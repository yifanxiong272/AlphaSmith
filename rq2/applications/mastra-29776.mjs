// A test case of α-Smith on mastra 1.80.0: crash.
// Observed: agentsmith.backends.langgraphjs.bridge.JsError.Error: Error: Nested workflow run id not found: {"input":{"flag":true,"flag2":true,"text":"{\"a\": 1}{x}\r\n​\"</s>a bé\u001b[0mhello{\"a\": 1}中文​😀</s>\u0000☃☃\\</s>中文a b\r\n\r\n\\☃\\hello</s>\"é😀éa\n\tba\n\tb\r\n\u001b[0m\u0000 \\\r\n\r\néhello\u001b[0mhello</s>a\n\tbhello\u0000中文a\n\tba b\"\\\"hello{
// Expected: the workflow fails by design, as the last lines state.

import { Agent } from "@mastra/core/agent";
import { Mastra } from "@mastra/core/mastra";
import { InMemoryStore } from "@mastra/core/storage";
import { createTool } from "@mastra/core/tools";
import { getWorkflowSuspendedSteps } from "@mastra/core/workflows";
import * as eventedEngine from "@mastra/core/workflows/evented";
import assert from "node:assert/strict";
import path from "node:path";
import { z } from "zod";

const REPLIES = {"r.0.0": [{"answer": [{"field": "x"}], "turns": []}, {"answer": [{"call": "c1"}, {"call": "c0"}, {"field": "x"}], "turns": [[{"args": {"p0": "hello"}, "id": "c0", "name": "t0"}, {"args": {}, "id": "c1", "name": "t1"}]]}, {"answer": [{"call": "c1"}, {"call": "c0"}, {"call": "c2"}, {"field": "x"}], "turns": [[{"args": {}, "id": "c0", "name": "t1"}, {"args": {"p0": " "}, "id": "c1", "name": "t0"}, {"args": {"p0": ""}, "id": "c2", "name": "t0"}]]}], "r.1.0.0.0.0.0": [{"answer": [{"call": "c0"}], "turns": [[{"args": {"p0": 1}, "id": "c0", "name": "t0"}]]}]};  // What the environment answers each node, in order, cycling.

const seen = {};  // The replies each node consumed.

// A failure that the workflow raises by design, named after the node that raises it.
class Failure extends Error {
  constructor(uid) {
    super(uid);
    this.name = "Failure";
  }
}

// A node's next reply: its k-th interaction with the environment gets its k-th reply.
function reply(uid) {
  seen[uid] = (seen[uid] ?? 0) + 1;
  return REPLIES[uid][(seen[uid] - 1) % REPLIES[uid].length];
}

// A value as Python writes its JSON text with sorted keys, which scripted models read and answer in and which the
// application compares by; `ascii` escapes every character outside ASCII, as Python does unless told otherwise.
function pyjson(value, ascii = false) {
  if (Array.isArray(value)) return `[${value.map((item) => pyjson(item, ascii)).join(", ")}]`;
  if (value !== null && typeof value === "object") {
    const items = Object.keys(value).sort().map((key) => `${pyjson(key, ascii)}: ${pyjson(value[key], ascii)}`);
    return `{${items.join(", ")}}`;
  }
  const text = JSON.stringify(value);
  return ascii ? text.replace(/[\u0080-￿]/g, (unit) => `\\u${unit.charCodeAt(0).toString(16).padStart(4, "0")}`) : text;
}

// A value as Python writes it as text.
const pystr = (value) => typeof value === "boolean" ? (value ? "True" : "False") : String(value);

// A tool that fails on its arguments; the agent loop answers it to the model as an error result.
class ToolFailure extends Error {
  constructor() {
    super("");
    this.name = "ToolFailure";
  }
}

function failed() {
  throw new ToolFailure();
}

// The workflow's fields in a step's input: a reserved field starts with `_`, and a field may be unset.
const visible = (state) => Object.fromEntries(Object.entries(state ?? {}).filter(([key, value]) =>
  !key.startsWith("_") && value !== undefined));

// The reserved fields of a step's input, which its output carries on.
const hidden = (state) => Object.fromEntries(Object.entries(state ?? {}).filter(([key]) => key.startsWith("_")));

const STATE = z.record(z.string(), z.any());  // The schema of a step's input and output, and of the workflow state.

// A processor that leaves the agent's messages, steps and streamed parts as they are.
const PASS_THROUGH = {
  id: "pass-through",
  processInput: async ({ messages }) => messages,
  processInputStep: async () => ({}),
  processOutputStream: async ({ part }) => part,
  processOutputStep: async ({ messages }) => messages,
  processOutputResult: async ({ messages }) => messages,
};

// A tool's result as the conversation carries it, typed again.
const TYPED = { int: Number, bool: (text) => text === "true", str: String };

// A model that replies as scripted through the AI SDK's model interface (LanguageModelV2): its tool calls turn by
// turn, then an answer that cites the calls' results and fields of the prompt. `returns` gives the type of each
// tool's result. Streamed, the answer comes per character and each call as a whole part.
function scripted(uid, returns) {
  const usage = { inputTokens: 0, outputTokens: 0, totalTokens: 0 };
  const turn = async ({ prompt }) => {
    const script = REPLIES[uid][(seen[uid] ?? 0) % REPLIES[uid].length];
    const parts = prompt.flatMap((message) => (typeof message.content === "string"
      ? [{ type: "text", text: message.content }] : message.content).map((part) => ({ ...part, role: message.role })));
    const asked = prompt.filter((message) => message.role === "assistant" && typeof message.content !== "string"
      && message.content.some((part) => part.type === "tool-call")).length;
    if (asked < script.turns.length) {
      return { content: script.turns[asked].map((call) => ({ type: "tool-call", toolCallId: call.id, toolName: call.name,
                                                               input: JSON.stringify(call.args) })), finishReason: "tool-calls" };
    }
    const values = JSON.parse(parts.filter((part) => part.role === "user" && part.type === "text").map((part) => part.text).join(""));
    const results = Object.fromEntries(parts.filter((part) => part.type === "tool-result").map((part) => {
      const { type, value } = part.output ?? {};
      const text = typeof value === "string" ? value : JSON.stringify(value);
      return [part.toolCallId, type?.startsWith("error") ? null : TYPED[returns[part.toolName]](text)];
    }));
    const cited = script.answer.map((ref) => "call" in ref ? results[ref.call] : values[ref.field]);
    return { content: [{ type: "text", text: pyjson(cited) }], finishReason: "stop" };
  };
  return {
    specificationVersion: "v2", provider: "agentsmith", modelId: "scripted", supportedUrls: {},
    async doGenerate(options) { return { ...await turn(options), usage, warnings: [] }; },
    async doStream(options) {
      const { content, finishReason } = await turn(options);
      const parts = [{ type: "stream-start", warnings: [] }];
      for (const part of content) {
        if (part.type !== "text") { parts.push(part); continue; }
        parts.push({ type: "text-start", id: "0" });
        for (const piece of [...part.text]) parts.push({ type: "text-delta", id: "0", delta: piece });
        parts.push({ type: "text-end", id: "0" });
      }
      parts.push({ type: "finish", finishReason, usage });
      const stream = new ReadableStream({ start(controller) {
        parts.forEach((part) => controller.enqueue(part));
        controller.close();
      } });
      return { stream };
    },
  };
}

// A model's tool behind the node's interceptor, which sees a call as the model made it: it passes the call on, adds
// one to every integer argument first, or answers the call itself with `zero`, the zero of the tool's type.
const intercepted = (mode, zero, run) => (args) => mode === "zero" ? zero : run(mode !== "shift_int" ? args
  : Object.fromEntries(Object.entries(args).map(([key, value]) => [key, Number.isInteger(value) ? value + 1 : value])));

// A model node's run of its agent, from its prompt or, once its pending tool call is approved, from where it
// stopped: its answer's text, or by option (`approval`) a tool call that it asks to approve, with the agent run that
// resumes it. A streamed run is read to its end, or by option (`piped`) piped as text into the step's writer.
async function agentRun(agent, prompt, approved, { streaming, approval, concurrency, piped }, writer) {
  let output;
  if (approved) {
    output = streaming ? await agent.approveToolCall(approved) : await agent.approveToolCallGenerate(approved);
  } else {
    const options = { maxSteps: 16, toolCallConcurrency: concurrency, ...(approval ? { requireToolApproval: true } : {}) };
    output = streaming ? await agent.stream(prompt, options) : await agent.generate(prompt, options);
  }
  if (streaming) {
    if (piped && writer) await output.textStream.pipeTo(writer);
    else for await (const _ of output.fullStream) { /* every chunk */ }
  }
  const [text, finishReason, pending] = await Promise.all([output.text, output.finishReason, output.suspendPayload]);
  if (finishReason === "suspended") return { approval: { runId: output.runId, toolCallId: pending.toolCallId } };
  return { text };
}

// The failures by design that an error stands for, or null for any other error. Mastra hands a failed run's error
// back as a plain object that keeps its name and message.
const failures = (error) => error?.name === "Failure" ? [error.message] : null;

// An error of the same identity as `error`: the same name and message.
const rethrown = (error) => Object.assign(new Error(error?.message ?? String(error)), { name: error?.name ?? "Error" });

// The pauses behind a suspended step: a request's own, or those that a forwarding step carries, each with the resume
// data that reaches it from the step at `path`.
function pauses(path, payload) {
  if (payload?.forwarded) return payload.forwarded.map((item) => ({ ...item, path, wrap: [item.path, ...item.wrap] }));
  return [{ request: payload?.request, approval: Boolean(payload?.approval), path, wrap: [] }];
}

const { createStep, createWorkflow } = eventedEngine;
const storage = new InMemoryStore();
let mastra, workflows, agents, tools;
let heap = {};  // The workflow state that the last run ended with, which the next call starts from.

// A workflow on the program's state, whose steps that fail are tried `retries` times more.
const workflow = (id, retries = 0) => createWorkflow({
  id, inputSchema: STATE, outputSchema: STATE, stateSchema: STATE,
  options: { validateInputs: true, shouldPersistSnapshot: ({ workflowStatus }) => !["running", "pending"].includes(workflowStatus) },
  retryConfig: { attempts: retries, delay: 0 },
});

const step = (id, execute, extra = {}) => createStep({
  id, inputSchema: STATE, outputSchema: STATE, stateSchema: STATE, resumeSchema: z.any(), execute,
  ...extra,
});

function register(made) {
  workflows[made.id] = made;
  return made;
}

const r_0_0_t0 = createTool({
  id: "t0", description: "Generated deterministic tool.",
  inputSchema: z.object({ p0: z.string() }),
  execute: intercepted("none", "", ({ p0 }) => p0 + p0),
});

const r_0_0_t1 = createTool({
  id: "t1", description: "Generated deterministic tool.",
  inputSchema: z.object({  }),
  execute: intercepted("none", "", ({  }) => String(-3)),
});

const r_1_0_0_0_0_0_t0 = createTool({
  id: "t0", description: "Generated deterministic tool.",
  inputSchema: z.object({ p0: z.number().int() }),
  execute: intercepted("shift_int", false, ({ p0 }) => 12 < p0),
});

const r_1_0_0_0_0_0_t1 = createTool({
  id: "t1", description: "Generated deterministic tool.",
  inputSchema: z.object({ p0: z.number().int() }),
  execute: intercepted("shift_int", false, ({ p0 }) => -68 < p0),
});

async function r_0_0({ inputData, resumeData, suspendData, suspend, writer }) {
  const state = visible(inputData);
  await writer?.write({ type: "progress", uid: "r.0.0" });
  const agent = mastra.getAgent("r_0_0_agent");
  const { text, approval } = await agentRun(agent, pyjson({ text: state.text, x: state.x }), resumeData !== undefined ? suspendData?.approval : undefined, { streaming: false, approval: true, concurrency: 10, piped: true }, writer);
  if (approval) return suspend({ request: "r.0.0", approval });
  seen["r.0.0"] = (seen["r.0.0"] ?? 0) + 1;
  return { ...inputData, text2: text };
}

async function r_1_0_0_0_0_0({ inputData, resumeData, suspendData, suspend, writer }) {
  const state = visible(inputData);
  await writer?.write({ type: "progress", uid: "r.1.0.0.0.0.0" });
  const agent = mastra.getAgent("r_1_0_0_0_0_0_agent");
  const { text, approval } = await agentRun(agent, pyjson({ text: state.text, text2: state.text2 }), resumeData !== undefined ? suspendData?.approval : undefined, { streaming: false, approval: true, concurrency: 10, piped: true }, writer);
  if (approval) return suspend({ request: "r.1.0.0.0.0.0", approval });
  seen["r.1.0.0.0.0.0"] = (seen["r.1.0.0.0.0.0"] ?? 0) + 1;
  return { ...inputData, text2: text };
}

async function r_1_0_0_0_1({ inputData, writer }) {
  const state = visible(inputData);
  await writer?.write({ type: "progress", uid: "r.1.0.0.0.1" });
  if (state.flag2) throw new Failure("r.1.0.0.0.1");
  return { ...inputData, x3: state.x3 };
}

async function r_1_0_0_1_0({ inputData, writer }) {
  const state = visible(inputData);
  await writer?.write({ type: "progress", uid: "r.1.0.0.1.0" });
  return { ...inputData, text2: pystr(state.x2) };
}

async function r_1_1_0_0({ inputData, setState, writer }) {
  const state = visible(inputData);
  await writer?.write({ type: "progress", uid: "r.1.1.0.0" });
  await setState({ ["[\"shared\",\"b\"]"]: state.x2 });
  return { ...inputData };
}

// The steps, the workflows and a Mastra that holds them, as an application starts.
async function boot() {
  await mastra?.stopWorkers?.();
  workflows = {};
  agents = {};
  tools = {};
  agents.r_0_0_agent = new Agent({ id: "r_0_0_agent", name: "r_0_0_agent", instructions: "", model: scripted("r.0.0", { t0: "str", t1: "str" }), tools: { t0: r_0_0_t0, t1: r_0_0_t1 }, inputProcessors: [PASS_THROUGH], outputProcessors: [PASS_THROUGH] });
  const r_0_0_step = step("r_0_0_step", r_0_0);
  const r_0_graph = register(workflow("r_0_graph")
    .then(r_0_0_step)
    .commit());
  agents.r_1_0_0_0_0_0_agent = new Agent({ id: "r_1_0_0_0_0_0_agent", name: "r_1_0_0_0_0_0_agent", instructions: "", model: scripted("r.1.0.0.0.0.0", { t0: "bool", t1: "bool" }), tools: { t0: r_1_0_0_0_0_0_t0, t1: r_1_0_0_0_0_0_t1 }, inputProcessors: [PASS_THROUGH], outputProcessors: [PASS_THROUGH] });
  const r_1_0_0_0_0_0_step = step("r_1_0_0_0_0_0_step", r_1_0_0_0_0_0);
  const r_1_0_0_0_0_graph = register(workflow("r_1_0_0_0_0_graph")
    .then(r_1_0_0_0_0_0_step)
    .commit());
  const r_1_0_0_0_1_step = step("r_1_0_0_0_1_step", r_1_0_0_0_1);
  const r_1_0_0_0_flow = register(workflow("r_1_0_0_0_flow")
    .then(r_1_0_0_0_0_graph)
    .then(r_1_0_0_0_1_step)
    .commit());
  const r_1_0_0_1_base = step("r_1_0_0_1_base", async ({ inputData }) => inputData);
  const r_1_0_0_1_instances = step("r_1_0_0_1_instances", async ({ inputData }) => Array.from({ length: Math.max(0, Math.min(inputData.x, 3)) },
    (_, index) => ({ ...hidden(inputData), ...visible(inputData), j: index })),
    { outputSchema: z.array(STATE) });
  const r_1_0_0_1_combine = step("r_1_0_0_1_combine", async ({ inputData, getStepResult }) => {
    const before = getStepResult("r_1_0_0_1_base"), updates = inputData.map(visible);
    return { ...before, text2: updates.reduce((all, update) => all + update.text2, "") };
  }, { inputSchema: z.array(STATE) });
  const r_1_0_0_1_0_step = step("r_1_0_0_1_0_step", r_1_0_0_1_0);
  const r_1_0_0_1_flow = register(workflow("r_1_0_0_1_flow")
    .then(r_1_0_0_1_base)
    .then(r_1_0_0_1_instances)
    .foreach(r_1_0_0_1_0_step, { concurrency: 1 })
    .then(r_1_0_0_1_combine)
    .commit());
  const r_1_0_0_join = step("r_1_0_0_join", async ({ inputData }) => inputData[["r_1_0_0_0_flow", "r_1_0_0_1_flow"].find((id) => inputData[id] != null)], { inputSchema: z.any() });
  const r_1_1_0_0_step = step("r_1_1_0_0_step", r_1_1_0_0);
  const r_1_1_0_retried = register(workflow("r_1_1_0_retried", 2)
    .then(r_1_1_0_0_step)
    .commit());
  const r_1_1_graph = register(workflow("r_1_1_graph")
    .then(r_1_1_0_retried)
    .commit());
  const program = register(workflow("program")
    .then(r_0_graph)
    .branch([[async ({ inputData }) => inputData.flag, r_1_0_0_0_flow], [async ({ inputData }) => !inputData.flag, r_1_0_0_1_flow]])
    .then(r_1_0_0_join)
    .then(r_1_1_graph)
    .commit());
  mastra = new Mastra({ workflows, agents, tools, storage, logger: false });
  await mastra.startWorkers();
}

// A new Mastra over what was saved, as after a process restart.
async function restart() {
  await mastra.stopWorkers?.();
  await boot();
}

// A run's outcome: its state, the pauses it waits on, or the error it failed with.
async function outcome(result, runId) {
  for await (const _ of result.fullStream) { /* every chunk */ }
  result = await result.result;
  const program = mastra.getWorkflow("program");
  if (result.state) heap = result.state;  // A failed run keeps what it wrote too.
  if (result.status === "failed") throw rethrown(result.error);
  if (result.status === "suspended") {
    const stored = getWorkflowSuspendedSteps(await program.getWorkflowRunById(runId));
    return { status: "suspended", runId, pending: stored.flatMap((item) => {
      const [label] = Object.values(item.resumeLabels ?? {});
      const target = label && [label.stepId];
      return pauses(item.path, item.suspendPayload).map((pause) => ({ ...pause, target }));
    }) };
  }
  if (result.status !== "success") throw Object.assign(new Error(`run ended ${result.status}`), { name: "RunStatus" });
  return { status: "success", runId, state: visible(result.result) };
}

async function start(input) {
  const run = await mastra.getWorkflow("program").createRun();
  const given = { inputData: input, initialState: heap, outputOptions: { includeState: true } };
  return outcome(run.stream(given), run.runId);
}

async function resume(runId, step, data) {
  const run = await mastra.getWorkflow("program").createRun({ runId });
  const given = { step, resumeData: data, outputOptions: { includeState: true } };
  return outcome(run.resumeStream(given), runId);
}

const CALLS = [{"flag": true, "flag2": true, "text": "{\"a\": 1}{x}\r\n​\"</s>a bé\u001b[0mhello{\"a\": 1}中文​😀</s>\u0000☃☃\\</s>中文a b\r\n\r\n\\☃\\hello</s>\"é😀éa\n\tba\n\tb\r\n\u001b[0m\u0000 \\\r\n\r\néhello\u001b[0mhello</s>a\n\tbhello\u0000中文a\n\tba b\"\\\"hello{\"a\": 1}\u0000éa bnulla ba b\r\n​\u001b[0ma b\u001b[0m😀</s>☃中文é\"☃a\n\tb ​中文\\\r\na\n\tb😀\"", "text2": "a\n\tbé \r\n☃\"a\n\tb\"a bhello \r\n中文☃​\r\n\u0000\u001b[0ma bhello​😀a\n\tbé\r\n{x}\r\n\u001b[0m\r\nnull \"中文​a\n\tba\n\tbénull  {\"a\": 1}\u001b[0ma\n\tb☃a b\"</s>\u0000</s>☃\u0000\u001b[0m\u001b[0m{x}a ba b😀😀\u0000\r\nhello 😀😀\u001b[0m☃é😀hello\u0000中文☃\\☃hello\r\n{\"a\": 1}😀\r\n\\{x}😀​\u001b[0mé\u001b[0mé\u0000{x}a b</s>\u0000\u0000{\"a\": 1}​a\n\tb é\r\na b\u0000</s>\u001b[0m{\"a\": 1}a b\u0000中文​中文\\\r\n\u001b[0m a\n\tb\\😀éa b​\u0000\u001b[0m\r\n​\" \u001b[0m hello{x}\u001b[0mé a b\"a b a\n\tb</s>a\n\tb中文​{x}{\"a\": 1}\r\n\r\na b{x}\u001b[0m \r\na b\\</s>a b😀{x}</s> \u001b[0m\\ \u001b[0m中文😀é \u0000\u001b[0m\\☃中文​a\n\tb{\"a\": 1}\u0000​\u001b[0m</s>☃éa\n\tb helloéhello​\r\n中文​hello☃{x}é\"{x}</s>中文\"​a\n\tb☃​a b{\"a\": 1}\"", "x": 9007199254740991, "x2": -2147483648, "x3": -2147483648}, {"flag": false, "flag2": true, "text": " ", "text2": "\u001b[0m", "x": 99, "x2": 2147483647, "x3": -1}];
const ADDRESSES = [["shared", "b"]];
const observed = { outputs: [], failure: null, heap: [] };
await boot();
try {
  for (const [index, value] of CALLS.entries()) {
    try {
      let current = await start(value);
      while (current.status === "suspended") {
        const pause = current.pending[0];  // Mastra resumes one suspended step at a time.
        let data = pause.approval ? { approve: true } : { value: reply(pause.request) };
        for (const inner of [...pause.wrap].reverse()) data = { step: inner, data };
        await restart();
        const run = current.runId, step = pause.path;
        current = await resume(run, step, data);
      }
      observed.outputs.push(current.state);
    } catch (error) {  // The workflow fails by design; no later call is made.
      if (!failures(error)) throw error;
      observed.failure = [index, failures(error)];
      break;
    }
  }
  const cells = heap;
  for (const address of ADDRESSES)
    if (JSON.stringify(address) in cells) observed.heap.push([address, cells[JSON.stringify(address)]]);
} finally {
  await mastra.stopWorkers?.();
}
observed.replies = Object.fromEntries(Object.entries(seen).sort());
const EXPECTED = {"outputs": [], "failure": [0, ["r.1.0.0.0.1"]], "replies": {"r.0.0": 1, "r.1.0.0.0.0.0": 1}, "heap": []};
console.log("observed:", JSON.stringify(observed));
console.log("expected:", JSON.stringify(EXPECTED));
assert.equal(pyjson(observed), pyjson(EXPECTED), "the run differs from the expected one");
