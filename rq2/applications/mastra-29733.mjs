// A test case of α-Smith on mastra 1.80.0: finding.
// Observed: agentsmith.contracts.InjectedFailure: r.0.1.0.1.0.0.0:user
// Expected: the workflow fails by design, as the last lines state.

import { Agent } from "@mastra/core/agent";
import { Mastra } from "@mastra/core/mastra";
import { InMemoryStore } from "@mastra/core/storage";
import { createTool } from "@mastra/core/tools";
import * as defaultEngine from "@mastra/core/workflows";
import assert from "node:assert/strict";
import path from "node:path";
import { z } from "zod";

const REPLIES = {"r.0.1.0.0.0": [{"answer": [{"call": "c0"}, {"call": "c1"}], "turns": [[{"args": {}, "id": "c0", "name": "t0"}, {"args": {}, "id": "c1", "name": "t0"}]]}, {"answer": [{"field": "x2"}, {"field": "x2"}], "turns": []}], "r.0.1.0.1.0.0.0": [true]};  // What the environment answers each node, in order, cycling.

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

const { createStep, createWorkflow } = defaultEngine;
const storage = new InMemoryStore();
let mastra, workflows, agents, tools;
let heap = {};  // The workflow state that the last run ended with, which the next call starts from.
const finished = new Map();  // By run, what the program's onFinish callback last received.

// A workflow on the program's state, whose steps that fail are tried `retries` times more.
const workflow = (id, retries = 0) => createWorkflow({
  id, inputSchema: STATE, outputSchema: STATE, stateSchema: STATE,
  options: { validateInputs: true, ...(id === "program" ? { onFinish: (result) => { finished.set(result.runId, result); } } : {}) },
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

const r_0_1_0_0_0_t0 = createTool({
  id: "t0", description: "Generated deterministic tool.",
  inputSchema: z.object({ p0: z.number().int().optional() }),
  execute: intercepted("forward", false, ({ p0 = -3 }) => -2147483648 < p0),
});

const r_0_1_0_0_0_t1 = createTool({
  id: "t1", description: "Generated deterministic tool.",
  inputSchema: z.object({  }),
  execute: intercepted("forward", false, ({  }) => true === false),
});

async function r_0_0_0({ inputData, setState }) {
  const state = visible(inputData);
  await setState({ ["[\"shared\",\"a\"]"]: state.flag2 });
  return { ...inputData };
}

async function prompt_r_0_1_0_0_0({ inputData }) {
  const state = visible(inputData);
  return { prompt: pyjson({ flag2: state.flag2, x2: state.x2 }), state: inputData };
}

async function answer_r_0_1_0_0_0({ inputData: { text, state } }) {
  seen["r.0.1.0.0.0"] = (seen["r.0.1.0.0.0"] ?? 0) + 1;
  return { ...state, flag3: text };
}

async function r_0_1_0_1_0_0_0({ inputData }) {
  const state = visible(inputData);
  if (reply("r.0.1.0.1.0.0.0")) throw new Failure("r.0.1.0.1.0.0.0");
  return { ...inputData, x: state.x };
}

// The steps, the workflows and a Mastra that holds them, as an application starts.
async function boot() {
  await mastra?.stopWorkers?.();
  workflows = {};
  agents = {};
  tools = {};
  const r_0_0_0_step = step("r_0_0_0_step", r_0_0_0);
  agents.r_0_1_0_0_0_agent = new Agent({ id: "r_0_1_0_0_0_agent", name: "r_0_1_0_0_0_agent", instructions: "", model: scripted("r.0.1.0.0.0", { t0: "bool", t1: "bool" }), tools: { t0: r_0_1_0_0_0_t0, t1: r_0_1_0_0_0_t1 }, inputProcessors: [PASS_THROUGH], outputProcessors: [PASS_THROUGH] });
  const r_0_1_0_0_0_prompt = step("r_0_1_0_0_0_prompt", prompt_r_0_1_0_0_0, { outputSchema: z.object({ prompt: z.string(), state: STATE }) });
  const r_0_1_0_0_0_answer = step("r_0_1_0_0_0_answer", answer_r_0_1_0_0_0, { inputSchema: z.object({ text: z.string(), state: STATE }) });
  const r_0_1_0_0_0_model = register(workflow("r_0_1_0_0_0_model")
    .then(r_0_1_0_0_0_prompt)
    .map({ prompt: { step: r_0_1_0_0_0_prompt, path: "prompt" } })
    .agent(agents.r_0_1_0_0_0_agent, { maxSteps: 16, toolCallConcurrency: 1 }, { id: "r_0_1_0_0_0_agent" })
    .map({ text: { step: { id: "r_0_1_0_0_0_agent" }, path: "text" }, state: { step: r_0_1_0_0_0_prompt, path: "state" } })
    .then(r_0_1_0_0_0_answer)
    .commit());
  const r_0_1_0_1_0_0_0_step = step("r_0_1_0_1_0_0_0_step", r_0_1_0_1_0_0_0);
  const r_0_1_0_1_0_flow = register(workflow("r_0_1_0_1_0_flow")
    .dountil(r_0_1_0_1_0_0_0_step, async ({ iterationCount }) => iterationCount >= 3)
    .commit());
  const r_0_flow = register(workflow("r_0_flow")
    .then(r_0_0_0_step)
    .dountil(r_0_1_0_0_0_model, async ({ iterationCount }) => iterationCount >= 2)
    .dountil(r_0_1_0_1_0_flow, async ({ iterationCount }) => iterationCount >= 1)
    .commit());
  const program = register(workflow("program")
    .dountil(r_0_flow, async ({ iterationCount }) => iterationCount >= 3)
    .commit());
  mastra = new Mastra({ workflows, agents, tools, storage, logger: false });
}

// A run's outcome: its state, the pauses it waits on, or the error it failed with.
async function outcome(result, runId) {
  const program = mastra.getWorkflow("program");
  const reported = finished.get(runId);
  finished.delete(runId);
  if (reported?.status !== result.status)
    throw Object.assign(new Error(`the run ended ${result.status}, callbacks ${reported?.status}`), { name: "RunStatus" });
  result = { ...result, result: reported.result, error: reported.error, state: reported.state };
  if (result.state) heap = result.state;  // A failed run keeps what it wrote too.
  if (result.status === "failed") throw rethrown(result.error);
  if (result.status !== "success") throw Object.assign(new Error(`run ended ${result.status}`), { name: "RunStatus" });
  return { status: "success", runId, state: visible(result.result) };
}

async function start(input) {
  const run = await mastra.getWorkflow("program").createRun();
  const given = { inputData: input, initialState: heap, outputOptions: { includeState: true } };
  return outcome(await run.start(given), run.runId);
}

const CALLS = [{"flag": true, "flag2": false, "text": "a b", "x": -3, "x2": -9007199254740991, "x3": 28}, {"flag": true, "flag2": false, "text": "a b", "x": -3, "x2": -9007199254740991, "x3": 28}, {"flag": true, "flag2": false, "text": "a b", "x": -3, "x2": -9007199254740991, "x3": 28}];
const ADDRESSES = [["shared", "a"]];
const observed = { outputs: [], failure: null, heap: [] };
await boot();
try {
  for (const [index, value] of CALLS.entries()) {
    try {
      let current = await start(value);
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
const EXPECTED = {"outputs": [], "failure": [0, ["r.0.1.0.1.0.0.0"]], "replies": {"r.0.1.0.0.0": 2, "r.0.1.0.1.0.0.0": 1}, "heap": [[["shared", "a"], false]]};
console.log("observed:", JSON.stringify(observed));
console.log("expected:", JSON.stringify(EXPECTED));
assert.equal(pyjson(observed), pyjson(EXPECTED), "the run differs from the expected one");
