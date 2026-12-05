// A test case of α-Smith on mastra 1.80.0: finding.
// Observed: the run ends as ok, and differs from the expected one below.

import { Agent } from "@mastra/core/agent";
import { Mastra } from "@mastra/core/mastra";
import { InMemoryStore } from "@mastra/core/storage";
import { createTool } from "@mastra/core/tools";
import { rehydrateWorkflow, toStorableGraph } from "@mastra/core/workflows";
import * as eventedEngine from "@mastra/core/workflows/evented";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import path from "node:path";
import { z } from "zod";

const REPLIES = {"r.0.0.0.1.1.0": [{"answer": [{"call": "c0"}, {"field": "x"}], "turns": [[{"args": {"p0": -71}, "id": "c0", "name": "t0"}]]}], "r.0.1.0": [{"answer": [], "turns": []}, {"answer": [], "turns": []}, {"answer": [{"call": "c0"}, {"call": "c1"}], "turns": [[{"args": {}, "id": "c0", "name": "t1"}], [{"args": {"p0": true}, "id": "c1", "name": "t0"}]]}]};  // What the environment answers each node, in order, cycling.

const seen = {};  // The replies each node consumed.

// A failure that the workflow raises by design, named after the node that raises it.
class Failure extends Error {
  constructor(uid) {
    super(uid);
    this.name = "Failure";
  }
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

const sleep = (seconds) => new Promise((resolve) => setTimeout(resolve, seconds * 1000));

const SEED = "4df36797594f782a";  // Fixes the waits of this application's schedule.

const RUNS = {};  // How often a node ran on a state.

// A short wait, in seconds, before a node runs, so that tasks interleave differently: fixed by the node, its state
// and how often it ran on that state.
function wait(uid, state) {
  const key = `${SEED}:${uid}:${pyjson(state, true)}`;
  RUNS[key] = (RUNS[key] ?? 0) + 1;
  return [0, 0, 0.001, 0.003, 0.01][createHash("sha256").update(`${key}:${RUNS[key]}`).digest()[0] % 5];
}

// A parallel's state from its branches' states: of each branch the fields that it writes (`written`, in the
// branches' order); no branch changes the other fields.
function joined(branches, written) {
  const state = { ...branches[0] };
  branches.forEach((branch, index) => written[index].forEach((field) => { state[field] = branch[field]; }));
  return state;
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

// The reserved fields of a step's input, which its output carries on.
const hidden = (state) => Object.fromEntries(Object.entries(state ?? {}).filter(([key]) => key.startsWith("_")));

const STATE = z.record(z.string(), z.any());  // The schema of a step's input and output, and of the workflow state.

const LOOSE = z.object({}).passthrough();  // A tool step's object that is not a state: branch outputs, a mapping's.

// A step of a dynamic workflow: a tool registered under its id (in `tools`), whose execution context carries the
// workflow's. It declares a state (`schema`) or what the step declares: an object as it is, a map's instances as
// states, and anything else as an object.
function toolStep(createStep, tools, schema, id, execute, extra = {}) {
  const declared = (given) => !given ? schema : given instanceof z.ZodObject ? given
    : given instanceof z.ZodArray ? z.array(schema) : LOOSE;
  const { retries, inputSchema, outputSchema, suspendSchema, resumeSchema } = extra;
  tools[id] = createTool({
    id, description: id, inputSchema: declared(inputSchema), outputSchema: declared(outputSchema),
    suspendSchema, resumeSchema,
    execute: (inputData, { workflow, writer }) => execute({
      inputData, state: workflow.state, setState: workflow.setState, resumeData: workflow.resumeData,
      suspendData: workflow.suspendPayload, suspend: workflow.suspend, writer }) });
  return createStep(tools[id], retries ? { retries } : {});
}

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
let graphs, kept = false;  // The workflows' stored graphs, and whether Mastra keeps them.

// A workflow on the program's state, whose steps that fail are tried `retries` times more.
const workflow = (id, retries = 0) => createWorkflow({
  id, inputSchema: STATE, outputSchema: STATE, stateSchema: STATE,
  options: { validateInputs: true },
  retryConfig: { attempts: retries, delay: 0 },
});

const SCHEMA = z.object({ flag: z.boolean().optional(), text: z.string().optional(), text2: z.string().optional(), x: z.number().int().optional(), size: z.string().optional(), slot: z.number().int().optional(), flag2: z.number().int().optional(), _rounds_r_0_0_0_0: z.number().optional(), _rounds_r_0_1: z.number().optional() }).passthrough();
const step = (id, execute, extra = {}) => toolStep(createStep, tools, SCHEMA, id, execute, extra);

function register(made) {
  workflows[made.id] = made;
  return made;
}

const r_0_0_0_1_1_0_t0 = createTool({
  id: "t0", description: "Generated deterministic tool.",
  inputSchema: z.object({ p0: z.number().int().optional() }),
  execute: intercepted("none", 0, ({ p0 = 2147483647 }) => p0 < 0 ? failed() : p0),
});

const r_0_0_0_1_1_0_t1 = createTool({
  id: "t1", description: "Generated deterministic tool.",
  inputSchema: z.object({ p0: z.number().int().optional() }),
  execute: intercepted("none", "", ({ p0 = -9007199254740991 }) => String(p0)),
});

const r_0_1_0_t0 = createTool({
  id: "t0", description: "Generated deterministic tool.",
  inputSchema: z.object({ p0: z.boolean() }),
  execute: intercepted("forward", false, ({ p0 }) => !p0),
});

const r_0_1_0_t1 = createTool({
  id: "t1", description: "Generated deterministic tool.",
  inputSchema: z.object({  }),
  execute: intercepted("forward", 0, ({  }) => -9007199254740991 - 9007199254740991),
});

async function r_0_0_0_0_0_0({ inputData, writer }) {
  const state = visible(inputData);
  await sleep(wait("r.0.0.0.0.0.0", state));
  await writer?.write({ type: "progress", uid: "r.0.0.0.0.0.0" });
  return { ...inputData, x: state.x + 0 };
}

async function r_0_0_0_1_0_0({ inputData, setState, writer }) {
  const state = visible(inputData);
  await sleep(wait("r.0.0.0.1.0.0", state));
  await writer?.write({ type: "progress", uid: "r.0.0.0.1.0.0" });
  await setState({ ["[\"shared\",\"a\"]"]: state.x });
  return { ...inputData };
}

async function r_0_0_0_1_1_0({ inputData, writer }) {
  const state = visible(inputData);
  await sleep(wait("r.0.0.0.1.1.0", state));
  await writer?.write({ type: "progress", uid: "r.0.0.0.1.1.0" });
  const agent = mastra.getAgent("r_0_0_0_1_1_0_agent");
  const { text } = await agentRun(agent, pyjson({ text: state.text, x: state.x }), undefined, { streaming: false, approval: false, concurrency: 10, piped: true }, writer);
  seen["r.0.0.0.1.1.0"] = (seen["r.0.0.0.1.1.0"] ?? 0) + 1;
  return { ...inputData, size: text };
}

async function r_0_1_0({ inputData, writer }) {
  const state = visible(inputData);
  await sleep(wait("r.0.1.0", state));
  await writer?.write({ type: "progress", uid: "r.0.1.0" });
  const agent = mastra.getAgent("r_0_1_0_agent");
  const { text } = await agentRun(agent, pyjson({ size: state.size, text: state.text }), undefined, { streaming: false, approval: false, concurrency: 10, piped: true }, writer);
  seen["r.0.1.0"] = (seen["r.0.1.0"] ?? 0) + 1;
  return { ...inputData, size: text };
}

async function r_1_0_0_0_0({ inputData, setState, writer }) {
  const state = visible(inputData);
  await sleep(wait("r.1.0.0.0.0", state));
  await writer?.write({ type: "progress", uid: "r.1.0.0.0.0" });
  await setState({ ["[\"r\",\"1\",\"0\",\"0\",\"0\",\"0\",\"value\"]"]: state.x });
  return { ...inputData, slot: state.x };
}

async function r_1_0_0_0_1_0({ inputData, setState, writer }) {
  const state = visible(inputData);
  await sleep(wait("r.1.0.0.0.1.0", state));
  await writer?.write({ type: "progress", uid: "r.1.0.0.0.1.0" });
  await setState({ ["[\"r\",\"1\",\"0\",\"0\",\"0\",\"1\",\"0\",\"value\"]"]: state.slot });
  return { ...inputData, flag2: state.slot };
}

async function r_1_0_0_1({ inputData, setState, writer }) {
  const state = visible(inputData);
  await sleep(wait("r.1.0.0.1", state));
  await writer?.write({ type: "progress", uid: "r.1.0.0.1" });
  await setState({ ["[\"r\",\"1\",\"0\",\"0\",\"1\",\"value\"]"]: state.x });
  return { ...inputData, x: state.x };
}

// The steps, the workflows and a Mastra that holds them, as an application starts.
async function boot() {
  await mastra?.stopWorkers?.();
  workflows = {};
  agents = {};
  tools = {};
  const r_0_0_0_0_count = step("r_0_0_0_0_count", async ({ inputData }) => ({ ...inputData, _rounds_r_0_0_0_0: inputData._rounds_r_0_0_0_0 + 1 }));
  const r_0_0_0_0_0_0_step = step("r_0_0_0_0_0_0_step", r_0_0_0_0_0_0);
  const r_0_0_0_0_round = register(workflow("r_0_0_0_0_round")
    .then(r_0_0_0_0_0_0_step)
    .then(r_0_0_0_0_count)
    .commit());
  const r_0_0_0_0_reset = step("r_0_0_0_0_reset", async ({ inputData }) => ({ ...inputData, _rounds_r_0_0_0_0: 0 }));
  const r_0_0_0_0_rounds = register(workflow("r_0_0_0_0_rounds")
    .then(r_0_0_0_0_reset)
    .dowhile(r_0_0_0_0_round, { predicate: { op: "and", args: [
      { op: "lt", left: { path: "inputData._rounds_r_0_0_0_0" }, right: { literal: 3 } },
      { op: "truthy", value: { path: "inputData.flag" } }] } })
    .commit());
  const r_0_0_0_0_skip = step("r_0_0_0_0_skip", async ({ inputData }) => inputData);
  const r_0_0_0_0_join = step("r_0_0_0_0_join", async ({ inputData }) => inputData[["r_0_0_0_0_rounds", "r_0_0_0_0_skip"].find((id) => inputData[id] != null)], { inputSchema: z.any() });
  const r_0_0_0_0_flow = register(workflow("r_0_0_0_0_flow")
    .branch([[{ predicate: { op: "truthy", value: { path: "inputData.flag" } } }, r_0_0_0_0_rounds], [{ predicate: { op: "falsy", value: { path: "inputData.flag" } } }, r_0_0_0_0_skip]])
    .then(r_0_0_0_0_join)
    .commit());
  const r_0_0_0_1_0_0_step = step("r_0_0_0_1_0_0_step", r_0_0_0_1_0_0);
  const r_0_0_0_1_0_flow = register(workflow("r_0_0_0_1_0_flow")
    .then(r_0_0_0_1_0_0_step)
    .commit());
  agents.r_0_0_0_1_1_0_agent = new Agent({ id: "r_0_0_0_1_1_0_agent", name: "r_0_0_0_1_1_0_agent", instructions: "", model: scripted("r.0.0.0.1.1.0", { t0: "int", t1: "str" }), tools: { t0: r_0_0_0_1_1_0_t0, t1: r_0_0_0_1_1_0_t1 } });
  const r_0_0_0_1_1_0_step = step("r_0_0_0_1_1_0_step", r_0_0_0_1_1_0);
  const r_0_0_0_1_1_flow = register(workflow("r_0_0_0_1_1_flow")
    .then(r_0_0_0_1_1_0_step)
    .commit());
  const r_0_0_0_1_join = step("r_0_0_0_1_join", async ({ inputData }) => {
    const states = ["r_0_0_0_1_0_flow", "r_0_0_0_1_1_flow"].map((id) => inputData[id]);
    return { ...hidden(states[0]), ...joined(states.map(visible), [[], ["size"]]) };
  }, { inputSchema: z.any() });
  const r_0_0_0_1_flow = register(workflow("r_0_0_0_1_flow")
    .parallel([r_0_0_0_1_0_flow, r_0_0_0_1_1_flow])
    .then(r_0_0_0_1_join)
    .commit());
  const r_0_0_0_join = step("r_0_0_0_join", async ({ inputData }) => {
    const states = ["r_0_0_0_0_flow", "r_0_0_0_1_flow"].map((id) => inputData[id]);
    return { ...hidden(states[0]), ...joined(states.map(visible), [["x"], ["size"]]) };
  }, { inputSchema: z.any() });
  const r_0_1_count = step("r_0_1_count", async ({ inputData }) => ({ ...inputData, _rounds_r_0_1: inputData._rounds_r_0_1 + 1 }));
  agents.r_0_1_0_agent = new Agent({ id: "r_0_1_0_agent", name: "r_0_1_0_agent", instructions: "", model: scripted("r.0.1.0", { t0: "bool", t1: "int" }), tools: { t0: r_0_1_0_t0, t1: r_0_1_0_t1 } });
  const r_0_1_0_step = step("r_0_1_0_step", r_0_1_0);
  const r_0_1_round = register(workflow("r_0_1_round")
    .then(r_0_1_0_step)
    .then(r_0_1_count)
    .commit());
  const r_0_1_reset = step("r_0_1_reset", async ({ inputData }) => ({ ...inputData, _rounds_r_0_1: 0 }));
  const r_0_1_rounds = register(workflow("r_0_1_rounds")
    .then(r_0_1_reset)
    .dowhile(r_0_1_round, { predicate: { op: "and", args: [
      { op: "lt", left: { path: "inputData._rounds_r_0_1" }, right: { literal: 1 } },
      { op: "truthy", value: { path: "inputData.flag" } }] } })
    .commit());
  const r_0_1_skip = step("r_0_1_skip", async ({ inputData }) => inputData);
  const r_0_1_join = step("r_0_1_join", async ({ inputData }) => inputData[["r_0_1_rounds", "r_0_1_skip"].find((id) => inputData[id] != null)], { inputSchema: z.any() });
  const r_1_0_0_0_0_step = step("r_1_0_0_0_0_step", r_1_0_0_0_0);
  const r_1_0_0_0_1_0_step = step("r_1_0_0_0_1_0_step", r_1_0_0_0_1_0);
  const r_1_0_0_0_flow = register(workflow("r_1_0_0_0_flow")
    .then(r_1_0_0_0_0_step)
    .sleep(1, { id: "r_1_0_0_0_sleep" })
    .then(r_1_0_0_0_1_0_step)
    .commit());
  const r_1_0_0_1_step = step("r_1_0_0_1_step", r_1_0_0_1);
  const r_1_0_0_join = step("r_1_0_0_join", async ({ inputData }) => {
    const states = ["r_1_0_0_0_flow", "r_1_0_0_1_step"].map((id) => inputData[id]);
    return { ...hidden(states[0]), ...joined(states.map(visible), [["flag2", "slot"], ["x"]]) };
  }, { inputSchema: z.any() });
  const program = register(workflow("program")
    .parallel([r_0_0_0_0_flow, r_0_0_0_1_flow])
    .then(r_0_0_0_join)
    .sleep(1, { id: "r_0_sleep" })
    .branch([[{ predicate: { op: "truthy", value: { path: "inputData.flag" } } }, r_0_1_rounds], [{ predicate: { op: "falsy", value: { path: "inputData.flag" } } }, r_0_1_skip]])
    .then(r_0_1_join)
    .sleep(1, { id: "r_sleep" })
    .parallel([r_1_0_0_0_flow, r_1_0_0_1_step])
    .then(r_1_0_0_join)
    .commit());
  mastra = new Mastra({ workflows: {}, agents, tools, storage, logger: false });
  const exported = z.toJSONSchema(SCHEMA, { io: "input" });
  const schema = { ...exported, additionalProperties: true };
  const state = { type: "object", additionalProperties: true };
  graphs ??= Object.values(workflows).map((made) => ({
    id: made.id, inputSchema: schema, outputSchema: schema, stateSchema: state,
    graph: toStorableGraph(made.stepGraph) }));
  for (const graph of graphs) {
    const { workflow: made } = await rehydrateWorkflow(graph, mastra, { engineType: "evented" });
    mastra.addWorkflow(made);
  }
  await mastra.startWorkers();
}

// A run's outcome: its state, the pauses it waits on, or the error it failed with.
async function outcome(result, runId) {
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

const CALLS = [{"flag": true, "text": " ", "text2": "{x}", "x": -1}, {"flag": true, "text": " ", "text2": "{x}", "x": -1}, {"flag": false, "text": "\\", "text2": "😀", "x": 2}, {"flag": false, "text": "\\", "text2": "😀", "x": 2}];
const ADDRESSES = [["r", "1", "0", "0", "0", "0", "value"], ["r", "1", "0", "0", "0", "1", "0", "value"], ["r", "1", "0", "0", "1", "value"], ["shared", "a"]];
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
const EXPECTED = {"outputs": [{"flag": true, "text": " ", "text2": "{x}", "x": -1, "size": "[]", "slot": -1, "flag2": -1}, {"flag": true, "text": " ", "text2": "{x}", "x": -1, "size": "[]", "slot": -1, "flag2": -1}, {"flag": false, "text": "\\", "text2": "😀", "x": 2, "size": "[null, 2]", "slot": 2, "flag2": 2}, {"flag": false, "text": "\\", "text2": "😀", "x": 2, "size": "[null, 2]", "slot": 2, "flag2": 2}], "failure": null, "replies": {"r.0.0.0.1.1.0": 4, "r.0.1.0": 2}, "heap": [[["r", "1", "0", "0", "0", "0", "value"], 2], [["r", "1", "0", "0", "0", "1", "0", "value"], 2], [["r", "1", "0", "0", "1", "value"], 2], [["shared", "a"], 2]]};
console.log("observed:", JSON.stringify(observed));
console.log("expected:", JSON.stringify(EXPECTED));
assert.equal(pyjson(observed), pyjson(EXPECTED), "the run differs from the expected one");
