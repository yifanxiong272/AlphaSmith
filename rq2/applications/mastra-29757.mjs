// A test case of α-Smith on mastra 1.80.0: finding.
// Observed: agentsmith.contracts.SchemaViolation: r.0.0: predicate: missing ['flag']
// Expected: the workflow fails by design, as the last lines state.

import { Agent } from "@mastra/core/agent";
import { Mastra } from "@mastra/core/mastra";
import { InMemoryStore } from "@mastra/core/storage";
import { createTool } from "@mastra/core/tools";
import * as defaultEngine from "@mastra/core/workflows";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import path from "node:path";
import { z } from "zod";

const REPLIES = {"r.0.0.0.0.0.0": [true, false, true], "r.0.0.0.0.0.1": [{"answer": [{"field": "text"}], "turns": []}, {"answer": [{"field": "flag2"}, {"call": "c1"}, {"call": "c2"}, {"call": "c0"}], "turns": [[{"args": {"p0": -3}, "id": "c0", "name": "t0"}], [{"args": {}, "id": "c1", "name": "t1"}, {"args": {}, "id": "c2", "name": "t1"}]]}, {"answer": [{"field": "flag2"}], "turns": []}], "r.0.0.0.0.1": [{"answer": [{"call": "c0"}, {"call": "c1"}, {"field": "flag3"}, {"field": "flag2"}], "turns": [[{"args": {}, "id": "c0", "name": "t0"}], [{"args": {"p1": -1}, "id": "c1", "name": "t0"}]]}], "r.0.0.0.1.0": [9007199254740991]};  // What the environment answers each node, in order, cycling.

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

const sleep = (seconds) => new Promise((resolve) => setTimeout(resolve, seconds * 1000));

const SEED = "1a50ff750059734c";  // Fixes the waits of this application's schedule.

const RUNS = {};  // How often a node ran on a state.

// A short wait, in seconds, before a node runs, so that tasks interleave differently: fixed by the node, its state
// and how often it ran on that state.
function wait(uid, state) {
  const key = `${SEED}:${uid}:${pyjson(state, true)}`;
  RUNS[key] = (RUNS[key] ?? 0) + 1;
  return [0, 0, 0.001, 0.003, 0.01][createHash("sha256").update(`${key}:${RUNS[key]}`).digest()[0] % 5];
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

// What a step that forwards a nested run's pauses declares of each.
const FORWARDED = z.object({ request: z.string().optional(), approval: z.boolean(), path: z.array(z.string()),
                             wrap: z.array(z.array(z.string())) });

// What a step that suspends declares, by option, as its suspend payload and its resume data: a request's pause and
// its reply, a model's pending tool call and its approval, and for a step that runs a nested run the run's pauses
// that it forwards and the resume of one, which reaches the step it names.
const PAUSES = {
  request: { suspendSchema: z.object({ request: z.string() }), resumeSchema: z.object({ value: z.number().int() }) },
  model: { suspendSchema: z.object({ request: z.string(), approval: z.object({ runId: z.string(), toolCallId: z.string() }) }),
           resumeSchema: z.object({ approve: z.boolean() }) },
  nested: { suspendSchema: z.object({ nested: z.string(), workflow: z.string(), phase: z.enum(["body", "handler"]),
                                      base: STATE, writes: STATE, start: STATE, forwarded: z.array(FORWARDED) }),
            resumeSchema: z.object({ step: z.array(z.string()), data: z.any() }) },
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

// The cells of `after` that differ from `before`.
const changed = (before, after) => Object.fromEntries(Object.entries(after).filter(([key, value]) =>
  JSON.stringify(before?.[key]) !== JSON.stringify(value)));

// The pauses behind a suspended step: a request's own, or those that a forwarding step carries, each with the resume
// data that reaches it from the step at `path`.
function pauses(path, payload) {
  if (payload?.forwarded) return payload.forwarded.map((item) => ({ ...item, path, wrap: [item.path, ...item.wrap] }));
  return [{ request: payload?.request, approval: Boolean(payload?.approval), path, wrap: [] }];
}

// The pauses of a suspended run as it returned them.
const suspensions = (result) =>
  result.suspended.flatMap((path) => pauses(path, result.steps?.[path[0]]?.suspendPayload));

// A step's run of `workflow` as a run of its own on the step's input and state. The step takes back the cells that
// its runs wrote and only those, as a parallel sibling may have written others since; a step keeps only its last
// state update, so each update carries every write of the step so far (`prior`: a failed body's, or those before a
// pause). A pause of the nested run suspends the step with it, and the step's resume resumes it. A failure carries
// the state its run ended with, which a recovery's handler starts from, and the step's writes.
async function nested(workflow, { inputData, state, setState, resumeData, suspendData, suspend }, phase = "body", prior = {}) {
  let run, result, base;
  const options = { outputOptions: { includeState: true } };
  if (resumeData !== undefined && suspendData?.nested) {
    run = await mastra.getWorkflow(suspendData.workflow).createRun({ runId: suspendData.nested });
    result = await run.resume({ step: resumeData.step, resumeData: resumeData.data, ...options });
    [base, prior] = [suspendData.base, suspendData.writes];
  } else {
    run = await mastra.getWorkflow(workflow).createRun();
    result = await run.start({ inputData, initialState: state, ...options });
    base = state;
  }
  const writes = { ...prior, ...changed(base, result.state ?? {}) };
  if (Object.keys(writes).length) await setState(writes);
  if (result.status === "suspended") {
    return suspend({ nested: run.runId, workflow: suspendData?.workflow ?? workflow, phase, base: result.state,
                     writes, start: suspendData?.start ?? inputData, forwarded: suspensions(result) });
  }
  if (result.status === "failed") throw Object.assign(rethrown(result.error), { state: result.state, writes });
  return { ...hidden(inputData), ...visible(result.result) };
}

// Storage on a slow disk: each write of a run's snapshot, results or state first waits, while Mastra's other work
// goes on.
async function slow(storage) {
  const workflows = await storage.getStore("workflows");
  for (const write of ["persistWorkflowSnapshot", "updateWorkflowResults", "updateWorkflowState"]) {
    const original = workflows[write].bind(workflows);
    workflows[write] = async (...args) => {
      await sleep(0.002);
      return original(...args);
    };
  }
}

const { createStep, createWorkflow } = defaultEngine;
const storage = new InMemoryStore();
await slow(storage);
const store = new Map();  // The application's own store, which holds the heap.
let mastra, workflows, agents, tools;
let heap = {};  // The workflow state that the last run ended with, which the next call starts from.
const finished = new Map();  // By run, what the program's onFinish callback last received.

// A workflow on the program's state, whose steps that fail are tried `retries` times more.
const workflow = (id, retries = 0) => createWorkflow({
  id, inputSchema: STATE, outputSchema: STATE, stateSchema: STATE,
  options: { validateInputs: false, ...(id === "program" ? { onFinish: (result) => { finished.set(result.runId, result); } } : {}), shouldPersistSnapshot: ({ workflowStatus }) => !["running", "pending"].includes(workflowStatus) },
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

const r_0_0_0_0_0_1_t0 = createTool({
  id: "t0", description: "Generated deterministic tool.",
  inputSchema: z.object({ p0: z.number().int().optional() }),
  execute: intercepted("none", false, ({ p0 = -1 }) => -2147483648 < p0),
});

const r_0_0_0_0_0_1_t1 = createTool({
  id: "t1", description: "Generated deterministic tool.",
  inputSchema: z.object({  }),
  execute: intercepted("none", 0, ({  }) => -2 + -2147483648),
});

const r_0_0_0_0_1_t0 = createTool({
  id: "t0", description: "Generated deterministic tool.",
  inputSchema: z.object({ p0: z.number().int().optional(), p1: z.number().int().optional() }),
  execute: intercepted("forward", 0, ({ p0 = 53, p1 = 9007199254740991 }) => p0 - p1),
});

const r_0_0_0_0_1_t1 = createTool({
  id: "t1", description: "Generated deterministic tool.",
  inputSchema: z.object({  }),
  execute: intercepted("forward", 0, ({  }) => [..."a b"].length),
});

async function r_0_0_0_0_0_0({ inputData }) {
  const state = visible(inputData);
  await sleep(wait("r.0.0.0.0.0.0", state));
  if (reply("r.0.0.0.0.0.0")) throw new Failure("r.0.0.0.0.0.0");
  return { ...inputData, x: state.x };
}

async function r_0_0_0_0_0_1({ inputData, resumeData, suspendData, suspend, writer }) {
  const state = visible(inputData);
  await sleep(wait("r.0.0.0.0.0.1", state));
  const agent = mastra.getAgent("r_0_0_0_0_0_1_agent");
  const { text, approval } = await agentRun(agent, pyjson({ flag2: state.flag2, text: state.text }), resumeData !== undefined ? suspendData?.approval : undefined, { streaming: true, approval: true, concurrency: 10, piped: false }, writer);
  if (approval) return suspend({ request: "r.0.0.0.0.0.1", approval });
  seen["r.0.0.0.0.0.1"] = (seen["r.0.0.0.0.0.1"] ?? 0) + 1;
  return { ...inputData, text2: text };
}

async function r_0_0_0_0_1({ inputData, resumeData, suspendData, suspend, writer }) {
  const state = visible(inputData);
  await sleep(wait("r.0.0.0.0.1", state));
  const agent = mastra.getAgent("r_0_0_0_0_1_agent");
  const { text, approval } = await agentRun(agent, pyjson({ flag2: state.flag2, flag3: state.flag3 }), resumeData !== undefined ? suspendData?.approval : undefined, { streaming: true, approval: true, concurrency: 10, piped: false }, writer);
  if (approval) return suspend({ request: "r.0.0.0.0.1", approval });
  seen["r.0.0.0.0.1"] = (seen["r.0.0.0.0.1"] ?? 0) + 1;
  return { ...inputData, text: text };
}

async function r_0_0_0_1_0({ inputData, resumeData, suspend }) {
  const state = visible(inputData);
  await sleep(wait("r.0.0.0.1.0", state));
  if (resumeData === undefined) return suspend({ request: "r.0.0.0.1.0" });
  return { ...inputData, x: resumeData.value };
}

async function r_1_0({ inputData }) {
  const state = visible(inputData);
  await sleep(wait("r.1.0", state));
  await sleep(0.002);
  store.set("[\"r\",\"1\",\"0\",\"value\"]", state.x2);
  return { ...inputData, x3: store.get("[\"r\",\"1\",\"0\",\"value\"]") };
}

async function r_1_1({ inputData }) {
  const state = visible(inputData);
  await sleep(wait("r.1.1", state));
  await sleep(0.002);
  store.set("[\"r\",\"1\",\"1\",\"value\"]", state.x);
  return { ...inputData, size: store.get("[\"r\",\"1\",\"1\",\"value\"]") };
}

// The steps, the workflows and a Mastra that holds them, as an application starts.
async function boot() {
  await mastra?.stopWorkers?.();
  workflows = {};
  agents = {};
  tools = {};
  const r_0_0_0_0_0_0_step = step("r_0_0_0_0_0_0_step", r_0_0_0_0_0_0);
  agents.r_0_0_0_0_0_1_agent = new Agent({ id: "r_0_0_0_0_0_1_agent", name: "r_0_0_0_0_0_1_agent", instructions: "", model: scripted("r.0.0.0.0.0.1", { t0: "bool", t1: "int" }), tools: { t0: r_0_0_0_0_0_1_t0, t1: r_0_0_0_0_0_1_t1 } });
  const r_0_0_0_0_0_1_step = step("r_0_0_0_0_0_1_step", r_0_0_0_0_0_1, { ...PAUSES.model });
  agents.r_0_0_0_0_1_agent = new Agent({ id: "r_0_0_0_0_1_agent", name: "r_0_0_0_0_1_agent", instructions: "", model: scripted("r.0.0.0.0.1", { t0: "int", t1: "int" }), tools: { t0: r_0_0_0_0_1_t0, t1: r_0_0_0_0_1_t1 } });
  const r_0_0_0_0_1_step = step("r_0_0_0_0_1_step", r_0_0_0_0_1, { ...PAUSES.model });
  const r_0_0_0_0_flow = register(workflow("r_0_0_0_0_flow")
    .then(r_0_0_0_0_0_0_step)
    .sleep(async () => 1, { id: "r_0_0_0_0_0_sleep" })
    .then(r_0_0_0_0_0_1_step)
    .sleep(async () => 1, { id: "r_0_0_0_0_sleep" })
    .then(r_0_0_0_0_1_step)
    .commit());
  const r_0_0_0_1_0_step = step("r_0_0_0_1_0_step", r_0_0_0_1_0, { ...PAUSES.request });
  const r_0_0_0_1_flow = register(workflow("r_0_0_0_1_flow")
    .dountil(r_0_0_0_1_0_step, async ({ iterationCount }) => iterationCount >= 2)
    .commit());
  const r_0_0_0_join = step("r_0_0_0_join", async ({ inputData }) => inputData[["r_0_0_0_0_flow", "r_0_0_0_1_flow"].find((id) => inputData[id] != null)], { inputSchema: z.any() });
  const r_0_0_0_flow = register(workflow("r_0_0_0_flow")
    .branch([[{ predicate: { op: "truthy", value: { path: "inputData.flag2" } } }, r_0_0_0_0_flow], [{ predicate: { op: "falsy", value: { path: "inputData.flag2" } } }, r_0_0_0_1_flow]])
    .then(r_0_0_0_join)
    .commit());
  const r_0_0_rounds = register(workflow("r_0_0_rounds")
    .dowhile(r_0_0_0_flow, async ({ inputData, iterationCount }) => iterationCount < 2 && inputData.flag)
    .commit());
  const r_0_0_skip = step("r_0_0_skip", async ({ inputData }) => inputData);
  const r_0_0_join = step("r_0_0_join", async ({ inputData }) => inputData[["r_0_0_rounds", "r_0_0_skip"].find((id) => inputData[id] != null)], { inputSchema: z.any() });
  const r_0_0_flow = register(workflow("r_0_0_flow")
    .branch([[{ predicate: { op: "truthy", value: { path: "inputData.flag" } } }, r_0_0_rounds], [{ predicate: { op: "falsy", value: { path: "inputData.flag" } } }, r_0_0_skip]])
    .then(r_0_0_join)
    .commit());
  const r_0_rounds = register(workflow("r_0_rounds")
    .dowhile(r_0_0_flow, async ({ inputData, iterationCount }) => iterationCount < 3 && inputData.flag2)
    .commit());
  const r_0_skip = step("r_0_skip", async ({ inputData }) => inputData);
  const r_0_join = step("r_0_join", async ({ inputData }) => inputData[["r_0_rounds", "r_0_skip"].find((id) => inputData[id] != null)], { inputSchema: z.any() });
  const r_1_0_step = step("r_1_0_step", r_1_0);
  const r_1_1_step = step("r_1_1_step", r_1_1);
  const program = register(workflow("program")
    .branch([[{ predicate: { op: "truthy", value: { path: "inputData.flag2" } } }, r_0_rounds], [{ predicate: { op: "falsy", value: { path: "inputData.flag2" } } }, r_0_skip]])
    .then(r_0_join)
    .sleep(async () => 1, { id: "r_sleep" })
    .then(r_1_0_step)
    .sleep(async () => 1, { id: "r_1_sleep" })
    .then(r_1_1_step)
    .commit());
  mastra = new Mastra({ workflows, agents, tools, storage, logger: false });
}

// A new Mastra over what was saved, as after a process restart.
async function restart() {
  await mastra.stopWorkers?.();
  await boot();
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
  if (result.status === "failed") {
    const [failed] = failures(result.error) ?? [];
    travel = { runId, step: PATHS[failed] ?? Object.entries(result.steps ?? {})
      .filter(([, item]) => item?.status === "failed").map(([id]) => id)[0] };
    throw rethrown(result.error);
  }
  if (result.status === "suspended") return { status: "suspended", runId, pending: suspensions(result) };
  if (result.status !== "success") throw Object.assign(new Error(`run ended ${result.status}`), { name: "RunStatus" });
  return { status: "success", runId, state: visible(result.result) };
}

async function start(input) {
  const run = await mastra.getWorkflow("program").createRun();
  const given = { inputData: input, initialState: heap, outputOptions: { includeState: true } };
  return outcome(await run.start(given), run.runId);
}

async function resume(runId, step, data) {
  const run = await mastra.getWorkflow("program").createRun({ runId });
  const given = { step, resumeData: data, outputOptions: { includeState: true } };
  return outcome(await run.resume(given), runId);
}

let travel;  // The run that failed last, and its failed step.

// Resume the failed run from its failed step, keeping what completed.
async function timeTravel() {
  const run = await mastra.getWorkflow("program").createRun({ runId: travel.runId });
  const given = { step: travel.step, outputOptions: { includeState: true } };
  return outcome(await run.timeTravel(given), travel.runId);
}

const RESUMES = 1;  // How often a failed call is resumed.
const RESUMABLE = ["r.0.0.0.0.0.0"];  // The failures that a call is resumed from.
const PATHS = {"r.0.0.0.0.0.0": ["r_0_rounds", "r_0_0_flow", "r_0_0_rounds", "r_0_0_0_flow", "r_0_0_0_0_flow", "r_0_0_0_0_0_0_step"], "r.0.0.0.0.0.1": ["r_0_rounds", "r_0_0_flow", "r_0_0_rounds", "r_0_0_0_flow", "r_0_0_0_0_flow", "r_0_0_0_0_0_1_step"], "r.0.0.0.0.1": ["r_0_rounds", "r_0_0_flow", "r_0_0_rounds", "r_0_0_0_flow", "r_0_0_0_0_flow", "r_0_0_0_0_1_step"], "r.0.0.0.1.0": ["r_0_rounds", "r_0_0_flow", "r_0_0_rounds", "r_0_0_0_flow", "r_0_0_0_1_flow", "r_0_0_0_1_0_step"], "r.1.0": ["r_1_0_step"], "r.1.1": ["r_1_1_step"]};  // Each atom's step, from the program's workflow.
let resumed = 0;  // How often the current call was resumed.

// Run, and travel back to the failed step after a failure that the input resumes.
async function attempt(run) {
  while (true) {
    try {
      return await run();
    } catch (error) {
      const failed = failures(error);
      const resumable = failed?.every((uid) => RESUMABLE.includes(uid));
      if (!resumable || resumed === RESUMES) throw error;
    }
    resumed += 1;
    run = timeTravel;
    await restart();
  }
}

const CALLS = [{"flag": true, "flag2": true, "flag3": false, "text": "a\n\tb", "text2": "​", "x": 79, "x2": 81}, {"flag": false, "flag2": true, "flag3": true, "text": "a\n\tb", "text2": "null", "x": 2147483647, "x2": 2147483647}, {"flag": true, "flag2": true, "flag3": false, "text": "a\n\tb", "text2": "​", "x": 79, "x2": 81}, {"flag": false, "flag2": true, "flag3": true, "text": "a\n\tb", "text2": "null", "x": 2147483647, "x2": 2147483647}, {"flag": true, "flag2": true, "flag3": false, "text": "a\n\tb", "text2": "​", "x": 79, "x2": 81}];
const ADDRESSES = [["r", "1", "0", "value"], ["r", "1", "1", "value"]];
const observed = { outputs: [], failure: null, heap: [] };
await boot();
try {
  for (const [index, value] of CALLS.entries()) {
    resumed = 0;
    try {
      let current = await attempt(() => start(value));
      while (current.status === "suspended") {
        const pause = current.pending[0];  // Mastra resumes one suspended step at a time.
        let data = pause.approval ? { approve: true } : { value: reply(pause.request) };
        for (const inner of [...pause.wrap].reverse()) data = { step: inner, data };
        await restart();
        const run = current.runId, step = pause.path;
        current = await attempt(() => resume(run, step, data));
      }
      observed.outputs.push(current.state);
    } catch (error) {  // The workflow fails by design; no later call is made.
      if (!failures(error)) throw error;
      observed.failure = [index, failures(error)];
      break;
    }
  }
  const cells = Object.fromEntries(store);
  for (const address of ADDRESSES)
    if (JSON.stringify(address) in cells) observed.heap.push([address, cells[JSON.stringify(address)]]);
} finally {
  await mastra.stopWorkers?.();
}
observed.replies = Object.fromEntries(Object.entries(seen).sort());
const EXPECTED = {"outputs": [], "failure": [0, ["r.0.0.0.0.0.0"]], "replies": {"r.0.0.0.0.0.0": 3, "r.0.0.0.0.0.1": 1, "r.0.0.0.0.1": 1}, "heap": []};
console.log("observed:", JSON.stringify(observed));
console.log("expected:", JSON.stringify(EXPECTED));
assert.equal(pyjson(observed), pyjson(EXPECTED), "the run differs from the expected one");
