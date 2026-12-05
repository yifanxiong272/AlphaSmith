// A test case of α-Smith on mastra 1.80.0: finding.
// Observed: the run ends as ok, and differs from the expected one below.

import { Agent } from "@mastra/core/agent";
import { Mastra } from "@mastra/core/mastra";
import { createTool } from "@mastra/core/tools";
import { getWorkflowSuspendedSteps } from "@mastra/core/workflows";
import * as eventedEngine from "@mastra/core/workflows/evented";
import { LibSQLStore } from "@mastra/libsql";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { z } from "zod";

const REPLIES = {"r.0.0.0.0": [{"answer": [{"field": "x"}, {"field": "x"}], "turns": []}, {"answer": [{"call": "c1"}, {"call": "c0"}, {"call": "c2"}, {"call": "c3"}, {"call": "c4"}], "turns": [[{"args": {}, "id": "c0", "name": "t0"}, {"args": {"p0": 18}, "id": "c1", "name": "t1"}], [{"args": {}, "id": "c2", "name": "t0"}, {"args": {}, "id": "c3", "name": "t0"}, {"args": {"p0": 0}, "id": "c4", "name": "t1"}]]}, {"answer": [], "turns": []}]};  // What the environment answers each node, in order, cycling.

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

const SEED = "33c28adda5936aba";  // Fixes the waits of this application's schedule.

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

const { createStep, createWorkflow } = eventedEngine;
const directory = fs.mkdtempSync(path.join(os.tmpdir(), "agentsmith-"));
let storage = new LibSQLStore({ id: "agentsmith", url: `file:${path.join(directory, "mastra.db")}` });
await slow(storage);
let mastra, workflows, agents, tools;
let heap = {};  // The workflow state that the last run ended with, which the next call starts from.

// A workflow on the program's state, whose steps that fail are tried `retries` times more.
const workflow = (id, retries = 0) => createWorkflow({
  id, inputSchema: STATE, outputSchema: STATE, stateSchema: STATE,
  options: { validateInputs: true },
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

const r_0_0_0_0_t0 = createTool({
  id: "t0", description: "Generated deterministic tool.",
  inputSchema: z.object({ p0: z.number().int().optional() }),
  execute: intercepted("none", "", ({ p0 = 94 }) => String(p0)),
});

const r_0_0_0_0_t1 = createTool({
  id: "t1", description: "Generated deterministic tool.",
  inputSchema: z.object({ p0: z.number().int() }),
  execute: intercepted("none", false, ({ p0 }) => p0 < -3),
});

async function r_0_0_0_0({ inputData, resumeData, suspendData, suspend, writer }) {
  const state = visible(inputData);
  await sleep(wait("r.0.0.0.0", state));
  const agent = mastra.getAgent("r_0_0_0_0_agent");
  const { text, approval } = await agentRun(agent, pyjson({ x: state.x, x2: state.x2 }), resumeData !== undefined ? suspendData?.approval : undefined, { streaming: true, approval: true, concurrency: 10, piped: false }, writer);
  if (approval) return suspend({ request: "r.0.0.0.0", approval });
  seen["r.0.0.0.0"] = (seen["r.0.0.0.0"] ?? 0) + 1;
  return { ...inputData, flag2: text };
}

async function r_0_1_0_0({ inputData, state: held }) {
  const state = visible(inputData);
  await sleep(wait("r.0.1.0.0", state));
  const value = held?.["[\"shared\",\"b\"]"];
  return { ...inputData, x: value !== undefined ? value : 13 };
}

async function r_0_1_1({ inputData, setState }) {
  const state = visible(inputData);
  await sleep(wait("r.0.1.1", state));
  await setState({ ["[\"other\",\"b\"]"]: state.flag });
  return { ...inputData };
}

// The steps, the workflows and a Mastra that holds them, as an application starts.
async function boot() {
  await mastra?.stopWorkers?.();
  workflows = {};
  agents = {};
  tools = {};
  agents.r_0_0_0_0_agent = new Agent({ id: "r_0_0_0_0_agent", name: "r_0_0_0_0_agent", instructions: "", model: scripted("r.0.0.0.0", { t0: "str", t1: "bool" }), tools: { t0: r_0_0_0_0_t0, t1: r_0_0_0_0_t1 } });
  const r_0_0_0_0_step = step("r_0_0_0_0_step", r_0_0_0_0);
  const r_0_0_0_flow = register(workflow("r_0_0_0_flow")
    .then(r_0_0_0_0_step)
    .commit());
  const r_0_0_flow = register(workflow("r_0_0_flow")
    .dountil(r_0_0_0_flow, async ({ iterationCount }) => iterationCount >= 3)
    .commit());
  const r_0_1_0_0_step = step("r_0_1_0_0_step", r_0_1_0_0);
  const r_0_1_0_flow = register(workflow("r_0_1_0_flow")
    .then(r_0_1_0_0_step)
    .commit());
  const r_0_1_1_step = step("r_0_1_1_step", r_0_1_1);
  const r_0_1_join = step("r_0_1_join", async ({ inputData }) => {
    const states = ["r_0_1_0_flow", "r_0_1_1_step"].map((id) => inputData[id]);
    return { ...hidden(states[0]), ...joined(states.map(visible), [["x"], []]) };
  }, { inputSchema: z.any() });
  const r_0_1_flow = register(workflow("r_0_1_flow")
    .parallel([r_0_1_0_flow, r_0_1_1_step])
    .then(r_0_1_join)
    .commit());
  const r_0_join = step("r_0_join", async ({ inputData }) => {
    const states = ["r_0_0_flow", "r_0_1_flow"].map((id) => inputData[id]);
    return { ...hidden(states[0]), ...joined(states.map(visible), [["flag2"], ["x"]]) };
  }, { inputSchema: z.any() });
  const program = register(workflow("program")
    .parallel([r_0_0_flow, r_0_1_flow])
    .then(r_0_join)
    .commit());
  mastra = new Mastra({ workflows, agents, tools, storage, logger: false });
  await mastra.startWorkers();
}

// A run's outcome: its state, the pauses it waits on, or the error it failed with.
async function outcome(result, runId) {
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
  return outcome(await run.start(given), run.runId);
}

async function resume(runId, step, data) {
  const run = await mastra.getWorkflow("program").createRun({ runId });
  const given = { step, resumeData: data, outputOptions: { includeState: true } };
  return outcome(await run.resume(given), runId);
}

const CALLS = [{"flag": true, "x": 2, "x2": 76}, {"flag": true, "x": 2, "x2": 76}, {"flag": true, "x": 2147483647, "x2": 61}, {"flag": true, "x": 2147483647, "x2": 61}];
const ADDRESSES = [["other", "b"], ["shared", "b"]];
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
  await storage.close();
  fs.rmSync(directory, { recursive: true, force: true });
}
observed.replies = Object.fromEntries(Object.entries(seen).sort());
const EXPECTED = {"outputs": [{"flag": true, "x": 13, "x2": 76, "flag2": "[]"}, {"flag": true, "x": 13, "x2": 76, "flag2": "[]"}, {"flag": true, "x": 13, "x2": 61, "flag2": "[]"}, {"flag": true, "x": 13, "x2": 61, "flag2": "[]"}], "failure": null, "replies": {"r.0.0.0.0": 12}, "heap": [[["other", "b"], true]]};
console.log("observed:", JSON.stringify(observed));
console.log("expected:", JSON.stringify(EXPECTED));
assert.equal(pyjson(observed), pyjson(EXPECTED), "the run differs from the expected one");
