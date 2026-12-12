// A test case of α-Smith on mastra 1.80.0: inconclusive.
// Observed: agentsmith.execution.Stalled: no CPU progress for 2.0 s
// Expected: the workflow fails by design, as the last lines state.

import { Agent } from "@mastra/core/agent";
import { Mastra } from "@mastra/core/mastra";
import { createTool } from "@mastra/core/tools";
import * as eventedEngine from "@mastra/core/workflows/evented";
import { LibSQLStore } from "@mastra/libsql";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { z } from "zod";

const REPLIES = {"r.0.0.0.1.0": [{"answer": [{"call": "c1"}, {"call": "c2"}, {"call": "c3"}, {"call": "c0"}], "turns": [[{"args": {"p0": -57}, "id": "c0", "name": "t1"}], [{"args": {"p0": 9007199254740991}, "id": "c1", "name": "t1"}, {"args": {"p0": -2147483648}, "id": "c2", "name": "t1"}, {"args": {"p0": -87}, "id": "c3", "name": "t0"}]]}, {"answer": [{"call": "c2"}, {"call": "c0"}, {"call": "c1"}], "turns": [[{"args": {"p0": 1}, "id": "c0", "name": "t1"}, {"args": {"p0": 3}, "id": "c1", "name": "t1"}], [{"args": {"p0": -74}, "id": "c2", "name": "t1"}]]}]};  // What the environment answers each node, in order, cycling.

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
  options: { validateInputs: true, shouldPersistSnapshot: ({ workflowStatus }) => !["running", "pending"].includes(workflowStatus) },
  retryConfig: { attempts: retries, delay: 5 },
});

const step = (id, execute, extra = {}) => createStep({
  id, inputSchema: STATE, outputSchema: STATE, stateSchema: STATE, resumeSchema: z.any(), execute,
  ...extra,
});

function register(made) {
  workflows[made.id] = made;
  return made;
}

const r_0_0_0_1_0_t0 = createTool({
  id: "t0", description: "Generated deterministic tool.",
  inputSchema: z.object({ p0: z.number().int() }),
  execute: intercepted("forward", 0, ({ p0 }) => p0 < 0 ? failed() : p0),
});

const r_0_0_0_1_0_t1 = createTool({
  id: "t1", description: "Generated deterministic tool.",
  inputSchema: z.object({ p0: z.number().int() }),
  execute: intercepted("forward", 0, ({ p0 }) => p0 - 1),
});

async function r_0_0_0_0_0({ inputData }) {
  const state = visible(inputData);
  if (state.flag2) throw new Failure("r.0.0.0.0.0");
  return { ...inputData, x2: state.x2 };
}

async function prompt_r_0_0_0_1_0({ inputData }) {
  const state = visible(inputData);
  return { prompt: pyjson({ flag: state.flag, flag3: state.flag3 }), state: inputData };
}

async function answer_r_0_0_0_1_0({ inputData: { text, state } }) {
  seen["r.0.0.0.1.0"] = (seen["r.0.0.0.1.0"] ?? 0) + 1;
  return { ...state, text2: text };
}

// The steps, the workflows and a Mastra that holds them, as an application starts.
async function boot() {
  await mastra?.stopWorkers?.();
  workflows = {};
  agents = {};
  tools = {};
  const r_0_0_0_0_0_step = step("r_0_0_0_0_0_step", r_0_0_0_0_0);
  const r_0_0_0_0_flow = register(workflow("r_0_0_0_0_flow")
    .dountil(r_0_0_0_0_0_step, async ({ iterationCount }) => iterationCount >= 2)
    .commit());
  agents.r_0_0_0_1_0_agent = new Agent({ id: "r_0_0_0_1_0_agent", name: "r_0_0_0_1_0_agent", instructions: "", model: scripted("r.0.0.0.1.0", { t0: "int", t1: "int" }), tools: { t0: r_0_0_0_1_0_t0, t1: r_0_0_0_1_0_t1 } });
  const r_0_0_0_1_0_prompt = step("r_0_0_0_1_0_prompt", prompt_r_0_0_0_1_0, { outputSchema: z.object({ prompt: z.string(), state: STATE }) });
  const r_0_0_0_1_0_answer = step("r_0_0_0_1_0_answer", answer_r_0_0_0_1_0, { inputSchema: z.object({ text: z.string(), state: STATE }) });
  const r_0_0_0_1_0_model = register(workflow("r_0_0_0_1_0_model")
    .then(r_0_0_0_1_0_prompt)
    .map({ prompt: { step: r_0_0_0_1_0_prompt, path: "prompt" } })
    .agent(agents.r_0_0_0_1_0_agent, { maxSteps: 16, toolCallConcurrency: 10 }, { id: "r_0_0_0_1_0_agent" })
    .map({ text: { step: { id: "r_0_0_0_1_0_agent" }, path: "text" }, state: { step: r_0_0_0_1_0_prompt, path: "state" } })
    .then(r_0_0_0_1_0_answer)
    .commit());
  const r_0_0_0_1_retried = register(workflow("r_0_0_0_1_retried", 2)
    .then(r_0_0_0_1_0_model)
    .commit());
  const r_0_0_0_1_flow = register(workflow("r_0_0_0_1_flow")
    .then(r_0_0_0_1_retried)
    .commit());
  const r_0_0_0_join = step("r_0_0_0_join", async ({ inputData }) => inputData[["r_0_0_0_0_flow", "r_0_0_0_1_flow"].find((id) => inputData[id] != null)], { inputSchema: z.any() });
  const r_0_0_0_flow = register(workflow("r_0_0_0_flow")
    .branch([[{ predicate: { op: "truthy", value: { path: "inputData.flag2" } } }, r_0_0_0_0_flow], [{ predicate: { op: "falsy", value: { path: "inputData.flag2" } } }, r_0_0_0_1_flow]])
    .then(r_0_0_0_join)
    .commit());
  const r_0_0_flow = register(workflow("r_0_0_flow")
    .dountil(r_0_0_0_flow, async ({ iterationCount }) => iterationCount >= 3)
    .commit());
  const r_0_flow = register(workflow("r_0_flow")
    .dountil(r_0_0_flow, async ({ iterationCount }) => iterationCount >= 1)
    .commit());
  const program = register(workflow("program")
    .dountil(r_0_flow, async ({ iterationCount }) => iterationCount >= 1)
    .commit());
  mastra = new Mastra({ workflows, agents, tools, storage, logger: false });
  await mastra.startWorkers();
}

// A run's outcome: its state, the pauses it waits on, or the error it failed with.
async function outcome(result, runId) {
  for await (const _ of result.fullStream) { /* every chunk */ }
  result = await result.result;
  if (result.state) heap = result.state;  // A failed run keeps what it wrote too.
  if (result.status === "failed") {
    const [failed] = failures(result.error) ?? [];
    travel = { runId, step: PATHS[failed] ?? Object.entries(result.steps ?? {})
      .filter(([, item]) => item?.status === "failed").map(([id]) => id)[0] };
    throw rethrown(result.error);
  }
  if (result.status !== "success") throw Object.assign(new Error(`run ended ${result.status}`), { name: "RunStatus" });
  return { status: "success", runId, state: visible(result.result) };
}

async function start(input) {
  const run = await mastra.getWorkflow("program").createRun();
  const given = { inputData: input, initialState: heap, outputOptions: { includeState: true } };
  return outcome(run.stream(given), run.runId);
}

let travel;  // The run that failed last, and its failed step.

// Resume the failed run from its failed step, keeping what completed.
async function timeTravel() {
  const run = await mastra.getWorkflow("program").createRun({ runId: travel.runId });
  const given = { step: travel.step, outputOptions: { includeState: true } };
  return outcome(run.timeTravelStream(given), travel.runId);
}

const RESUMES = 2;  // How often a failed call is resumed.
const RESUMABLE = ["r.0.0.0.0.0"];  // The failures that a call is resumed from.
const PATHS = {"r.0.0.0.0.0": ["r_0_flow", "r_0_0_flow", "r_0_0_0_flow", "r_0_0_0_0_flow", "r_0_0_0_0_0_step"], "r.0.0.0.1.0": ["r_0_flow", "r_0_0_flow", "r_0_0_0_flow", "r_0_0_0_1_flow", "r_0_0_0_1_retried", "r_0_0_0_1_0_model"]};  // Each atom's step, from the program's workflow.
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
  }
}

const CALLS = [{"flag": false, "flag2": false, "flag3": false, "text": "hello", "text2": "​", "x": 9007199254740991, "x2": 9007199254740991, "x3": 22}, {"flag": false, "flag2": true, "flag3": false, "text": "\\", "text2": "\r\n", "x": 69, "x2": 27, "x3": -3}, {"flag": false, "flag2": true, "flag3": false, "text": "\\", "text2": "\r\n", "x": 69, "x2": 27, "x3": -3}, {"flag": true, "flag2": true, "flag3": false, "text": "a\n\tb", "text2": "​", "x": 2, "x2": -16, "x3": -83}, {"flag": false, "flag2": false, "flag3": false, "text": "hello", "text2": "​", "x": 9007199254740991, "x2": 9007199254740991, "x3": 22}];
const observed = { outputs: [], failure: null, heap: [] };
await boot();
try {
  for (const [index, value] of CALLS.entries()) {
    resumed = 0;
    try {
      let current = await attempt(() => start(value));
      observed.outputs.push(current.state);
    } catch (error) {  // The workflow fails by design; no later call is made.
      if (!failures(error)) throw error;
      observed.failure = [index, failures(error)];
      break;
    }
  }
} finally {
  await mastra.stopWorkers?.();
  await storage.close();
  fs.rmSync(directory, { recursive: true, force: true });
}
observed.replies = Object.fromEntries(Object.entries(seen).sort());
const EXPECTED = {"outputs": [{"flag": false, "flag2": false, "flag3": false, "text": "hello", "text2": "[9007199254740990, -2147483649, null, -58]", "x": 9007199254740991, "x2": 9007199254740991, "x3": 22}], "failure": [1, ["r.0.0.0.0.0"]], "replies": {"r.0.0.0.1.0": 3}, "heap": []};
console.log("observed:", JSON.stringify(observed));
console.log("expected:", JSON.stringify(EXPECTED));
assert.equal(pyjson(observed), pyjson(EXPECTED), "the run differs from the expected one");
