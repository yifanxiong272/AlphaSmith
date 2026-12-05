// A test case of α-Smith on mastra 1.80.0: finding.
// Observed: the run ends as ok, and differs from the expected one below.

import { Agent } from "@mastra/core/agent";
import { Mastra } from "@mastra/core/mastra";
import { InMemoryStore } from "@mastra/core/storage";
import { createTool } from "@mastra/core/tools";
import * as defaultEngine from "@mastra/core/workflows";
import { rehydrateWorkflow, toStorableGraph } from "@mastra/core/workflows";
import assert from "node:assert/strict";
import path from "node:path";
import { z } from "zod";

const REPLIES = {"r.0.0.0.0.0.0": [false, true], "r.0.0.1.0": [{"answer": [{"call": "c2"}, {"field": "flag"}, {"call": "c3"}, {"call": "c0"}, {"call": "c1"}, {"field": "flag"}], "turns": [[{"args": {}, "id": "c0", "name": "t0"}], [{"args": {}, "id": "c1", "name": "t1"}, {"args": {}, "id": "c2", "name": "t0"}, {"args": {}, "id": "c3", "name": "t0"}]]}, {"answer": [{"call": "c0"}, {"field": "flag"}, {"field": "flag"}], "turns": [[{"args": {}, "id": "c0", "name": "t0"}]]}, {"answer": [{"call": "c0"}], "turns": [[{"args": {}, "id": "c0", "name": "t1"}]]}]};  // What the environment answers each node, in order, cycling.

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

// A processor that leaves the agent's messages, steps and streamed parts as they are.
const PASS_THROUGH = {
  id: "pass-through",
  processInput: async ({ messages }) => messages,
  processInputStep: async () => ({}),
  processOutputStream: async ({ part }) => part,
  processOutputStep: async ({ messages }) => messages,
  processOutputResult: async ({ messages }) => messages,
};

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

// A recovery's step: its body runs as a nested run, and a failure by design goes on with the handler, as a nested
// run too, from the state that the recovery began with. A resumed step goes on in the phase it paused in.
async function recovered(body, handler, params) {
  const phase = params.resumeData !== undefined ? params.suspendData?.phase : "body";
  if (phase === "handler") return nested(handler, params, "handler");
  try {
    return await nested(body, params, "body");
  } catch (error) {
    if (!failures(error)) throw error;
    const start = params.suspendData?.start ?? params.inputData;
    return nested(handler, { ...params, inputData: start, state: error.state ?? params.state, resumeData: undefined,
                             suspendData: undefined }, "handler", error.writes);
  }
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
let mastra, workflows, agents, tools;
let heap = {};  // The workflow state that the last run ended with, which the next call starts from.
let graphs, kept = false;  // The workflows' stored graphs, and whether Mastra keeps them.

// A workflow on the program's state, whose steps that fail are tried `retries` times more.
const workflow = (id, retries = 0) => createWorkflow({
  id, inputSchema: STATE, outputSchema: STATE, stateSchema: STATE,
  options: { validateInputs: true },
  retryConfig: { attempts: retries, delay: 0 },
});

const SCHEMA = z.object({ flag: z.boolean().optional(), flag2: z.boolean().optional(), text: z.string().optional(), text2: z.string().optional(), x: z.number().int().optional(), x2: z.number().int().optional(), x3: z.number().int().optional(), flag3: z.string().optional(), _rounds_r_0: z.number().optional(), _rounds_r_0_0_0_0: z.number().optional(), _rounds_r_0_0_0_0_0_1: z.number().optional(), _rounds_r_0_0_0_1: z.number().optional(), _rounds_r_0_0_1: z.number().optional() }).passthrough();
const step = (id, execute, extra = {}) => toolStep(createStep, tools, SCHEMA, id, execute, extra);

function register(made) {
  workflows[made.id] = made;
  return made;
}

const r_0_0_1_0_t0 = createTool({
  id: "t0", description: "Generated deterministic tool.",
  inputSchema: z.object({  }),
  execute: intercepted("zero", "", ({  }) => String(-3)),
});

const r_0_0_1_0_t1 = createTool({
  id: "t1", description: "Generated deterministic tool.",
  inputSchema: z.object({  }),
  execute: intercepted("zero", 0, ({  }) => 0 - -1),
});

async function r_0_0_0_0_0_0({ inputData }) {
  const state = visible(inputData);
  if (reply("r.0.0.0.0.0.0")) throw new Failure("r.0.0.0.0.0.0");
  return { ...inputData, x3: state.x3 };
}

async function r_0_0_0_0_0_1_0({ inputData }) {
  const state = visible(inputData);
  return { ...inputData, x3: [...state.text].length };
}

async function r_0_0_0_1_0({ inputData, setState }) {
  const state = visible(inputData);
  await setState({ ["[\"shared\",\"b\"]"]: state.text2 });
  return { ...inputData };
}

async function prompt_r_0_0_1_0({ inputData }) {
  const state = visible(inputData);
  return { prompt: pyjson({ flag: state.flag, text: state.text }), state: inputData };
}

async function answer_r_0_0_1_0({ inputData: { text, state } }) {
  seen["r.0.0.1.0"] = (seen["r.0.0.1.0"] ?? 0) + 1;
  return { ...state, flag3: text };
}

// The steps, the workflows and a Mastra that holds them, as an application starts.
async function boot() {
  await mastra?.stopWorkers?.();
  workflows = {};
  agents = {};
  tools = {};
  const r_0_reset = step("r_0_reset", async ({ inputData }) => ({ ...inputData, _rounds_r_0: 0 }));
  const r_0_count = step("r_0_count", async ({ inputData }) => ({ ...inputData, _rounds_r_0: inputData._rounds_r_0 + 1 }));
  const r_0_0_0_0_count = step("r_0_0_0_0_count", async ({ inputData }) => ({ ...inputData, _rounds_r_0_0_0_0: inputData._rounds_r_0_0_0_0 + 1 }));
  const r_0_0_0_0_0_0_step = step("r_0_0_0_0_0_0_step", r_0_0_0_0_0_0);
  const r_0_0_0_0_0_body = register(workflow("r_0_0_0_0_0_body")
    .then(r_0_0_0_0_0_0_step)
    .commit());
  const r_0_0_0_0_0_1_count = step("r_0_0_0_0_0_1_count", async ({ inputData }) => ({ ...inputData, _rounds_r_0_0_0_0_0_1: inputData._rounds_r_0_0_0_0_0_1 + 1 }));
  const r_0_0_0_0_0_1_0_step = step("r_0_0_0_0_0_1_0_step", r_0_0_0_0_0_1_0);
  const r_0_0_0_0_0_1_round = register(workflow("r_0_0_0_0_0_1_round")
    .then(r_0_0_0_0_0_1_0_step)
    .then(r_0_0_0_0_0_1_count)
    .commit());
  const r_0_0_0_0_0_1_reset = step("r_0_0_0_0_0_1_reset", async ({ inputData }) => ({ ...inputData, _rounds_r_0_0_0_0_0_1: 0 }));
  const r_0_0_0_0_0_1_rounds = register(workflow("r_0_0_0_0_0_1_rounds")
    .then(r_0_0_0_0_0_1_reset)
    .dowhile(r_0_0_0_0_0_1_round, { predicate: { op: "and", args: [
      { op: "lt", left: { path: "inputData._rounds_r_0_0_0_0_0_1" }, right: { literal: 2 } },
      { op: "truthy", value: { path: "inputData.flag" } }] } })
    .commit());
  const r_0_0_0_0_0_1_skip = step("r_0_0_0_0_0_1_skip", async ({ inputData }) => inputData);
  const r_0_0_0_0_0_1_join = step("r_0_0_0_0_0_1_join", async ({ inputData }) => inputData[["r_0_0_0_0_0_1_rounds", "r_0_0_0_0_0_1_skip"].find((id) => inputData[id] != null)], { inputSchema: z.any() });
  const r_0_0_0_0_0_handler = register(workflow("r_0_0_0_0_0_handler")
    .branch([[{ predicate: { op: "truthy", value: { path: "inputData.flag" } } }, r_0_0_0_0_0_1_rounds], [{ predicate: { op: "falsy", value: { path: "inputData.flag" } } }, r_0_0_0_0_0_1_skip]])
    .then(r_0_0_0_0_0_1_join)
    .commit());
  const r_0_0_0_0_0_step = step("r_0_0_0_0_0_step", (params) => recovered("r_0_0_0_0_0_body", "r_0_0_0_0_0_handler", params));
  const r_0_0_0_0_round = register(workflow("r_0_0_0_0_round")
    .then(r_0_0_0_0_0_step)
    .then(r_0_0_0_0_count)
    .commit());
  const r_0_0_0_0_reset = step("r_0_0_0_0_reset", async ({ inputData }) => ({ ...inputData, _rounds_r_0_0_0_0: 0 }));
  const r_0_0_0_0_rounds = register(workflow("r_0_0_0_0_rounds")
    .then(r_0_0_0_0_reset)
    .dowhile(r_0_0_0_0_round, { predicate: { op: "and", args: [
      { op: "lt", left: { path: "inputData._rounds_r_0_0_0_0" }, right: { literal: 1 } },
      { op: "truthy", value: { path: "inputData.flag2" } }] } })
    .commit());
  const r_0_0_0_0_skip = step("r_0_0_0_0_skip", async ({ inputData }) => inputData);
  const r_0_0_0_0_join = step("r_0_0_0_0_join", async ({ inputData }) => inputData[["r_0_0_0_0_rounds", "r_0_0_0_0_skip"].find((id) => inputData[id] != null)], { inputSchema: z.any() });
  const r_0_0_0_0_flow = register(workflow("r_0_0_0_0_flow")
    .branch([[{ predicate: { op: "truthy", value: { path: "inputData.flag2" } } }, r_0_0_0_0_rounds], [{ predicate: { op: "falsy", value: { path: "inputData.flag2" } } }, r_0_0_0_0_skip]])
    .then(r_0_0_0_0_join)
    .commit());
  const r_0_0_0_1_count = step("r_0_0_0_1_count", async ({ inputData }) => ({ ...inputData, _rounds_r_0_0_0_1: inputData._rounds_r_0_0_0_1 + 1 }));
  const r_0_0_0_1_0_step = step("r_0_0_0_1_0_step", r_0_0_0_1_0);
  const r_0_0_0_1_round = register(workflow("r_0_0_0_1_round")
    .then(r_0_0_0_1_0_step)
    .then(r_0_0_0_1_count)
    .commit());
  const r_0_0_0_1_reset = step("r_0_0_0_1_reset", async ({ inputData }) => ({ ...inputData, _rounds_r_0_0_0_1: 0 }));
  const r_0_0_0_1_rounds = register(workflow("r_0_0_0_1_rounds")
    .then(r_0_0_0_1_reset)
    .dowhile(r_0_0_0_1_round, { predicate: { op: "and", args: [
      { op: "lt", left: { path: "inputData._rounds_r_0_0_0_1" }, right: { literal: 1 } },
      { op: "truthy", value: { path: "inputData.flag2" } }] } })
    .commit());
  const r_0_0_0_1_skip = step("r_0_0_0_1_skip", async ({ inputData }) => inputData);
  const r_0_0_0_1_join = step("r_0_0_0_1_join", async ({ inputData }) => inputData[["r_0_0_0_1_rounds", "r_0_0_0_1_skip"].find((id) => inputData[id] != null)], { inputSchema: z.any() });
  const r_0_0_0_1_flow = register(workflow("r_0_0_0_1_flow")
    .branch([[{ predicate: { op: "truthy", value: { path: "inputData.flag2" } } }, r_0_0_0_1_rounds], [{ predicate: { op: "falsy", value: { path: "inputData.flag2" } } }, r_0_0_0_1_skip]])
    .then(r_0_0_0_1_join)
    .commit());
  const r_0_0_0_join = step("r_0_0_0_join", async ({ inputData }) => {
    const states = ["r_0_0_0_0_flow", "r_0_0_0_1_flow"].map((id) => inputData[id]);
    return { ...hidden(states[0]), ...joined(states.map(visible), [["x3"], []]) };
  }, { inputSchema: z.any() });
  const r_0_0_0_flow = register(workflow("r_0_0_0_flow")
    .parallel([r_0_0_0_0_flow, r_0_0_0_1_flow])
    .then(r_0_0_0_join)
    .commit());
  const r_0_0_1_reset = step("r_0_0_1_reset", async ({ inputData }) => ({ ...inputData, _rounds_r_0_0_1: 0 }));
  const r_0_0_1_count = step("r_0_0_1_count", async ({ inputData }) => ({ ...inputData, _rounds_r_0_0_1: inputData._rounds_r_0_0_1 + 1 }));
  agents.r_0_0_1_0_agent = new Agent({ id: "r_0_0_1_0_agent", name: "r_0_0_1_0_agent", instructions: "", model: scripted("r.0.0.1.0", { t0: "str", t1: "int" }), tools: { t0: r_0_0_1_0_t0, t1: r_0_0_1_0_t1 }, inputProcessors: [PASS_THROUGH], outputProcessors: [PASS_THROUGH] });
  const r_0_0_1_0_prompt = step("r_0_0_1_0_prompt", prompt_r_0_0_1_0, { outputSchema: z.object({ prompt: z.string(), state: STATE }) });
  const r_0_0_1_0_answer = step("r_0_0_1_0_answer", answer_r_0_0_1_0, { inputSchema: z.object({ text: z.string(), state: STATE }) });
  const r_0_0_1_0_model = register(workflow("r_0_0_1_0_model")
    .then(r_0_0_1_0_prompt)
    .map({ prompt: { step: r_0_0_1_0_prompt, path: "prompt" } })
    .agent(agents.r_0_0_1_0_agent, { maxSteps: 16, toolCallConcurrency: 10 }, { id: "r_0_0_1_0_agent" })
    .map({ text: { step: { id: "r_0_0_1_0_agent" }, path: "text" }, state: { step: r_0_0_1_0_prompt, path: "state" } })
    .then(r_0_0_1_0_answer)
    .commit());
  const r_0_0_1_round = register(workflow("r_0_0_1_round")
    .then(r_0_0_1_0_model)
    .then(r_0_0_1_count)
    .commit());
  const r_0_0_1_flow = register(workflow("r_0_0_1_flow")
    .then(r_0_0_1_reset)
    .dountil(r_0_0_1_round, { predicate: { op: "gte", left: { path: "inputData._rounds_r_0_0_1" }, right: { literal: 2 } } })
    .commit());
  const r_0_0_join = step("r_0_0_join", async ({ inputData }) => {
    const states = ["r_0_0_0_flow", "r_0_0_1_flow"].map((id) => inputData[id]);
    return { ...hidden(states[0]), ...joined(states.map(visible), [["x3"], ["flag3"]]) };
  }, { inputSchema: z.any() });
  const r_0_round = register(workflow("r_0_round")
    .parallel([r_0_0_0_flow, r_0_0_1_flow])
    .then(r_0_0_join)
    .then(r_0_count)
    .commit());
  const r_graph = register(workflow("r_graph")
    .then(r_0_reset)
    .dountil(r_0_round, { predicate: { op: "gte", left: { path: "inputData._rounds_r_0" }, right: { literal: 3 } } })
    .commit());
  const program = register(workflow("program")
    .then(r_graph)
    .commit());
  mastra = new Mastra({ workflows: {}, agents, tools, storage, logger: false });
  const exported = z.toJSONSchema(SCHEMA, { io: "input" });
  const schema = { ...exported, additionalProperties: true };
  const state = { type: "object", additionalProperties: true };
  graphs ??= Object.values(workflows).map((made) => ({
    id: made.id, inputSchema: schema, outputSchema: schema, stateSchema: state,
    graph: toStorableGraph(made.stepGraph) }));
  for (const graph of graphs) {
    const { workflow: made } = await rehydrateWorkflow(graph, mastra, { engineType: "default" });
    mastra.addWorkflow(made);
  }
}

// A run's outcome: its state, the pauses it waits on, or the error it failed with.
async function outcome(result, runId) {
  for await (const _ of result.fullStream) { /* every chunk */ }
  result = await result.result;
  const program = mastra.getWorkflow("program");
  const reported = ["success", "failed"].includes(result.status) ? await program.getWorkflowRunById(runId) : result;
  if (reported?.status !== result.status)
    throw Object.assign(new Error(`the run ended ${result.status}, stored ${reported?.status}`), { name: "RunStatus" });
  result = { ...result, result: reported.result, error: reported.error };
  if (result.state) heap = result.state;  // A failed run keeps what it wrote too.
  if (result.status === "failed") throw rethrown(result.error);
  if (result.status !== "success") throw Object.assign(new Error(`run ended ${result.status}`), { name: "RunStatus" });
  return { status: "success", runId, state: visible(result.result) };
}

async function start(input) {
  const run = await mastra.getWorkflow("program").createRun();
  const given = { inputData: input, initialState: heap, outputOptions: { includeState: true } };
  return outcome(run.stream(given), run.runId);
}

const CALLS = [{"flag": true, "flag2": true, "text": "</s>é\r\na ba\n\tbhello{\"a\": 1}\"\"\u0000😀a b{\"a\": 1}hello\\hello\r\nhelloa\n\tba b\r\n a\n\tba b 中文中文\r\na b\r\n😀​\" \u001b[0m{\"a\": 1}</s>\r\nénullnull😀\" {\"a\": 1}\r\n\u001b[0m\"</s>é\r\n é\"\u0000\u001b[0ma ba b \r\na\n\tb\r\na\n\tb \"é{x}\r\n\\a\n\tb☃null\u0000\r\n​éa\n\tb{\"a\": 1}{x}</s>\r\n</s>{x}\\​ \u0000a b{\"a\": 1}中文 中文\r\n\\null☃a b{x}null\u0000énulla b\u001b[0m\u001b[0m\"\u0000\u0000a b☃ {x}</s> 😀a ba\n\tba\n\tb\r\n\r\néhello 中文a béa b\u001b[0m\r\n</s></s>{\"a\": 1}\u001b[0m\"{x}{\"a\": 1}a bé</s>​😀{\"a\": 1} \u0000a\n\tb中文\u001b[0m\"{\"a\": 1}\u001b[0m\u0000☃a b☃hello\\{x}\r\n😀中文​{\"a\": 1}\"😀helloé☃😀​中文a\n\tbhelloé\r\n\u0000😀{x}\"\u0000é😀{\"a\": 1}a\n\tba\n\tb\r\n\\😀​hello{\"a\": 1} 中文中文a b{x}a ba b\u001b[0ma\n\tbhello中文\r\n😀\u001b[0ma\n\tb\u0000😀\u0000中文é\u001b[0mhello\\hello中文\u001b[0m\\\u0000\u001b[0ma b ​\r\n\u001b[0mhelloa\n\tb</s> 😀hello\\☃é☃a\n\tbhello\"​\u0000\u001b[0m ☃\u001b[0mnull a\n\tb​a b</s></s>\u0000😀\r\n☃\\{\"a\": 1}éa b😀</s>\r\nnull null\r\n\r\n ​é{\"a\": 1}\\\u001b[0m\u001b[0m</s>nulla b​é\u001b[0m\u0000中文\"\u001b[0m​a\n\tb{x}\\\r\nhello\" \"☃{x}a b中文a ba b\r\nnull\\\u0000\u001b[0mhellonull​☃\r\n\r\nhello\u001b[0m\"é\"\u001b[0m\u0000\u0000null中文\u0000☃\r\n\r\nhello\\null\u001b[0ma b\r\n{\"a\": 1}é </s>\u001b[0m\"中文\r\n a\n\tb</s> 😀\u0000hello\u0000{x}null​😀hello</s>\"​中文{\"a\": 1}中文\u001b[0m\u001b[0ma\n\tba b\u001b[0m\r\n😀{\"a\": 1}☃é{x}​\r\n</s> \u0000a bé\\{\"a\": 1}hello\r\nhelloa\n\tba\n\tba\n\tb\"​a\n\tbé\r\na b</s>é😀a\n\tb\\{x}\\{x}null{x}énullé\\☃☃\u001b[0mhello  {\"a\": 1}{x}</s>{\"a\": 1}\u0000​null{x}</s>{\"a\": 1}\u0000 a\n\tbhello é{\"a\": 1}\r\né\r\néé 中文a\n\tb\r\n\"nulla béé中文", "text2": " ", "x": 98, "x2": 0, "x3": -3}, {"flag": true, "flag2": true, "text": "\u0000", "text2": "\r\n", "x": 1, "x2": 9007199254740991, "x3": -2147483648}, {"flag": true, "flag2": true, "text": "\u0000", "text2": "\r\n", "x": 1, "x2": 9007199254740991, "x3": -2147483648}, {"flag": true, "flag2": true, "text": "\u0000", "text2": "\r\n", "x": 1, "x2": 9007199254740991, "x3": -2147483648}, {"flag": true, "flag2": true, "text": "\u0000", "text2": "\r\n", "x": 1, "x2": 9007199254740991, "x3": -2147483648}];
const ADDRESSES = [["shared", "b"]];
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
const EXPECTED = {"outputs": [{"flag": true, "flag2": true, "text": "</s>é\r\na ba\n\tbhello{\"a\": 1}\"\"\u0000😀a b{\"a\": 1}hello\\hello\r\nhelloa\n\tba b\r\n a\n\tba b 中文中文\r\na b\r\n😀​\" \u001b[0m{\"a\": 1}</s>\r\nénullnull😀\" {\"a\": 1}\r\n\u001b[0m\"</s>é\r\n é\"\u0000\u001b[0ma ba b \r\na\n\tb\r\na\n\tb \"é{x}\r\n\\a\n\tb☃null\u0000\r\n​éa\n\tb{\"a\": 1}{x}</s>\r\n</s>{x}\\​ \u0000a b{\"a\": 1}中文 中文\r\n\\null☃a b{x}null\u0000énulla b\u001b[0m\u001b[0m\"\u0000\u0000a b☃ {x}</s> 😀a ba\n\tba\n\tb\r\n\r\néhello 中文a béa b\u001b[0m\r\n</s></s>{\"a\": 1}\u001b[0m\"{x}{\"a\": 1}a bé</s>​😀{\"a\": 1} \u0000a\n\tb中文\u001b[0m\"{\"a\": 1}\u001b[0m\u0000☃a b☃hello\\{x}\r\n😀中文​{\"a\": 1}\"😀helloé☃😀​中文a\n\tbhelloé\r\n\u0000😀{x}\"\u0000é😀{\"a\": 1}a\n\tba\n\tb\r\n\\😀​hello{\"a\": 1} 中文中文a b{x}a ba b\u001b[0ma\n\tbhello中文\r\n😀\u001b[0ma\n\tb\u0000😀\u0000中文é\u001b[0mhello\\hello中文\u001b[0m\\\u0000\u001b[0ma b ​\r\n\u001b[0mhelloa\n\tb</s> 😀hello\\☃é☃a\n\tbhello\"​\u0000\u001b[0m ☃\u001b[0mnull a\n\tb​a b</s></s>\u0000😀\r\n☃\\{\"a\": 1}éa b😀</s>\r\nnull null\r\n\r\n ​é{\"a\": 1}\\\u001b[0m\u001b[0m</s>nulla b​é\u001b[0m\u0000中文\"\u001b[0m​a\n\tb{x}\\\r\nhello\" \"☃{x}a b中文a ba b\r\nnull\\\u0000\u001b[0mhellonull​☃\r\n\r\nhello\u001b[0m\"é\"\u001b[0m\u0000\u0000null中文\u0000☃\r\n\r\nhello\\null\u001b[0ma b\r\n{\"a\": 1}é </s>\u001b[0m\"中文\r\n a\n\tb</s> 😀\u0000hello\u0000{x}null​😀hello</s>\"​中文{\"a\": 1}中文\u001b[0m\u001b[0ma\n\tba b\u001b[0m\r\n😀{\"a\": 1}☃é{x}​\r\n</s> \u0000a bé\\{\"a\": 1}hello\r\nhelloa\n\tba\n\tba\n\tb\"​a\n\tbé\r\na b</s>é😀a\n\tb\\{x}\\{x}null{x}énullé\\☃☃\u001b[0mhello  {\"a\": 1}{x}</s>{\"a\": 1}\u0000​null{x}</s>{\"a\": 1}\u0000 a\n\tbhello é{\"a\": 1}\r\né\r\néé 中文a\n\tb\r\n\"nulla béé中文", "text2": " ", "x": 98, "x2": 0, "x3": 1187, "flag3": "[0]"}, {"flag": true, "flag2": true, "text": "\u0000", "text2": "\r\n", "x": 1, "x2": 9007199254740991, "x3": 1, "flag3": "[0]"}, {"flag": true, "flag2": true, "text": "\u0000", "text2": "\r\n", "x": 1, "x2": 9007199254740991, "x3": 1, "flag3": "[0]"}, {"flag": true, "flag2": true, "text": "\u0000", "text2": "\r\n", "x": 1, "x2": 9007199254740991, "x3": 1, "flag3": "[0]"}, {"flag": true, "flag2": true, "text": "\u0000", "text2": "\r\n", "x": 1, "x2": 9007199254740991, "x3": 1, "flag3": "[0]"}], "failure": null, "replies": {"r.0.0.0.0.0.0": 15, "r.0.0.1.0": 30}, "heap": [[["shared", "b"], "\r\n"]]};
console.log("observed:", JSON.stringify(observed));
console.log("expected:", JSON.stringify(EXPECTED));
assert.equal(pyjson(observed), pyjson(EXPECTED), "the run differs from the expected one");
