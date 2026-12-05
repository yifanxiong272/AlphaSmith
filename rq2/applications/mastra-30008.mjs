// A test case of α-Smith on mastra 1.80.0: finding.
// Observed: agentsmith.contracts.SchemaViolation: r.1.0.0.1: input schema mismatch
// Expected: the workflow fails by design, as the last lines state.

import { Agent } from "@mastra/core/agent";
import { Mastra } from "@mastra/core/mastra";
import { InMemoryStore } from "@mastra/core/storage";
import { createTool } from "@mastra/core/tools";
import { getWorkflowSuspendedSteps, rehydrateWorkflow, toStorableGraph } from "@mastra/core/workflows";
import * as eventedEngine from "@mastra/core/workflows/evented";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import path from "node:path";
import { z } from "zod";

const REPLIES = {"r.0.0": [{"answer": [{"call": "c1"}, {"call": "c3"}, {"call": "c0"}, {"call": "c2"}, {"field": "flag2"}], "turns": [[{"args": {}, "id": "c0", "name": "t1"}, {"args": {"p0": " "}, "id": "c1", "name": "t0"}], [{"args": {"p0": "​"}, "id": "c2", "name": "t0"}, {"args": {"p0": ""}, "id": "c3", "name": "t0"}]]}, {"answer": [{"field": "flag2"}, {"field": "flag2"}, {"call": "c0"}, {"call": "c1"}, {"call": "c2"}], "turns": [[{"args": {}, "id": "c0", "name": "t0"}, {"args": {}, "id": "c1", "name": "t0"}, {"args": {}, "id": "c2", "name": "t0"}]]}, {"answer": [{"call": "c0"}, {"field": "flag2"}], "turns": [[{"args": {}, "id": "c0", "name": "t0"}]]}], "r.1.1.1.0.1": [{"answer": [{"call": "c0"}, {"call": "c2"}, {"call": "c3"}, {"call": "c1"}], "turns": [[{"args": {"p0": "\u001b[0m😀😀\r\n☃a\n\tba\n\tb​\\\"\u001b[0méhello\\{\"a\": 1}\u001b[0m </s>\"​😀a b</s>é😀a\n\tb\r\n中文helloa bnull\u0000a ba\n\tb中文a b\u001b[0m \u001b[0ma b\\  \\é\\\u0000\u001b[0m​null☃a bé​ hello☃null ☃{\"a\": 1}{\"a\": 1}hello éé\\ \u0000中文{\"a\": 1}\"a\n\tba ba bé\"\u0000☃a b☃a\n\tb中文</s>a\n\tba\n\tba b{x}null\"\r\n​😀null中文</s> a\n\tb\r\n\u001b[0mnull\"\u0000\r\n{x}\"​\r\n{x} ​\u001b[0m\u0000{x}é\u0000 \r\nhello\r\n{\"a\": 1}a\n\tba ba\n\tb😀a\n\tb\u001b[0m​null\u0000a\n\tb\r\nnull中文\u001b[0m\u0000😀é </s> \r\na bnullnull 中文😀☃</s>​{\"a\": 1}a\n\tb</s>\\\"</s> é\u0000 ​☃☃中文{\"a\": 1}\r\n{x} \r\na b é</s>\u001b[0ma\n\tba\n\tb{x}</s>a\n\tb\u001b[0m☃\r\n\u0000​é\\</s>a\n\tb\u0000hellohello</s>a\n\tb\u0000中文 nulla b 😀</s>hellonull中文nulléhello{x}a\n\tba\n\tb\r\n😀é\r\na b 😀é a b\u001b[0m 中文😀\u001b[0m</s></s>\u0000a bénull éhello\u001b[0m \u0000中文éhello😀\u0000​ a b</s>a ba b\r\n​\u001b[0mnull\\{\"a\": 1}{x} \\\u001b[0m{x} \r\n\u0000​a ba b\u001b[0m\"☃\\hello\"​\u001b[0m{\"a\": 1}{x}a b\r\nhello​😀{x}\"a\n\tba b中文a bhellohelloa b{x}hello\u001b[0m{\"a\": 1}a\n\tb\r\n\u001b[0m\"{\"a\": 1} \"\u0000\r\n\r\n\u0000\u001b[0mhelloa\n\tbnull\u001b[0m☃a b\\😀\u0000\u001b[0m\"\u001b[0m😀☃\u0000{x}中文​a\n\tb{\"a\": 1}中文a b\u0000a b\\\\\u001b[0m{x} \u0000é☃ \u001b[0m\u0000中文é中文中文​a\n\tb\u001b[0m 中文</s>hello😀 \u0000😀\r\néa\n\tb helloa\n\tb ​\u001b[0m \r\nhelloé\u0000☃{\"a\": 1}null\u001b[0m\u001b[0m\"😀中文{x}☃中文\r\n{\"a\": 1}a b \u0000a b\u001b[0m​ \u0000☃\u001b[0m☃\r\n☃😀hello中文 \"{x}\\{x}​hello \r\n \\​é a\n\tb☃\r\nhello​{\"a\": 1}中文a b\\\u001b[0m{\"a\": 1}a\n\tb☃a\n\tb\r\n\u0000{\"a\": 1}</s>a bhello\\helloé中文​\u0000\u0000</s>é☃a\n\tb\u001b[0m\r\nnull\"\u0000☃a b😀\u0000 中文\u001b[0m "}, "id": "c0", "name": "t1"}, {"args": {"p0": " "}, "id": "c1", "name": "t1"}, {"args": {"p0": "é"}, "id": "c2", "name": "t1"}], [{"args": {"p0": "\u0000"}, "id": "c3", "name": "t1"}]]}, {"answer": [{"field": "size"}, {"field": "size"}], "turns": []}]};  // What the environment answers each node, in order, cycling.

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

const SEED = "a864257c9c49b98b";  // Fixes the waits of this application's schedule.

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

const { createStep, createWorkflow } = eventedEngine;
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

const SCHEMA = z.object({ flag: z.boolean().optional(), flag2: z.boolean().optional(), x: z.number().int().optional(), y: z.string().optional(), label: z.number().int().optional(), size: z.number().int().optional(), x2: z.string().optional() }).passthrough();
const step = (id, execute, extra = {}) => toolStep(createStep, tools, SCHEMA, id, execute, extra);

function register(made) {
  workflows[made.id] = made;
  return made;
}

const r_0_0_t0 = createTool({
  id: "t0", description: "Generated deterministic tool.",
  inputSchema: z.object({ p0: z.string().optional() }),
  execute: intercepted("none", 0, ({ p0 = "☃hello</s>\u0000 a b\r\n</s>hello​null{x}\r\nnull中文a b\u001b[0mhellonull</s>中文a ba\n\tb\\</s>{x}a\n\tb\u0000a b\u0000\"a ba\n\tb😀a\n\tb\u001b[0ma\n\tb</s>a\n\tb​\"a\n\tbéhellohello中文 \"{x}\\hello</s>é☃​null{\"a\": 1} a\n\tb{\"a\": 1}\u0000null😀{\"a\": 1}\u001b[0m\\\u0000\\\u001b[0méa\n\tbé☃a\n\tb☃{x}é{\"a\": 1} \u001b[0m\r\n</s>中文</s>helloa\n\tb\\{\"a\": 1}hello null</s>a b\"中文{x}a\n\tbnull{x}\"{x}</s>hello😀hellonull\u0000é </s> a b a\n\tb☃\u0000中文</s>{\"a\": 1}{x}null​{x}a b😀\"\r\n\"中文{x}{\"a\": 1}😀\r\n\u001b[0m\\{x}{\"a\": 1}null\r\n中文{\"a\": 1}hello​\u0000 ☃中文☃\r\n😀{x}\u0000中文\r\né\r\na\n\tbnulla b{\"a\": 1}☃{x}é</s>中文\"\r\n\u0000a\n\tbhelloa\n\tb中文é\r\nhello{\"a\": 1}\\ " }) => [...p0].length),
});

const r_0_0_t1 = createTool({
  id: "t1", description: "Generated deterministic tool.",
  inputSchema: z.object({  }),
  execute: intercepted("none", "", ({  }) => "</s>​中文éé\u001b[0mnull\"a\n\tb</s>中文</s>\u001b[0m\r\na b😀\\\u001b[0m\" a\n\tb\r\n☃\u0000{\"a\": 1}\"a b中文​\u001b[0ma\n\tba\n\tb\r\n\u0000{x}a ba b\r\nhello\u0000\u001b[0m{x}\r\n\u001b[0m</s>😀\u0000a b\\a b😀\\\u0000\u001b[0m☃a\n\tbé😀\u0000nullé😀\r\nhello \u001b[0mé\u0000\u001b[0m\u0000​ 😀中文\\hello\u001b[0m\r\n​hello☃\u0000☃null​{x} hello中文\r\n中文\\helloa\n\tbhello\u001b[0mhello\u0000😀helloa\n\tb\u0000\"\r\n中文​hellonull\"a\n\tb\\ ​a b\u0000\r\n{x}​ é</s> a b\r\n​ {\"a\": 1}hello\u0000​☃\\</s>\"\u001b[0m​☃a b\u0000é{\"a\": 1}中文\\\r\n\u0000\r\nnull☃\r\n{x} 😀a\n\tb\u001b[0m​hello\\{\"a\": 1}​hello\u0000null\r\n\\\r\nnull中文😀</s> \r\n☃\u0000{x}" + "{x}"),
});

const r_1_1_1_0_1_t0 = createTool({
  id: "t0", description: "Generated deterministic tool.",
  inputSchema: z.object({  }),
  execute: intercepted("zero", "", ({  }) => String(2147483647)),
});

const r_1_1_1_0_1_t1 = createTool({
  id: "t1", description: "Generated deterministic tool.",
  inputSchema: z.object({ p0: z.string() }),
  execute: intercepted("zero", 0, ({ p0 }) => [...p0].length),
});

const tool_r_1_1_1_1 = createTool({
  id: "tool_r_1_1_1_1", description: "Generated deterministic tool.",
  inputSchema: z.object({  }),
  execute: ({  }) => String(9007199254740991),
});

async function r_0_0({ inputData, resumeData, suspendData, suspend, writer }) {
  const state = visible(inputData);
  await sleep(wait("r.0.0", state));
  const agent = mastra.getAgent("r_0_0_agent");
  const { text, approval } = await agentRun(agent, pyjson({ flag2: state.flag2 }), resumeData !== undefined ? suspendData?.approval : undefined, { streaming: true, approval: true, concurrency: 1, piped: false }, writer);
  if (approval) return suspend({ request: "r.0.0", approval }, { resumeLabel: "r.0.0" });
  seen["r.0.0"] = (seen["r.0.0"] ?? 0) + 1;
  return { ...inputData, y: text };
}

async function r_0_1({ inputData }) {
  const state = visible(inputData);
  await sleep(wait("r.0.1", state));
  if (state.flag2) throw new Failure("r.0.1");
  return { ...inputData, x: state.x };
}

async function r_1_0_0_0({ inputData }) {
  const state = visible(inputData);
  await sleep(wait("r.1.0.0.0", state));
  if (state.flag2) throw new Failure("r.1.0.0.0");
  return { ...inputData, x: state.x };
}

async function r_1_0_0_1({ inputData }) {
  const state = visible(inputData);
  await sleep(wait("r.1.0.0.1", state));
  if (state.flag) throw new Failure("r.1.0.0.1");
  return { ...inputData, x: state.x };
}

async function r_1_0_1_0({ inputData }) {
  const state = visible(inputData);
  await sleep(wait("r.1.0.1.0", state));
  return { ...inputData, x: [...state.y].length };
}

async function r_1_0_1_1({ inputData }) {
  const state = visible(inputData);
  await sleep(wait("r.1.0.1.1", state));
  return { ...inputData, label: [...state.y].length };
}

async function r_1_1_0({ inputData }) {
  const state = visible(inputData);
  await sleep(wait("r.1.1.0", state));
  if (state.flag2) throw new Failure("r.1.1.0");
  return { ...inputData, x: state.x };
}

async function r_1_1_1_0_0({ inputData }) {
  const state = visible(inputData);
  await sleep(wait("r.1.1.1.0.0", state));
  return { ...inputData, size: [...state.y].length };
}

async function r_1_1_1_0_1({ inputData, resumeData, suspendData, suspend, writer }) {
  const state = visible(inputData);
  await sleep(wait("r.1.1.1.0.1", state));
  const agent = mastra.getAgent("r_1_1_1_0_1_agent");
  const { text, approval } = await agentRun(agent, pyjson({ size: state.size }), resumeData !== undefined ? suspendData?.approval : undefined, { streaming: true, approval: true, concurrency: 1, piped: false }, writer);
  if (approval) return suspend({ request: "r.1.1.1.0.1", approval }, { resumeLabel: "r.1.1.1.0.1" });
  seen["r.1.1.1.0.1"] = (seen["r.1.1.1.0.1"] ?? 0) + 1;
  return { ...inputData, y: text };
}

async function r_1_1_1_1({ inputData }) {
  const state = visible(inputData);
  await sleep(wait("r.1.1.1.1", state));
  return { ...inputData, x2: await tool_r_1_1_1_1.execute({  }, {}) };
}

// The steps, the workflows and a Mastra that holds them, as an application starts.
async function boot() {
  await mastra?.stopWorkers?.();
  workflows = {};
  agents = {};
  tools = {};
  agents.r_0_0_agent = new Agent({ id: "r_0_0_agent", name: "r_0_0_agent", instructions: "", model: scripted("r.0.0", { t0: "int", t1: "str" }), tools: { t0: r_0_0_t0, t1: r_0_0_t1 } });
  const r_0_0_step = step("r_0_0_step", r_0_0, { ...PAUSES.model });
  const r_0_1_step = step("r_0_1_step", r_0_1);
  const r_1_0_0_0_step = step("r_1_0_0_0_step", r_1_0_0_0);
  const r_1_0_0_1_step = step("r_1_0_0_1_step", r_1_0_0_1);
  const r_1_0_1_0_step = step("r_1_0_1_0_step", r_1_0_1_0);
  const r_1_0_1_1_step = step("r_1_0_1_1_step", r_1_0_1_1);
  const r_1_0_1_join = step("r_1_0_1_join", async ({ inputData }) => {
    const states = ["r_1_0_1_0_step", "r_1_0_1_1_step"].map((id) => inputData[id]);
    return { ...hidden(states[0]), ...joined(states.map(visible), [["x"], ["label"]]) };
  }, { inputSchema: z.any() });
  const r_1_1_0_step = step("r_1_1_0_step", r_1_1_0);
  const r_1_1_1_0_0_step = step("r_1_1_1_0_0_step", r_1_1_1_0_0);
  agents.r_1_1_1_0_1_agent = new Agent({ id: "r_1_1_1_0_1_agent", name: "r_1_1_1_0_1_agent", instructions: "", model: scripted("r.1.1.1.0.1", { t0: "str", t1: "int" }), tools: { t0: r_1_1_1_0_1_t0, t1: r_1_1_1_0_1_t1 } });
  const r_1_1_1_0_1_step = step("r_1_1_1_0_1_step", r_1_1_1_0_1, { ...PAUSES.model });
  const r_1_1_1_1_step = step("r_1_1_1_1_step", r_1_1_1_1);
  const program = register(workflow("program")
    .then(r_0_0_step)
    .sleep(1, { id: "r_0_sleep" })
    .then(r_0_1_step)
    .sleep(1, { id: "r_sleep" })
    .then(r_1_0_0_0_step)
    .sleep(1, { id: "r_1_0_0_sleep" })
    .then(r_1_0_0_1_step)
    .sleep(1, { id: "r_1_0_sleep" })
    .parallel([r_1_0_1_0_step, r_1_0_1_1_step])
    .then(r_1_0_1_join)
    .sleep(1, { id: "r_1_sleep" })
    .then(r_1_1_0_step)
    .sleep(1, { id: "r_1_1_sleep" })
    .then(r_1_1_1_0_0_step)
    .sleep(1, { id: "r_1_1_1_0_sleep" })
    .then(r_1_1_1_0_1_step)
    .sleep(1, { id: "r_1_1_1_sleep" })
    .then(r_1_1_1_1_step)
    .commit());
  mastra = new Mastra({ workflows: {}, agents, tools, storage, logger: false });
  const exported = z.toJSONSchema(SCHEMA, { io: "input" });
  const schema = exported;
  const state = { type: "object" };
  graphs ??= Object.values(workflows).map((made) => ({
    id: made.id, inputSchema: schema, outputSchema: schema, stateSchema: state,
    graph: toStorableGraph(made.stepGraph) }));
  for (const graph of graphs) {
    const { workflow: made } = await rehydrateWorkflow(graph, mastra, { engineType: "evented" });
    mastra.addWorkflow(made);
  }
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
  const reported = ["success", "failed"].includes(result.status) ? await program.getWorkflowRunById(runId) : result;
  if (reported?.status !== result.status)
    throw Object.assign(new Error(`the run ended ${result.status}, stored ${reported?.status}`), { name: "RunStatus" });
  result = { ...result, result: reported.result, error: reported.error };
  if (result.state) heap = result.state;  // A failed run keeps what it wrote too.
  if (result.status === "failed") {
    const [failed] = failures(result.error) ?? [];
    travel = { runId, step: PATHS[failed] ?? Object.entries(result.steps ?? {})
      .filter(([, item]) => item?.status === "failed").map(([id]) => id)[0] };
    throw rethrown(result.error);
  }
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

let travel;  // The run that failed last, and its failed step.

// Resume the failed run from its failed step, keeping what completed.
async function timeTravel() {
  const run = await mastra.getWorkflow("program").createRun({ runId: travel.runId });
  const given = { step: travel.step, outputOptions: { includeState: true } };
  return outcome(run.timeTravelStream(given), travel.runId);
}

const RESUMES = 2;  // How often a failed call is resumed.
const RESUMABLE = ["r.0.1", "r.1.0.0.0", "r.1.0.0.1", "r.1.1.0"];  // The failures that a call is resumed from.
const PATHS = {"r.0.0": ["r_0_0_step"], "r.0.1": ["r_0_1_step"], "r.1.0.0.0": ["r_1_0_0_0_step"], "r.1.0.0.1": ["r_1_0_0_1_step"], "r.1.0.1.0": ["r_1_0_1_0_step"], "r.1.0.1.1": ["r_1_0_1_1_step"], "r.1.1.0": ["r_1_1_0_step"], "r.1.1.1.0.0": ["r_1_1_1_0_0_step"], "r.1.1.1.0.1": ["r_1_1_1_0_1_step"], "r.1.1.1.1": ["r_1_1_1_1_step"]};  // Each atom's step, from the program's workflow.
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

const CALLS = [{"flag": true, "flag2": false, "x": -1}];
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
        const run = current.runId, step = pause.wrap.length ? pause.path : pause.target;
        current = await attempt(() => resume(run, step, data));
      }
      observed.outputs.push(current.state);
    } catch (error) {  // The workflow fails by design; no later call is made.
      if (!failures(error)) throw error;
      observed.failure = [index, failures(error)];
      break;
    }
  }
} finally {
  await mastra.stopWorkers?.();
}
observed.replies = Object.fromEntries(Object.entries(seen).sort());
const EXPECTED = {"outputs": [], "failure": [0, ["r.1.0.0.1"]], "replies": {"r.0.0": 1}, "heap": []};
console.log("observed:", JSON.stringify(observed));
console.log("expected:", JSON.stringify(EXPECTED));
assert.equal(pyjson(observed), pyjson(EXPECTED), "the run differs from the expected one");
