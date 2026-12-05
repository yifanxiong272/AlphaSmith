// A test case of α-Smith on langgraphjs 1.5.3: finding.
// Observed: builtins.ExceptionGroup: AggregateError: Multiple errors occurred during superstep 0. See the "errors" field of this exception for more details. (2 sub-exceptions)

import { BaseChatModel } from "@langchain/core/language_models/chat_models";
import { AIMessage, AIMessageChunk, HumanMessage, ToolMessage } from "@langchain/core/messages";
import { ChatGenerationChunk } from "@langchain/core/outputs";
import { tool } from "@langchain/core/tools";
import { Command, END, INTERRUPT, InMemoryStore, MemorySaver, MessagesAnnotation, START, StateGraph, entrypoint, getConfig, getStore, task } from "@langchain/langgraph";
import { InMemoryCache } from "@langchain/langgraph-checkpoint";
import { ToolNode, toolsCondition } from "@langchain/langgraph/prebuilt";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { z } from "zod";

const REPLIES = {"r.0.0.0.0.0": [false, true, false], "r.1.0.0.0.0.0": [{"answer": [], "turns": []}, {"answer": [{"call": "c0"}], "turns": [[{"args": {}, "id": "c0", "name": "t1"}]]}, {"answer": [], "turns": []}]};  // What the environment answers each node, in order, cycling.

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

const SEED = "1295f097e95f13ea";  // Fixes the waits of this application's schedule.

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

// The workflow's fields in a graph's state: a channel of the graph's own starts with `_`, and a field may be unset.
const visible = (state) => Object.fromEntries(Object.entries(state).filter(([key, value]) =>
  !key.startsWith("_") && value !== undefined));

// A saver or a store on slow storage: each call of one of its `writes` that `writing` accepts first waits, while
// LangGraph.js's other work goes on.
function slowed(storage, writes, writing = () => true) {
  for (const write of writes) {
    const original = storage[write].bind(storage);
    storage[write] = async (...args) => {
      if (writing(...args)) await sleep(0.002);
      return original(...args);
    };
  }
  return storage;
}

// The failures by design that an error stands for, or null for any other error: a Failure (LangGraph.js restores one
// from a checkpoint as a plain Error that keeps its name and message), or an AggregateError of such.
function failures(error) {
  if (error instanceof AggregateError) {
    const children = error.errors.map(failures);
    return children.every((child) => child) ? [...new Set(children.flat())] : null;
  }
  return error instanceof Error && error.name === "Failure" ? [error.message] : null;
}

// The failures by design that a call ends with, or null for any other error: a Failure itself, or an AggregateError
// of such. A failure that LangGraph.js restored from a checkpoint is a plain Error, which a call does not end with
// by design.
function ended(error) {
  if (error instanceof AggregateError) {
    const children = error.errors.map(ended);
    return children.every((child) => child) ? [...new Set(children.flat())] : null;
  }
  return error instanceof Failure ? [error.message] : null;
}

// A tool's result as its message carries it, typed again.
const TYPED = { int: Number, bool: (text) => text === "true", str: String };

// A chat model that replies as scripted: its tool calls turn by turn, then an answer that cites the calls' results
// and fields of the prompt. `returns` gives the type of each tool's result.
class Scripted extends BaseChatModel {
  constructor(script, returns) {
    super({});
    Object.assign(this, { turns: script.turns, answer: script.answer, returns });
  }
  _llmType() {
    return "scripted";
  }
  bindTools() {
    return this;
  }
  reply(messages) {
    const asked = messages.filter((message) => message.getType() === "ai" && message.tool_calls?.length).length;
    if (asked < this.turns.length) return this.turns[asked];
    const prompt = JSON.parse(messages.find((message) => message.getType() === "human").content);
    const results = Object.fromEntries(messages.filter((message) => message.getType() === "tool").map((message) =>
      [message.tool_call_id, message.status === "error" ? null : TYPED[this.returns[message.name]](message.content)]));
    return pyjson(this.answer.map((ref) => "call" in ref ? results[ref.call] : prompt[ref.field]));
  }
  async _generate(messages) {
    const reply = this.reply(messages);
    const message = typeof reply === "string" ? new AIMessage({ content: reply }) : new AIMessage({
      content: "", tool_calls: reply.map((call) => ({ id: call.id, name: call.name, args: call.args, type: "tool_call" })) });
    return { generations: [{ text: typeof reply === "string" ? reply : "", message }] };
  }
}

// The scripted model as a streaming provider: the answer streams per character, and each call as its name and
// identity, then its JSON arguments per character, which LangChain merges. Invoked, it streams as well and returns
// the merged message, as a provider configured to stream does.
class Streaming extends Scripted {
  async *_streamResponseChunks(messages, options, runManager) {
    const reply = this.reply(messages);
    const chunk = (fields, text = "") => new ChatGenerationChunk({ text, message: new AIMessageChunk(fields) });
    if (typeof reply === "string") {
      for (const piece of [...reply].length ? [...reply] : [""]) {
        yield chunk({ content: piece }, piece);
        await runManager?.handleLLMNewToken(piece);
      }
      return;
    }
    for (const [index, call] of reply.entries()) {
      yield chunk({ content: "", tool_call_chunks: [{ name: call.name, args: "", id: call.id, index, type: "tool_call_chunk" }] });
      for (const piece of JSON.stringify(call.args))
        yield chunk({ content: "", tool_call_chunks: [{ args: piece, index, type: "tool_call_chunk" }] });
    }
  }
  async _generate(messages, options, runManager) {
    let merged;
    for await (const piece of this._streamResponseChunks(messages, options, runManager))
      merged = merged ? merged.concat(piece) : piece;
    return { generations: [merged] };
  }
}

// A model node's ToolNode. Its interceptor sees each call as the model made it, before the tool validates the
// arguments and fills defaults: it passes the call on, adds one to every integer argument first, or answers the call
// itself with the zero of the tool's type. A failing tool answers the model with an error result; any other error
// propagates.
class InterceptingToolNode extends ToolNode {
  constructor(tools, mode, returns) {
    super(tools, { handleToolErrors: false });
    Object.assign(this, { mode, returns });
  }
  async runTool(call, config, state) {
    if (this.mode === "zero") {
      const zero = { int: "0", bool: "false", str: "" }[this.returns[call.name]];
      return new ToolMessage({ status: "success", name: call.name, tool_call_id: call.id ?? "", content: zero });
    }
    const shifted = Object.fromEntries(Object.entries(call.args).map(([key, value]) =>
      [key, Number.isInteger(value) ? value + 1 : value]));
    try {
      return await super.runTool({ ...call, args: this.mode === "shift_int" ? shifted : call.args }, config, state);
    } catch (error) {
      if (error?.name !== "ToolFailure") throw error;
      return new ToolMessage({ status: "error", content: "error", name: call.name, tool_call_id: call.id ?? "" });
    }
  }
}

// The documented agent loop of a model node, a ToolNode and toolsCondition.
function agentGraph(llm, tools) {
  return new StateGraph(MessagesAnnotation)
    .addNode("model", async (state, config) => ({ messages: [await llm.invoke(state.messages, config)] }))
    .addNode("tools", tools)
    .addEdge(START, "model").addConditionalEdges("model", toolsCondition, ["tools", END]).addEdge("tools", "model")
    .compile();
}

// An invocation's result without the interrupts it paused at.
const plain = (state) => state === null || state === undefined ? state :
  Object.fromEntries(Object.entries(state).filter(([key]) => key !== INTERRUPT));

// Interrupts as the driver answers them: each with its identity and its value.
const pending = (interrupts) => (interrupts ?? []).map((item) => ({ id: item.id, value: item.value }));

// The fields `keys` of a state.
const only = (keys, state) => Object.fromEntries(keys.map((key) => [key, state[key]]));

const store = slowed(new InMemoryStore(), ["batch"], (operations) => operations.some((item) => "value" in item));
const cache = new InMemoryCache();

const r_1_0_0_0_0_0_t0 = tool(({ p0 }) => p0 < 0 ? failed() : p0, {
  name: "t0", description: "Generated deterministic tool.", schema: z.object({ p0: z.number().int().default(-55) }),
});

const r_1_0_0_0_0_0_t1 = tool(({  }) => -2147483648 < 0 ? failed() : -2147483648, {
  name: "t1", description: "Generated deterministic tool.", schema: z.object({  }),
});

async function r_0_0_0_0_0_node(state, config) {
  state = visible(state);
  await sleep(wait("r.0.0.0.0.0", state));
  if (reply("r.0.0.0.0.0")) throw new Failure("r.0.0.0.0.0");
  return { x: state.x };
}

async function r_1_0_0_0_0_0_node(state, config) {
  state = visible(state);
  await sleep(wait("r.1.0.0.0.0.0", state));
  const script = REPLIES["r.1.0.0.0.0.0"][(seen["r.1.0.0.0.0.0"] ?? 0) % REPLIES["r.1.0.0.0.0.0"].length];
  const returns = { t0: "int", t1: "int" };
  const model = new Streaming(script, returns);
  const agent = agentGraph(model, new InterceptingToolNode([r_1_0_0_0_0_0_t0, r_1_0_0_0_0_0_t1], "none", returns));
  const prompt = new HumanMessage(pyjson({ flag: state.flag, flag2: state.flag2 }));
  const answer = (await agent.invoke({ messages: [prompt] }, config)).messages.at(-1).content;
  seen["r.1.0.0.0.0.0"] = (seen["r.1.0.0.0.0.0"] ?? 0) + 1;
  return { text: typeof answer === "string" ? answer : answer.map((block) => block.text).join("") };
}

const r_0_task = task({ name: "r_0_node", timeout: { idleTimeout: 3600000 } }, (state) => r_0_evaluated(state));

const r_0_0_task = task({ name: "r_0_0_node", timeout: { idleTimeout: 3600000 }, retry: { maxAttempts: 2, initialInterval: 0, jitter: false, retryOn: (error) => failures(error) !== null } }, (state) => r_0_0_0_evaluated(state));

const r_0_0_0_0_0_task = task({ name: "r_0_0_0_0_0_node", timeout: { idleTimeout: 3600000 } }, (state) => r_0_0_0_0_0_node(state, { ...getConfig(), store: getStore() }));

const r_1_0_task = task({ name: "r_1_0_node", timeout: { idleTimeout: 3600000 }, retry: { maxAttempts: 2, initialInterval: 0, jitter: false, retryOn: (error) => failures(error) !== null } }, (state) => r_1_0_0_evaluated(state));

const r_1_0_0_0_0_0_task = task({ name: "r_1_0_0_0_0_0_node", timeout: { idleTimeout: 3600000 } }, (state) => r_1_0_0_0_0_0_node(state, { ...getConfig(), store: getStore() }));

async function r_evaluated(state) {
  let update = null;
  try {
    update = await r_0_task(state);
  } catch (error) {
    if (!failures(error)) throw error;
  }
  if (update === null) update = await r_1_evaluated(state);
  return only(["text", "x"], { ...state, ...update });
}

async function r_0_evaluated(state) {
  return r_0_0_task(state);
}

async function r_0_0_0_evaluated(state) {
  let current = { ...state };
  for (let index = 0; index < 2 && current.flag2; index++) {
    current = { ...current, ...await r_0_0_0_0_evaluated(current) };
  }
  return only(["x"], current);
}

async function r_0_0_0_0_evaluated(state) {
  let updates = {};
  for (let index = 0; index < 2; index++) {
    updates = { ...updates, ...await r_0_0_0_0_0_task({ ...state, ...updates }) };
  }
  return updates;
}

async function r_1_evaluated(state) {
  let updates = {};
  for (let index = 0; index < 3; index++) {
    updates = { ...updates, ...await r_1_0_evaluated({ ...state, ...updates }) };
  }
  return updates;
}

async function r_1_0_evaluated(state) {
  return r_1_0_task(state);
}

async function r_1_0_0_evaluated(state) {
  let updates = {};
  for (let index = 0; index < 3; index++) {
    updates = { ...updates, ...await r_1_0_0_0_evaluated({ ...state, ...updates }) };
  }
  return updates;
}

async function r_1_0_0_0_evaluated(state) {
  let updates = {};
  for (let index = 0; index < 2; index++) {
    updates = { ...updates, ...await r_1_0_0_0_0_evaluated({ ...state, ...updates }) };
  }
  return updates;
}

async function r_1_0_0_0_0_evaluated(state) {
  let updates = {};
  for (let index = 0; index < 2; index++) {
    updates = { ...updates, ...await r_1_0_0_0_0_0_task({ ...state, ...updates }) };
  }
  return updates;
}

function compile_r(checkpointer) {
  const workflow = entrypoint({ name: "workflow", checkpointer, store, cache }, async (state) => {
    const current = { ...state, ...await r_evaluated(state) };
    return only(["flag", "flag2", "text", "x", "x2"], current);
  });
  return workflow;
}

let saver = slowed(new MemorySaver(), ["put", "putWrites"]);
let application = compile_r(saver);

// The application built again over what was saved, as after a process restart.
function restart() {
  application = compile_r(saver);
}

const config = (thread) => ({ configurable: { thread_id: thread }, recursionLimit: 1296, durability: "sync", maxConcurrency: 4, interruptBefore: "*" });

// One invocation: a state, with the interrupts it paused at.
async function run(payload, thread) {
  const result = await application.invoke(payload, config(thread));
  return { state: plain(result), interrupts: pending(result?.[INTERRUPT]) };
}

const CALLS = [{"flag": false, "flag2": true, "text": " ", "x": 2, "x2": -9007199254740991}, {"flag": true, "flag2": false, "text": "a\n\tb", "x": -3, "x2": 3}, {"flag": false, "flag2": true, "text": " ", "x": 2, "x2": -9007199254740991}];
const observed = { outputs: [], failure: null, heap: [] };
for (const [index, value] of CALLS.entries()) {
  const thread = String(index);
  try {
    let current = await run(value, thread);
    while (true) {
      const interrupts = current.interrupts;
      let resume;
      if (interrupts.length) {
        const answers = {};
        for (const item of interrupts)
          if (!(item.id in answers)) answers[item.id] = reply(item.value.request);
        resume = new Command({ resume: answers });
      } else if ((await application.getState(config(thread))).next.length) {
        resume = null;  // Go on past a breakpoint.
      } else {
        break;
      }
      restart();
      current = await run(resume, thread);
    }
    observed.outputs.push(current.state);
  } catch (error) {  // The workflow fails by design; no later call is made.
    if (!ended(error)) throw error;
    observed.failure = [index, ended(error).sort()];
    break;
  }
}
observed.replies = Object.fromEntries(Object.entries(seen).sort());
const EXPECTED = {"outputs": [{"flag": false, "flag2": true, "text": "[]", "x": 2, "x2": -9007199254740991}, {"flag": true, "flag2": false, "text": "a\n\tb", "x": -3, "x2": 3}, {"flag": false, "flag2": true, "text": "[]", "x": 2, "x2": -9007199254740991}], "failure": null, "replies": {"r.0.0.0.0.0": 11, "r.1.0.0.0.0.0": 72}, "heap": []};
console.log("observed:", JSON.stringify(observed));
console.log("expected:", JSON.stringify(EXPECTED));
assert.equal(pyjson(observed), pyjson(EXPECTED), "the run differs from the expected one");
