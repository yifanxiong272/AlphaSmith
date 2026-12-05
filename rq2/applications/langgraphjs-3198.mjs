// A test case of α-Smith on langgraphjs 1.5.3: finding.
// Observed: agentsmith.contracts.SchemaViolation: r.1.0.0.0.0 paused anew 2 times in a call that runs it 1

import { BaseChatModel } from "@langchain/core/language_models/chat_models";
import { AIMessage, AIMessageChunk, HumanMessage, ToolMessage } from "@langchain/core/messages";
import { ChatGenerationChunk } from "@langchain/core/outputs";
import { tool } from "@langchain/core/tools";
import { Annotation, Command, END, INTERRUPT, InMemoryStore, START, StateGraph, interrupt } from "@langchain/langgraph";
import { InMemoryCache } from "@langchain/langgraph-checkpoint";
import { SqliteSaver } from "@langchain/langgraph-checkpoint-sqlite";
import { ToolNode, createReactAgent } from "@langchain/langgraph/prebuilt";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { z } from "zod";

const REPLIES = {"r.0.0.0.0.0": [{"answer": [{"call": "c3"}, {"call": "c2"}, {"call": "c0"}, {"field": "flag2"}, {"call": "c4"}, {"call": "c5"}, {"call": "c1"}], "turns": [[{"args": {"p0": -9007199254740991}, "id": "c0", "name": "t1"}, {"args": {"p0": 1}, "id": "c1", "name": "t1"}, {"args": {}, "id": "c2", "name": "t0"}], [{"args": {}, "id": "c3", "name": "t0"}, {"args": {}, "id": "c4", "name": "t0"}, {"args": {}, "id": "c5", "name": "t0"}]]}], "r.1.0.0.0.0": [-79, 9007199254740991]};  // What the environment answers each node, in order, cycling.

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

const SEED = "044d3e0e16a8e1ba";  // Fixes the waits of this application's schedule.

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

const caught = new Set();  // The failures that recoveries handled, by name and message.

// Whether a recovery handles the error its body's node failed with. A restored failure that its name and message
// do not tell, such as a group, is trusted if a recovery handled it before; any other error propagates as a new
// error of the same identity, since LangGraph.js swallows the very error it handed the handler.
function handled(error) {
  const key = `${error?.name}:${error?.message}`;
  if (failures(error)) caught.add(key);
  else if (!caught.has(key)) throw rethrown(error);
}

// An error of the same identity as `error`: the same name, message, stack and cause.
function rethrown(error) {
  if (!(error instanceof Error)) return error;
  const copy = error instanceof AggregateError ? new AggregateError(error.errors, error.message) : new Error(error.message);
  return Object.assign(copy, { name: error.name, stack: error.stack, cause: error.cause });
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

// An invocation's result without the interrupts it paused at.
const plain = (state) => state === null || state === undefined ? state :
  Object.fromEntries(Object.entries(state).filter(([key]) => key !== INTERRUPT));

const store = slowed(new InMemoryStore(), ["batch"], (operations) => operations.some((item) => "value" in item));
const cache = new InMemoryCache();
const directory = fs.mkdtempSync(path.join(os.tmpdir(), "agentsmith-"));

const r_0_0_0_0_0_t0 = tool(({  }) => String(2), {
  name: "t0", description: "Generated deterministic tool.", schema: z.object({  }),
});

const r_0_0_0_0_0_t1 = tool(({ p0 }) => String(p0), {
  name: "t1", description: "Generated deterministic tool.", schema: z.object({ p0: z.number().int() }),
});

// The channels of every graph: the workflow's fields, and the channels of its loops and maps.
const channels = () => ({
  flag: Annotation(),
  flag2: Annotation(),
  flag3: Annotation(),
  size: Annotation(),
  text: Annotation(),
  text2: Annotation(),
  x: Annotation(),
  x2: Annotation(),
  x3: Annotation(),
  _agentsmith_repeat_r_0: Annotation(),
  _agentsmith_repeat_r_0_0: Annotation(),
});

async function r_0_0_0_0_0_node(state, config) {
  state = visible(state);
  await sleep(wait("r.0.0.0.0.0", state));
  const script = REPLIES["r.0.0.0.0.0"][(seen["r.0.0.0.0.0"] ?? 0) % REPLIES["r.0.0.0.0.0"].length];
  const returns = { t0: "str", t1: "str" };
  const model = new Streaming(script, returns);
  const agent = createReactAgent({ llm: model, tools: new InterceptingToolNode([r_0_0_0_0_0_t0, r_0_0_0_0_0_t1], "zero", returns) });
  const prompt = new HumanMessage(pyjson({ flag2: state.flag2, flag3: state.flag3 }));
  const answer = (await agent.invoke({ messages: [prompt] }, config)).messages.at(-1).content;
  seen["r.0.0.0.0.0"] = (seen["r.0.0.0.0.0"] ?? 0) + 1;
  return { size: typeof answer === "string" ? answer : answer.map((block) => block.text).join("") };
}

async function r_1_0_1_0_node(state, config) {
  state = visible(state);
  await sleep(wait("r.1.0.1.0", state));
  await config.store.put(["r", "1", "0", "1", "0"], "value", { value: state.x3 });
  return { x: (await config.store.get(["r", "1", "0", "1", "0"], "value")).value.value };
}

async function r_1_0_0_0_1_node(state, config) {
  state = visible(state);
  await sleep(wait("r.1.0.0.0.1", state));
  if (state.flag) throw new Failure("r.1.0.0.0.1");
  return { x3: state.x3 };
}

async function r_1_0_0_0_0_node(state, config) {
  state = visible(state);
  await sleep(wait("r.1.0.0.0.0", state));
  return { x3: interrupt({ request: "r.1.0.0.0.0" }) };
}

async function r_1_0_0_1_0_node(state, config) {
  state = visible(state);
  await sleep(wait("r.1.0.0.1.0", state));
  return { x: state.x + -1 };
}

function compile_r_0_0_0_0_0(checkpointer) {
  const builder = new StateGraph({
    stateSchema: Annotation.Root(channels()),
    output: Annotation.Root({ size: Annotation() }),
  });
  builder.addNode("r_0_0_0_0_0_node", r_0_0_0_0_0_node, { timeout: { runTimeout: 3600000 } });
  builder.addEdge(START, "r_0_0_0_0_0_node").addEdge("r_0_0_0_0_0_node", END);
  const graph = builder.compile({ checkpointer, store, cache });
  return graph;
}

function compile_r_0_0_0_0(checkpointer) {
  const builder = new StateGraph({
    stateSchema: Annotation.Root(channels()),
    output: Annotation.Root({ size: Annotation() }),
  });
  builder.addNode("r_0_0_0_0_node", compile_r_0_0_0_0_0(), { timeout: { runTimeout: 3600000 } });
  builder.addEdge("r_0_0_0_0_node", "r_0_0_0_0_return");
  builder.addNode("r_0_0_0_0_return", () => ({}));
  builder.addEdge(START, "r_0_0_0_0_node").addEdge("r_0_0_0_0_return", END);
  const graph = builder.compile({ checkpointer, store, cache });
  return graph;
}

function compile_r_1_0_1_0(checkpointer) {
  const builder = new StateGraph({
    stateSchema: Annotation.Root(channels()),
    output: Annotation.Root({ x: Annotation() }),
  });
  builder.addNode("r_1_0_1_0_node", r_1_0_1_0_node, { timeout: { runTimeout: 3600000 } });
  builder.addEdge(START, "r_1_0_1_0_node").addEdge("r_1_0_1_0_node", END);
  const graph = builder.compile({ checkpointer, store, cache });
  return graph;
}

function compile_r_1_0_0_1_0(checkpointer) {
  const builder = new StateGraph({
    stateSchema: Annotation.Root(channels()),
    output: Annotation.Root({ x: Annotation() }),
  });
  builder.addNode("r_1_0_0_1_0_node", r_1_0_0_1_0_node, { cachePolicy: true, timeout: { runTimeout: 3600000 } });
  builder.addEdge(START, "r_1_0_0_1_0_node").addEdge("r_1_0_0_1_0_node", END);
  const graph = builder.compile({ checkpointer, store, cache });
  return graph;
}

function compile_r_1_0_0(checkpointer) {
  const builder = new StateGraph({
    stateSchema: Annotation.Root(channels()),
    output: Annotation.Root({ x: Annotation(), x3: Annotation() }),
  });
  builder.addNode("r_1_0_0_0_node", r_1_0_0_0_0_node, {
    timeout: { runTimeout: 3600000 },
    retryPolicy: { maxAttempts: 1 },
    ends: ["r_1_0_0_0_recover"],
    errorHandler: async (state, error, config) => {
      handled(error.error);
      return new Command({ update: await r_1_0_0_0_1_node(state, config), goto: "r_1_0_0_0_recover" });
    },
  });
  builder.addEdge("r_1_0_0_0_node", "r_1_0_0_0_recover");
  builder.addNode("r_1_0_0_0_recover", () => ({}));
  builder.addNode("r_1_0_0_1_node", compile_r_1_0_0_1_0(), { timeout: { runTimeout: 3600000 } });
  builder.addEdge("r_1_0_0_1_node", "r_1_0_0_1_return");
  builder.addNode("r_1_0_0_1_return", () => ({}));
  builder.addNode("r_1_0_0_join", () => ({}));
  builder.addNode("r_1_0_0_choose", (state) => ({}));
  builder.addConditionalEdges("r_1_0_0_choose", (state) => state.flag ? "r_1_0_0_0_node" : "r_1_0_0_1_node", ["r_1_0_0_0_node", "r_1_0_0_1_node"]);
  builder.addEdge("r_1_0_0_0_recover", "r_1_0_0_join");
  builder.addEdge("r_1_0_0_1_return", "r_1_0_0_join");
  builder.addEdge(START, "r_1_0_0_choose").addEdge("r_1_0_0_join", END);
  const graph = builder.compile({ checkpointer, store, cache });
  return graph;
}

function compile_r_1_0(checkpointer) {
  const builder = new StateGraph({
    stateSchema: Annotation.Root(channels()),
    output: Annotation.Root({ x: Annotation(), x3: Annotation() }),
  });
  builder.addNode("r_1_0_1_node", compile_r_1_0_1_0(), { timeout: { runTimeout: 3600000 } });
  builder.addEdge("r_1_0_1_node", "r_1_0_1_return");
  builder.addNode("r_1_0_1_return", () => ({}));
  builder.addNode("r_1_0_node", compile_r_1_0_0(), {
    timeout: { runTimeout: 3600000 },
    retryPolicy: { maxAttempts: 1 },
    ends: ["r_1_0_recover", "r_1_0_1_node"],
    errorHandler: async (state, error, config) => {
      handled(error.error);
      return new Command({ goto: "r_1_0_1_node" });
    },
  });
  builder.addEdge("r_1_0_node", "r_1_0_recover");
  builder.addEdge("r_1_0_1_return", "r_1_0_recover");
  builder.addNode("r_1_0_recover", () => ({}));
  builder.addEdge(START, "r_1_0_node").addEdge("r_1_0_recover", END);
  const graph = builder.compile({ checkpointer, store, cache });
  return graph;
}

function compile_r(checkpointer) {
  const builder = new StateGraph({
    stateSchema: Annotation.Root(channels()),
    output: Annotation.Root({ flag: Annotation(), flag2: Annotation(), flag3: Annotation(), size: Annotation(), text: Annotation(), text2: Annotation(), x: Annotation(), x2: Annotation(), x3: Annotation() }),
  });
  builder.addNode("r_0_0_0_node", compile_r_0_0_0_0(), { timeout: { runTimeout: 3600000 }, retryPolicy: { maxAttempts: 1, initialInterval: 0, jitter: false, retryOn: (error) => failures(error) !== null } });
  builder.addEdge("r_0_0_0_node", "r_0_0_0_retried");
  builder.addNode("r_0_0_0_retried", () => ({}));
  builder.addNode("r_0_0_start", () => ({ _agentsmith_repeat_r_0_0: 0 }));
  builder.addNode("r_0_0_done", () => ({}));
  builder.addEdge("r_0_0_start", "r_0_0_0_node");
  builder.addEdge("r_0_0_0_retried", "r_0_0_tick");
  builder.addNode("r_0_0_tick", (state) => ({ _agentsmith_repeat_r_0_0: state._agentsmith_repeat_r_0_0 + 1 }));
  builder.addConditionalEdges("r_0_0_tick", (state) => state._agentsmith_repeat_r_0_0 < 2 ? "r_0_0_0_node" : "r_0_0_done", ["r_0_0_0_node", "r_0_0_done"]);
  builder.addNode("r_0_start", () => ({ _agentsmith_repeat_r_0: 0 }));
  builder.addNode("r_0_done", () => ({}));
  builder.addEdge("r_0_start", "r_0_0_start");
  builder.addEdge("r_0_0_done", "r_0_tick");
  builder.addNode("r_0_tick", (state) => ({ _agentsmith_repeat_r_0: state._agentsmith_repeat_r_0 + 1 }));
  builder.addConditionalEdges("r_0_tick", (state) => state._agentsmith_repeat_r_0 < 1 ? "r_0_0_start" : "r_0_done", ["r_0_0_start", "r_0_done"]);
  builder.addNode("r_1_node", compile_r_1_0(), { timeout: { runTimeout: 3600000 } });
  builder.addEdge("r_1_node", "r_1_return");
  builder.addNode("r_1_return", () => ({}));
  builder.addNode("r_fork", () => ({}));
  builder.addNode("r_join", () => ({}));
  builder.addEdge("r_fork", "r_0_start");
  builder.addEdge("r_fork", "r_1_node");
  builder.addEdge(["r_0_done", "r_1_return"], "r_join");
  builder.addEdge(START, "r_fork").addEdge("r_join", END);
  const graph = builder.compile({ checkpointer, store, cache });
  return graph;
}

let saver = slowed(SqliteSaver.fromConnString(path.join(directory, "checkpoints.sqlite")), ["put", "putWrites"]);
let application = compile_r(saver);

// The application built again over what was saved, as after a process restart.
function restart() {
  saver.db.close();  // A restarted application opens the same file again.
  saver = slowed(SqliteSaver.fromConnString(path.join(directory, "checkpoints.sqlite")), ["put", "putWrites"]);
  application = compile_r(saver);
}

const config = (thread) => ({ configurable: { thread_id: thread }, recursionLimit: 320, durability: "exit", maxConcurrency: 4 });

// One invocation: a state, with the interrupts it paused at.
async function run(payload, thread) {
  const events = await application.streamEvents(payload, { ...config(thread), outputKeys: application.outputChannels, version: "v3" });
  const state = plain(await events.output);
  const taken = (item) => ({ id: item.interruptId, value: item.payload });
  return { state, interrupts: events.interrupts.map(taken) };
}

const CALLS = [{"flag": false, "flag2": true, "flag3": false, "text": "😀😀\"\u0000 \u001b[0m\r\n​a b a\n\tb\r\na\n\tb\u0000😀\r\na\n\tb</s> </s>​\"\u001b[0m中文hello😀a\n\tb{x}\u001b[0m😀a\n\tbé</s>​\"</s>\u001b[0m{\"a\": 1}{\"a\": 1}😀☃\u0000☃hello{\"a\": 1}a\n\tb{x}hellohello{\"a\": 1}\r\n😀😀😀😀😀a bhello hello中文 ​", "text2": " ", "x": 9007199254740991, "x2": 100, "x3": 57}, {"flag": true, "flag2": false, "flag3": false, "text": "a\n\tb\r\nnull\u0000中文\u0000\u001b[0m{x}{\"a\": 1}\u001b[0m a\n\tb\u0000{\"a\": 1}\r\n\r\na\n\tbé中文é a b😀😀a ba b☃</s></s> null\r\nnull\r\n\r\nnullhello</s> ☃\r\n\u0000hello\\\"a b☃\u0000{x}中文hello\u0000{x}​\"\u0000\r\n☃é é\\\\\r\nnull😀a b​\u0000\u0000​\u0000\u0000​\"a\n\tbnullnullé{x}中文{x}\r\n😀 \u0000 \u0000😀{x}{x}😀\\ énullé中文 hello\"\u001b[0m</s>a\n\tb\r\néa b\r\n\u001b[0m{\"a\": 1}​ \r\na b😀{\"a\": 1}{\"a\": 1}​{x} </s>é😀hello{\"a\": 1}a\n\tb中文</s>{\"a\": 1}​\u001b[0m{\"a\": 1}éé中文é☃\u0000 \u0000\u0000\"中文中文", "text2": "\u001b[0m", "x": -48, "x2": 2, "x3": 67}, {"flag": true, "flag2": false, "flag3": false, "text": "a\n\tb\r\nnull\u0000中文\u0000\u001b[0m{x}{\"a\": 1}\u001b[0m a\n\tb\u0000{\"a\": 1}\r\n\r\na\n\tbé中文é a b😀😀a ba b☃</s></s> null\r\nnull\r\n\r\nnullhello</s> ☃\r\n\u0000hello\\\"a b☃\u0000{x}中文hello\u0000{x}​\"\u0000\r\n☃é é\\\\\r\nnull😀a b​\u0000\u0000​\u0000\u0000​\"a\n\tbnullnullé{x}中文{x}\r\n😀 \u0000 \u0000😀{x}{x}😀\\ énullé中文 hello\"\u001b[0m</s>a\n\tb\r\néa b\r\n\u001b[0m{\"a\": 1}​ \r\na b😀{\"a\": 1}{\"a\": 1}​{x} </s>é😀hello{\"a\": 1}a\n\tb中文</s>{\"a\": 1}​\u001b[0m{\"a\": 1}éé中文é☃\u0000 \u0000\u0000\"中文中文", "text2": "\u001b[0m", "x": -48, "x2": 2, "x3": 67}];
const ADDRESSES = [["r", "1", "0", "1", "0", "value"]];
const observed = { outputs: [], failure: null, heap: [] };
try {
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
  for (const address of ADDRESSES) {
    const item = await store.get(address.slice(0, -1), address.at(-1));
    if (item) observed.heap.push([address, item.value.value]);
  }
} finally {
  if (saver.db?.open) saver.db.close();
  fs.rmSync(directory, { recursive: true, force: true });
}
observed.replies = Object.fromEntries(Object.entries(seen).sort());
const EXPECTED = {"outputs": [{"flag": false, "flag2": true, "flag3": false, "text": "😀😀\"\u0000 \u001b[0m\r\n​a b a\n\tb\r\na\n\tb\u0000😀\r\na\n\tb</s> </s>​\"\u001b[0m中文hello😀a\n\tb{x}\u001b[0m😀a\n\tbé</s>​\"</s>\u001b[0m{\"a\": 1}{\"a\": 1}😀☃\u0000☃hello{\"a\": 1}a\n\tb{x}hellohello{\"a\": 1}\r\n😀😀😀😀😀a bhello hello中文 ​", "text2": " ", "x": 9007199254740990, "x2": 100, "x3": 57, "size": "[\"\", \"\", \"\", true, \"\", \"\", \"\"]"}, {"flag": true, "flag2": false, "flag3": false, "text": "a\n\tb\r\nnull\u0000中文\u0000\u001b[0m{x}{\"a\": 1}\u001b[0m a\n\tb\u0000{\"a\": 1}\r\n\r\na\n\tbé中文é a b😀😀a ba b☃</s></s> null\r\nnull\r\n\r\nnullhello</s> ☃\r\n\u0000hello\\\"a b☃\u0000{x}中文hello\u0000{x}​\"\u0000\r\n☃é é\\\\\r\nnull😀a b​\u0000\u0000​\u0000\u0000​\"a\n\tbnullnullé{x}中文{x}\r\n😀 \u0000 \u0000😀{x}{x}😀\\ énullé中文 hello\"\u001b[0m</s>a\n\tb\r\néa b\r\n\u001b[0m{\"a\": 1}​ \r\na b😀{\"a\": 1}{\"a\": 1}​{x} </s>é😀hello{\"a\": 1}a\n\tb中文</s>{\"a\": 1}​\u001b[0m{\"a\": 1}éé中文é☃\u0000 \u0000\u0000\"中文中文", "text2": "\u001b[0m", "x": -48, "x2": 2, "x3": -79, "size": "[\"\", \"\", \"\", false, \"\", \"\", \"\"]"}, {"flag": true, "flag2": false, "flag3": false, "text": "a\n\tb\r\nnull\u0000中文\u0000\u001b[0m{x}{\"a\": 1}\u001b[0m a\n\tb\u0000{\"a\": 1}\r\n\r\na\n\tbé中文é a b😀😀a ba b☃</s></s> null\r\nnull\r\n\r\nnullhello</s> ☃\r\n\u0000hello\\\"a b☃\u0000{x}中文hello\u0000{x}​\"\u0000\r\n☃é é\\\\\r\nnull😀a b​\u0000\u0000​\u0000\u0000​\"a\n\tbnullnullé{x}中文{x}\r\n😀 \u0000 \u0000😀{x}{x}😀\\ énullé中文 hello\"\u001b[0m</s>a\n\tb\r\néa b\r\n\u001b[0m{\"a\": 1}​ \r\na b😀{\"a\": 1}{\"a\": 1}​{x} </s>é😀hello{\"a\": 1}a\n\tb中文</s>{\"a\": 1}​\u001b[0m{\"a\": 1}éé中文é☃\u0000 \u0000\u0000\"中文中文", "text2": "\u001b[0m", "x": -48, "x2": 2, "x3": 9007199254740991, "size": "[\"\", \"\", \"\", false, \"\", \"\", \"\"]"}], "failure": null, "replies": {"r.0.0.0.0.0": 6, "r.1.0.0.0.0": 2}, "heap": []};
console.log("observed:", JSON.stringify(observed));
console.log("expected:", JSON.stringify(EXPECTED));
assert.equal(pyjson(observed), pyjson(EXPECTED), "the run differs from the expected one");
