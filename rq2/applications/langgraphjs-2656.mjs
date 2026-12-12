// A test case of α-Smith on langgraphjs 1.5.3: finding.
// Observed: agentsmith.contracts.SchemaViolation: r.0.1.0.0.0.0: input schema mismatch

import { BaseChatModel } from "@langchain/core/language_models/chat_models";
import { AIMessage, HumanMessage, ToolMessage } from "@langchain/core/messages";
import { tool } from "@langchain/core/tools";
import { Annotation, Command, DeltaChannel, END, INTERRUPT, InMemoryStore, START, Send, StateGraph } from "@langchain/langgraph";
import { SqliteSaver } from "@langchain/langgraph-checkpoint-sqlite";
import { ToolNode, createReactAgent } from "@langchain/langgraph/prebuilt";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { z } from "zod";

const REPLIES = {"r.0.1.0.1.0": [{"answer": [{"call": "c4"}, {"call": "c3"}, {"call": "c5"}, {"call": "c2"}, {"call": "c1"}, {"call": "c0"}], "turns": [[{"args": {}, "id": "c0", "name": "t1"}, {"args": {"p0": 2147483647}, "id": "c1", "name": "t0"}, {"args": {}, "id": "c2", "name": "t0"}], [{"args": {}, "id": "c3", "name": "t0"}, {"args": {"p0": 0}, "id": "c4", "name": "t0"}, {"args": {}, "id": "c5", "name": "t0"}]]}]};  // What the environment answers each node, in order, cycling.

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

const SEED = "3202df8437cfe9d8";  // Fixes the waits of this application's schedule.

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

// The reducer of a map's collector: its instances report to it, and reporting null starts a new collection.
const collect = (collected, reported) => reported === null ? [] : [...(collected ?? []), ...reported];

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

// Interrupts as the driver answers them: each with its identity and its value.
const pending = (interrupts) => (interrupts ?? []).map((item) => ({ id: item.id, value: item.value }));

const STREAM_MODES = ["values", "updates", "messages", "custom", "debug", "tasks", "checkpoints"];

const store = slowed(new InMemoryStore(), ["batch"], (operations) => operations.some((item) => "value" in item));
const directory = fs.mkdtempSync(path.join(os.tmpdir(), "agentsmith-"));

const r_0_1_0_1_0_t0 = tool(({ p0 }) => p0 - 9007199254740991, {
  name: "t0", description: "Generated deterministic tool.", schema: z.object({ p0: z.number().int().default(9007199254740991) }),
});

const r_0_1_0_1_0_t1 = tool(({  }) => !false, {
  name: "t1", description: "Generated deterministic tool.", schema: z.object({  }),
});

// The channels of every graph: the workflow's fields, and the channels of its loops and maps.
const channels = () => ({
  flag: Annotation(),
  flag2: Annotation(),
  flag3: Annotation(),
  text: Annotation(),
  text2: Annotation(),
  x: Annotation(),
  x2: Annotation(),
  x3: Annotation(),
  j: Annotation(),
  _agentsmith_map_r_0_0_0: () => new DeltaChannel((collected, reports) => reports.reduce(collect, collected)),
});

async function r_0_0_0_0_node(state, config) {
  state = visible(state);
  await sleep(wait("r.0.0.0.0", state));
  return { x2: [...state.text].length };
}

async function r_0_1_0_0_0_0_node(state, config) {
  state = visible(state);
  await sleep(wait("r.0.1.0.0.0.0", state));
  if (state.flag) throw new Failure("r.0.1.0.0.0.0");
  return { x2: state.x2 };
}

async function r_0_1_0_1_0_node(state, config) {
  state = visible(state);
  await sleep(wait("r.0.1.0.1.0", state));
  const script = REPLIES["r.0.1.0.1.0"][(seen["r.0.1.0.1.0"] ?? 0) % REPLIES["r.0.1.0.1.0"].length];
  const returns = { t0: "int", t1: "bool" };
  const model = new Scripted(script, returns);
  const agent = createReactAgent({ llm: model, tools: new InterceptingToolNode([r_0_1_0_1_0_t0, r_0_1_0_1_0_t1], "none", returns) });
  const prompt = new HumanMessage(pyjson({ flag: state.flag, flag2: state.flag2 }));
  const answer = (await agent.invoke({ messages: [prompt] }, config)).messages.at(-1).content;
  seen["r.0.1.0.1.0"] = (seen["r.0.1.0.1.0"] ?? 0) + 1;
  return { x3: typeof answer === "string" ? answer : answer.map((block) => block.text).join("") };
}

async function r_0_1_0_1_1_node(state, config) {
  state = visible(state);
  await sleep(wait("r.0.1.0.1.1", state));
  return { text2: [...state.x3].length };
}

function compile_r_0_0_0_0(checkpointer) {
  const builder = new StateGraph({
    stateSchema: Annotation.Root(channels()),
    output: Annotation.Root({ x2: Annotation() }),
  });
  builder.addNode("r_0_0_0_0_node", r_0_0_0_0_node);
  builder.addEdge(START, "r_0_0_0_0_node").addEdge("r_0_0_0_0_node", END);
  const graph = builder.compile({ checkpointer, store });
  return graph;
}

function compile_r_0_0_0(checkpointer) {
  const builder = new StateGraph({
    stateSchema: Annotation.Root(channels()),
    output: Annotation.Root({ x2: Annotation() }),
  });
  const graph_r_0_0_0_0 = compile_r_0_0_0_0();
  builder.addNode("r_0_0_0_map", () => ({ _agentsmith_map_r_0_0_0: null }));
  builder.addNode("r_0_0_0_instance", async (state, config) => ({ _agentsmith_map_r_0_0_0: [[state.j, await graph_r_0_0_0_0.invoke(state, config)]] }));
  builder.addNode("r_0_0_0_combine", (state) => {
    const updates = [...state._agentsmith_map_r_0_0_0].sort((a, b) => a[0] - b[0]).map(([, update]) => update);
    return { x2: updates.reduce((all, update) => all + update.x2, 0), _agentsmith_map_r_0_0_0: null };
  }, { defer: true });
  builder.addConditionalEdges("r_0_0_0_map", (state) => {
    const states = Array.from({ length: Math.max(0, Math.min(state.x, 3)) }, (_, index) => ({ ...visible(state), j: index }));
    return states.length ? states.map((item) => new Send("r_0_0_0_instance", item)) : "r_0_0_0_combine";
  }, ["r_0_0_0_instance", "r_0_0_0_combine"]);
  builder.addEdge("r_0_0_0_instance", "r_0_0_0_combine");
  builder.addEdge(START, "r_0_0_0_map").addEdge("r_0_0_0_combine", END);
  const graph = builder.compile({ checkpointer, store });
  return graph;
}

function compile_r_0_1_0_0_0_0(checkpointer) {
  const builder = new StateGraph({
    stateSchema: Annotation.Root(channels()),
    output: Annotation.Root({ x2: Annotation() }),
  });
  builder.addNode("r_0_1_0_0_0_0_node", r_0_1_0_0_0_0_node);
  builder.addEdge(START, "r_0_1_0_0_0_0_node").addEdge("r_0_1_0_0_0_0_node", END);
  const graph = builder.compile({ checkpointer, store });
  return graph;
}

function compile_r_0_1_0_0_0(checkpointer) {
  const builder = new StateGraph({
    stateSchema: Annotation.Root(channels()),
    output: Annotation.Root({ x2: Annotation() }),
  });
  builder.addNode("r_0_1_0_0_0_node", compile_r_0_1_0_0_0_0());
  builder.addEdge("r_0_1_0_0_0_node", "r_0_1_0_0_0_return");
  builder.addNode("r_0_1_0_0_0_return", () => ({}), { defer: true });
  builder.addEdge(START, "r_0_1_0_0_0_node").addEdge("r_0_1_0_0_0_return", END);
  const graph = builder.compile({ checkpointer, store });
  return graph;
}

function compile_r_0_1_0(checkpointer) {
  const builder = new StateGraph({
    stateSchema: Annotation.Root(channels()),
    output: Annotation.Root({ text2: Annotation(), x2: Annotation(), x3: Annotation() }),
  });
  builder.addNode("r_0_1_0_0_node", compile_r_0_1_0_0_0());
  builder.addEdge("r_0_1_0_0_node", "r_0_1_0_0_return");
  builder.addNode("r_0_1_0_0_return", () => ({}), { defer: true });
  builder.addNode("r_0_1_0_1_0_node", r_0_1_0_1_0_node);
  builder.addNode("r_0_1_0_1_1_node", r_0_1_0_1_1_node);
  builder.addEdge("r_0_1_0_1_0_node", "r_0_1_0_1_1_node");
  builder.addEdge("r_0_1_0_0_return", "r_0_1_0_1_0_node");
  builder.addEdge(START, "r_0_1_0_0_node").addEdge("r_0_1_0_1_1_node", END);
  const graph = builder.compile({ checkpointer, store });
  return graph;
}

function compile_r_0(checkpointer) {
  const builder = new StateGraph({
    stateSchema: Annotation.Root(channels()),
    output: Annotation.Root({ text2: Annotation(), x2: Annotation(), x3: Annotation() }),
  });
  builder.addNode("r_0_0_node", compile_r_0_0_0());
  builder.addEdge("r_0_0_node", "r_0_0_return");
  builder.addNode("r_0_0_return", () => ({}), { defer: true });
  builder.addNode("r_0_1_node", compile_r_0_1_0());
  builder.addEdge("r_0_1_node", "r_0_1_return");
  builder.addNode("r_0_1_return", () => ({}), { defer: true });
  builder.addEdge("r_0_0_return", "r_0_1_node");
  builder.addEdge(START, "r_0_0_node").addEdge("r_0_1_return", END);
  const graph = builder.compile({ checkpointer, store });
  return graph;
}

function compile_r(checkpointer) {
  const builder = new StateGraph({
    stateSchema: Annotation.Root(channels()),
    output: Annotation.Root({ flag: Annotation(), flag2: Annotation(), flag3: Annotation(), text: Annotation(), text2: Annotation(), x: Annotation(), x2: Annotation(), x3: Annotation() }),
  });
  builder.addNode("r_node", compile_r_0());
  builder.addEdge("r_node", "r_return");
  builder.addNode("r_return", () => ({}), { defer: true });
  builder.addEdge(START, "r_node").addEdge("r_return", END);
  const graph = builder.compile({ checkpointer, store, interruptBefore: "*" });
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

const config = (thread) => ({ configurable: { thread_id: thread }, recursionLimit: 224, durability: "exit", maxConcurrency: 1 });

// One invocation: a state, with the interrupts it paused at.
async function run(payload, thread) {
  let state = null, interrupts = [];
  const stream = await application.stream(payload, { ...config(thread), outputKeys: application.outputChannels, streamMode: STREAM_MODES, subgraphs: true });
  for await (const [namespace, mode, data] of stream) {
    if (mode !== "values" || namespace.length) continue;
    if (data && INTERRUPT in data) interrupts = interrupts.concat(pending(data[INTERRUPT]));
    else state = plain(data);
  }
  return { state, interrupts };
}

const RESUMES = 2;  // How often a failed call is resumed.
const RESUMABLE = ["r.0.1.0.0.0.0"];  // The failures that a call is resumed from.
let resumed = 0;  // How often the current call was resumed.

// Run, and resume the call from its checkpoint after a failure that the input resumes.
async function attempt(payload, thread) {
  while (true) {
    try {
      return await run(payload, thread);
    } catch (error) {
      const failed = ended(error);
      const resumable = failed?.every((uid) => RESUMABLE.includes(uid));
      if (!resumable || resumed === RESUMES) throw error;
    }
    resumed += 1;
    payload = null;
    restart();
  }
}

const CALLS = [{"flag": false, "flag2": true, "flag3": false, "text": "a b\\ 中文\u0000null\r\n☃☃null😀a b😀{\"a\": 1}\r\n\u001b[0m</s>hello\"\u001b[0m{\"a\": 1}a b\u0000\u0000hello\u001b[0m\r\n\u0000\u0000a béhello\r\n​\"\u0000é</s>\u0000\r\n{x}\u0000☃{x}{x}中文é\r\n😀\u0000\"a\n\tb{x}hellohelloa b</s>\"helloa b​\"中文  a b{\"a\": 1}{\"a\": 1}\r\n</s></s>\"a\n\tba b😀a b{x}\r\na b\"é\r\n\\\u0000​{\"a\": 1}​😀énull☃\"​{\"a\": 1} é​éa ba b😀中文☃a b{x}{x}😀😀​a b\u0000{\"a\": 1}\\\"{x}a\n\tbnull{\"a\": 1}\u0000a b😀a bnull\"中文é{x} a ba\n\tba b\\\\☃</s> \\\r\n☃hello中文\u001b[0mé\r\n null{\"a\": 1}é \"​a ba\n\tba\n\tb\"\"\"{\"a\": 1}a b☃{\"a\": 1}\\中文</s>☃a\n\tb\u0000 ​ \u0000é☃</s>☃​ \"😀éé中文</s>​é中文中文☃\u001b[0m😀{x}{x}中文​\"é中文\r\n​{x}​​a\n\tbé\u001b[0m\"", "x": 48}, {"flag": false, "flag2": true, "flag3": false, "text": "a b\\ 中文\u0000null\r\n☃☃null😀a b😀{\"a\": 1}\r\n\u001b[0m</s>hello\"\u001b[0m{\"a\": 1}a b\u0000\u0000hello\u001b[0m\r\n\u0000\u0000a béhello\r\n​\"\u0000é</s>\u0000\r\n{x}\u0000☃{x}{x}中文é\r\n😀\u0000\"a\n\tb{x}hellohelloa b</s>\"helloa b​\"中文  a b{\"a\": 1}{\"a\": 1}\r\n</s></s>\"a\n\tba b😀a b{x}\r\na b\"é\r\n\\\u0000​{\"a\": 1}​😀énull☃\"​{\"a\": 1} é​éa ba b😀中文☃a b{x}{x}😀😀​a b\u0000{\"a\": 1}\\\"{x}a\n\tbnull{\"a\": 1}\u0000a b😀a bnull\"中文é{x} a ba\n\tba b\\\\☃</s> \\\r\n☃hello中文\u001b[0mé\r\n null{\"a\": 1}é \"​a ba\n\tba\n\tb\"\"\"{\"a\": 1}a b☃{\"a\": 1}\\中文</s>☃a\n\tb\u0000 ​ \u0000é☃</s>☃​ \"😀éé中文</s>​é中文中文☃\u001b[0m😀{x}{x}中文​\"é中文\r\n​{x}​​a\n\tbé\u001b[0m\"", "x": 48}, {"flag": false, "flag2": true, "flag3": false, "text": "a b\\ 中文\u0000null\r\n☃☃null😀a b😀{\"a\": 1}\r\n\u001b[0m</s>hello\"\u001b[0m{\"a\": 1}a b\u0000\u0000hello\u001b[0m\r\n\u0000\u0000a béhello\r\n​\"\u0000é</s>\u0000\r\n{x}\u0000☃{x}{x}中文é\r\n😀\u0000\"a\n\tb{x}hellohelloa b</s>\"helloa b​\"中文  a b{\"a\": 1}{\"a\": 1}\r\n</s></s>\"a\n\tba b😀a b{x}\r\na b\"é\r\n\\\u0000​{\"a\": 1}​😀énull☃\"​{\"a\": 1} é​éa ba b😀中文☃a b{x}{x}😀😀​a b\u0000{\"a\": 1}\\\"{x}a\n\tbnull{\"a\": 1}\u0000a b😀a bnull\"中文é{x} a ba\n\tba b\\\\☃</s> \\\r\n☃hello中文\u001b[0mé\r\n null{\"a\": 1}é \"​a ba\n\tba\n\tb\"\"\"{\"a\": 1}a b☃{\"a\": 1}\\中文</s>☃a\n\tb\u0000 ​ \u0000é☃</s>☃​ \"😀éé中文</s>​é中文中文☃\u001b[0m😀{x}{x}中文​\"é中文\r\n​{x}​​a\n\tbé\u001b[0m\"", "x": 48}, {"flag": false, "flag2": true, "flag3": false, "text": "a b\\ 中文\u0000null\r\n☃☃null😀a b😀{\"a\": 1}\r\n\u001b[0m</s>hello\"\u001b[0m{\"a\": 1}a b\u0000\u0000hello\u001b[0m\r\n\u0000\u0000a béhello\r\n​\"\u0000é</s>\u0000\r\n{x}\u0000☃{x}{x}中文é\r\n😀\u0000\"a\n\tb{x}hellohelloa b</s>\"helloa b​\"中文  a b{\"a\": 1}{\"a\": 1}\r\n</s></s>\"a\n\tba b😀a b{x}\r\na b\"é\r\n\\\u0000​{\"a\": 1}​😀énull☃\"​{\"a\": 1} é​éa ba b😀中文☃a b{x}{x}😀😀​a b\u0000{\"a\": 1}\\\"{x}a\n\tbnull{\"a\": 1}\u0000a b😀a bnull\"中文é{x} a ba\n\tba b\\\\☃</s> \\\r\n☃hello中文\u001b[0mé\r\n null{\"a\": 1}é \"​a ba\n\tba\n\tb\"\"\"{\"a\": 1}a b☃{\"a\": 1}\\中文</s>☃a\n\tb\u0000 ​ \u0000é☃</s>☃​ \"😀éé中文</s>​é中文中文☃\u001b[0m😀{x}{x}中文​\"é中文\r\n​{x}​​a\n\tbé\u001b[0m\"", "x": 48}, {"flag": false, "flag2": true, "flag3": false, "text": "a b\\ 中文\u0000null\r\n☃☃null😀a b😀{\"a\": 1}\r\n\u001b[0m</s>hello\"\u001b[0m{\"a\": 1}a b\u0000\u0000hello\u001b[0m\r\n\u0000\u0000a béhello\r\n​\"\u0000é</s>\u0000\r\n{x}\u0000☃{x}{x}中文é\r\n😀\u0000\"a\n\tb{x}hellohelloa b</s>\"helloa b​\"中文  a b{\"a\": 1}{\"a\": 1}\r\n</s></s>\"a\n\tba b😀a b{x}\r\na b\"é\r\n\\\u0000​{\"a\": 1}​😀énull☃\"​{\"a\": 1} é​éa ba b😀中文☃a b{x}{x}😀😀​a b\u0000{\"a\": 1}\\\"{x}a\n\tbnull{\"a\": 1}\u0000a b😀a bnull\"中文é{x} a ba\n\tba b\\\\☃</s> \\\r\n☃hello中文\u001b[0mé\r\n null{\"a\": 1}é \"​a ba\n\tba\n\tb\"\"\"{\"a\": 1}a b☃{\"a\": 1}\\中文</s>☃a\n\tb\u0000 ​ \u0000é☃</s>☃​ \"😀éé中文</s>​é中文中文☃\u001b[0m😀{x}{x}中文​\"é中文\r\n​{x}​​a\n\tbé\u001b[0m\"", "x": 48}];
const observed = { outputs: [], failure: null, heap: [] };
try {
  for (const [index, value] of CALLS.entries()) {
    const thread = String(index);
    resumed = 0;
    try {
      let current = await attempt(value, thread);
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
        current = await attempt(resume, thread);
      }
      observed.outputs.push(current.state);
    } catch (error) {  // The workflow fails by design; no later call is made.
      if (!ended(error)) throw error;
      observed.failure = [index, ended(error).sort()];
      break;
    }
  }
} finally {
  if (saver.db?.open) saver.db.close();
  fs.rmSync(directory, { recursive: true, force: true });
}
observed.replies = Object.fromEntries(Object.entries(seen).sort());
const EXPECTED = {"outputs": [{"flag": false, "flag2": true, "flag3": false, "text": "a b\\ 中文\u0000null\r\n☃☃null😀a b😀{\"a\": 1}\r\n\u001b[0m</s>hello\"\u001b[0m{\"a\": 1}a b\u0000\u0000hello\u001b[0m\r\n\u0000\u0000a béhello\r\n​\"\u0000é</s>\u0000\r\n{x}\u0000☃{x}{x}中文é\r\n😀\u0000\"a\n\tb{x}hellohelloa b</s>\"helloa b​\"中文  a b{\"a\": 1}{\"a\": 1}\r\n</s></s>\"a\n\tba b😀a b{x}\r\na b\"é\r\n\\\u0000​{\"a\": 1}​😀énull☃\"​{\"a\": 1} é​éa ba b😀中文☃a b{x}{x}😀😀​a b\u0000{\"a\": 1}\\\"{x}a\n\tbnull{\"a\": 1}\u0000a b😀a bnull\"中文é{x} a ba\n\tba b\\\\☃</s> \\\r\n☃hello中文\u001b[0mé\r\n null{\"a\": 1}é \"​a ba\n\tba\n\tb\"\"\"{\"a\": 1}a b☃{\"a\": 1}\\中文</s>☃a\n\tb\u0000 ​ \u0000é☃</s>☃​ \"😀éé中文</s>​é中文中文☃\u001b[0m😀{x}{x}中文​\"é中文\r\n​{x}​​a\n\tbé\u001b[0m\"", "x": 48, "x2": 1506, "x3": "[-9007199254740991, 0, 0, 0, -9007197107257344, true]", "text2": 53}, {"flag": false, "flag2": true, "flag3": false, "text": "a b\\ 中文\u0000null\r\n☃☃null😀a b😀{\"a\": 1}\r\n\u001b[0m</s>hello\"\u001b[0m{\"a\": 1}a b\u0000\u0000hello\u001b[0m\r\n\u0000\u0000a béhello\r\n​\"\u0000é</s>\u0000\r\n{x}\u0000☃{x}{x}中文é\r\n😀\u0000\"a\n\tb{x}hellohelloa b</s>\"helloa b​\"中文  a b{\"a\": 1}{\"a\": 1}\r\n</s></s>\"a\n\tba b😀a b{x}\r\na b\"é\r\n\\\u0000​{\"a\": 1}​😀énull☃\"​{\"a\": 1} é​éa ba b😀中文☃a b{x}{x}😀😀​a b\u0000{\"a\": 1}\\\"{x}a\n\tbnull{\"a\": 1}\u0000a b😀a bnull\"中文é{x} a ba\n\tba b\\\\☃</s> \\\r\n☃hello中文\u001b[0mé\r\n null{\"a\": 1}é \"​a ba\n\tba\n\tb\"\"\"{\"a\": 1}a b☃{\"a\": 1}\\中文</s>☃a\n\tb\u0000 ​ \u0000é☃</s>☃​ \"😀éé中文</s>​é中文中文☃\u001b[0m😀{x}{x}中文​\"é中文\r\n​{x}​​a\n\tbé\u001b[0m\"", "x": 48, "x2": 1506, "x3": "[-9007199254740991, 0, 0, 0, -9007197107257344, true]", "text2": 53}, {"flag": false, "flag2": true, "flag3": false, "text": "a b\\ 中文\u0000null\r\n☃☃null😀a b😀{\"a\": 1}\r\n\u001b[0m</s>hello\"\u001b[0m{\"a\": 1}a b\u0000\u0000hello\u001b[0m\r\n\u0000\u0000a béhello\r\n​\"\u0000é</s>\u0000\r\n{x}\u0000☃{x}{x}中文é\r\n😀\u0000\"a\n\tb{x}hellohelloa b</s>\"helloa b​\"中文  a b{\"a\": 1}{\"a\": 1}\r\n</s></s>\"a\n\tba b😀a b{x}\r\na b\"é\r\n\\\u0000​{\"a\": 1}​😀énull☃\"​{\"a\": 1} é​éa ba b😀中文☃a b{x}{x}😀😀​a b\u0000{\"a\": 1}\\\"{x}a\n\tbnull{\"a\": 1}\u0000a b😀a bnull\"中文é{x} a ba\n\tba b\\\\☃</s> \\\r\n☃hello中文\u001b[0mé\r\n null{\"a\": 1}é \"​a ba\n\tba\n\tb\"\"\"{\"a\": 1}a b☃{\"a\": 1}\\中文</s>☃a\n\tb\u0000 ​ \u0000é☃</s>☃​ \"😀éé中文</s>​é中文中文☃\u001b[0m😀{x}{x}中文​\"é中文\r\n​{x}​​a\n\tbé\u001b[0m\"", "x": 48, "x2": 1506, "x3": "[-9007199254740991, 0, 0, 0, -9007197107257344, true]", "text2": 53}, {"flag": false, "flag2": true, "flag3": false, "text": "a b\\ 中文\u0000null\r\n☃☃null😀a b😀{\"a\": 1}\r\n\u001b[0m</s>hello\"\u001b[0m{\"a\": 1}a b\u0000\u0000hello\u001b[0m\r\n\u0000\u0000a béhello\r\n​\"\u0000é</s>\u0000\r\n{x}\u0000☃{x}{x}中文é\r\n😀\u0000\"a\n\tb{x}hellohelloa b</s>\"helloa b​\"中文  a b{\"a\": 1}{\"a\": 1}\r\n</s></s>\"a\n\tba b😀a b{x}\r\na b\"é\r\n\\\u0000​{\"a\": 1}​😀énull☃\"​{\"a\": 1} é​éa ba b😀中文☃a b{x}{x}😀😀​a b\u0000{\"a\": 1}\\\"{x}a\n\tbnull{\"a\": 1}\u0000a b😀a bnull\"中文é{x} a ba\n\tba b\\\\☃</s> \\\r\n☃hello中文\u001b[0mé\r\n null{\"a\": 1}é \"​a ba\n\tba\n\tb\"\"\"{\"a\": 1}a b☃{\"a\": 1}\\中文</s>☃a\n\tb\u0000 ​ \u0000é☃</s>☃​ \"😀éé中文</s>​é中文中文☃\u001b[0m😀{x}{x}中文​\"é中文\r\n​{x}​​a\n\tbé\u001b[0m\"", "x": 48, "x2": 1506, "x3": "[-9007199254740991, 0, 0, 0, -9007197107257344, true]", "text2": 53}, {"flag": false, "flag2": true, "flag3": false, "text": "a b\\ 中文\u0000null\r\n☃☃null😀a b😀{\"a\": 1}\r\n\u001b[0m</s>hello\"\u001b[0m{\"a\": 1}a b\u0000\u0000hello\u001b[0m\r\n\u0000\u0000a béhello\r\n​\"\u0000é</s>\u0000\r\n{x}\u0000☃{x}{x}中文é\r\n😀\u0000\"a\n\tb{x}hellohelloa b</s>\"helloa b​\"中文  a b{\"a\": 1}{\"a\": 1}\r\n</s></s>\"a\n\tba b😀a b{x}\r\na b\"é\r\n\\\u0000​{\"a\": 1}​😀énull☃\"​{\"a\": 1} é​éa ba b😀中文☃a b{x}{x}😀😀​a b\u0000{\"a\": 1}\\\"{x}a\n\tbnull{\"a\": 1}\u0000a b😀a bnull\"中文é{x} a ba\n\tba b\\\\☃</s> \\\r\n☃hello中文\u001b[0mé\r\n null{\"a\": 1}é \"​a ba\n\tba\n\tb\"\"\"{\"a\": 1}a b☃{\"a\": 1}\\中文</s>☃a\n\tb\u0000 ​ \u0000é☃</s>☃​ \"😀éé中文</s>​é中文中文☃\u001b[0m😀{x}{x}中文​\"é中文\r\n​{x}​​a\n\tbé\u001b[0m\"", "x": 48, "x2": 1506, "x3": "[-9007199254740991, 0, 0, 0, -9007197107257344, true]", "text2": 53}], "failure": null, "replies": {"r.0.1.0.1.0": 5}, "heap": []};
console.log("observed:", JSON.stringify(observed));
console.log("expected:", JSON.stringify(EXPECTED));
assert.equal(pyjson(observed), pyjson(EXPECTED), "the run differs from the expected one");
