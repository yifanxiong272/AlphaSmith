// A test case of α-Smith on langgraphjs 1.5.3: finding.
// Observed: agentsmith.contracts.SchemaViolation: a state is ill-typed; after agentsmith.contracts.InjectedFailure: r.0.0.0:user
// Expected: the workflow fails by design, as the last lines state.

import { BaseChatModel } from "@langchain/core/language_models/chat_models";
import { AIMessage, AIMessageChunk, HumanMessage, ToolMessage } from "@langchain/core/messages";
import { ChatGenerationChunk } from "@langchain/core/outputs";
import { tool } from "@langchain/core/tools";
import { Annotation, Command, END, INTERRUPT, InMemoryStore, START, StateGraph, interrupt, task } from "@langchain/langgraph";
import { SqliteSaver } from "@langchain/langgraph-checkpoint-sqlite";
import { ToolNode, createReactAgent } from "@langchain/langgraph/prebuilt";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { z } from "zod";

const REPLIES = {"r.0.0.0": [true, false, true], "r.0.1.0.0.0.0": [-68, -2147483648], "r.0.1.0.0.1": [{"answer": [], "turns": []}, {"answer": [{"call": "c0"}], "turns": [[{"args": {}, "id": "c0", "name": "t1"}]]}, {"answer": [{"call": "c0"}, {"field": "flag"}, {"call": "c1"}, {"call": "c2"}, {"call": "c3"}, {"field": "flag"}], "turns": [[{"args": {}, "id": "c0", "name": "t0"}, {"args": {}, "id": "c1", "name": "t1"}, {"args": {}, "id": "c2", "name": "t1"}], [{"args": {}, "id": "c3", "name": "t1"}]]}], "r.0.1.1.0.1": [31, -45]};  // What the environment answers each node, in order, cycling.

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

// An invocation's result without the interrupts it paused at.
const plain = (state) => state === null || state === undefined ? state :
  Object.fromEntries(Object.entries(state).filter(([key]) => key !== INTERRUPT));

// Interrupts as the driver answers them: each with its identity and its value.
const pending = (interrupts) => (interrupts ?? []).map((item) => ({ id: item.id, value: item.value }));

const store = slowed(new InMemoryStore(), ["batch"], (operations) => operations.some((item) => "value" in item));
const directory = fs.mkdtempSync(path.join(os.tmpdir(), "agentsmith-"));

const r_0_1_0_0_1_t0 = tool(({ p0 }) => p0 + "☃", {
  name: "t0", description: "Generated deterministic tool.", schema: z.object({ p0: z.string().default("") }),
});

const r_0_1_0_0_1_t1 = tool(({  }) => 2147483647 < 0 ? failed() : 2147483647, {
  name: "t1", description: "Generated deterministic tool.", schema: z.object({  }),
});

// The channels of every graph: the workflow's fields, and the channels of its loops and maps.
const channels = () => ({
  flag: Annotation(),
  flag2: Annotation(),
  flag3: Annotation(),
  label: Annotation(),
  result: Annotation(),
  size: Annotation(),
  slot: Annotation(),
  text: Annotation(),
  text2: Annotation(),
  x: Annotation(),
  x2: Annotation(),
  x3: Annotation(),
  y: Annotation(),
  _agentsmith_repeat_r_0_1_0: Annotation(),
  _agentsmith_repeat_r_0_1_0_0_0: Annotation(),
});

async function r_0_0_0_node(state, config) {
  state = visible(state);
  if (reply("r.0.0.0")) throw new Failure("r.0.0.0");
  return { x2: state.x2 };
}

async function r_0_0_1_node(state, config) {
  state = visible(state);
  return { size: 0 };
}

async function r_0_1_0_0_0_0_node(state, config) {
  state = visible(state);
  return { slot: interrupt({ request: "r.0.1.0.0.0.0" }) };
}

async function r_0_1_0_0_1_node(state, config) {
  state = visible(state);
  const script = REPLIES["r.0.1.0.0.1"][(seen["r.0.1.0.0.1"] ?? 0) % REPLIES["r.0.1.0.0.1"].length];
  const returns = { t0: "str", t1: "int" };
  const model = new Streaming(script, returns);
  const agent = createReactAgent({ llm: model, tools: new InterceptingToolNode([r_0_1_0_0_1_t0, r_0_1_0_0_1_t1], "shift_int", returns) });
  const prompt = new HumanMessage(pyjson({ flag: state.flag, flag2: state.flag2 }));
  const answer = (await agent.invoke({ messages: [prompt] }, config)).messages.at(-1).content;
  seen["r.0.1.0.0.1"] = (seen["r.0.1.0.0.1"] ?? 0) + 1;
  return { result: typeof answer === "string" ? answer : answer.map((block) => block.text).join("") };
}

async function r_0_1_1_0_0_node(state, config) {
  state = visible(state);
  return { label: [...state.result].length };
}

async function r_0_1_1_0_1_node(state, config) {
  state = visible(state);
  return { y: interrupt({ request: "r.0.1.1.0.1" }) };
}

async function r_0_1_1_1_node(state, config) {
  state = visible(state);
  return { x2: state.x2 + 0 };
}

function compile_r_0(checkpointer) {
  const builder = new StateGraph({
    stateSchema: Annotation.Root(channels()),
    output: Annotation.Root({ label: Annotation(), result: Annotation(), size: Annotation(), slot: Annotation(), x2: Annotation(), y: Annotation() }),
  });
  builder.addNode("r_0_0_0_node", r_0_0_0_node);
  builder.addNode("r_0_0_1_node", r_0_0_1_node);
  builder.addNode("r_0_0_fork", () => ({}));
  builder.addNode("r_0_0_join", () => ({}), { defer: true });
  builder.addEdge("r_0_0_fork", "r_0_0_0_node");
  builder.addEdge("r_0_0_fork", "r_0_0_1_node");
  builder.addEdge(["r_0_0_0_node", "r_0_0_1_node"], "r_0_0_join");
  builder.addNode("r_0_1_0_0_0_0_node", r_0_1_0_0_0_0_node);
  builder.addNode("r_0_1_0_0_0_start", () => ({ _agentsmith_repeat_r_0_1_0_0_0: 0 }));
  builder.addNode("r_0_1_0_0_0_done", () => ({}), { defer: true });
  builder.addEdge("r_0_1_0_0_0_start", "r_0_1_0_0_0_0_node");
  builder.addEdge("r_0_1_0_0_0_0_node", "r_0_1_0_0_0_tick");
  builder.addNode("r_0_1_0_0_0_tick", (state) => ({ _agentsmith_repeat_r_0_1_0_0_0: state._agentsmith_repeat_r_0_1_0_0_0 + 1 }));
  builder.addConditionalEdges("r_0_1_0_0_0_tick", (state) => state._agentsmith_repeat_r_0_1_0_0_0 < 3 ? "r_0_1_0_0_0_0_node" : "r_0_1_0_0_0_done", ["r_0_1_0_0_0_0_node", "r_0_1_0_0_0_done"]);
  builder.addNode("r_0_1_0_0_1_node", r_0_1_0_0_1_node);
  builder.addNode("r_0_1_0_0_fork", () => ({}));
  builder.addNode("r_0_1_0_0_join", () => ({}), { defer: true });
  builder.addEdge("r_0_1_0_0_fork", "r_0_1_0_0_0_start");
  builder.addEdge("r_0_1_0_0_fork", "r_0_1_0_0_1_node");
  builder.addEdge(["r_0_1_0_0_0_done", "r_0_1_0_0_1_node"], "r_0_1_0_0_join");
  builder.addNode("r_0_1_0_start", () => ({ _agentsmith_repeat_r_0_1_0: 0 }));
  builder.addNode("r_0_1_0_done", () => ({}), { defer: true });
  builder.addEdge("r_0_1_0_start", "r_0_1_0_0_fork");
  builder.addEdge("r_0_1_0_0_join", "r_0_1_0_tick");
  builder.addNode("r_0_1_0_tick", (state) => ({ _agentsmith_repeat_r_0_1_0: state._agentsmith_repeat_r_0_1_0 + 1 }));
  builder.addConditionalEdges("r_0_1_0_tick", (state) => state._agentsmith_repeat_r_0_1_0 < 2 ? "r_0_1_0_0_fork" : "r_0_1_0_done", ["r_0_1_0_0_fork", "r_0_1_0_done"]);
  builder.addNode("r_0_1_1_0_0_node", r_0_1_1_0_0_node);
  builder.addNode("r_0_1_1_0_1_node", r_0_1_1_0_1_node);
  builder.addNode("r_0_1_1_0_fork", () => ({}));
  builder.addNode("r_0_1_1_0_join", () => ({}), { defer: true });
  builder.addEdge("r_0_1_1_0_fork", "r_0_1_1_0_0_node");
  builder.addEdge("r_0_1_1_0_fork", "r_0_1_1_0_1_node");
  builder.addEdge(["r_0_1_1_0_0_node", "r_0_1_1_0_1_node"], "r_0_1_1_0_join");
  builder.addNode("r_0_1_1_1_node", r_0_1_1_1_node);
  builder.addEdge("r_0_1_1_0_join", "r_0_1_1_1_node");
  builder.addEdge("r_0_1_0_done", "r_0_1_1_0_fork");
  builder.addEdge("r_0_0_join", "r_0_1_0_start");
  builder.addEdge(START, "r_0_0_fork").addEdge("r_0_1_1_1_node", END);
  const graph = builder.compile({ checkpointer, store });
  graph.stepTimeout = 3600000;
  return graph;
}

function compile_r(checkpointer) {
  const builder = new StateGraph({
    stateSchema: Annotation.Root(channels()),
    output: Annotation.Root({ flag: Annotation(), flag2: Annotation(), flag3: Annotation(), label: Annotation(), result: Annotation(), size: Annotation(), slot: Annotation(), text: Annotation(), text2: Annotation(), x: Annotation(), x2: Annotation(), x3: Annotation(), y: Annotation() }),
  });
  builder.addNode("r_node", compile_r_0(true), { retryPolicy: { maxAttempts: 2, initialInterval: 0, jitter: false, retryOn: (error) => failures(error) !== null } });
  builder.addEdge("r_node", "r_retried");
  builder.addNode("r_retried", () => ({}), { defer: true });
  builder.addEdge(START, "r_node").addEdge("r_retried", END);
  const graph = builder.compile({ checkpointer, store, interruptAfter: "*" });
  graph.stepTimeout = 3600000;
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

const config = (thread) => ({ configurable: { thread_id: thread }, recursionLimit: 400, durability: "exit" });

// One invocation: a state, with the interrupts it paused at.
async function run(payload, thread) {
  let state = null, interrupts = [];
  for await (const event of application.streamEvents(payload, { ...config(thread), outputKeys: application.outputChannels, version: "v2" })) {
    if (event.parent_ids?.length) continue;
    if (event.event === "on_chain_stream" && event.data.chunk && INTERRUPT in event.data.chunk)
      interrupts = interrupts.concat(pending(event.data.chunk[INTERRUPT]));
    if (event.event === "on_chain_end") state = plain(event.data.output);
  }
  return { state, interrupts };
}

const CALLS = [{"flag": true, "flag2": false, "flag3": false, "text": "a\n\tb</s>中文é😀{x}\u0000a\n\tb{\"a\": 1}中文\r\n\"\u0000\\{\"a\": 1}{x}\u0000\r\n中文\u0000\\a\n\tbnull\r\né☃</s>a b​\r\n☃\r\n \u0000\"☃é\\a\n\tbhello☃中文</s>\u001b[0m{x}☃ a b\"\u001b[0m中文中文​\u001b[0m{\"a\": 1}中文null☃\u0000\u001b[0m{x}helloa bé中文☃hello{x}\"\\</s>{x}a\n\tb\"☃hello\u001b[0m\\{x}a\n\tba\n\tb中文null\"null😀\u0000{\"a\": 1}\r\n</s>​☃é\"​☃\"</s>\u0000</s>null\\a bhello\r\n​</s>​a b​中文中文\r\n</s>\r\nnull{\"a\": 1}😀\r\n😀nullnullé\u0000😀a\n\tba b\\​</s></s>😀\u001b[0mhello\\😀\"中文\u0000\\", "text2": "\r\nhello\u0000😀null☃​éhello{\"a\": 1} hello 中文{x}a b☃☃\r\n\"a\n\tbhello{\"a\": 1}\u001b[0m\u001b[0m\r\n ☃☃☃ \r\n\\\"\r\n </s>null​a\n\tba\n\tb</s>\u0000hellohello \\ a b中文中文a\n\tb\r\n\\\r\n\u001b[0m😀</s>a\n\tb\r\n​​é{x}\u0000\r\n \u0000a\n\tb☃hello😀\"</s>\r\nhello\u001b[0m{\"a\": 1}中文\u0000a\n\tb中文a\n\tb☃\u0000{\"a\": 1}helloa\n\tb\"\\ 中文\r\n😀\u0000 é</s>a\n\tbnull\u0000\"😀\r\nhello☃é</s> 中文a\n\tbhello\u001b[0m☃\u001b[0mnull ​a\n\tb nulléhello\u001b[0m\"</s>\u001b[0mhello☃中文a\n\tb☃☃a\n\tb  中文☃\r\nhellonull ☃a\n\tba\n\tb☃\u001b[0m \u0000\\{\"a\": 1}\\ \u001b[0m😀\\hello中文\u001b[0mnull\\ ​\u001b[0m\"\r\n😀a\n\tbnull \u001b[0m中文\r\n\"hellohello 中文\u001b[0m😀\\\u001b[0ma\n\tbnull中文\u001b[0ma\n\tb☃{x}</s>☃</s>{\"a\": 1}\r\n</s>\\\r\n \u0000null{x}a b</s>​\"{\"a\": 1}é​☃\u0000\r\n{x}hello☃a\n\tb​​☃\\ \r\n 😀😀hello \r\n</s></s>\u001b[0m☃a b​", "x": 1, "x2": 2147483647, "x3": 2}, {"flag": true, "flag2": false, "flag3": true, "text": "{\"a\": 1}", "text2": "中文\\\u0000\u001b[0m​helloé\r\n\u0000a\n\tb\u001b[0m\u0000\u0000\u0000中文\u0000null\u0000\u0000​a\n\tbhello中文☃😀☃</s>😀a\n\tb \\​a\n\tb{x}\r\né\r\na\n\tb\u0000a\n\tb{x}😀中文☃\u0000\r\né\u001b[0m{\"a\": 1}​a b{x}hello😀{x}a b a b</s>nulla b\r\n中文helloa b😀\u0000\"\"☃</s>\u001b[0m\u0000a b\\null 😀hello 中文</s>\u001b[0ma b{x}😀é{\"a\": 1}😀\\\"</s>{\"a\": 1}</s>{x}\\a ba b{x}☃{x}\u0000\u001b[0m\u0000😀中文\\😀a\n\tb\u001b[0m\u001b[0m​a b{x}中文\"😀\u001b[0m\\☃😀\\ a\n\tb\r\nnull\u0000{\"a\": 1}\u001b[0m\u001b[0mnull​中文a ba\n\tbé\u001b[0m\r\n\u0000hello😀 ☃中文null😀​😀​\u001b[0mhello\\☃\r\n\u001b[0m\\\"\"é \"{\"a\": 1}</s>\u001b[0m{x}\"a\n\tb\u0000\r\n\u0000\r\n\r\n😀😀a\n\tba\n\tbé​\"a b中文\\{x}\r\n{x}a béa\n\tba b\u0000\\​☃😀☃☃\u001b[0m☃null</s>😀\"\u0000 a b☃hello中文nulla ba b☃helloé\\ a\n\tb{\"a\": 1}{x} \u0000hellonull​​a\n\tb\u001b[0m</s>\u001b[0ma\n\tb</s>a b\\\u001b[0m{\"a\": 1}\r\n☃\u001b[0ma b\u001b[0m{\"a\": 1}\u0000\"😀helloa\n\tb{x}\u0000é</s>énull\r\n\u0000hello\u0000é\u001b[0mhello​null\u0000\"é​ \u0000 a b\u001b[0ma\n\tbéa b😀​a\n\tbhello中文a\n\tb\\a b\u001b[0mhello\"éhello\u0000\u001b[0mnull\r\n😀\u0000 \u0000null😀​\u001b[0m☃☃\u0000null😀hello{\"a\": 1}\\a b{\"a\": 1}</s>​a bnullhello</s>hellohello​hello {x}a\n\tb\r\n</s>a b中文hello{\"a\": 1}☃\u001b[0m \r\n ééhelloa\n\tb\u001b[0ma bnull😀</s></s>hello\r\né☃\r\n\u0000\u001b[0mhello</s>a\n\tb​a b\u001b[0m\r\na\n\tb\r\néé </s>{x} \r\na\n\tbhello\"\"​\u001b[0m\u0000</s>☃\u0000{\"a\": 1}</s>😀 😀\u001b[0m😀{x}null\r\nnullnull​a\n\tb​é中文\"中文null\u001b[0m</s>\u0000 hello{x}\r\n☃éa\n\tb\u001b[0m\u0000hello{\"a\": 1}a\n\tb中文\u0000☃</s>{x}null中文☃\u0000\u001b[0m</s>a\n\tbnulla\n\tb</s>{\"a\": 1}a\n\tb a b😀</s>☃a\n\tb​ \\a\n\tb\r\n{\"a\": 1}hello😀☃\"{x}a b中文</s>\r\na\n\tb \u001b[0m{\"a\": 1}\\\u001b[0m☃😀a\n\tbhello\u0000{\"a\": 1}\"énulla\n\tb</s>{\"a\": 1}中文hello\u0000", "x": 88, "x2": -2, "x3": 0}, {"flag": false, "flag2": false, "flag3": false, "text": "{\"a\": 1}", "text2": "\u0000", "x": 3, "x2": -9007199254740991, "x3": -1}, {"flag": true, "flag2": true, "flag3": false, "text": "😀é \u0000​null中文\r\n☃​\\中文a\n\tba b\u001b[0m☃hello\u0000é\r\n{\"a\": 1}</s>a\n\tb\u0000\\{x}{\"a\": 1}a b\\\r\n\u0000​hello😀é中文{x}{\"a\": 1}\u0000</s>null\"a\n\tb\u001b[0m​helloéhello\u001b[0m\\{\"a\": 1}\\😀a\n\tb{\"a\": 1}\\\"\u0000hello</s>{x}☃\"\r\n ​ \u0000\u0000中文\r\n\u001b[0m{\"a\": 1}a\n\tbhello{x}</s>\u0000中文null☃\r\n\u001b[0mnullnulla\n\tbé\"\r\n\"a b\u0000é\"\u001b[0m</s>\u001b[0m\u0000中文é​a b中文a b​\u001b[0m{x}☃\u0000\"hello☃{x}</s>a\n\tb\u001b[0m</s>​null\r\n​😀\"nulléa\n\tb{x}é{x} a\n\tb​☃😀\r\n\r\n\\ \r\n</s>é 中文 éa\n\tb中文{x}hello\\\\\r\na\n\tb{\"a\": 1}​é{x}\r\n{\"a\": 1}\r\n\"a\n\tbnullé\r\n{x}{\"a\": 1}a\n\tb{\"a\": 1}\\中文helloa\n\tb\"a ba\n\tb​\u0000\\😀😀</s>null\"a bhello \r\na\n\tba ba b​\r\nhelloa\n\tb\"😀\u0000{\"a\": 1}{x}</s>hello \u0000é", "text2": "\r\n", "x": -11, "x2": 9007199254740991, "x3": 2147483647}, {"flag": true, "flag2": false, "flag3": false, "text": "a\n\tb</s>中文é😀{x}\u0000a\n\tb{\"a\": 1}中文\r\n\"\u0000\\{\"a\": 1}{x}\u0000\r\n中文\u0000\\a\n\tbnull\r\né☃</s>a b​\r\n☃\r\n \u0000\"☃é\\a\n\tbhello☃中文</s>\u001b[0m{x}☃ a b\"\u001b[0m中文中文​\u001b[0m{\"a\": 1}中文null☃\u0000\u001b[0m{x}helloa bé中文☃hello{x}\"\\</s>{x}a\n\tb\"☃hello\u001b[0m\\{x}a\n\tba\n\tb中文null\"null😀\u0000{\"a\": 1}\r\n</s>​☃é\"​☃\"</s>\u0000</s>null\\a bhello\r\n​</s>​a b​中文中文\r\n</s>\r\nnull{\"a\": 1}😀\r\n😀nullnullé\u0000😀a\n\tba b\\​</s></s>😀\u001b[0mhello\\😀\"中文\u0000\\", "text2": "\r\nhello\u0000😀null☃​éhello{\"a\": 1} hello 中文{x}a b☃☃\r\n\"a\n\tbhello{\"a\": 1}\u001b[0m\u001b[0m\r\n ☃☃☃ \r\n\\\"\r\n </s>null​a\n\tba\n\tb</s>\u0000hellohello \\ a b中文中文a\n\tb\r\n\\\r\n\u001b[0m😀</s>a\n\tb\r\n​​é{x}\u0000\r\n \u0000a\n\tb☃hello😀\"</s>\r\nhello\u001b[0m{\"a\": 1}中文\u0000a\n\tb中文a\n\tb☃\u0000{\"a\": 1}helloa\n\tb\"\\ 中文\r\n😀\u0000 é</s>a\n\tbnull\u0000\"😀\r\nhello☃é</s> 中文a\n\tbhello\u001b[0m☃\u001b[0mnull ​a\n\tb nulléhello\u001b[0m\"</s>\u001b[0mhello☃中文a\n\tb☃☃a\n\tb  中文☃\r\nhellonull ☃a\n\tba\n\tb☃\u001b[0m \u0000\\{\"a\": 1}\\ \u001b[0m😀\\hello中文\u001b[0mnull\\ ​\u001b[0m\"\r\n😀a\n\tbnull \u001b[0m中文\r\n\"hellohello 中文\u001b[0m😀\\\u001b[0ma\n\tbnull中文\u001b[0ma\n\tb☃{x}</s>☃</s>{\"a\": 1}\r\n</s>\\\r\n \u0000null{x}a b</s>​\"{\"a\": 1}é​☃\u0000\r\n{x}hello☃a\n\tb​​☃\\ \r\n 😀😀hello \r\n</s></s>\u001b[0m☃a b​", "x": 1, "x2": 2147483647, "x3": 2}];
const observed = { outputs: [], failure: null, heap: [] };
try {
  for (const [index, value] of CALLS.entries()) {
    const thread = String(index);
    try {
      let current = await run(value, thread);
      while (true) {
        const interrupts = pending((await application.getState(config(thread))).tasks.flatMap((task) => task.interrupts ?? []));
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
} finally {
  if (saver.db?.open) saver.db.close();
  fs.rmSync(directory, { recursive: true, force: true });
}
observed.replies = Object.fromEntries(Object.entries(seen).sort());
const EXPECTED = {"outputs": [{"flag": true, "flag2": false, "flag3": false, "text": "a\n\tb</s>中文é😀{x}\u0000a\n\tb{\"a\": 1}中文\r\n\"\u0000\\{\"a\": 1}{x}\u0000\r\n中文\u0000\\a\n\tbnull\r\né☃</s>a b​\r\n☃\r\n \u0000\"☃é\\a\n\tbhello☃中文</s>\u001b[0m{x}☃ a b\"\u001b[0m中文中文​\u001b[0m{\"a\": 1}中文null☃\u0000\u001b[0m{x}helloa bé中文☃hello{x}\"\\</s>{x}a\n\tb\"☃hello\u001b[0m\\{x}a\n\tba\n\tb中文null\"null😀\u0000{\"a\": 1}\r\n</s>​☃é\"​☃\"</s>\u0000</s>null\\a bhello\r\n​</s>​a b​中文中文\r\n</s>\r\nnull{\"a\": 1}😀\r\n😀nullnullé\u0000😀a\n\tba b\\​</s></s>😀\u001b[0mhello\\😀\"中文\u0000\\", "text2": "\r\nhello\u0000😀null☃​éhello{\"a\": 1} hello 中文{x}a b☃☃\r\n\"a\n\tbhello{\"a\": 1}\u001b[0m\u001b[0m\r\n ☃☃☃ \r\n\\\"\r\n </s>null​a\n\tba\n\tb</s>\u0000hellohello \\ a b中文中文a\n\tb\r\n\\\r\n\u001b[0m😀</s>a\n\tb\r\n​​é{x}\u0000\r\n \u0000a\n\tb☃hello😀\"</s>\r\nhello\u001b[0m{\"a\": 1}中文\u0000a\n\tb中文a\n\tb☃\u0000{\"a\": 1}helloa\n\tb\"\\ 中文\r\n😀\u0000 é</s>a\n\tbnull\u0000\"😀\r\nhello☃é</s> 中文a\n\tbhello\u001b[0m☃\u001b[0mnull ​a\n\tb nulléhello\u001b[0m\"</s>\u001b[0mhello☃中文a\n\tb☃☃a\n\tb  中文☃\r\nhellonull ☃a\n\tba\n\tb☃\u001b[0m \u0000\\{\"a\": 1}\\ \u001b[0m😀\\hello中文\u001b[0mnull\\ ​\u001b[0m\"\r\n😀a\n\tbnull \u001b[0m中文\r\n\"hellohello 中文\u001b[0m😀\\\u001b[0ma\n\tbnull中文\u001b[0ma\n\tb☃{x}</s>☃</s>{\"a\": 1}\r\n</s>\\\r\n \u0000null{x}a b</s>​\"{\"a\": 1}é​☃\u0000\r\n{x}hello☃a\n\tb​​☃\\ \r\n 😀😀hello \r\n</s></s>\u001b[0m☃a b​", "x": 1, "x2": 2147483647, "x3": 2, "size": 0, "slot": -2147483648, "result": "[2147483647]", "label": 12, "y": 31}], "failure": [1, ["r.0.0.0"]], "replies": {"r.0.0.0": 4, "r.0.1.0.0.0.0": 6, "r.0.1.0.0.1": 2, "r.0.1.1.0.1": 1}, "heap": []};
console.log("observed:", JSON.stringify(observed));
console.log("expected:", JSON.stringify(EXPECTED));
assert.equal(pyjson(observed), pyjson(EXPECTED), "the run differs from the expected one");
