// A test case of α-Smith on langgraphjs 1.5.3: finding.
// Observed: agentsmith.contracts.SchemaViolation: step runs of ['r.0.0.0.0.0.0'] reported complete more than once

import { BaseChatModel } from "@langchain/core/language_models/chat_models";
import { AIMessage, HumanMessage, ToolMessage } from "@langchain/core/messages";
import { tool } from "@langchain/core/tools";
import { Annotation, Command, END, INTERRUPT, InMemoryStore, MessagesAnnotation, START, StateGraph, interrupt } from "@langchain/langgraph";
import { InMemoryCache } from "@langchain/langgraph-checkpoint";
import { SqliteSaver } from "@langchain/langgraph-checkpoint-sqlite";
import { ToolNode, toolsCondition } from "@langchain/langgraph/prebuilt";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { z } from "zod";

const REPLIES = {"r.0.0.0.0.0.1": [0, 12, 9007199254740991], "r.0.0.0.1": [{"answer": [{"field": "x"}, {"field": "flag"}], "turns": []}]};  // What the environment answers each node, in order, cycling.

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

// A value as Python writes it as text.
const pystr = (value) => typeof value === "boolean" ? (value ? "True" : "False") : String(value);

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

const STREAM_MODES = ["values", "updates", "messages", "custom", "debug", "tasks", "checkpoints"];

const store = slowed(new InMemoryStore(), ["batch"], (operations) => operations.some((item) => "value" in item));
const cache = new InMemoryCache();
const directory = fs.mkdtempSync(path.join(os.tmpdir(), "agentsmith-"));

const r_0_0_0_1_t0 = tool(({ p0 }) => [...p0].length, {
  name: "t0", description: "Generated deterministic tool.", schema: z.object({ p0: z.string() }),
});

const r_0_0_0_1_t1 = tool(({  }) => [..."é"].length, {
  name: "t1", description: "Generated deterministic tool.", schema: z.object({  }),
});

// The channels of every graph: the workflow's fields, and the channels of its loops and maps.
const channels = () => ({
  flag: Annotation(),
  label: Annotation(),
  result: Annotation(),
  text2: Annotation(),
  x: Annotation(),
  x2: Annotation(),
});

async function r_0_0_0_0_0_0_1_node(state, config) {
  state = visible(state);
  await config.store.put(["shared"], "b", { value: state.x });
  return {};
}

async function r_0_0_0_0_0_0_0_node(state, config) {
  state = visible(state);
  if (state.flag) throw new Failure("r.0.0.0.0.0.0.0");
  return { x: state.x };
}

async function r_0_0_0_0_0_1_node(state, config) {
  state = visible(state);
  return { result: interrupt({ request: "r.0.0.0.0.0.1" }) };
}

async function r_0_0_0_1_node(state, config) {
  state = visible(state);
  const script = REPLIES["r.0.0.0.1"][(seen["r.0.0.0.1"] ?? 0) % REPLIES["r.0.0.0.1"].length];
  const returns = { t0: "int", t1: "int" };
  const model = new Scripted(script, returns);
  const agent = agentGraph(model, new InterceptingToolNode([r_0_0_0_1_t0, r_0_0_0_1_t1], "zero", returns));
  const prompt = new HumanMessage(pyjson({ flag: state.flag, x: state.x }));
  const answer = (await agent.invoke({ messages: [prompt] }, config)).messages.at(-1).content;
  seen["r.0.0.0.1"] = (seen["r.0.0.0.1"] ?? 0) + 1;
  return { label: typeof answer === "string" ? answer : answer.map((block) => block.text).join("") };
}

async function r_1_0_0_0_node(state, config) {
  state = visible(state);
  return { text2: pystr(state.x2) };
}

async function r_1_0_0_1_0_node(state, config) {
  state = visible(state);
  await config.store.put(["other"], "b", { value: state.x2 });
  return {};
}

function compile_r_0_0_0_0_0(checkpointer) {
  const builder = new StateGraph({
    stateSchema: Annotation.Root(channels()),
    output: Annotation.Root({ result: Annotation(), x: Annotation() }),
  });
  builder.addNode("r_0_0_0_0_0_0_node", r_0_0_0_0_0_0_0_node, {
    retryPolicy: { maxAttempts: 1 },
    ends: ["r_0_0_0_0_0_0_recover"],
    errorHandler: async (state, error, config) => {
      handled(error.error);
      return new Command({ update: await r_0_0_0_0_0_0_1_node(state, config), goto: "r_0_0_0_0_0_0_recover" });
    },
  });
  builder.addEdge("r_0_0_0_0_0_0_node", "r_0_0_0_0_0_0_recover");
  builder.addNode("r_0_0_0_0_0_0_recover", () => ({}));
  builder.addNode("r_0_0_0_0_0_1_node", r_0_0_0_0_0_1_node);
  builder.addNode("r_0_0_0_0_0_fork", () => ({}));
  builder.addNode("r_0_0_0_0_0_join", () => ({}));
  builder.addEdge("r_0_0_0_0_0_fork", "r_0_0_0_0_0_0_node");
  builder.addEdge("r_0_0_0_0_0_fork", "r_0_0_0_0_0_1_node");
  builder.addEdge(["r_0_0_0_0_0_0_recover", "r_0_0_0_0_0_1_node"], "r_0_0_0_0_0_join");
  builder.addEdge(START, "r_0_0_0_0_0_fork").addEdge("r_0_0_0_0_0_join", END);
  const graph = builder.compile({ checkpointer, store, cache });
  graph.stepTimeout = 3600000;
  return graph;
}

function compile_r_0_0_0(checkpointer) {
  const builder = new StateGraph({
    stateSchema: Annotation.Root(channels()),
    output: Annotation.Root({ label: Annotation(), result: Annotation(), x: Annotation() }),
  });
  builder.addNode("r_0_0_0_0_node", compile_r_0_0_0_0_0(true), { retryPolicy: { maxAttempts: 1, initialInterval: 0, jitter: false, retryOn: (error) => failures(error) !== null } });
  builder.addEdge("r_0_0_0_0_node", "r_0_0_0_0_retried");
  builder.addNode("r_0_0_0_0_retried", () => ({}));
  builder.addNode("r_0_0_0_1_node", r_0_0_0_1_node);
  builder.addNode("r_0_0_0_fork", () => ({}));
  builder.addNode("r_0_0_0_join", () => ({}));
  builder.addEdge("r_0_0_0_fork", "r_0_0_0_0_node");
  builder.addEdge("r_0_0_0_fork", "r_0_0_0_1_node");
  builder.addEdge(["r_0_0_0_0_retried", "r_0_0_0_1_node"], "r_0_0_0_join");
  builder.addEdge(START, "r_0_0_0_fork").addEdge("r_0_0_0_join", END);
  const graph = builder.compile({ checkpointer, store, cache });
  graph.stepTimeout = 3600000;
  return graph;
}

function compile_r_0_0(checkpointer) {
  const builder = new StateGraph({
    stateSchema: Annotation.Root(channels()),
    output: Annotation.Root({ label: Annotation(), result: Annotation(), x: Annotation() }),
  });
  builder.addNode("r_0_0_node", compile_r_0_0_0(true));
  builder.addEdge("r_0_0_node", "r_0_0_return");
  builder.addNode("r_0_0_return", () => ({}));
  builder.addEdge(START, "r_0_0_node").addEdge("r_0_0_return", END);
  const graph = builder.compile({ checkpointer, store, cache });
  graph.stepTimeout = 3600000;
  return graph;
}

function compile_r_1_0_0_1_0(checkpointer) {
  const builder = new StateGraph({
    stateSchema: Annotation.Root(channels()),
    output: Annotation.Root({  }),
  });
  builder.addNode("r_1_0_0_1_0_node", r_1_0_0_1_0_node);
  builder.addEdge(START, "r_1_0_0_1_0_node").addEdge("r_1_0_0_1_0_node", END);
  const graph = builder.compile({ checkpointer, store, cache });
  graph.stepTimeout = 3600000;
  return graph;
}

function compile_r_1_0_0(checkpointer) {
  const builder = new StateGraph({
    stateSchema: Annotation.Root(channels()),
    output: Annotation.Root({ text2: Annotation() }),
  });
  builder.addNode("r_1_0_0_0_node", r_1_0_0_0_node, { cachePolicy: true });
  builder.addNode("r_1_0_0_1_node", compile_r_1_0_0_1_0(true));
  builder.addEdge("r_1_0_0_1_node", "r_1_0_0_1_return");
  builder.addNode("r_1_0_0_1_return", () => ({}));
  builder.addNode("r_1_0_0_fork", () => ({}));
  builder.addNode("r_1_0_0_join", () => ({}));
  builder.addEdge("r_1_0_0_fork", "r_1_0_0_0_node");
  builder.addEdge("r_1_0_0_fork", "r_1_0_0_1_node");
  builder.addEdge(["r_1_0_0_0_node", "r_1_0_0_1_return"], "r_1_0_0_join");
  builder.addEdge(START, "r_1_0_0_fork").addEdge("r_1_0_0_join", END);
  const graph = builder.compile({ checkpointer, store, cache });
  graph.stepTimeout = 3600000;
  return graph;
}

function compile_r_1_0(checkpointer) {
  const builder = new StateGraph({
    stateSchema: Annotation.Root(channels()),
    output: Annotation.Root({ text2: Annotation() }),
  });
  builder.addNode("r_1_0_node", compile_r_1_0_0(true), { retryPolicy: { maxAttempts: 2, initialInterval: 0, jitter: false, retryOn: (error) => failures(error) !== null } });
  builder.addEdge("r_1_0_node", "r_1_0_retried");
  builder.addNode("r_1_0_retried", () => ({}));
  builder.addEdge(START, "r_1_0_node").addEdge("r_1_0_retried", END);
  const graph = builder.compile({ checkpointer, store, cache });
  graph.stepTimeout = 3600000;
  return graph;
}

function compile_r(checkpointer) {
  const builder = new StateGraph({
    stateSchema: Annotation.Root(channels()),
    output: Annotation.Root({ flag: Annotation(), label: Annotation(), result: Annotation(), text2: Annotation(), x: Annotation(), x2: Annotation() }),
  });
  builder.addNode("r_0_node", compile_r_0_0(true));
  builder.addEdge("r_0_node", "r_0_return");
  builder.addNode("r_0_return", () => ({}));
  builder.addNode("r_1_node", compile_r_1_0(true));
  builder.addEdge("r_1_node", "r_1_return");
  builder.addNode("r_1_return", () => ({}));
  builder.addNode("r_fork", () => ({}));
  builder.addNode("r_join", () => ({}));
  builder.addEdge("r_fork", "r_0_node");
  builder.addEdge("r_fork", "r_1_node");
  builder.addEdge(["r_0_return", "r_1_return"], "r_join");
  builder.addEdge(START, "r_fork").addEdge("r_join", END);
  const graph = builder.compile({ checkpointer, store, cache, interruptBefore: "*" });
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

const config = (thread) => ({ configurable: { thread_id: thread }, recursionLimit: 288, durability: "sync", maxConcurrency: 4 });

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

const CALLS = [{"flag": true, "x": -9007199254740991, "x2": 1}, {"flag": true, "x": 0, "x2": -62}, {"flag": true, "x": -9007199254740991, "x2": 1}, {"flag": true, "x": -9007199254740991, "x2": 1}, {"flag": true, "x": -9007199254740991, "x2": 1}];
const ADDRESSES = [["other", "b"], ["shared", "b"]];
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
  for (const address of ADDRESSES) {
    const item = await store.get(address.slice(0, -1), address.at(-1));
    if (item) observed.heap.push([address, item.value.value]);
  }
} finally {
  if (saver.db?.open) saver.db.close();
  fs.rmSync(directory, { recursive: true, force: true });
}
observed.replies = Object.fromEntries(Object.entries(seen).sort());
const EXPECTED = {"outputs": [{"flag": true, "x": -9007199254740991, "x2": 1, "result": 0, "label": "[-9007199254740991, true]", "text2": "1"}, {"flag": true, "x": 0, "x2": -62, "result": 12, "label": "[0, true]", "text2": "-62"}, {"flag": true, "x": -9007199254740991, "x2": 1, "result": 9007199254740991, "label": "[-9007199254740991, true]", "text2": "1"}, {"flag": true, "x": -9007199254740991, "x2": 1, "result": 0, "label": "[-9007199254740991, true]", "text2": "1"}, {"flag": true, "x": -9007199254740991, "x2": 1, "result": 12, "label": "[-9007199254740991, true]", "text2": "1"}], "failure": null, "replies": {"r.0.0.0.0.0.1": 5, "r.0.0.0.1": 5}, "heap": [[["other", "b"], 1], [["shared", "b"], -9007199254740991]]};
console.log("observed:", JSON.stringify(observed));
console.log("expected:", JSON.stringify(EXPECTED));
assert.equal(pyjson(observed), pyjson(EXPECTED), "the run differs from the expected one");
