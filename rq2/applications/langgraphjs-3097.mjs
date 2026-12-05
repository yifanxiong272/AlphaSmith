// A test case of α-Smith on langgraphjs 1.5.3: crash.
// Observed: agentsmith.backends.langgraphjs.bridge.JsError.Exit: Exit: Node exited with status 1
// Expected: the workflow fails by design, as the last lines state.

import { BaseChatModel } from "@langchain/core/language_models/chat_models";
import { AIMessage, HumanMessage, ToolMessage } from "@langchain/core/messages";
import { tool } from "@langchain/core/tools";
import { Annotation, END, INTERRUPT, InMemoryStore, MessagesAnnotation, START, StateGraph } from "@langchain/langgraph";
import { InMemoryCache } from "@langchain/langgraph-checkpoint";
import { SqliteSaver } from "@langchain/langgraph-checkpoint-sqlite";
import { ToolNode, toolsCondition } from "@langchain/langgraph/prebuilt";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { z } from "zod";

const REPLIES = {"r.0.0.0": [{"answer": [{"call": "c0"}, {"field": "flag3"}], "turns": [[{"args": {}, "id": "c0", "name": "t1"}]]}, {"answer": [{"call": "c1"}, {"field": "flag3"}, {"call": "c0"}, {"call": "c2"}], "turns": [[{"args": {}, "id": "c0", "name": "t0"}], [{"args": {}, "id": "c1", "name": "t1"}, {"args": {}, "id": "c2", "name": "t1"}]]}, {"answer": [], "turns": []}], "r.0.1.1": [true]};  // What the environment answers each node, in order, cycling.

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

const SEED = "b9f1a209798306a1";  // Fixes the waits of this application's schedule.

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

const store = slowed(new InMemoryStore(), ["batch"], (operations) => operations.some((item) => "value" in item));
const cache = new InMemoryCache();
const directory = fs.mkdtempSync(path.join(os.tmpdir(), "agentsmith-"));

const r_0_0_0_t0 = tool(({  }) => String(-100), {
  name: "t0", description: "Generated deterministic tool.", schema: z.object({  }),
});

const r_0_0_0_t1 = tool(({  }) => 2147483647 < -1, {
  name: "t1", description: "Generated deterministic tool.", schema: z.object({  }),
});

// The channels of every graph: the workflow's fields, and the channels of its loops and maps.
const channels = () => ({
  flag: Annotation(),
  flag2: Annotation(),
  flag3: Annotation(),
  x: Annotation(),
  x3: Annotation(),
});

async function r_0_0_0_node(state, config) {
  state = visible(state);
  await sleep(wait("r.0.0.0", state));
  const script = REPLIES["r.0.0.0"][(seen["r.0.0.0"] ?? 0) % REPLIES["r.0.0.0"].length];
  const returns = { t0: "str", t1: "bool" };
  const model = new Scripted(script, returns);
  const agent = agentGraph(model, new InterceptingToolNode([r_0_0_0_t0, r_0_0_0_t1], "zero", returns));
  const prompt = new HumanMessage(pyjson({ flag3: state.flag3 }));
  const answer = (await agent.invoke({ messages: [prompt] }, config)).messages.at(-1).content;
  seen["r.0.0.0"] = (seen["r.0.0.0"] ?? 0) + 1;
  return { x3: typeof answer === "string" ? answer : answer.map((block) => block.text).join("") };
}

async function r_0_0_1_node(state, config) {
  state = visible(state);
  await sleep(wait("r.0.0.1", state));
  return { x: state.x + 0 };
}

async function r_0_1_0_0_node(state, config) {
  state = visible(state);
  await sleep(wait("r.0.1.0.0", state));
  return { x: state.x + 0 };
}

async function r_0_1_0_1_node(state, config) {
  state = visible(state);
  await sleep(wait("r.0.1.0.1", state));
  return { x: state.x + -3 };
}

async function r_0_1_1_node(state, config) {
  state = visible(state);
  await sleep(wait("r.0.1.1", state));
  if (reply("r.0.1.1")) throw new Failure("r.0.1.1");
  return { x: state.x };
}

function compile_r_0(checkpointer) {
  const builder = new StateGraph({
    stateSchema: Annotation.Root(channels()),
    output: Annotation.Root({ x: Annotation(), x3: Annotation() }),
  });
  builder.addNode("r_0_0_0_node", r_0_0_0_node);
  builder.addNode("r_0_0_1_node", r_0_0_1_node, { cachePolicy: { keyFunc: ([input]) => JSON.stringify(["x"].map((key) => input?.[key] ?? null)) } });
  builder.addEdge("r_0_0_0_node", "r_0_0_1_node");
  builder.addNode("r_0_1_0_0_node", r_0_1_0_0_node, { cachePolicy: { keyFunc: ([input]) => JSON.stringify(["x"].map((key) => input?.[key] ?? null)) } });
  builder.addNode("r_0_1_0_1_node", r_0_1_0_1_node, { cachePolicy: { keyFunc: ([input]) => JSON.stringify(["x"].map((key) => input?.[key] ?? null)) } });
  builder.addEdge("r_0_1_0_0_node", "r_0_1_0_1_node");
  builder.addNode("r_0_1_1_node", r_0_1_1_node);
  builder.addEdge("r_0_1_0_1_node", "r_0_1_1_node");
  builder.addEdge("r_0_0_1_node", "r_0_1_0_0_node");
  builder.addEdge(START, "r_0_0_0_node").addEdge("r_0_1_1_node", END);
  const graph = builder.compile({ checkpointer, store, cache });
  return graph;
}

function compile_r(checkpointer) {
  const builder = new StateGraph({
    stateSchema: Annotation.Root(channels()),
    output: Annotation.Root({ flag: Annotation(), flag2: Annotation(), flag3: Annotation(), x: Annotation(), x3: Annotation() }),
  });
  builder.addNode("r_node", compile_r_0(false), { retryPolicy: { maxAttempts: 3, initialInterval: 0, jitter: false, retryOn: (error) => failures(error) !== null } });
  builder.addEdge("r_node", "r_retried");
  builder.addNode("r_retried", () => ({}), { defer: true });
  builder.addEdge(START, "r_node").addEdge("r_retried", END);
  const graph = builder.compile({ checkpointer, store, cache });
  return graph;
}

let saver = slowed(SqliteSaver.fromConnString(path.join(directory, "checkpoints.sqlite")), ["put", "putWrites"]);
let application = compile_r(saver);

const config = (thread) => ({ configurable: { thread_id: thread }, recursionLimit: 176, durability: "sync", maxConcurrency: 1 });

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

const CALLS = [{"flag": false, "flag2": false, "flag3": false, "x": -2147483648}, {"flag": false, "flag2": false, "flag3": false, "x": -2147483648}, {"flag": false, "flag2": false, "flag3": false, "x": 9007199254740991}, {"flag": false, "flag2": false, "flag3": false, "x": -2147483648}, {"flag": false, "flag2": false, "flag3": false, "x": 9007199254740991}];
const observed = { outputs: [], failure: null, heap: [] };
try {
  for (const [index, value] of CALLS.entries()) {
    const thread = String(index);
    try {
      let current = await run(value, thread);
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
const EXPECTED = {"outputs": [], "failure": [0, ["r.0.1.1"]], "replies": {"r.0.0.0": 3, "r.0.1.1": 3}, "heap": []};
console.log("observed:", JSON.stringify(observed));
console.log("expected:", JSON.stringify(EXPECTED));
assert.equal(pyjson(observed), pyjson(EXPECTED), "the run differs from the expected one");
