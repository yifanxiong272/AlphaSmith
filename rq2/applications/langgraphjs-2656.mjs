// A test case of α-Smith on langgraphjs 1.5.3: finding.
// Observed: agentsmith.contracts.InjectedFailure: r.0.1.0.0:user
// Expected: the workflow fails by design, as the last lines state.

import { BaseChatModel } from "@langchain/core/language_models/chat_models";
import { AIMessage, HumanMessage, ToolMessage } from "@langchain/core/messages";
import { tool } from "@langchain/core/tools";
import { Annotation, END, INTERRUPT, InMemoryStore, MemorySaver, MessagesAnnotation, START, StateGraph } from "@langchain/langgraph";
import { InMemoryCache } from "@langchain/langgraph-checkpoint";
import { ToolNode, toolsCondition } from "@langchain/langgraph/prebuilt";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { z } from "zod";

const REPLIES = {"r.0.1.0.1": [{"answer": [{"call": "c0"}], "turns": [[{"args": {}, "id": "c0", "name": "t0"}]]}, {"answer": [], "turns": []}, {"answer": [{"call": "c0"}, {"call": "c1"}, {"field": "flag"}], "turns": [[{"args": {}, "id": "c0", "name": "t0"}, {"args": {}, "id": "c1", "name": "t1"}]]}]};  // What the environment answers each node, in order, cycling.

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

const SEED = "0fc059644f04d625";  // Fixes the waits of this application's schedule.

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

const tool_r_0_0_0 = tool(({ p0 }) => "a b" + p0, {
  name: "tool_r_0_0_0", description: "Generated deterministic tool.", schema: z.object({ p0: z.string() }),
});

const r_0_1_0_1_t0 = tool(({  }) => [..."é"].length, {
  name: "t0", description: "Generated deterministic tool.", schema: z.object({  }),
});

const r_0_1_0_1_t1 = tool(({  }) => -2 < 0 ? failed() : -2, {
  name: "t1", description: "Generated deterministic tool.", schema: z.object({  }),
});

// The channels of every graph: the workflow's fields, and the channels of its loops and maps.
const channels = () => ({
  flag: Annotation(),
  flag2: Annotation(),
  flag3: Annotation(),
  text: Annotation(),
  x: Annotation(),
});

async function r_0_0_0_node(state, config) {
  state = visible(state);
  await sleep(wait("r.0.0.0", state));
  return { text: await tool_r_0_0_0.invoke({ p0: "{x}​</s>\r\n\u001b[0m​{\"a\": 1}\r\nhellohello\u001b[0m\\ a\n\tb\u0000\\\u0000é</s>{\"a\": 1}</s>\u0000 \r\né\u001b[0m\u0000中文😀 \u0000😀</s>\r\n😀\\null\u0000\r\n\u001b[0m☃a b</s>中文\" \u0000hello{x}中文hello😀\\😀\\a b☃a b​a\n\tb😀a b😀\"a ba\n\tbnullhello☃{x}\u0000中文中文\r\n​\u0000\u001b[0m\\😀\u001b[0m​</s>\u001b[0m中文éa\n\tb☃a\n\tb\u0000éa b​​a b\u001b[0mnullhello\\中文hello é\"a b</s>{\"a\": 1}{\"a\": 1}\r\n\u0000\r\néa\n\tb\r\né\u0000{x}{x}\\\u0000 中文{\"a\": 1}\r\n{x}a ba b​\r\n 中文{\"a\": 1}\u001b[0mhello​中文a\n\tb\\​nulla b a\n\tb</s>{x}😀 ​ 中文​\u001b[0m​hello\r\né\\a\n\tba b\\中文null{\"a\": 1}a\n\tb\u0000null\u0000 😀\\​\u0000\\中文😀é</s>a b\r\n😀hello{x}☃\u001b[0ma b{x}hello中文\u001b[0m😀\u001b[0m{\"a\": 1}​\"hello​​{\"a\": 1}{\"a\": 1}😀\"nulla\n\tb{\"a\": 1}\u001b[0ma\n\tb</s>hello☃{x}a ba\n\tb\\\u0000hello\r\nnull{\"a\": 1}a b\r\nhellohelloa b{\"a\": 1}\r\n a\n\tba bé​é\"\u001b[0ma ba b\r\na\n\tb\u001b[0ma b☃\r\n{\"a\": 1}中文</s> é \" ☃\r\na b  \"nullhellohello</s>\"\u0000😀\u0000\u001b[0m\"😀 a\n\tba\n\tb{x}中文​\u0000☃{x} 😀{\"a\": 1}hello\\{\"a\": 1}{x}</s>\r\n​\"nulla bnull{\"a\": 1}\\helloa\n\tb{\"a\": 1}a\n\tb\\\u0000</s>a\n\tb\\\"中文a\n\tb​​中文\r\nnullnull\\中文a\n\tb</s>\r\n☃a b中文hellonull​\u0000{x}nullnull\r\n😀{x}\"\r\n{x}\\☃{x} 中文\r\n中文\u001b[0m{\"a\": 1}é\r\n{\"a\": 1}​{x}\r\n\u001b[0m  ​é\r\n​​é ​{\"a\": 1}\u0000中文​</s>\r\n☃é😀中文​\u001b[0m\u001b[0ma b{\"a\": 1}​</s>null\u0000{\"a\": 1}中文\u0000hello​\u001b[0m\u0000中文hello\"\r\n\r\n​​</s> hello{x}\\\\hello{\"a\": 1}\\éé​a\n\tb{x}\\null​\"☃中文☃\u001b[0mé</s></s>a b​\"ééa\n\tb😀​hello</s>null \u001b[0m {x}\u001b[0ma\n\tb\"" }, config) };
}

async function r_0_0_1_node(state, config) {
  state = visible(state);
  await sleep(wait("r.0.0.1", state));
  if (state.flag) throw new Failure("r.0.0.1");
  return { x: state.x };
}

async function r_0_1_0_0_node(state, config) {
  state = visible(state);
  await sleep(wait("r.0.1.0.0", state));
  if (state.flag3) throw new Failure("r.0.1.0.0");
  return { x: state.x };
}

async function r_0_1_0_1_node(state, config) {
  state = visible(state);
  await sleep(wait("r.0.1.0.1", state));
  const script = REPLIES["r.0.1.0.1"][(seen["r.0.1.0.1"] ?? 0) % REPLIES["r.0.1.0.1"].length];
  const returns = { t0: "int", t1: "int" };
  const model = new Scripted(script, returns);
  const agent = agentGraph(model, new InterceptingToolNode([r_0_1_0_1_t0, r_0_1_0_1_t1], "none", returns));
  const prompt = new HumanMessage(pyjson({ flag: state.flag, text: state.text }));
  const answer = (await agent.invoke({ messages: [prompt] }, config)).messages.at(-1).content;
  seen["r.0.1.0.1"] = (seen["r.0.1.0.1"] ?? 0) + 1;
  return { text: typeof answer === "string" ? answer : answer.map((block) => block.text).join("") };
}

function compile_r_0_1_0(checkpointer) {
  const builder = new StateGraph({
    stateSchema: Annotation.Root(channels()),
    output: Annotation.Root({ text: Annotation(), x: Annotation() }),
  });
  builder.addNode("r_0_1_0_0_node", r_0_1_0_0_node, { cachePolicy: true, timeout: { runTimeout: 3600000 } });
  builder.addNode("r_0_1_0_1_node", r_0_1_0_1_node, { timeout: { runTimeout: 3600000 } });
  builder.addEdge("r_0_1_0_0_node", "r_0_1_0_1_node");
  builder.addEdge(START, "r_0_1_0_0_node").addEdge("r_0_1_0_1_node", END);
  const graph = builder.compile({ checkpointer, store, cache });
  graph.stepTimeout = 3600000;
  return graph;
}

function compile_r_0(checkpointer) {
  const builder = new StateGraph({
    stateSchema: Annotation.Root(channels()),
    output: Annotation.Root({ text: Annotation(), x: Annotation() }),
  });
  builder.addNode("r_0_0_0_node", r_0_0_0_node, { cachePolicy: true, timeout: { runTimeout: 3600000 } });
  builder.addNode("r_0_0_1_node", r_0_0_1_node, { cachePolicy: true, timeout: { runTimeout: 3600000 } });
  builder.addNode("r_0_0_fork", () => ({}));
  builder.addNode("r_0_0_join", () => ({}), { defer: true });
  builder.addEdge("r_0_0_fork", "r_0_0_0_node");
  builder.addEdge("r_0_0_fork", "r_0_0_1_node");
  builder.addEdge(["r_0_0_0_node", "r_0_0_1_node"], "r_0_0_join");
  builder.addNode("r_0_1_node", compile_r_0_1_0(), { timeout: { runTimeout: 3600000 }, retryPolicy: { maxAttempts: 2, initialInterval: 0, jitter: false, retryOn: (error) => failures(error) !== null } });
  builder.addEdge("r_0_1_node", "r_0_1_retried");
  builder.addNode("r_0_1_retried", () => ({}), { defer: true });
  builder.addEdge("r_0_0_join", "r_0_1_node");
  builder.addEdge(START, "r_0_0_fork").addEdge("r_0_1_retried", END);
  const graph = builder.compile({ checkpointer, store, cache });
  graph.stepTimeout = 3600000;
  return graph;
}

function compile_r(checkpointer) {
  const builder = new StateGraph({
    stateSchema: Annotation.Root(channels()),
    output: Annotation.Root({ flag: Annotation(), flag2: Annotation(), flag3: Annotation(), text: Annotation(), x: Annotation() }),
  });
  builder.addNode("r_node", compile_r_0(), { timeout: { runTimeout: 3600000 } });
  builder.addEdge("r_node", "r_return");
  builder.addNode("r_return", () => ({}), { defer: true });
  builder.addEdge(START, "r_node").addEdge("r_return", END);
  const graph = builder.compile({ checkpointer, store, cache });
  graph.stepTimeout = 3600000;
  return graph;
}

let saver = slowed(new MemorySaver(), ["put", "putWrites"]);
let application = compile_r(saver);

const config = (thread) => ({ configurable: { thread_id: thread }, recursionLimit: 160, durability: "async", maxConcurrency: 1 });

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

const RESUMES = 2;  // How often a failed call is resumed.
const RESUMABLE = ["r.0.0.1"];  // The failures that a call is resumed from.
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
  }
}

const CALLS = [{"flag": true, "flag2": false, "flag3": false, "text": "\u001b[0m", "x": -9007199254740991}, {"flag": false, "flag2": true, "flag3": true, "text": "\\", "x": 82}, {"flag": false, "flag2": true, "flag3": true, "text": "\\", "x": 82}, {"flag": false, "flag2": true, "flag3": true, "text": "\\", "x": 82}];
const observed = { outputs: [], failure: null, heap: [] };
for (const [index, value] of CALLS.entries()) {
  const thread = String(index);
  resumed = 0;
  try {
    let current = await attempt(value, thread);
    observed.outputs.push(current.state);
  } catch (error) {  // The workflow fails by design; no later call is made.
    if (!ended(error)) throw error;
    observed.failure = [index, ended(error).sort()];
    break;
  }
}
observed.replies = Object.fromEntries(Object.entries(seen).sort());
const EXPECTED = {"outputs": [], "failure": [0, ["r.0.0.1"]], "replies": {}, "heap": []};
console.log("observed:", JSON.stringify(observed));
console.log("expected:", JSON.stringify(EXPECTED));
assert.equal(pyjson(observed), pyjson(EXPECTED), "the run differs from the expected one");
