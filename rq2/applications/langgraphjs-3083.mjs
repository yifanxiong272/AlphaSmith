// A test case of α-Smith on langgraphjs 1.5.3: finding.
// Observed: agentsmith.contracts.SchemaViolation: step runs of ['r.0.0.0.0.0'] reported complete more than once

import { BaseChatModel } from "@langchain/core/language_models/chat_models";
import { AIMessage, AIMessageChunk, HumanMessage, ToolMessage } from "@langchain/core/messages";
import { ChatGenerationChunk } from "@langchain/core/outputs";
import { tool } from "@langchain/core/tools";
import { Annotation, DeltaChannel, END, INTERRUPT, InMemoryStore, MessagesAnnotation, START, Send, StateGraph } from "@langchain/langgraph";
import { InMemoryCache } from "@langchain/langgraph-checkpoint";
import { SqliteSaver } from "@langchain/langgraph-checkpoint-sqlite";
import { ToolNode, toolsCondition } from "@langchain/langgraph/prebuilt";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { z } from "zod";

const REPLIES = {"r.0.0.0.0.0": [true, false], "r.0.0.0.0.1": [false], "r.0.0.0.1": [{"answer": [{"call": "c2"}, {"call": "c0"}, {"call": "c1"}], "turns": [[{"args": {}, "id": "c0", "name": "t0"}, {"args": {}, "id": "c1", "name": "t0"}, {"args": {}, "id": "c2", "name": "t0"}]]}], "r.0.0.1.0": [{"answer": [{"field": "x"}, {"field": "flag"}], "turns": []}, {"answer": [{"field": "flag"}, {"field": "x"}, {"call": "c1"}, {"call": "c0"}], "turns": [[{"args": {}, "id": "c0", "name": "t1"}, {"args": {}, "id": "c1", "name": "t1"}]]}]};  // What the environment answers each node, in order, cycling.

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

const SEED = "5a473eeaa4a29c01";  // Fixes the waits of this application's schedule.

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

const STREAM_MODES = ["values", "updates", "messages", "custom", "debug", "tasks", "checkpoints"];

const store = new InMemoryStore();
const cache = new InMemoryCache();
const directory = fs.mkdtempSync(path.join(os.tmpdir(), "agentsmith-"));

const r_0_0_0_1_t0 = tool(({  }) => true === false, {
  name: "t0", description: "Generated deterministic tool.", schema: z.object({  }),
});

const r_0_0_0_1_t1 = tool(({  }) => true === true, {
  name: "t1", description: "Generated deterministic tool.", schema: z.object({  }),
});

const r_0_0_1_0_t0 = tool(({ p0 }) => "{x}" === p0, {
  name: "t0", description: "Generated deterministic tool.", schema: z.object({ p0: z.string().default("😀") }),
});

const r_0_0_1_0_t1 = tool(({  }) => String(-22), {
  name: "t1", description: "Generated deterministic tool.", schema: z.object({  }),
});

const tool_r_1_0_0_0_0_0_0_0 = tool(({  }) => 2147483647 + 9007199254740991, {
  name: "tool_r_1_0_0_0_0_0_0_0", description: "Generated deterministic tool.", schema: z.object({  }),
});

const tool_r_1_0_0_0_0_1_0 = tool(({ p0 }) => p0 === false, {
  name: "tool_r_1_0_0_0_0_1_0", description: "Generated deterministic tool.", schema: z.object({ p0: z.boolean() }),
});

// The channels of every graph: the workflow's fields, and the channels of its loops and maps.
const channels = () => ({
  flag: Annotation(),
  label: Annotation(),
  text2: Annotation(),
  x: Annotation(),
  x2: Annotation(),
  y: Annotation(),
  _agentsmith_repeat_r_0: Annotation(),
  _agentsmith_repeat_r_0_0_1: Annotation(),
  _agentsmith_repeat_r_1: Annotation(),
  _agentsmith_repeat_r_1_0: Annotation(),
  _agentsmith_repeat_r_1_0_0_0: Annotation(),
  _agentsmith_repeat_r_1_0_0_0_0_0_0: Annotation(),
  _agentsmith_repeat_r_1_0_0_0_0_1: Annotation(),
  _agentsmith_repeat_r_1_0_0_1: Annotation(),
  i: Annotation(),
  _agentsmith_map_r_1_0_0_0_0_0: () => new DeltaChannel((collected, reports) => reports.reduce(collect, collected)),
});

async function r_0_0_0_0_0_node(state, config) {
  state = visible(state);
  await sleep(wait("r.0.0.0.0.0", state));
  if (reply("r.0.0.0.0.0")) throw new Failure("r.0.0.0.0.0");
  return { x2: state.x2 };
}

async function r_0_0_0_0_1_node(state, config) {
  state = visible(state);
  await sleep(wait("r.0.0.0.0.1", state));
  if (reply("r.0.0.0.0.1")) throw new Failure("r.0.0.0.0.1");
  return { x: state.x };
}

async function r_0_0_0_1_node(state, config) {
  state = visible(state);
  await sleep(wait("r.0.0.0.1", state));
  const script = REPLIES["r.0.0.0.1"][(seen["r.0.0.0.1"] ?? 0) % REPLIES["r.0.0.0.1"].length];
  const returns = { t0: "bool", t1: "bool" };
  const model = new Streaming(script, returns);
  const agent = agentGraph(model, new InterceptingToolNode([r_0_0_0_1_t0, r_0_0_0_1_t1], "zero", returns));
  const prompt = new HumanMessage(pyjson({ flag: state.flag }));
  const answer = (await agent.invoke({ messages: [prompt] }, config)).messages.at(-1).content;
  seen["r.0.0.0.1"] = (seen["r.0.0.0.1"] ?? 0) + 1;
  return { text2: typeof answer === "string" ? answer : answer.map((block) => block.text).join("") };
}

async function r_0_0_1_0_node(state, config) {
  state = visible(state);
  await sleep(wait("r.0.0.1.0", state));
  const script = REPLIES["r.0.0.1.0"][(seen["r.0.0.1.0"] ?? 0) % REPLIES["r.0.0.1.0"].length];
  const returns = { t0: "bool", t1: "str" };
  const model = new Streaming(script, returns);
  const agent = agentGraph(model, new InterceptingToolNode([r_0_0_1_0_t0, r_0_0_1_0_t1], "none", returns));
  const prompt = new HumanMessage(pyjson({ flag: state.flag, x: state.x }));
  const answer = (await agent.invoke({ messages: [prompt] }, config)).messages.at(-1).content;
  seen["r.0.0.1.0"] = (seen["r.0.0.1.0"] ?? 0) + 1;
  return { label: typeof answer === "string" ? answer : answer.map((block) => block.text).join("") };
}

async function r_1_0_0_0_0_0_0_0_node(state, config) {
  state = visible(state);
  await sleep(wait("r.1.0.0.0.0.0.0.0", state));
  return { x2: await tool_r_1_0_0_0_0_0_0_0.invoke({  }, config) };
}

async function r_1_0_0_0_0_1_0_node(state, config) {
  state = visible(state);
  await sleep(wait("r.1.0.0.0.0.1.0", state));
  return { flag: await tool_r_1_0_0_0_0_1_0.invoke({ p0: true }, config) };
}

async function r_1_0_0_1_0_node(state, config) {
  state = visible(state);
  await sleep(wait("r.1.0.0.1.0", state));
  return { y: [...state.label].length };
}

function compile_r_1_0_0_0_0_0_0(checkpointer) {
  const builder = new StateGraph({
    stateSchema: Annotation.Root(channels()),
    output: Annotation.Root({ x2: Annotation() }),
  });
  builder.addNode("r_1_0_0_0_0_0_0_0_node", r_1_0_0_0_0_0_0_0_node, { cachePolicy: true, timeout: { idleTimeout: 3600000 } });
  builder.addNode("r_1_0_0_0_0_0_0_start", () => ({ _agentsmith_repeat_r_1_0_0_0_0_0_0: 0 }));
  builder.addNode("r_1_0_0_0_0_0_0_done", () => ({}));
  builder.addEdge("r_1_0_0_0_0_0_0_start", "r_1_0_0_0_0_0_0_0_node");
  builder.addEdge("r_1_0_0_0_0_0_0_0_node", "r_1_0_0_0_0_0_0_tick");
  builder.addNode("r_1_0_0_0_0_0_0_tick", (state) => ({ _agentsmith_repeat_r_1_0_0_0_0_0_0: state._agentsmith_repeat_r_1_0_0_0_0_0_0 + 1 }));
  builder.addConditionalEdges("r_1_0_0_0_0_0_0_tick", (state) => state._agentsmith_repeat_r_1_0_0_0_0_0_0 < 2 ? "r_1_0_0_0_0_0_0_0_node" : "r_1_0_0_0_0_0_0_done", ["r_1_0_0_0_0_0_0_0_node", "r_1_0_0_0_0_0_0_done"]);
  builder.addEdge(START, "r_1_0_0_0_0_0_0_start").addEdge("r_1_0_0_0_0_0_0_done", END);
  const graph = builder.compile({ checkpointer, store, cache });
  return graph;
}

function compile_r(checkpointer) {
  const builder = new StateGraph({
    stateSchema: Annotation.Root(channels()),
    output: Annotation.Root({ flag: Annotation(), label: Annotation(), text2: Annotation(), x: Annotation(), x2: Annotation(), y: Annotation() }),
  });
  builder.addNode("r_0_0_0_0_0_node", r_0_0_0_0_0_node, { timeout: { idleTimeout: 3600000 } });
  builder.addNode("r_0_0_0_0_1_node", r_0_0_0_0_1_node, { timeout: { idleTimeout: 3600000 } });
  builder.addNode("r_0_0_0_0_join", () => ({}));
  builder.addNode("r_0_0_0_0_choose", (state) => ({}));
  builder.addConditionalEdges("r_0_0_0_0_choose", (state) => state.flag ? "r_0_0_0_0_0_node" : "r_0_0_0_0_1_node", ["r_0_0_0_0_0_node", "r_0_0_0_0_1_node"]);
  builder.addEdge("r_0_0_0_0_0_node", "r_0_0_0_0_join");
  builder.addEdge("r_0_0_0_0_1_node", "r_0_0_0_0_join");
  builder.addNode("r_0_0_0_1_node", r_0_0_0_1_node, { timeout: { idleTimeout: 3600000 } });
  builder.addEdge("r_0_0_0_0_join", "r_0_0_0_1_node");
  builder.addNode("r_0_0_1_0_node", r_0_0_1_0_node, { timeout: { idleTimeout: 3600000 } });
  builder.addNode("r_0_0_1_start", () => ({ _agentsmith_repeat_r_0_0_1: 0 }));
  builder.addNode("r_0_0_1_done", () => ({}));
  builder.addEdge("r_0_0_1_start", "r_0_0_1_0_node");
  builder.addEdge("r_0_0_1_0_node", "r_0_0_1_tick");
  builder.addNode("r_0_0_1_tick", (state) => ({ _agentsmith_repeat_r_0_0_1: state._agentsmith_repeat_r_0_0_1 + 1 }));
  builder.addConditionalEdges("r_0_0_1_tick", (state) => state._agentsmith_repeat_r_0_0_1 < 1 ? "r_0_0_1_0_node" : "r_0_0_1_done", ["r_0_0_1_0_node", "r_0_0_1_done"]);
  builder.addEdge("r_0_0_0_1_node", "r_0_0_1_start");
  builder.addNode("r_0_start", () => ({ _agentsmith_repeat_r_0: 0 }));
  builder.addNode("r_0_done", () => ({}));
  builder.addEdge("r_0_start", "r_0_0_0_0_choose");
  builder.addEdge("r_0_0_1_done", "r_0_tick");
  builder.addNode("r_0_tick", (state) => ({ _agentsmith_repeat_r_0: state._agentsmith_repeat_r_0 + 1 }));
  builder.addConditionalEdges("r_0_tick", (state) => state._agentsmith_repeat_r_0 < 1 ? "r_0_0_0_0_choose" : "r_0_done", ["r_0_0_0_0_choose", "r_0_done"]);
  const graph_r_1_0_0_0_0_0_0 = compile_r_1_0_0_0_0_0_0();
  builder.addNode("r_1_0_0_0_0_0_map", () => ({ _agentsmith_map_r_1_0_0_0_0_0: null }));
  builder.addNode("r_1_0_0_0_0_0_instance", async (state, config) => ({ _agentsmith_map_r_1_0_0_0_0_0: [[state.i, await graph_r_1_0_0_0_0_0_0.invoke(state, config)]] }), { timeout: { idleTimeout: 3600000 } });
  builder.addNode("r_1_0_0_0_0_0_combine", (state) => {
    const updates = [...state._agentsmith_map_r_1_0_0_0_0_0].sort((a, b) => a[0] - b[0]).map(([, update]) => update);
    return { x2: updates.reduce((all, update) => all + update.x2, 0), _agentsmith_map_r_1_0_0_0_0_0: null };
  });
  builder.addConditionalEdges("r_1_0_0_0_0_0_map", (state) => {
    const states = Array.from({ length: Math.max(0, Math.min(state.x2, 3)) }, (_, index) => ({ ...visible(state), i: index }));
    return states.length ? states.map((item) => new Send("r_1_0_0_0_0_0_instance", item)) : "r_1_0_0_0_0_0_combine";
  }, ["r_1_0_0_0_0_0_instance", "r_1_0_0_0_0_0_combine"]);
  builder.addEdge("r_1_0_0_0_0_0_instance", "r_1_0_0_0_0_0_combine");
  builder.addNode("r_1_0_0_0_0_1_0_node", r_1_0_0_0_0_1_0_node, { cachePolicy: true, timeout: { idleTimeout: 3600000 } });
  builder.addNode("r_1_0_0_0_0_1_start", () => ({ _agentsmith_repeat_r_1_0_0_0_0_1: 0 }));
  builder.addNode("r_1_0_0_0_0_1_done", () => ({}));
  builder.addEdge("r_1_0_0_0_0_1_start", "r_1_0_0_0_0_1_0_node");
  builder.addEdge("r_1_0_0_0_0_1_0_node", "r_1_0_0_0_0_1_tick");
  builder.addNode("r_1_0_0_0_0_1_tick", (state) => ({ _agentsmith_repeat_r_1_0_0_0_0_1: state._agentsmith_repeat_r_1_0_0_0_0_1 + 1 }));
  builder.addConditionalEdges("r_1_0_0_0_0_1_tick", (state) => state._agentsmith_repeat_r_1_0_0_0_0_1 < 3 ? "r_1_0_0_0_0_1_0_node" : "r_1_0_0_0_0_1_done", ["r_1_0_0_0_0_1_0_node", "r_1_0_0_0_0_1_done"]);
  builder.addEdge("r_1_0_0_0_0_0_combine", "r_1_0_0_0_0_1_start");
  builder.addNode("r_1_0_0_0_start", () => ({ _agentsmith_repeat_r_1_0_0_0: 0 }));
  builder.addNode("r_1_0_0_0_done", () => ({}));
  builder.addEdge("r_1_0_0_0_start", "r_1_0_0_0_0_0_map");
  builder.addEdge("r_1_0_0_0_0_1_done", "r_1_0_0_0_tick");
  builder.addNode("r_1_0_0_0_tick", (state) => ({ _agentsmith_repeat_r_1_0_0_0: state._agentsmith_repeat_r_1_0_0_0 + 1 }));
  builder.addConditionalEdges("r_1_0_0_0_tick", (state) => state._agentsmith_repeat_r_1_0_0_0 < 1 ? "r_1_0_0_0_0_0_map" : "r_1_0_0_0_done", ["r_1_0_0_0_0_0_map", "r_1_0_0_0_done"]);
  builder.addNode("r_1_0_0_1_0_node", r_1_0_0_1_0_node, { cachePolicy: true, timeout: { idleTimeout: 3600000 } });
  builder.addNode("r_1_0_0_1_start", () => ({ _agentsmith_repeat_r_1_0_0_1: 0 }));
  builder.addNode("r_1_0_0_1_done", () => ({}));
  builder.addEdge("r_1_0_0_1_start", "r_1_0_0_1_0_node");
  builder.addEdge("r_1_0_0_1_0_node", "r_1_0_0_1_tick");
  builder.addNode("r_1_0_0_1_tick", (state) => ({ _agentsmith_repeat_r_1_0_0_1: state._agentsmith_repeat_r_1_0_0_1 + 1 }));
  builder.addConditionalEdges("r_1_0_0_1_tick", (state) => state._agentsmith_repeat_r_1_0_0_1 < 2 ? "r_1_0_0_1_0_node" : "r_1_0_0_1_done", ["r_1_0_0_1_0_node", "r_1_0_0_1_done"]);
  builder.addEdge("r_1_0_0_0_done", "r_1_0_0_1_start");
  builder.addNode("r_1_0_start", () => ({ _agentsmith_repeat_r_1_0: 0 }));
  builder.addNode("r_1_0_done", () => ({}));
  builder.addEdge("r_1_0_start", "r_1_0_0_0_start");
  builder.addEdge("r_1_0_0_1_done", "r_1_0_tick");
  builder.addNode("r_1_0_tick", (state) => ({ _agentsmith_repeat_r_1_0: state._agentsmith_repeat_r_1_0 + 1 }));
  builder.addConditionalEdges("r_1_0_tick", (state) => state._agentsmith_repeat_r_1_0 < 1 ? "r_1_0_0_0_start" : "r_1_0_done", ["r_1_0_0_0_start", "r_1_0_done"]);
  builder.addNode("r_1_start", () => ({ _agentsmith_repeat_r_1: 0 }));
  builder.addNode("r_1_done", () => ({}));
  builder.addEdge("r_1_start", "r_1_0_start");
  builder.addEdge("r_1_0_done", "r_1_tick");
  builder.addNode("r_1_tick", (state) => ({ _agentsmith_repeat_r_1: state._agentsmith_repeat_r_1 + 1 }));
  builder.addConditionalEdges("r_1_tick", (state) => state._agentsmith_repeat_r_1 < 3 ? "r_1_0_start" : "r_1_done", ["r_1_0_start", "r_1_done"]);
  builder.addEdge("r_0_done", "r_1_start");
  builder.addEdge(START, "r_0_start").addEdge("r_1_done", END);
  const graph = builder.compile({ checkpointer, store, cache });
  return graph;
}

let saver = SqliteSaver.fromConnString(path.join(directory, "checkpoints.sqlite"));
let application = compile_r(saver);

// The application built again over what was saved, as after a process restart.
function restart() {
  saver.db.close();  // A restarted application opens the same file again.
  saver = SqliteSaver.fromConnString(path.join(directory, "checkpoints.sqlite"));
  application = compile_r(saver);
}

const config = (thread) => ({ configurable: { thread_id: thread }, recursionLimit: 912, durability: "exit" });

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
const RESUMABLE = ["r.0.0.0.0.0", "r.0.0.0.0.1"];  // The failures that a call is resumed from.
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

const CALLS = [{"flag": true, "x": 2, "x2": -1}, {"flag": false, "x": -29, "x2": -55}, {"flag": false, "x": -29, "x2": -55}, {"flag": true, "x": 2, "x2": -1}, {"flag": false, "x": -29, "x2": -55}];
const observed = { outputs: [], failure: null, heap: [] };
try {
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
} finally {
  if (saver.db?.open) saver.db.close();
  fs.rmSync(directory, { recursive: true, force: true });
}
observed.replies = Object.fromEntries(Object.entries(seen).sort());
const EXPECTED = {"outputs": [{"flag": false, "x": 2, "x2": 0, "text2": "[false, false, false]", "label": "[2, true]", "y": 9}, {"flag": false, "x": -29, "x2": 0, "text2": "[false, false, false]", "label": "[false, -29, \"-22\", \"-22\"]", "y": 26}, {"flag": false, "x": -29, "x2": 0, "text2": "[false, false, false]", "label": "[-29, false]", "y": 12}, {"flag": false, "x": 2, "x2": 0, "text2": "[false, false, false]", "label": "[true, 2, \"-22\", \"-22\"]", "y": 23}, {"flag": false, "x": -29, "x2": 0, "text2": "[false, false, false]", "label": "[-29, false]", "y": 12}], "failure": null, "replies": {"r.0.0.0.0.0": 4, "r.0.0.0.0.1": 3, "r.0.0.0.1": 5, "r.0.0.1.0": 5}, "heap": []};
console.log("observed:", JSON.stringify(observed));
console.log("expected:", JSON.stringify(EXPECTED));
assert.equal(pyjson(observed), pyjson(EXPECTED), "the run differs from the expected one");
