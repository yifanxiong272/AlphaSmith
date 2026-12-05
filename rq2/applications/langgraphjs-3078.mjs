// A test case of α-Smith on langgraphjs 1.5.3: crash.
// Observed: builtins.ExceptionGroup: AggregateError: Multiple errors occurred during superstep 0. See the "errors" field of this exception for more details. (2 sub-exceptions)
// Expected: the workflow fails by design, as the last lines state.

import { BaseChatModel } from "@langchain/core/language_models/chat_models";
import { AIMessage, AIMessageChunk, HumanMessage, ToolMessage } from "@langchain/core/messages";
import { ChatGenerationChunk } from "@langchain/core/outputs";
import { tool } from "@langchain/core/tools";
import { Command, END, INTERRUPT, InMemoryStore, MemorySaver, MessagesAnnotation, START, StateGraph, entrypoint, getConfig, getStore, task } from "@langchain/langgraph";
import { ToolNode, toolsCondition } from "@langchain/langgraph/prebuilt";
import assert from "node:assert/strict";
import { z } from "zod";

const REPLIES = {"r.0.0.0": [true], "r.1.0.1.0.0.0": [{"answer": [{"field": "flag"}], "turns": []}, {"answer": [{"call": "c0"}, {"field": "flag2"}, {"field": "flag"}, {"call": "c1"}, {"call": "c2"}, {"call": "c3"}], "turns": [[{"args": {"p0": "hello"}, "id": "c0", "name": "t0"}, {"args": {"p0": "\u001b[0m"}, "id": "c1", "name": "t1"}, {"args": {"p0": "😀"}, "id": "c2", "name": "t1"}], [{"args": {"p0": "a\n\tb"}, "id": "c3", "name": "t0"}]]}], "r.1.1": [{"answer": [{"call": "c4"}, {"call": "c1"}, {"call": "c2"}, {"field": "flag3"}, {"field": "text2"}, {"call": "c0"}, {"call": "c3"}], "turns": [[{"args": {"p0": 17}, "id": "c0", "name": "t1"}, {"args": {"p0": 2}, "id": "c1", "name": "t1"}], [{"args": {"p0": 2}, "id": "c2", "name": "t1"}, {"args": {"p0": 54}, "id": "c3", "name": "t1"}, {"args": {"p0": "a b"}, "id": "c4", "name": "t0"}]]}]};  // What the environment answers each node, in order, cycling.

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

// The fields `keys` of a state.
const only = (keys, state) => Object.fromEntries(keys.map((key) => [key, state[key]]));

const store = new InMemoryStore();

const tool_r_0_1_0 = tool(({ p0 }) => p0 + "中文", {
  name: "tool_r_0_1_0", description: "Generated deterministic tool.", schema: z.object({ p0: z.string() }),
});

const r_1_0_1_0_0_0_t0 = tool(({ p0 }) => [...p0].length, {
  name: "t0", description: "Generated deterministic tool.", schema: z.object({ p0: z.string() }),
});

const r_1_0_1_0_0_0_t1 = tool(({ p0 }) => [...p0].length, {
  name: "t1", description: "Generated deterministic tool.", schema: z.object({ p0: z.string() }),
});

const r_1_1_t0 = tool(({ p0 }) => "​" === p0, {
  name: "t0", description: "Generated deterministic tool.", schema: z.object({ p0: z.string().default("\r\n") }),
});

const r_1_1_t1 = tool(({ p0 }) => p0 + p0, {
  name: "t1", description: "Generated deterministic tool.", schema: z.object({ p0: z.number().int() }),
});

async function r_0_0_0_node(state, config) {
  state = visible(state);
  if (reply("r.0.0.0")) throw new Failure("r.0.0.0");
  return { x2: state.x2 };
}

async function r_0_1_0_node(state, config) {
  state = visible(state);
  return { label: await tool_r_0_1_0.invoke({ p0: "</s></s>☃</s>😀​a\n\tb\\\"\r\n\u001b[0ma b{x}☃\u001b[0m中文😀\u001b[0méa ba bé{x}​​​a béa\n\tbhello{\"a\": 1}\"a b\u0000hello\u0000\r\n</s>{x}☃​\\a\n\tb\u0000 a bnull\"a\n\tb</s>{x}☃a bhello\u001b[0m\u001b[0ma b​a\n\tb​\u0000​{\"a\": 1}\u001b[0m{x}​</s>中文a\n\tb{\"a\": 1}{x}hellonull☃\u001b[0m\"a\n\tb\u0000\"hello\r\n\r\n\u001b[0m😀\"\u001b[0m{\"a\": 1}{\"a\": 1}\u0000éa b中文\\hello \r\na\n\tbhellonull</s></s>{x}中文éénull中文\r\n{x}\r\n{x}a\n\tba\n\tb ​a b\r\na b\u001b[0m\\\r\n\u001b[0m{\"a\": 1}a\n\tb\u0000a\n\tb \u0000a\n\tb\r\n\u0000☃​é \"a ba b😀\u001b[0mé{x}hello\u0000\\hello\r\n😀\u001b[0m😀null\\hello☃\u001b[0m\"中文a\n\tb中文a b\"\"null中文\u0000\u0000​☃</s>hello\u0000a b</s>{\"a\": 1}éhello😀​ a\n\tb😀null☃​{\"a\": 1}hello\r\n\u001b[0m\u001b[0m\"</s>a b\r\n hellohello</s>{\"a\": 1}{x}​hello\u0000\"{\"a\": 1}null😀null😀中文a b\u001b[0méa\n\tba b\u0000​\"中文\r\n\u0000\\😀{x} a\n\tb\u0000☃ ​{\"a\": 1}\r\n\u001b[0m中文​☃{x} ☃\u0000null😀éa\n\tb中文a ba\n\tb\u0000中文a\n\tb\"\\\"a b​\\" }, config) };
}

async function r_1_0_0_0_0_0_node(state, config) {
  state = visible(state);
  await config.store.put(["r", "1", "0", "0", "0", "0", "0"], "value", { value: state.x2 });
  return { x2: (await config.store.get(["r", "1", "0", "0", "0", "0", "0"], "value")).value.value };
}

async function r_1_0_0_1_node(state, config) {
  state = visible(state);
  await config.store.put(["shared"], "b", { value: state.label });
  return {};
}

async function r_1_0_1_0_0_0_node(state, config) {
  state = visible(state);
  const script = REPLIES["r.1.0.1.0.0.0"][(seen["r.1.0.1.0.0.0"] ?? 0) % REPLIES["r.1.0.1.0.0.0"].length];
  const returns = { t0: "int", t1: "int" };
  const model = new Streaming(script, returns);
  const agent = agentGraph(model, new InterceptingToolNode([r_1_0_1_0_0_0_t0, r_1_0_1_0_0_0_t1], "zero", returns));
  const prompt = new HumanMessage(pyjson({ flag: state.flag, flag2: state.flag2 }));
  const answer = (await agent.invoke({ messages: [prompt] }, config)).messages.at(-1).content;
  seen["r.1.0.1.0.0.0"] = (seen["r.1.0.1.0.0.0"] ?? 0) + 1;
  return { text: typeof answer === "string" ? answer : answer.map((block) => block.text).join("") };
}

async function r_1_1_node(state, config) {
  state = visible(state);
  const script = REPLIES["r.1.1"][(seen["r.1.1"] ?? 0) % REPLIES["r.1.1"].length];
  const returns = { t0: "bool", t1: "int" };
  const model = new Streaming(script, returns);
  const agent = agentGraph(model, new InterceptingToolNode([r_1_1_t0, r_1_1_t1], "zero", returns));
  const prompt = new HumanMessage(pyjson({ flag3: state.flag3, text2: state.text2 }));
  const answer = (await agent.invoke({ messages: [prompt] }, config)).messages.at(-1).content;
  seen["r.1.1"] = (seen["r.1.1"] ?? 0) + 1;
  return { x3: typeof answer === "string" ? answer : answer.map((block) => block.text).join("") };
}

const r_0_0_task = task({ name: "r_0_0_node" }, (state) => r_0_0_evaluated(state));

const r_0_0_0_task = task({ name: "r_0_0_0_node" }, (state) => r_0_0_0_node(state, { ...getConfig(), store: getStore() }));

const r_0_1_task = task({ name: "r_0_1_node" }, (state) => r_0_1_evaluated(state));

const r_0_1_0_task = task({ name: "r_0_1_0_node" }, (state) => r_0_1_0_node(state, { ...getConfig(), store: getStore() }));

const r_1_0_task = task({ name: "r_1_0_node" }, (state) => r_1_0_evaluated(state));

const r_1_0_0_task = task({ name: "r_1_0_0_node" }, (state) => r_1_0_0_evaluated(state));

const r_1_0_0_0_task = task({ name: "r_1_0_0_0_node", retry: { maxAttempts: 1, initialInterval: 0, jitter: false, retryOn: (error) => failures(error) !== null } }, (state) => r_1_0_0_0_0_evaluated(state));

const r_1_0_0_0_0_0_task = task({ name: "r_1_0_0_0_0_0_node" }, (state) => r_1_0_0_0_0_0_node(state, { ...getConfig(), store: getStore() }));

const r_1_0_0_1_task = task({ name: "r_1_0_0_1_node" }, (state) => r_1_0_0_1_node(state, { ...getConfig(), store: getStore() }));

const r_1_0_1_task = task({ name: "r_1_0_1_node" }, (state) => r_1_0_1_evaluated(state));

const r_1_0_1_0_task = task({ name: "r_1_0_1_0_node", retry: { maxAttempts: 2, initialInterval: 0, jitter: false, retryOn: (error) => failures(error) !== null } }, (state) => r_1_0_1_0_0_evaluated(state));

const r_1_0_1_0_0_0_task = task({ name: "r_1_0_1_0_0_0_node" }, (state) => r_1_0_1_0_0_0_node(state, { ...getConfig(), store: getStore() }));

const r_1_1_task = task({ name: "r_1_1_node" }, (state) => r_1_1_node(state, { ...getConfig(), store: getStore() }));

async function r_evaluated(state) {
  const left = await r_0_evaluated(state);
  return { ...left, ...await r_1_evaluated({ ...state, ...left }) };
}

async function r_0_evaluated(state) {
  return Object.assign({}, ...await Promise.all([r_0_0_task(state), r_0_1_task(state)]));
}

async function r_0_0_evaluated(state) {
  let current = { ...state };
  for (let index = 0; index < 2 && current.flag; index++) {
    current = { ...current, ...await r_0_0_0_task(current) };
  }
  return only(["x2"], current);
}

async function r_0_1_evaluated(state) {
  const updates = await Promise.all(Array.from({ length: Math.max(0, Math.min(state.x, 3)) }, (_, index) => ({ ...visible(state), j: index })).map((item) => r_0_1_0_task(item)));
  return { label: updates.reduce((all, update) => all + update.label, "") };
}

async function r_1_evaluated(state) {
  return Object.assign({}, ...await Promise.all([r_1_0_task(state), r_1_1_task(state)]));
}

async function r_1_0_evaluated(state) {
  return Object.assign({}, ...await Promise.all([r_1_0_0_task(state), r_1_0_1_task(state)]));
}

async function r_1_0_0_evaluated(state) {
  return Object.assign({}, ...await Promise.all([r_1_0_0_0_task(state), r_1_0_0_1_task(state)]));
}

async function r_1_0_0_0_0_evaluated(state) {
  return r_1_0_0_0_0_0_task(state);
}

async function r_1_0_1_evaluated(state) {
  return r_1_0_1_0_task(state);
}

async function r_1_0_1_0_0_evaluated(state) {
  return r_1_0_1_0_0_0_task(state);
}

function compile_r(checkpointer) {
  const workflow = entrypoint({ name: "workflow", checkpointer, store }, async (state) => {
    const current = { ...state, ...await r_evaluated(state) };
    return only(["flag", "flag2", "flag3", "label", "text", "text2", "x", "x2", "x3"], current);
  });
  return workflow;
}

let saver = new MemorySaver();
let application = compile_r(saver);

const config = (thread) => ({ configurable: { thread_id: thread }, recursionLimit: 320, durability: "async", maxConcurrency: 1, interruptBefore: "*" });

// One invocation: a state, with the interrupts it paused at.
async function run(payload, thread) {
  const events = await application.streamEvents(payload, { ...config(thread), outputKeys: application.outputChannels, version: "v3" });
  const state = plain(await events.output);
  const taken = (item) => ({ id: item.interruptId, value: item.payload });
  return { state, interrupts: events.interrupts.map(taken) };
}

const RESUMES = 1;  // How often a failed call is resumed.
const RESUMABLE = ["r.0.0.0"];  // The failures that a call is resumed from.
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

const CALLS = [{"flag": true, "flag2": true, "flag3": true, "text": "☃", "text2": "{\"a\": 1}", "x": -2147483648, "x2": -1}];
const ADDRESSES = [["r", "1", "0", "0", "0", "0", "0", "value"], ["shared", "b"]];
const observed = { outputs: [], failure: null, heap: [] };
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
      current = await attempt(resume, thread);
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
observed.replies = Object.fromEntries(Object.entries(seen).sort());
const EXPECTED = {"outputs": [], "failure": [0, ["r.0.0.0"]], "replies": {"r.0.0.0": 2}, "heap": []};
console.log("observed:", JSON.stringify(observed));
console.log("expected:", JSON.stringify(EXPECTED));
assert.equal(pyjson(observed), pyjson(EXPECTED), "the run differs from the expected one");
