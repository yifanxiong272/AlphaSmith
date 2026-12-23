// A test case of α-Smith on langgraphjs 1.5.3: finding.
// Observed: agentsmith.contracts.SchemaViolation: r.0.0: map instance update: not a state

import { BaseChatModel } from "@langchain/core/language_models/chat_models";
import { AIMessage, HumanMessage, ToolMessage } from "@langchain/core/messages";
import { tool } from "@langchain/core/tools";
import { Command, INTERRUPT, InMemoryStore, MemorySaver, entrypoint, getConfig, getStore, task } from "@langchain/langgraph";
import { ToolNode, createReactAgent } from "@langchain/langgraph/prebuilt";
import assert from "node:assert/strict";
import { z } from "zod";

const REPLIES = {"r.1": [{"answer": [{"field": "text"}, {"field": "text"}], "turns": []}, {"answer": [{"field": "text"}, {"call": "c0"}, {"call": "c2"}, {"field": "size"}, {"call": "c1"}], "turns": [[{"args": {"p0": -2}, "id": "c0", "name": "t1"}, {"args": {}, "id": "c1", "name": "t1"}], [{"args": {}, "id": "c2", "name": "t0"}]]}, {"answer": [{"call": "c0"}, {"field": "size"}, {"call": "c1"}], "turns": [[{"args": {}, "id": "c0", "name": "t0"}], [{"args": {}, "id": "c1", "name": "t0"}]]}]};  // What the environment answers each node, in order, cycling.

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

// An invocation's result without the interrupts it paused at.
const plain = (state) => state === null || state === undefined ? state :
  Object.fromEntries(Object.entries(state).filter(([key]) => key !== INTERRUPT));

// Interrupts as the driver answers them: each with its identity and its value.
const pending = (interrupts) => (interrupts ?? []).map((item) => ({ id: item.id, value: item.value }));

// The fields `keys` of a state.
const only = (keys, state) => Object.fromEntries(keys.map((key) => [key, state[key]]));

const store = slowed(new InMemoryStore(), ["batch"], (operations) => operations.some((item) => "value" in item));

const tool_r_0_0_0_0 = tool(({ p0 }) => 2 < p0, {
  name: "tool_r_0_0_0_0", description: "Generated deterministic tool.", schema: z.object({ p0: z.number().int() }),
});

const tool_r_0_1_0_0 = tool(({ p0 }) => p0 + "</s>", {
  name: "tool_r_0_1_0_0", description: "Generated deterministic tool.", schema: z.object({ p0: z.string() }),
});

const r_1_t0 = tool(({  }) => -2 < 2, {
  name: "t0", description: "Generated deterministic tool.", schema: z.object({  }),
});

const r_1_t1 = tool(({ p0 }) => p0 + -1, {
  name: "t1", description: "Generated deterministic tool.", schema: z.object({ p0: z.number().int().default(30) }),
});

async function r_0_0_0_0_node(state, config) {
  state = visible(state);
  return { flag2: await tool_r_0_0_0_0.invoke({ p0: state.k }, config) };
}

async function r_0_1_0_0_node(state, config) {
  state = visible(state);
  return { size: await tool_r_0_1_0_0.invoke({ p0: "😀" }, config) };
}

async function r_0_1_1_0_0_node(state, config) {
  state = visible(state);
  const item = await config.store.get(["shared"], "b");
  return { y: item ? item.value.value : "missing" };
}

async function r_0_1_1_0_1_0_node(state, config) {
  state = visible(state);
  await config.store.put(["r", "0", "1", "1", "0", "1", "0"], "value", { value: state.x });
  return { x: (await config.store.get(["r", "0", "1", "1", "0", "1", "0"], "value")).value.value };
}

async function r_0_1_1_0_1_1_node(state, config) {
  state = visible(state);
  await config.store.put(["r", "0", "1", "1", "0", "1", "1"], "value", { value: state.x });
  return { x: (await config.store.get(["r", "0", "1", "1", "0", "1", "1"], "value")).value.value };
}

async function r_1_node(state, config) {
  state = visible(state);
  const script = REPLIES["r.1"][(seen["r.1"] ?? 0) % REPLIES["r.1"].length];
  const returns = { t0: "bool", t1: "int" };
  const model = new Scripted(script, returns);
  const agent = createReactAgent({ llm: model, tools: new InterceptingToolNode([r_1_t0, r_1_t1], "forward", returns) });
  const prompt = new HumanMessage(pyjson({ size: state.size, text: state.text }));
  const answer = (await agent.invoke({ messages: [prompt] }, config)).messages.at(-1).content;
  seen["r.1"] = (seen["r.1"] ?? 0) + 1;
  return { text: typeof answer === "string" ? answer : answer.map((block) => block.text).join("") };
}

const r_0_0_0_task = task({ name: "r_0_0_0_node", timeout: { runTimeout: 3600000 } }, (state) => r_0_0_0_evaluated(state));

const r_0_0_0_0_task = task({ name: "r_0_0_0_0_node", timeout: { runTimeout: 3600000 } }, (state) => r_0_0_0_0_node(state, { ...getConfig(), store: getStore() }));

const r_0_1_0_0_task = task({ name: "r_0_1_0_0_node", timeout: { runTimeout: 3600000 } }, (state) => r_0_1_0_0_node(state, { ...getConfig(), store: getStore() }));

const r_0_1_1_0_task = task({ name: "r_0_1_1_0_node", timeout: { runTimeout: 3600000 } }, (state) => r_0_1_1_0_evaluated(state));

const r_0_1_1_0_0_task = task({ name: "r_0_1_1_0_0_node", timeout: { runTimeout: 3600000 } }, (state) => r_0_1_1_0_0_node(state, { ...getConfig(), store: getStore() }));

const r_0_1_1_0_1_0_task = task({ name: "r_0_1_1_0_1_0_node", timeout: { runTimeout: 3600000 } }, (state) => r_0_1_1_0_1_0_node(state, { ...getConfig(), store: getStore() }));

const r_0_1_1_0_1_1_task = task({ name: "r_0_1_1_0_1_1_node", timeout: { runTimeout: 3600000 } }, (state) => r_0_1_1_0_1_1_node(state, { ...getConfig(), store: getStore() }));

const r_1_task = task({ name: "r_1_node", timeout: { runTimeout: 3600000 } }, (state) => r_1_node(state, { ...getConfig(), store: getStore() }));

async function r_evaluated(state) {
  const left = await r_0_evaluated(state);
  return { ...left, ...await r_1_task({ ...state, ...left }) };
}

async function r_0_evaluated(state) {
  const left = await r_0_0_evaluated(state);
  return { ...left, ...await r_0_1_evaluated({ ...state, ...left }) };
}

async function r_0_0_evaluated(state) {
  const updates = await Promise.all(Array.from({ length: Math.max(0, Math.min(state.x, 3)) }, (_, index) => ({ ...visible(state), k: index })).map((item) => r_0_0_0_task(item)));
  return { flag2: updates.reduce((all, update) => all || update.flag2, false) };
}

async function r_0_0_0_evaluated(state) {
  const updates = await Promise.all(Array.from({ length: Math.max(0, Math.min(state.k, 3)) }, (_, index) => ({ ...visible(state), i: index })).map((item) => r_0_0_0_0_task(item)));
  return { flag2: updates.reduce((all, update) => all || update.flag2, false) };
}

async function r_0_1_evaluated(state) {
  const left = await r_0_1_0_evaluated(state);
  return { ...left, ...await r_0_1_1_evaluated({ ...state, ...left }) };
}

async function r_0_1_0_evaluated(state) {
  return r_0_1_0_0_task(state);
}

async function r_0_1_1_evaluated(state) {
  return r_0_1_1_0_task(state);
}

async function r_0_1_1_0_evaluated(state) {
  const left = await r_0_1_1_0_0_task(state);
  return { ...left, ...await r_0_1_1_0_1_evaluated({ ...state, ...left }) };
}

async function r_0_1_1_0_1_evaluated(state) {
  const left = await r_0_1_1_0_1_0_task(state);
  return { ...left, ...await r_0_1_1_0_1_1_task({ ...state, ...left }) };
}

function compile_r(checkpointer) {
  const workflow = entrypoint({ name: "workflow", checkpointer, store }, async (state) => {
    const current = { ...state, ...await r_evaluated(state) };
    return only(["flag", "flag2", "flag3", "size", "text", "text2", "x", "y"], current);
  });
  workflow.stepTimeout = 3600000;
  return workflow;
}

let saver = slowed(new MemorySaver(), ["put", "putWrites"]);
let application = compile_r(saver);

const config = (thread) => ({ configurable: { thread_id: thread }, recursionLimit: 256, durability: "async", interruptAfter: "*" });

// One invocation: a state, with the interrupts it paused at.
async function run(payload, thread) {
  const result = await application.invoke(payload, config(thread));
  return { state: plain(result), interrupts: pending(result?.[INTERRUPT]) };
}

const CALLS = [{"flag": true, "flag2": true, "flag3": false, "text": "", "text2": "", "x": 6}, {"flag": false, "flag2": true, "flag3": false, "text": "\u0000", "text2": "\u0000", "x": -3}, {"flag": false, "flag2": false, "flag3": false, "text": "a b", "text2": "\u0000", "x": 1}];
const ADDRESSES = [["r", "0", "1", "1", "0", "1", "0", "value"], ["r", "0", "1", "1", "0", "1", "1", "value"], ["shared", "b"]];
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
observed.replies = Object.fromEntries(Object.entries(seen).sort());
const EXPECTED = {"outputs": [{"flag": true, "flag2": false, "flag3": false, "text": "[\"\", \"\"]", "text2": "", "x": 6, "size": "😀</s>", "y": "missing"}, {"flag": false, "flag2": false, "flag3": false, "text": "[\"\\u0000\", -3, true, \"😀</s>\", 29]", "text2": "\u0000", "x": -3, "size": "😀</s>", "y": "missing"}, {"flag": false, "flag2": false, "flag3": false, "text": "[true, \"😀</s>\", true]", "text2": "\u0000", "x": 1, "size": "😀</s>", "y": "missing"}], "failure": null, "replies": {"r.1": 3}, "heap": [[["r", "0", "1", "1", "0", "1", "0", "value"], 1], [["r", "0", "1", "1", "0", "1", "1", "value"], 1]]};
console.log("observed:", JSON.stringify(observed));
console.log("expected:", JSON.stringify(EXPECTED));
assert.equal(pyjson(observed), pyjson(EXPECTED), "the run differs from the expected one");
