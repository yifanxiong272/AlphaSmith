// A test case of α-Smith on langgraphjs 1.5.3: finding.
// Observed: agentsmith.contracts.InjectedFailure: r.1.0.1.0:user
// Expected: the workflow fails by design, as the last lines state.

import { BaseChatModel } from "@langchain/core/language_models/chat_models";
import { AIMessage, HumanMessage, ToolMessage } from "@langchain/core/messages";
import { tool } from "@langchain/core/tools";
import { Annotation, Command, END, INTERRUPT, InMemoryStore, MemorySaver, START, StateGraph, interrupt } from "@langchain/langgraph";
import { ToolNode, createReactAgent } from "@langchain/langgraph/prebuilt";
import assert from "node:assert/strict";
import { z } from "zod";

const REPLIES = {"r.0.1": [{"answer": [{"field": "text2"}, {"call": "c0"}, {"field": "text2"}, {"call": "c1"}], "turns": [[{"args": {}, "id": "c0", "name": "t1"}, {"args": {"p0": -9007199254740991}, "id": "c1", "name": "t0"}]]}, {"answer": [{"call": "c1"}, {"field": "text2"}, {"call": "c0"}, {"field": "text2"}], "turns": [[{"args": {}, "id": "c0", "name": "t1"}, {"args": {"p0": -2147483648}, "id": "c1", "name": "t0"}]]}, {"answer": [{"call": "c5"}, {"call": "c3"}, {"call": "c0"}, {"call": "c1"}, {"call": "c2"}, {"field": "text2"}, {"field": "text2"}, {"call": "c4"}], "turns": [[{"args": {"p0": 33}, "id": "c0", "name": "t0"}, {"args": {"p0": -96}, "id": "c1", "name": "t0"}, {"args": {}, "id": "c2", "name": "t1"}], [{"args": {}, "id": "c3", "name": "t1"}, {"args": {"p0": 58}, "id": "c4", "name": "t0"}, {"args": {}, "id": "c5", "name": "t1"}]]}], "r.1.0.0": [-9007199254740991], "r.1.0.1.0": [true]};  // What the environment answers each node, in order, cycling.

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

const store = slowed(new InMemoryStore(), ["batch"], (operations) => operations.some((item) => "value" in item));

const r_0_1_t0 = tool(({ p0 }) => p0 - p0, {
  name: "t0", description: "Generated deterministic tool.", schema: z.object({ p0: z.number().int() }),
});

const r_0_1_t1 = tool(({  }) => String(-78), {
  name: "t1", description: "Generated deterministic tool.", schema: z.object({  }),
});

// The channels of every graph: the workflow's fields, and the channels of its loops and maps.
const channels = () => ({
  flag: Annotation(),
  flag2: Annotation(),
  label: Annotation(),
  size: Annotation(),
  text: Annotation(),
  text2: Annotation(),
  x: Annotation(),
  x2: Annotation(),
});

async function r_0_0_node(state, config) {
  state = visible(state);
  return { x: 13 };
}

async function r_0_1_node(state, config) {
  state = visible(state);
  const script = REPLIES["r.0.1"][(seen["r.0.1"] ?? 0) % REPLIES["r.0.1"].length];
  const returns = { t0: "int", t1: "str" };
  const model = new Scripted(script, returns);
  const agent = createReactAgent({ llm: model, tools: new InterceptingToolNode([r_0_1_t0, r_0_1_t1], "shift_int", returns) });
  const prompt = new HumanMessage(pyjson({ flag2: state.flag2, text2: state.text2 }));
  const answer = (await agent.invoke({ messages: [prompt] }, config)).messages.at(-1).content;
  seen["r.0.1"] = (seen["r.0.1"] ?? 0) + 1;
  return { size: typeof answer === "string" ? answer : answer.map((block) => block.text).join("") };
}

async function r_1_0_0_node(state, config) {
  state = visible(state);
  return { label: interrupt({ request: "r.1.0.0" }) };
}

async function r_1_0_1_0_node(state, config) {
  state = visible(state);
  if (reply("r.1.0.1.0")) throw new Failure("r.1.0.1.0");
  return { label: state.label };
}

async function r_1_0_1_1_node(state, config) {
  state = visible(state);
  await config.store.put(["r", "1", "0", "1", "1"], "value", { value: state.x });
  return { x2: (await config.store.get(["r", "1", "0", "1", "1"], "value")).value.value };
}

function compile_r_1_0(checkpointer) {
  const builder = new StateGraph({
    stateSchema: Annotation.Root(channels()),
    output: Annotation.Root({ label: Annotation(), x2: Annotation() }),
  });
  builder.addNode("r_1_0_0_node", r_1_0_0_node, { timeout: { idleTimeout: 3600000 } });
  builder.addNode("r_1_0_1_0_node", r_1_0_1_0_node, { timeout: { idleTimeout: 3600000 } });
  builder.addNode("r_1_0_1_1_node", r_1_0_1_1_node, { timeout: { idleTimeout: 3600000 } });
  builder.addEdge("r_1_0_1_0_node", "r_1_0_1_1_node");
  builder.addEdge("r_1_0_0_node", "r_1_0_1_0_node");
  builder.addEdge(START, "r_1_0_0_node").addEdge("r_1_0_1_1_node", END);
  const graph = builder.compile({ checkpointer, store });
  graph.stepTimeout = 3600000;
  return graph;
}

function compile_r(checkpointer) {
  const builder = new StateGraph({
    stateSchema: Annotation.Root(channels()),
    output: Annotation.Root({ flag: Annotation(), flag2: Annotation(), label: Annotation(), size: Annotation(), text: Annotation(), text2: Annotation(), x: Annotation(), x2: Annotation() }),
  });
  builder.addNode("r_0_0_node", r_0_0_node, { timeout: { idleTimeout: 3600000 } });
  builder.addNode("r_0_1_node", r_0_1_node, { timeout: { idleTimeout: 3600000 } });
  builder.addEdge("r_0_0_node", "r_0_1_node");
  builder.addNode("r_1_node", compile_r_1_0(), { timeout: { idleTimeout: 3600000 }, retryPolicy: { maxAttempts: 2, initialInterval: 0, jitter: false, retryOn: (error) => failures(error) !== null } });
  builder.addEdge("r_1_node", "r_1_retried");
  builder.addNode("r_1_retried", () => ({}), { defer: true });
  builder.addEdge("r_0_1_node", "r_1_node");
  builder.addEdge(START, "r_0_0_node").addEdge("r_1_retried", END);
  const graph = builder.compile({ checkpointer, store, interruptAfter: "*" });
  graph.stepTimeout = 3600000;
  return graph;
}

let saver = slowed(new MemorySaver(), ["put", "putWrites"]);
let application = compile_r(saver);

const config = (thread) => ({ configurable: { thread_id: thread }, recursionLimit: 176, durability: "async", maxConcurrency: 4 });

// One invocation: a state, with the interrupts it paused at.
async function run(payload, thread) {
  const result = await application.invoke(payload, config(thread));
  return { state: plain(result), interrupts: pending(result?.[INTERRUPT]) };
}

const CALLS = [{"flag": false, "flag2": false, "text": "{x}éa b\\​é\r\n😀 a b☃hello​null\\a\n\tb{\"a\": 1}{x}nullnull​é😀</s>{\"a\": 1}\" \r\n{\"a\": 1}</s>a\n\tb{\"a\": 1}\r\n\r\na\n\tba bhello{x}​{x}😀​a bhello a b​hello☃ a\n\tb\u001b[0m\\</s>null \u001b[0m​a b​</s>a\n\tb\u0000 hello\r\n\u0000\u0000​hello\r\n\"​nullhello</s>​a b😀\u001b[0m\r\n\u001b[0m\u0000\u001b[0mé\r\nhello\"null😀😀 \u001b[0mé {x}\u001b[0mé  中文{\"a\": 1} 😀\u001b[0m\u0000\u0000{\"a\": 1}中文\u001b[0m😀hello😀hello\"\r\nnull\u001b[0m\u0000a\n\tba\n\tba\n\tb中文{\"a\": 1}\"hello\r\n​\r\na b</s>☃  ☃\r\n​中文{x}\\éa\n\tb\u0000\u0000a b​\\null\u0000a b中文\u001b[0mnull☃☃\u001b[0m\u001b[0mhello\r\nnull{x}hellohelloa bé😀hello\u0000\"\"a b \u0000null\r\n☃{x}\r\nnull\u001b[0ma\n\tb\u0000😀a ba\n\tb​\u0000\u0000中文{x}a b😀a\n\tb☃\u001b[0m😀</s>\r\na b</s>{x}é中文😀é\u0000null{x}null​\"\u001b[0m\u0000\u001b[0m\\a\n\tba b😀{\"a\": 1}a\n\tbhello 😀\u0000a b\r\n😀hello {x}\u0000\\{\"a\": 1}\u001b[0m中文\u0000☃\u001b[0m \r\n☃a b中文​\u001b[0m{\"a\": 1} {\"a\": 1}a\n\tb\u0000\u001b[0mhello\u001b[0mhellohello{\"a\": 1}null​​null 😀{\"a\": 1} a b{x}😀é{x}😀a\n\tb </s>中文\r\na b\u001b[0m😀 😀a b\u0000☃\r\né\r\n\u001b[0m\u001b[0m😀😀{\"a\": 1}\" \u001b[0m中文</s>\\a\n\tb☃a b\u0000​中文hello​nullhello</s>\u001b[0m null\u001b[0ma bnull\u0000a\n\tb\" </s> {x}\u0000hello☃​中文nullnullhello\u001b[0m{\"a\": 1}​\u001b[0m中文\r\n\\a\n\tb\"\r\n</s>a b\u0000\\{\"a\": 1}a\n\tb中文a b\u0000😀 </s>hello", "text2": "{x}", "x": -1}, {"flag": false, "flag2": false, "text": "{x}éa b\\​é\r\n😀 a b☃hello​null\\a\n\tb{\"a\": 1}{x}nullnull​é😀</s>{\"a\": 1}\" \r\n{\"a\": 1}</s>a\n\tb{\"a\": 1}\r\n\r\na\n\tba bhello{x}​{x}😀​a bhello a b​hello☃ a\n\tb\u001b[0m\\</s>null \u001b[0m​a b​</s>a\n\tb\u0000 hello\r\n\u0000\u0000​hello\r\n\"​nullhello</s>​a b😀\u001b[0m\r\n\u001b[0m\u0000\u001b[0mé\r\nhello\"null😀😀 \u001b[0mé {x}\u001b[0mé  中文{\"a\": 1} 😀\u001b[0m\u0000\u0000{\"a\": 1}中文\u001b[0m😀hello😀hello\"\r\nnull\u001b[0m\u0000a\n\tba\n\tba\n\tb中文{\"a\": 1}\"hello\r\n​\r\na b</s>☃  ☃\r\n​中文{x}\\éa\n\tb\u0000\u0000a b​\\null\u0000a b中文\u001b[0mnull☃☃\u001b[0m\u001b[0mhello\r\nnull{x}hellohelloa bé😀hello\u0000\"\"a b \u0000null\r\n☃{x}\r\nnull\u001b[0ma\n\tb\u0000😀a ba\n\tb​\u0000\u0000中文{x}a b😀a\n\tb☃\u001b[0m😀</s>\r\na b</s>{x}é中文😀é\u0000null{x}null​\"\u001b[0m\u0000\u001b[0m\\a\n\tba b😀{\"a\": 1}a\n\tbhello 😀\u0000a b\r\n😀hello {x}\u0000\\{\"a\": 1}\u001b[0m中文\u0000☃\u001b[0m \r\n☃a b中文​\u001b[0m{\"a\": 1} {\"a\": 1}a\n\tb\u0000\u001b[0mhello\u001b[0mhellohello{\"a\": 1}null​​null 😀{\"a\": 1} a b{x}😀é{x}😀a\n\tb </s>中文\r\na b\u001b[0m😀 😀a b\u0000☃\r\né\r\n\u001b[0m\u001b[0m😀😀{\"a\": 1}\" \u001b[0m中文</s>\\a\n\tb☃a b\u0000​中文hello​nullhello</s>\u001b[0m null\u001b[0ma bnull\u0000a\n\tb\" </s> {x}\u0000hello☃​中文nullnullhello\u001b[0m{\"a\": 1}​\u001b[0m中文\r\n\\a\n\tb\"\r\n</s>a b\u0000\\{\"a\": 1}a\n\tb中文a b\u0000😀 </s>hello", "text2": "{x}", "x": -1}, {"flag": false, "flag2": true, "text": "", "text2": "", "x": 2}];
const ADDRESSES = [["r", "1", "0", "1", "1", "value"]];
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
const EXPECTED = {"outputs": [], "failure": [0, ["r.1.0.1.0"]], "replies": {"r.0.1": 1, "r.1.0.0": 2, "r.1.0.1.0": 2}, "heap": []};
console.log("observed:", JSON.stringify(observed));
console.log("expected:", JSON.stringify(EXPECTED));
assert.equal(pyjson(observed), pyjson(EXPECTED), "the run differs from the expected one");
