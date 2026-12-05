// A test case of α-Smith on langgraphjs 1.5.3: finding.
// Observed: agentsmith.contracts.SchemaViolation: r.1.1.0 paused anew 2 times in a call that runs it 1

import { BaseChatModel } from "@langchain/core/language_models/chat_models";
import { AIMessage, HumanMessage, ToolMessage } from "@langchain/core/messages";
import { tool } from "@langchain/core/tools";
import { Annotation, Command, END, INTERRUPT, InMemoryStore, Overwrite, START, Send, StateGraph, interrupt, task } from "@langchain/langgraph";
import { SqliteSaver } from "@langchain/langgraph-checkpoint-sqlite";
import { ToolNode, createReactAgent } from "@langchain/langgraph/prebuilt";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { z } from "zod";

const REPLIES = {"r.0": [{"answer": [{"call": "c0"}, {"call": "c1"}], "turns": [[{"args": {}, "id": "c0", "name": "t0"}, {"args": {}, "id": "c1", "name": "t0"}]]}, {"answer": [{"field": "x2"}, {"call": "c1"}, {"field": "x2"}, {"call": "c0"}, {"call": "c2"}, {"call": "c3"}], "turns": [[{"args": {}, "id": "c0", "name": "t0"}, {"args": {}, "id": "c1", "name": "t0"}, {"args": {}, "id": "c2", "name": "t0"}], [{"args": {}, "id": "c3", "name": "t1"}]]}], "r.1.1.0": [-1, 1], "r.1.1.1": [2147483647, -2147483648]};  // What the environment answers each node, in order, cycling.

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

const store = slowed(new InMemoryStore(), ["batch"], (operations) => operations.some((item) => "value" in item));
const directory = fs.mkdtempSync(path.join(os.tmpdir(), "agentsmith-"));

const r_0_t0 = tool(({  }) => "\\" + "a\n\tb", {
  name: "t0", description: "Generated deterministic tool.", schema: z.object({  }),
});

const r_0_t1 = tool(({  }) => 9007199254740991 < 0 ? failed() : 9007199254740991, {
  name: "t1", description: "Generated deterministic tool.", schema: z.object({  }),
});

const tool_r_1_0_0 = tool(({ p0 }) => p0 === p0, {
  name: "tool_r_1_0_0", description: "Generated deterministic tool.", schema: z.object({ p0: z.boolean().default(true) }),
});

// The channels of every graph: the workflow's fields, and the channels of its loops and maps.
const channels = () => ({
  flag: Annotation(),
  flag2: Annotation(),
  text: Annotation(),
  x: Annotation(),
  x2: Annotation(),
  y: Annotation(),
  i: Annotation(),
  _agentsmith_map_r_1_0: Annotation({ reducer: collect, default: () => [] }),
});

async function r_0_node(state, config) {
  state = visible(state);
  const script = REPLIES["r.0"][(seen["r.0"] ?? 0) % REPLIES["r.0"].length];
  const returns = { t0: "str", t1: "int" };
  const model = new Scripted(script, returns);
  const agent = createReactAgent({ llm: model, tools: new InterceptingToolNode([r_0_t0, r_0_t1], "none", returns) });
  const prompt = new HumanMessage(pyjson({ flag: state.flag, x2: state.x2 }));
  const answer = (await agent.invoke({ messages: [prompt] }, config)).messages.at(-1).content;
  seen["r.0"] = (seen["r.0"] ?? 0) + 1;
  return { flag2: typeof answer === "string" ? answer : answer.map((block) => block.text).join("") };
}

async function r_1_0_0_node(state, config) {
  state = visible(state);
  return { flag: await tool_r_1_0_0.invoke({  }, config) };
}

async function r_1_1_0_node(state, config) {
  state = visible(state);
  return { y: interrupt({ request: "r.1.1.0" }) };
}

async function r_1_1_1_node(state, config) {
  state = visible(state);
  return { x: interrupt({ request: "r.1.1.1" }) };
}

function compile_r_1_0_0(checkpointer) {
  const builder = new StateGraph({
    stateSchema: Annotation.Root(channels()),
    output: Annotation.Root({ flag: Annotation() }),
  });
  builder.addNode("r_1_0_0_node", r_1_0_0_node, { timeout: { runTimeout: 3600000 } });
  builder.addEdge(START, "r_1_0_0_node").addEdge("r_1_0_0_node", END);
  const graph = builder.compile({ checkpointer, store });
  return graph;
}

function compile_r(checkpointer) {
  const builder = new StateGraph({
    stateSchema: Annotation.Root(channels()),
    output: Annotation.Root({ flag: Annotation(), flag2: Annotation(), text: Annotation(), x: Annotation(), x2: Annotation(), y: Annotation() }),
  });
  builder.addNode("r_0_node", r_0_node, { timeout: { runTimeout: 3600000 } });
  const graph_r_1_0_0 = compile_r_1_0_0();
  builder.addNode("r_1_0_map", () => ({ _agentsmith_map_r_1_0: new Overwrite([]) }));
  builder.addNode("r_1_0_instance", async (state, config) => ({ _agentsmith_map_r_1_0: [[state.i, await graph_r_1_0_0.invoke(state, config)]] }), { timeout: { runTimeout: 3600000 } });
  builder.addNode("r_1_0_combine", (state) => {
    const updates = [...state._agentsmith_map_r_1_0].sort((a, b) => a[0] - b[0]).map(([, update]) => update);
    return { flag: updates.reduce((all, update) => all || update.flag, false), _agentsmith_map_r_1_0: new Overwrite([]) };
  });
  builder.addConditionalEdges("r_1_0_map", (state) => {
    const states = Array.from({ length: Math.max(0, Math.min(state.x, 3)) }, (_, index) => ({ ...visible(state), i: index }));
    return states.length ? states.map((item) => new Send("r_1_0_instance", item)) : "r_1_0_combine";
  }, ["r_1_0_instance", "r_1_0_combine"]);
  builder.addEdge("r_1_0_instance", "r_1_0_combine");
  builder.addNode("r_1_1_0_node", r_1_1_0_node, { timeout: { runTimeout: 3600000 } });
  builder.addNode("r_1_1_1_node", r_1_1_1_node, { timeout: { runTimeout: 3600000 } });
  builder.addNode("r_1_1_fork", () => ({}));
  builder.addNode("r_1_1_join", () => ({}));
  builder.addEdge("r_1_1_fork", "r_1_1_0_node");
  builder.addEdge("r_1_1_fork", "r_1_1_1_node");
  builder.addEdge(["r_1_1_0_node", "r_1_1_1_node"], "r_1_1_join");
  builder.addEdge("r_1_0_combine", "r_1_1_fork");
  builder.addEdge("r_0_node", "r_1_0_map");
  builder.addEdge(START, "r_0_node").addEdge("r_1_1_join", END);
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

const config = (thread) => ({ configurable: { thread_id: thread }, recursionLimit: 144, durability: "exit", maxConcurrency: 4 });

// One invocation: a state, with the interrupts it paused at.
async function run(payload, thread) {
  const result = await application.invoke(payload, config(thread));
  return { state: plain(result), interrupts: pending(result?.[INTERRUPT]) };
}

const CALLS = [{"flag": false, "text": "☃\u001b[0m\\a b  ​{\"a\": 1}a\n\tb\"nullhello\u001b[0m​中文{x}{\"a\": 1}​\u0000中文a ba\n\tb \u0000\"😀\\é\\a\n\tb</s>\r\na bhello\u001b[0m</s>中文\"☃\u001b[0ma\n\tb 中文\u0000\\null中文é中文\"☃\u0000\"\"\u001b[0mhello☃é\u001b[0m\u0000☃😀\" \\😀a bé{x}{x}\u001b[0mhelloé​{\"a\": 1}\u0000中文\r\na ba\n\tb\\a b{x}a\n\tb中文😀nulla b☃a b中文hello é😀😀\\hello​a b</s>{x}null​a\n\tb ​null  \\ 😀\"hello中文\\\r\n😀{\"a\": 1}a b中文éa\n\tbhello</s> ☃é\u0000\u0000a bhello\u001b[0ma b\u0000\\​ééa b\r\n ​éa bnull\u001b[0m中文 {\"a\": 1} \u0000\u0000​\\\r\n\r\n\r\n😀a ba b\\a\n\tbnull中文\r\n a ba b\u001b[0ma\n\tbhellonull{x}</s>{\"a\": 1}😀</s>a\n\tba ba ba\n\tbhello{\"a\": 1}</s>{\"a\": 1} ​😀中文</s>\u0000a\n\tb{\"a\": 1}a\n\tb {\"a\": 1}☃\\😀\u0000é</s></s>a b\u0000a\n\tb\u0000😀</s>\u001b[0ma\n\tb \u001b[0m☃é\u001b[0m😀\\☃☃😀{x}\u0000a\n\tb\u001b[0m中文\\hello\r\n\\\\énull\u0000a b\u001b[0m a\n\tb中文​a\n\tba b 中文{\"a\": 1}a\n\tb{\"a\": 1}\"\"a bnull\r\n \\😀☃😀  </s>\\hello\r\n​</s>☃helloa\n\tbhello\"\r\né \"中文​\"helloa\n\tb\r\n\\​null😀a\n\tb\r\n\u0000\\😀\u0000\u001b[0m☃\r\n😀中文😀</s></s>a\n\tb☃\r\n😀\r\n中文a\n\tb</s>\u0000\\é\"a b😀中文helloa\n\tba bhello a b中文​é ☃中文\r\na bnullhello\r\n\r\n\r\n\u001b[0m中文​ null a b​​ 中文hello😀中文hello​\"\u0000​null</s>\\\r\n\u001b[0m{x}\r\na b中文 \u001b[0m\u001b[0m</s>\u0000{x}a\n\tb​\u001b[0m\u0000helloa b</s>helloa ba b\u0000a b\u001b[0mé", "x": 3, "x2": 3}, {"flag": false, "text": "\u001b[0m", "x": -2147483648, "x2": 81}];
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
            if (!(item.id in answers) && !Object.keys(answers).length) answers[item.id] = reply(item.value.request);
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
const EXPECTED = {"outputs": [{"flag": true, "text": "☃\u001b[0m\\a b  ​{\"a\": 1}a\n\tb\"nullhello\u001b[0m​中文{x}{\"a\": 1}​\u0000中文a ba\n\tb \u0000\"😀\\é\\a\n\tb</s>\r\na bhello\u001b[0m</s>中文\"☃\u001b[0ma\n\tb 中文\u0000\\null中文é中文\"☃\u0000\"\"\u001b[0mhello☃é\u001b[0m\u0000☃😀\" \\😀a bé{x}{x}\u001b[0mhelloé​{\"a\": 1}\u0000中文\r\na ba\n\tb\\a b{x}a\n\tb中文😀nulla b☃a b中文hello é😀😀\\hello​a b</s>{x}null​a\n\tb ​null  \\ 😀\"hello中文\\\r\n😀{\"a\": 1}a b中文éa\n\tbhello</s> ☃é\u0000\u0000a bhello\u001b[0ma b\u0000\\​ééa b\r\n ​éa bnull\u001b[0m中文 {\"a\": 1} \u0000\u0000​\\\r\n\r\n\r\n😀a ba b\\a\n\tbnull中文\r\n a ba b\u001b[0ma\n\tbhellonull{x}</s>{\"a\": 1}😀</s>a\n\tba ba ba\n\tbhello{\"a\": 1}</s>{\"a\": 1} ​😀中文</s>\u0000a\n\tb{\"a\": 1}a\n\tb {\"a\": 1}☃\\😀\u0000é</s></s>a b\u0000a\n\tb\u0000😀</s>\u001b[0ma\n\tb \u001b[0m☃é\u001b[0m😀\\☃☃😀{x}\u0000a\n\tb\u001b[0m中文\\hello\r\n\\\\énull\u0000a b\u001b[0m a\n\tb中文​a\n\tba b 中文{\"a\": 1}a\n\tb{\"a\": 1}\"\"a bnull\r\n \\😀☃😀  </s>\\hello\r\n​</s>☃helloa\n\tbhello\"\r\né \"中文​\"helloa\n\tb\r\n\\​null😀a\n\tb\r\n\u0000\\😀\u0000\u001b[0m☃\r\n😀中文😀</s></s>a\n\tb☃\r\n😀\r\n中文a\n\tb</s>\u0000\\é\"a b😀中文helloa\n\tba bhello a b中文​é ☃中文\r\na bnullhello\r\n\r\n\r\n\u001b[0m中文​ null a b​​ 中文hello😀中文hello​\"\u0000​null</s>\\\r\n\u001b[0m{x}\r\na b中文 \u001b[0m\u001b[0m</s>\u0000{x}a\n\tb​\u001b[0m\u0000helloa b</s>helloa ba b\u0000a b\u001b[0mé", "x": 2147483647, "x2": 3, "flag2": "[\"\\\\a\\n\\tb\", \"\\\\a\\n\\tb\"]", "y": -1}, {"flag": false, "text": "\u001b[0m", "x": -2147483648, "x2": 81, "flag2": "[81, \"\\\\a\\n\\tb\", 81, \"\\\\a\\n\\tb\", \"\\\\a\\n\\tb\", 9007199254740991]", "y": 1}], "failure": null, "replies": {"r.0": 2, "r.1.1.0": 2, "r.1.1.1": 2}, "heap": []};
console.log("observed:", JSON.stringify(observed));
console.log("expected:", JSON.stringify(EXPECTED));
assert.equal(pyjson(observed), pyjson(EXPECTED), "the run differs from the expected one");
