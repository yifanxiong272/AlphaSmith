// A test case of α-Smith on langgraphjs 1.5.3: crash.
// Observed: agentsmith.backends.langgraphjs.bridge.JsError.Error: Error: BUG: multiple returns found for task r_0_0_0_0_1_node__78dcf092-83d7-5271-8492-dc280cfb09c0

import { BaseChatModel } from "@langchain/core/language_models/chat_models";
import { AIMessage, HumanMessage, ToolMessage } from "@langchain/core/messages";
import { tool } from "@langchain/core/tools";
import { Command, INTERRUPT, InMemoryStore, entrypoint, getConfig, getStore, interrupt, task } from "@langchain/langgraph";
import { InMemoryCache } from "@langchain/langgraph-checkpoint";
import { SqliteSaver } from "@langchain/langgraph-checkpoint-sqlite";
import { ToolNode, createReactAgent } from "@langchain/langgraph/prebuilt";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { z } from "zod";

const REPLIES = {"r.0.0.0.0.0.0": [-38, -3], "r.0.0.0.0.0.1": [{"answer": [{"field": "flag"}], "turns": []}, {"answer": [{"field": "flag"}, {"field": "flag"}], "turns": []}]};  // What the environment answers each node, in order, cycling.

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

const store = new InMemoryStore();
const cache = new InMemoryCache();
const directory = fs.mkdtempSync(path.join(os.tmpdir(), "agentsmith-"));

const r_0_0_0_0_0_1_t0 = tool(({  }) => String(9007199254740991), {
  name: "t0", description: "Generated deterministic tool.", schema: z.object({  }),
});

const r_0_0_0_0_0_1_t1 = tool(({  }) => -40 + 0, {
  name: "t1", description: "Generated deterministic tool.", schema: z.object({  }),
});

async function r_0_0_0_0_0_0_node(state, config) {
  state = visible(state);
  return { x: interrupt({ request: "r.0.0.0.0.0.0" }) };
}

async function r_0_0_0_0_0_1_node(state, config) {
  state = visible(state);
  const script = REPLIES["r.0.0.0.0.0.1"][(seen["r.0.0.0.0.0.1"] ?? 0) % REPLIES["r.0.0.0.0.0.1"].length];
  const returns = { t0: "str", t1: "int" };
  const model = new Scripted(script, returns);
  const agent = createReactAgent({ llm: model, tools: new InterceptingToolNode([r_0_0_0_0_0_1_t0, r_0_0_0_0_0_1_t1], "zero", returns) });
  const prompt = new HumanMessage(pyjson({ flag: state.flag, x: state.x }));
  const answer = (await agent.invoke({ messages: [prompt] }, config)).messages.at(-1).content;
  seen["r.0.0.0.0.0.1"] = (seen["r.0.0.0.0.0.1"] ?? 0) + 1;
  return { flag3: typeof answer === "string" ? answer : answer.map((block) => block.text).join("") };
}

async function r_0_0_0_0_1_node(state, config) {
  state = visible(state);
  return { flag2: 0 };
}

async function r_0_0_1_0_node(state, config) {
  state = visible(state);
  return { flag2: [...state.flag3].length };
}

const r_0_task = task({ name: "r_0_node", timeout: { idleTimeout: 3600000 } }, (state) => r_0_evaluated(state));

const r_0_0_0_0_0_task = task({ name: "r_0_0_0_0_0_node", timeout: { idleTimeout: 3600000 } }, (state) => r_0_0_0_0_0_evaluated(state));

const r_0_0_0_0_0_0_task = task({ name: "r_0_0_0_0_0_0_node", timeout: { idleTimeout: 3600000 } }, (state) => r_0_0_0_0_0_0_node(state, { ...getConfig(), store: getStore() }));

const r_0_0_0_0_0_1_task = task({ name: "r_0_0_0_0_0_1_node", timeout: { idleTimeout: 3600000 } }, (state) => r_0_0_0_0_0_1_node(state, { ...getConfig(), store: getStore() }));

const r_0_0_0_0_1_task = task({ name: "r_0_0_0_0_1_node", cachePolicy: { keyFunc: ([input]) => JSON.stringify([].map((key) => input[0]?.[key] ?? null)) }, timeout: { idleTimeout: 3600000 } }, (state) => r_0_0_0_0_1_node(state, { ...getConfig(), store: getStore() }));

const r_0_0_1_0_task = task({ name: "r_0_0_1_0_node", cachePolicy: { keyFunc: ([input]) => JSON.stringify(["flag3"].map((key) => input[0]?.[key] ?? null)) }, timeout: { idleTimeout: 3600000 } }, (state) => r_0_0_1_0_node(state, { ...getConfig(), store: getStore() }));

async function r_evaluated(state) {
  return r_0_task(state);
}

async function r_0_evaluated(state) {
  let updates = {};
  for (let index = 0; index < 2; index++) {
    updates = { ...updates, ...await r_0_0_evaluated({ ...state, ...updates }) };
  }
  return updates;
}

async function r_0_0_evaluated(state) {
  const left = await r_0_0_0_evaluated(state);
  return { ...left, ...await r_0_0_1_evaluated({ ...state, ...left }) };
}

async function r_0_0_0_evaluated(state) {
  let updates = {};
  for (let index = 0; index < 1; index++) {
    updates = { ...updates, ...await r_0_0_0_0_evaluated({ ...state, ...updates }) };
  }
  return updates;
}

async function r_0_0_0_0_evaluated(state) {
  return Object.assign({}, ...await Promise.all([r_0_0_0_0_0_task(state), r_0_0_0_0_1_task(state)]));
}

async function r_0_0_0_0_0_evaluated(state) {
  const left = await r_0_0_0_0_0_0_task(state);
  return { ...left, ...await r_0_0_0_0_0_1_task({ ...state, ...left }) };
}

async function r_0_0_1_evaluated(state) {
  return r_0_0_1_0_task(state);
}

function compile_r(checkpointer) {
  const workflow = entrypoint({ name: "workflow", checkpointer, store, cache }, async (state) => {
    const current = { ...state, ...await r_evaluated(state) };
    return only(["flag", "flag2", "flag3", "x"], current);
  });
  workflow.stepTimeout = 3600000;
  return workflow;
}

let saver = SqliteSaver.fromConnString(path.join(directory, "checkpoints.sqlite"));
let application = compile_r(saver);

const config = (thread) => ({ configurable: { thread_id: thread }, recursionLimit: 336, durability: "exit", maxConcurrency: 4, interruptBefore: "*" });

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

const CALLS = [{"flag": false, "x": 0}];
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
const EXPECTED = {"outputs": [{"flag": false, "x": -3, "flag3": "[false, false]", "flag2": 14}], "failure": null, "replies": {"r.0.0.0.0.0.0": 2, "r.0.0.0.0.0.1": 2}, "heap": []};
console.log("observed:", JSON.stringify(observed));
console.log("expected:", JSON.stringify(EXPECTED));
assert.equal(pyjson(observed), pyjson(EXPECTED), "the run differs from the expected one");
