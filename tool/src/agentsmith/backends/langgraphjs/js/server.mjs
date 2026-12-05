// The LangGraph.js side of α-Smith's bridge. It builds a lowered workflow as a LangGraph.js graph and runs
// it on request, one JSON line per message on stdin and stdout. Every payload, routing decision and map
// combination calls back to Python, which owns the semantics and the checks; this side only drives
// LangGraph.js the way an application does.
import { PythonFailure, python, serve } from "../../bridge.mjs";
import { prepareCoverage, takeCoverage } from "../../coverage.mjs";
import { BaseChatModel } from "@langchain/core/language_models/chat_models";
import { AIMessage, AIMessageChunk, HumanMessage, ToolMessage } from "@langchain/core/messages";
import { ChatGenerationChunk } from "@langchain/core/outputs";
import { tool } from "@langchain/core/tools";
import {
  Annotation, Command, DeltaChannel, END, INTERRUPT, InMemoryStore, MemorySaver, MessagesAnnotation, Overwrite, Send,
  START, StateGraph, entrypoint, getConfig, getStore, interrupt, task,
} from "@langchain/langgraph";
import { InMemoryCache } from "@langchain/langgraph-checkpoint";  // LangGraph.js's own cache, a dependency of it.
import { SqliteSaver } from "@langchain/langgraph-checkpoint-sqlite";
import { ToolNode, createReactAgent, toolsCondition } from "@langchain/langgraph/prebuilt";
import { z } from "zod";

// The program failures an error carries, as `contracts.failure_effects` reads them; null for others. A
// program failure LangGraph.js restored from a checkpoint, for an error handler that resumes or first
// runs after a restart, is a plain Error keeping the failure's name and message, which is its effect.
function effects(error) {
  if (error instanceof PythonFailure) return error.effects;
  if (error instanceof Error && error.name === "InjectedFailure") return [error.message];
  if (error instanceof AggregateError) {
    const children = error.errors.map(effects);
    return children.every((child) => child) ? [...new Set(children.flat())] : null;
  }
  return null;
}

const sleep = (seconds) => new Promise((resolve) => setTimeout(resolve, seconds * 1000));
const visible = (state) => Object.fromEntries(Object.entries(state).filter(([key, value]) =>
  !key.startsWith("_") && value !== undefined));  // Hidden channels are not fields.
const name = (node, suffix = "node") => `${node.uid.replaceAll(".", "_")}_${suffix}`;
const collect = (collected, reported) => reported === null ? [] : [...(collected ?? []), ...reported];
const channel = (node) => `_agentsmith_${node.op}_${node.uid.replaceAll(".", "_")}`;
const LOOPS = new Set(["repeat", "loop"]);
// A child graph's checkpointer: the parent's, one of its own per thread, or none.
const CHECKPOINTERS = { inherit: undefined, "per-thread": true, none: false };
// A timeout policy that never fires (milliseconds): each attempt then runs under LangGraph.js's watchdog.
const TIMEOUTS = { run: { runTimeout: 3600000 }, idle: { idleTimeout: 3600000 } };

// The cache an application gives LangGraph.js; Python counts its hits, misses and writes. The counts are reported
// without waiting and never fail an operation: LangGraph.js writes to its cache without awaiting the write, and a
// count that arrives after its run ended is refused, which must not become an unhandled rejection.
const count = (operation, items) => { python({ call: "cache", operation, items }).catch(() => {}); };
class ObservedCache extends InMemoryCache {
  async get(keys) {
    const values = await super.get(keys);
    count("hit", values.length);
    count("miss", keys.length - values.length);
    return values;
  }

  async set(pairs) {
    await super.set(pairs);
    count("set", pairs.length);
  }
}
const ATOMS = new Set(["add", "assign", "render", "length", "fail", "flaky", "request", "put", "get", "store",
                       "invoke", "model"]);

// A generated tool as an application declares one: typed parameters with their defaults. Its body,
// behind the agent's interceptor, runs in Python.
const TYPES = { int: () => z.number().int(), bool: () => z.boolean(), str: () => z.string() };
function generated(name, definition, run) {
  const schema = z.object(Object.fromEntries(Object.entries(definition.params).map(([key, type]) =>
    [key, key in definition.defaults ? TYPES[type]().default(definition.defaults[key]) : TYPES[type]()])));
  return tool(run, { name, description: "Generated deterministic tool.", schema });
}

// The model node's ToolNode. Its interceptor sees each call as the model made it, before the tool
// validates the arguments and fills defaults, and may rewrite them or answer the call itself, as
// `wrap_tool_call` does in Python. A failing tool answers the model with an error result; any other
// error, such as a violated contract, propagates, as `handle_tool_errors=(ToolFailure,)` does.
class InterceptingToolNode extends ToolNode {
  constructor(tools, uid) {
    super(tools, { handleToolErrors: false });
    this.uid = uid;
  }

  async runTool(call, config, state) {
    try {
      const intercepted = await python({ call: "intercept", uid: this.uid, name: call.name, args: call.args });
      if ("result" in intercepted) {
        const result = intercepted.result;
        return new ToolMessage({ status: "success", name: call.name, tool_call_id: call.id ?? "",
                                 content: typeof result === "string" ? result : JSON.stringify(result) });
      }
      return await super.runTool({ ...call, args: intercepted.args }, config, state);
    } catch (error) {
      if (error?.name !== "ToolFailure") throw error;
      return new ToolMessage({ status: "error", content: "error", name: call.name, tool_call_id: call.id ?? "" });
    }
  }
}

// A chat model replaying one script: Python derives every reply from the conversation it receives.
class ScriptedChatModel extends BaseChatModel {
  constructor(uid) {
    super({});
    this.uid = uid;
  }

  _llmType() { return "agentsmith-scripted"; }

  bindTools() { return this; }

  reply(messages) {
    return python({ call: "model", uid: this.uid, messages: messages.map(conversed) });
  }

  async _generate(messages) {
    const reply = await this.reply(messages);
    const message = typeof reply === "string" ? new AIMessage({ content: reply }) : new AIMessage({
      content: "", tool_calls: reply.map((call) => ({ id: call.id, name: call.name, args: call.args, type: "tool_call" })) });
    return { generations: [{ text: typeof reply === "string" ? reply : "", message }] };
  }
}

// The scripted model as a streaming provider: the answer streams per character (an empty one as one chunk), and each
// call streams its name and identity, then its JSON arguments per character, which LangChain merges. Invoked, it
// streams as well and returns the merged message, as a provider configured to stream does.
class StreamingChatModel extends ScriptedChatModel {
  async *_streamResponseChunks(messages, options, runManager) {
    const reply = await this.reply(messages);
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

const conversed = (message) => ({
  type: message.getType(), content: message.content, tool_calls: message.tool_calls ?? [],
  tool_call_id: message.tool_call_id ?? null, name: message.name ?? null, status: message.status ?? null,
});

// The agent loops a model node runs: the documented graph of a model node, a ToolNode and
// toolsCondition, or the prebuilt ReAct agent.
const AGENTS = {
  graph: (llm, tools, uid) => new StateGraph(MessagesAnnotation)
    .addNode("model", async (state, config) => ({ messages: [await llm.invoke(state.messages, config)] }))
    .addNode("tools", new InterceptingToolNode(tools, uid))
    .addEdge(START, "model").addConditionalEdges("model", toolsCondition, ["tools", END]).addEdge("tools", "model")
    .compile(),
  react: (llm, tools, uid) => createReactAgent({ llm, tools: new InterceptingToolNode(tools, uid) }),
};

function* walk(node) {
  yield node;
  for (const child of node.children) yield* walk(child);
}

// One lowered program: its graph, persistence and store, built as an application builds them.
class Workflow {
  constructor({ program, outputs, options }) {
    Object.assign(this, { program, outputs, options });
    this.caught = new Set();  // The failures recovery handlers caught, by name and message.
    // A graph hands its store batches of operations (`AsyncBatchedStore`); a batch with a put writes.
    this.store = this.slowed(new InMemoryStore(), ["batch"], (operations) => operations.some((item) => "value" in item));
    this.cache = options.cache ? new ObservedCache() : undefined;  // Shared by the calls, and kept by a restart.
    this.saver = this.checkpointer();
    try {
      this.graph = this.compile(program.root, null, this.saver);
    } catch (error) {
      this.close();
      throw error;
    }
  }

  checkpointer() {
    if (!this.options.checkpointer) return undefined;
    return this.slowed(this.options.saver === "sqlite" ? SqliteSaver.fromConnString(this.options.path)
                                                       : new MemorySaver(), ["put", "putWrites"]);
  }

  // A saver or store on slow storage: each call of one of its `writes` that `writing` accepts first waits,
  // while LangGraph.js's other work goes on.
  slowed(storage, writes, writing = () => true) {
    for (const write of this.options.storage_delay ? writes : []) {
      const original = storage[write].bind(storage);
      storage[write] = async (...args) => {
        if (writing(...args)) await sleep(this.options.storage_delay);
        return original(...args);
      };
    }
    return storage;
  }

  // A policy keyed on the fields the node's component reads, or undefined for LangGraph.js's default key. A key
  // function receives a node's input, or a task's arguments, of which the state is the first.
  cachePolicy(node) {
    if (this.options.cache_key !== "reads") return undefined;
    const reads = this.outputs.reads[node.uid], functional = this.options.authoring === "functional";
    return { keyFunc: ([input]) => {
      const state = functional ? input[0] : input;
      return JSON.stringify(reads.map((key) => state?.[key] ?? null));
    } };
  }

  restart() {  // A fresh graph over what was saved, as after a process restart.
    if (this.options.saver === "sqlite") {
      this.close();
      this.saver = this.checkpointer();
    }
    this.graph = this.compile(this.program.root, null, this.saver);
  }

  close() {  // Close the database a SQLite saver holds open; the store stays readable.
    if (this.saver?.db?.open) this.saver.db.close();
  }

  compile(root, output, checkpointer) {
    if (this.options.authoring === "functional") return new Functional(this).compile(checkpointer);
    const nodes = [...walk(this.program.root)];
    const fields = {};
    for (const key of this.outputs.final) fields[key] = Annotation();
    for (const item of nodes) {
      if (LOOPS.has(item.op)) fields[channel(item)] = Annotation();
      if (item.op === "map") {
        fields[item.params.index] = Annotation();
        // A map's instances report to one collector; reporting null starts a new collection. By option the
        // collector is a DeltaChannel, whose checkpoints keep its writes and replay them through the reducer.
        fields[channel(item)] = this.options.collector === "delta"
          ? () => new DeltaChannel((collected, reports) => reports.reduce(collect, collected))
          : Annotation({ reducer: collect, default: () => [] });
      }
    }
    const shown = {};
    for (const key of output ?? this.outputs.final) shown[key] = Annotation();
    const builder = new StateGraph({ stateSchema: Annotation.Root(fields), output: Annotation.Root(shown) });
    const [entry, exit] = new Lowering(this, builder).emit(root);
    builder.addEdge(START, entry).addEdge(exit, END);
    const breakpoints = this.options.breakpoints;
    const graph = builder.compile({
      checkpointer, store: this.store, ...(this.cache ? { cache: this.cache } : {}),
      ...(root === this.program.root && breakpoints === "before" ? { interruptBefore: "*" } : {}),
      ...(root === this.program.root && breakpoints === "after" ? { interruptAfter: "*" } : {}),
    });
    if (this.options.step_timeout) graph.stepTimeout = this.options.step_timeout * 1000;
    return graph;
  }

  config(thread) {
    return { configurable: { thread_id: thread }, recursionLimit: this.options.recursion_limit,
             ...(this.options.durability ? { durability: this.options.durability } : {}),
             ...(this.options.max_concurrency ? { maxConcurrency: this.options.max_concurrency } : {}),
             // An entrypoint takes its static interrupts per run, as Python's does.
             ...(this.options.authoring === "functional" && this.options.breakpoints !== "none"
               ? { [this.options.breakpoints === "before" ? "interruptBefore" : "interruptAfter"]: "*" } : {}) };
  }

  // One invocation: a call's state, a resumption, or null to continue; its result and pending interrupts.
  async invoke({ thread, input, resume }) {
    const payload = resume === undefined ? input : new Command({ resume });
    const config = this.config(thread);
    if (this.options.api === "invoke") {
      const result = await this.graph.invoke(payload, config);
      return { state: plain(result), interrupts: pending(result?.[INTERRUPT]) };
    }
    // Streams emit every state channel unless asked for the graph's output channels.
    const streamed = { ...config, outputKeys: this.graph.outputChannels };
    if (this.options.api === "stream_events_v3") {
      const run = await this.graph.streamEvents(payload, { ...streamed, version: "v3" });
      const state = plain(await run.output);
      return { state, interrupts: run.interrupts.map((item) => ({ id: item.interruptId, value: item.payload })) };
    }
    if (this.options.api === "stream_events_v2") {  // The root run's output, and the interrupts its chunks carry.
      let state = null, interrupts = [];
      for await (const event of this.graph.streamEvents(payload, { ...streamed, version: "v2" })) {
        if (event.parent_ids?.length) continue;
        if (event.event === "on_chain_stream" && event.data.chunk && INTERRUPT in event.data.chunk)
          interrupts = interrupts.concat(pending(event.data.chunk[INTERRUPT]));
        if (event.event === "on_chain_end") state = plain(event.data.output);
      }
      return { state, interrupts };
    }
    let state = null, interrupts = [];
    // The tasks mode tells the application of each task run that finished, which Python is told of as it streams,
    // so that a run the operation then fails in is reported too; every other mode is read as an application would.
    const modes = this.options.stream_modes === "all" ? STREAM_MODES : ["values", "tasks"];
    const stream = await this.graph.stream(payload, { ...streamed, streamMode: modes, subgraphs: true });
    for await (const [namespace, mode, data] of stream) {
      if (mode === "tasks") {
        if ("result" in data && data.error == null && !data.interrupts?.length)
          await python({ call: "report", name: data.name, run: [...namespace, data.id].join("/") });
      } else if (mode === "values" && namespace.length === 0) {  // A state, or the interrupts the run paused at.
        if (data && INTERRUPT in data) interrupts = interrupts.concat(pending(data[INTERRUPT]));
        else state = plain(data);
      }
    }
    return { state, interrupts };
  }

  async snapshot({ thread }) {
    const state = await this.graph.getState(this.config(thread));
    return { next: state.next, interrupts: pending(state.tasks.flatMap((task) => task.interrupts ?? [])) };
  }

  async heap({ addresses }) {
    const values = [];
    for (const address of addresses) {
      const item = await this.store.get(address.slice(0, -1), address.at(-1));
      values.push(item ? [address, item.value.value] : null);
    }
    return values.filter((value) => value !== null);
  }
}

const STREAM_MODES = ["values", "updates", "messages", "custom", "debug", "tasks", "checkpoints"];
const plain = (state) => state === null || state === undefined ? state :
  Object.fromEntries(Object.entries(state).filter(([key]) => key !== INTERRUPT));
const pending = (interrupts) => (interrupts ?? []).map((item) => ({ id: item.id, value: item.value }));

// The lowering of one graph: atoms become nodes calling back to Python, composites arrange them.
class Lowering {
  constructor(workflow, builder) {
    Object.assign(this, { workflow, builder, options: workflow.options });
  }

  emit(node) {
    return ATOMS.has(node.op) ? this.atom(node) : this[node.op](node);
  }

  addExit(exit) {
    this.add(exit, () => ({}), this.deferred());
  }

  add(name, action, options) {  // Without an option asked for, a node is added exactly as before any existed.
    return Object.keys(options).length ? this.builder.addNode(name, action, options) : this.builder.addNode(name, action);
  }

  deferred() {  // Join and exit nodes may wait until nothing else is pending.
    return this.options.defer ? { defer: true } : {};
  }

  timed() {  // Every node that runs a component may run under a timeout policy.
    return this.options.timeout ? { timeout: TIMEOUTS[this.options.timeout] } : {};
  }

  async payload(node, state, config) {
    const shown = visible(state);
    if (this.options.schedule) await sleep(await python({ call: "delay", uid: node.uid, state: shown }));
    const extra = {};
    const store = config.store;
    if (node.op === "request") extra.reply = interrupt({ request: node.uid });
    if (node.op === "put") {
      await store.put([node.params.namespace], node.params.key, { value: shown[node.params.src] });
    }
    if (node.op === "get") {
      const item = await store.get([node.params.namespace], node.params.key);
      if (item) extra.heap = item.value.value;
    }
    if (node.op === "store") {
      const namespace = node.uid.split(".");
      await store.put(namespace, "value", { value: shown[node.params.src] });
      extra.heap = (await store.get(namespace, "value")).value.value;
    }
    if (node.op === "invoke") {
      const call = node.params.call, name = `tool_${node.uid.replaceAll(".", "_")}`;
      const invoked = generated(name, call.tool, (args) => python({ call: "tool", uid: node.uid, name, args }));
      extra.result = await invoked.invoke(await python({ call: "arguments", uid: node.uid, state: shown }), config);
    }
    if (node.op === "model") {
      const agent = node.params.agent;
      const tools = agent.tools.map((item) => generated(item.name, item.definition,
        (args) => python({ call: "tool", uid: node.uid, name: item.name, args })));
      const model = this.options.model_stream ? new StreamingChatModel(node.uid) : new ScriptedChatModel(node.uid);
      const loop = AGENTS[this.options.agent](model, tools, node.uid);
      const prompt = await python({ call: "prompt", uid: node.uid, state: shown });
      const final = (await loop.invoke({ messages: [new HumanMessage(prompt)] }, config)).messages.at(-1);
      extra.answer = conversed(final);
    }
    return python({ call: "node", uid: node.uid, state: shown, ...extra });
  }

  atom(node) {
    const node_name = name(node);
    const cached = this.workflow.cache && this.workflow.outputs.cacheable.includes(node.uid)
      ? { cachePolicy: this.workflow.cachePolicy(node) ?? true } : {};
    this.add(node_name, (state, config) => this.payload(node, state, config), { ...cached, ...this.timed() });
    return [node_name, node_name];
  }

  route(at, update, successor, targets) {
    if (this.options.routing === "command") {
      this.builder.addNode(at, async (state) => {
        const written = update(state);
        return new Command({ update: written, goto: await successor({ ...state, ...written }) });
      }, { ends: targets });
    } else {
      this.builder.addNode(at, update);
      this.builder.addConditionalEdges(at, successor, targets);
    }
  }

  chosen(node, state) {
    return python({ call: "chosen", uid: node.uid, state: visible(state) });
  }

  sequence(node) {
    const [entry, middle] = this.emit(node.children[0]);
    const [next, exit] = this.emit(node.children[1]);
    this.builder.addEdge(middle, next);
    return [entry, exit];
  }

  parallel(node) {
    const branches = node.children.map((child) => this.emit(child));
    const [fork, join] = [name(node, "fork"), name(node, "join")];
    this.builder.addNode(fork, () => ({}));
    this.addExit(join);
    for (const [entry] of branches) this.builder.addEdge(fork, entry);
    this.builder.addEdge(branches.map(([, exit]) => exit), join);
    return [fork, join];
  }

  choice(node) {
    const [start, join] = [name(node, "choose"), name(node, "join")];
    const left = this.emit(node.children[0]), right = this.emit(node.children[1]);
    this.addExit(join);
    this.route(start, () => ({}), async (state) => (await this.chosen(node, state)) ? left[0] : right[0],
               [left[0], right[0]]);
    this.builder.addEdge(left[1], join).addEdge(right[1], join);
    return [start, join];
  }

  repeat(node) {
    const counter = channel(node);
    const [start, tick, done] = ["start", "tick", "done"].map((suffix) => name(node, suffix));
    const body = this.emit(node.children[0]);
    this.builder.addNode(start, () => ({ [counter]: 0 }));
    this.addExit(done);
    this.builder.addEdge(start, body[0]).addEdge(body[1], tick);
    this.route(tick, (state) => ({ [counter]: state[counter] + 1 }),
               (state) => state[counter] < node.params.count ? body[0] : done, [body[0], done]);
    return [start, done];
  }

  loop(node) {  // Enter and go round while the predicate holds and the count allows.
    const counter = channel(node);
    const [start, tick, done] = ["start", "tick", "done"].map((suffix) => name(node, suffix));
    const body = this.emit(node.children[0]);
    this.addExit(done);
    const proceed = async (state) =>
      state[counter] < node.params.count && await this.chosen(node, state) ? body[0] : done;
    this.route(start, () => ({ [counter]: 0 }), proceed, [body[0], done]);
    this.builder.addEdge(body[1], tick);
    this.route(tick, (state) => ({ [counter]: state[counter] + 1 }), proceed, [body[0], done]);
    return [start, done];
  }

  child(node) {  // A child graph of its own: the body of a subgraph, map, or composite retry or recovery.
    return this.workflow.compile(node, this.workflow.outputs.nodes[node.uid],
                                 CHECKPOINTERS[this.options.subgraph_checkpointer ?? "inherit"]);
  }

  map(node) {  // One task per instance runs the body's graph; the results join in index order.
    const body = node.children[0], collector = channel(node), graph = this.child(body);
    const [start, instance, combine] = ["map", "instance", "combine"].map((suffix) => name(node, suffix));
    // A collection is cleared by a null the reducer reads as a reset, or by an Overwrite bypassing the reducer.
    const cleared = () => this.options.reset === "overwrite" ? new Overwrite([]) : null;
    this.builder.addNode(start, () => ({ [collector]: cleared() }));
    this.add(instance, async (state, config) =>
      ({ [collector]: [[state[node.params.index], await graph.invoke(state, config)]] }), this.timed());
    this.add(combine, async (state) => {
      const updates = [...state[collector]].sort((a, b) => a[0] - b[0]).map(([, update]) => update);
      return { ...await python({ call: "combine", uid: node.uid, updates }), [collector]: cleared() };
    }, this.deferred());
    this.builder.addConditionalEdges(start, async (state) => {
      const states = await python({ call: "instances", uid: node.uid, state: visible(state) });
      return states.length ? states.map((item) => new Send(instance, item)) : combine;
    }, [instance, combine]);
    this.builder.addEdge(instance, combine);
    return [start, combine];
  }

  subgraph(node) {
    const [entry, exit] = [name(node), name(node, "return")];
    this.add(entry, this.child(node.children[0]), this.timed());
    this.builder.addEdge(entry, exit);
    this.addExit(exit);
    return [entry, exit];
  }

  materialize(node) {  // A node callable, or a compiled graph, for a single-node composite.
    return ATOMS.has(node.op) ? (state, config) => this.payload(node, state, config) : this.child(node);
  }

  // The body is one node whose error handler catches its declared failures: an atomic handler runs in
  // the error handler, and a composite one is routed to, its nodes beside the body's.
  recover(node) {
    const [body, handler] = node.children;
    const [entry, exit] = [name(node), name(node, "recover")];
    const caught = new Set(this.workflow.outputs.raises[body.uid]);
    const routed = ATOMS.has(handler.op) ? null : this.emit(handler);
    this.builder.addNode(entry, this.materialize(body), {
      ...this.timed(), retryPolicy: { maxAttempts: 1 }, ends: routed ? [exit, routed[0]] : [exit],
      errorHandler: async (state, error, config) => {
        // A restored failure whose effects its name and message do not tell, such as a group, is trusted if the
        // handler caught it before, as Python LangGraph's handler trusts the failure it checkpointed. An
        // undeclared failure propagates as a fresh error of the same identity, since LangGraph.js swallows
        // the very error it handed the handler.
        const failed = effects(error.error), seen = `${error.error?.name}:${error.error?.message}`;
        if (failed && failed.every((effect) => caught.has(effect))) this.workflow.caught.add(seen);
        else if (!this.workflow.caught.has(seen)) throw rethrown(error.error);
        if (routed) return new Command({ goto: routed[0] });
        return new Command({ update: await this.payload(handler, state, config), goto: exit });
      },
    });
    this.builder.addEdge(entry, exit);
    if (routed) this.builder.addEdge(routed[1], exit);
    this.addExit(exit);
    return [entry, exit];
  }

  retry(node) {  // Its attempts, without delay, on the body's declared failures only.
    const [entry, exit] = [name(node), name(node, "retried")];
    const declared = new Set(this.workflow.outputs.raises[node.children[0].uid]);
    this.builder.addNode(entry, this.materialize(node.children[0]), {
      ...this.timed(), retryPolicy: { maxAttempts: node.params.attempts, initialInterval: 0, jitter: false,
                     retryOn: (error) => (effects(error) ?? [null]).every((effect) => declared.has(effect)) },
    });
    this.builder.addEdge(entry, exit);
    this.addExit(exit);
    return [entry, exit];
  }
}

// The Functional API lowering: one task per node, a leaf running its payload and a composite evaluating its
// children's tasks as the entrypoint's own control flow, as Python's functional lowering does.
class Functional {
  constructor(workflow) {
    Object.assign(this, { workflow, options: workflow.options, lowering: new Lowering(workflow, null), tasks: {} });
  }

  // The contract's outputs of a composite whose children may write other fields too.
  only(node, state) {
    return Object.fromEntries(this.workflow.outputs.nodes[node.uid].map((key) => [key, state[key]]));
  }

  run(node, state) {
    return ATOMS.has(node.op) ? this.tasks[node.uid](state) : this.evaluate(node, state);
  }

  async evaluate(node, state) {
    const [first, second] = node.children;
    switch (node.op) {
      case "sequence": {
        const left = await this.run(first, state);
        return { ...left, ...await this.run(second, { ...state, ...left }) };
      }
      case "parallel":  // Both branches start from the same state, as tasks running side by side.
        return Object.assign({}, ...await Promise.all(node.children.map((child) => this.tasks[child.uid](state))));
      case "choice": {
        const taken = await this.lowering.chosen(node, state) ? first : second;
        return this.only(node, { ...state, ...await this.run(taken, state) });
      }
      case "repeat": {
        let updates = {};
        for (let index = 0; index < node.params.count; index++) {
          updates = { ...updates, ...await this.run(first, { ...state, ...updates }) };
        }
        return updates;
      }
      case "loop": {
        let current = { ...state };
        for (let index = 0; index < node.params.count && await this.lowering.chosen(node, current); index++) {
          current = { ...current, ...await this.run(first, current) };
        }
        return this.only(node, current);
      }
      case "recover": {  // The body's task is the failure boundary; the handler runs outside the catch.
        let update = null;
        try {
          update = await this.tasks[first.uid](state);
        } catch (error) {
          const caught = new Set(this.workflow.outputs.raises[first.uid]);
          const failed = effects(error);
          if (!failed || !failed.every((effect) => caught.has(effect))) throw error;
        }
        if (update === null) update = await this.run(second, state);
        return this.only(node, { ...state, ...update });
      }
      case "retry":  // The retry's own task carries the policy and evaluates the body.
      case "subgraph":
        return this.tasks[node.op === "retry" ? node.uid : first.uid](state);
      case "map": {
        const items = await python({ call: "instances", uid: node.uid, state: visible(state) });
        const updates = await Promise.all(items.map((item) => this.tasks[first.uid](item)));
        return python({ call: "combine", uid: node.uid, updates });
      }
    }
    throw new Error(`no functional lowering of ${node.op}`);
  }

  define(node) {
    const leaf = ATOMS.has(node.op);
    const body = node.op === "retry" ? (state) => this.run(node.children[0], state) : (state) => this.evaluate(node, state);
    const run = leaf ? (state) => this.lowering.payload(node, state, { ...getConfig(), store: getStore() }) : body;
    const cached = leaf && this.workflow.cache && this.workflow.outputs.cacheable.includes(node.uid);
    const declared = new Set(node.op === "retry" ? this.workflow.outputs.raises[node.children[0].uid] : []);
    this.tasks[node.uid] = task({
      name: name(node), ...(cached ? { cachePolicy: this.workflow.cachePolicy(node) ?? {} } : {}),
      ...(this.options.timeout ? { timeout: TIMEOUTS[this.options.timeout] } : {}),
      ...(node.op === "retry" ? { retry: { maxAttempts: node.params.attempts, initialInterval: 0, jitter: false,
        retryOn: (error) => (effects(error) ?? [null]).every((effect) => declared.has(effect)) } } : {}),
    }, run);
  }

  compile(checkpointer) {
    for (const node of walk(this.workflow.program.root)) this.define(node);
    const root = this.workflow.program.root;
    const workflow = entrypoint({
      name: "workflow", checkpointer, store: this.workflow.store,
      ...(this.workflow.cache ? { cache: this.workflow.cache } : {}),
    }, async (state) => {  // The graph's output channels: the final state's fields.
      const current = { ...state, ...await this.run(root, state) };
      return Object.fromEntries(this.workflow.outputs.final.map((key) => [key, current[key]]));
    });
    if (this.options.step_timeout) workflow.stepTimeout = this.options.step_timeout * 1000;
    return workflow;
  }
}

// An error of the same identity as `error`: the same Python failure, or a JavaScript error of the same
// name, message, stack and cause.
function rethrown(error) {
  if (error instanceof PythonFailure) return new PythonFailure(error);
  if (!(error instanceof Error)) return error;
  const copy = error instanceof AggregateError ? new AggregateError(error.errors, error.message) : new Error(error.message);
  return Object.assign(copy, { name: error.name, stack: error.stack, cause: error.cause });
}

// An error as Python rebuilds it: the token of a Python failure, or the JavaScript error's own tree.
function serialized(error) {
  if (!(error instanceof Error)) return { name: typeof error, message: String(error) };
  return {
    name: error.name, message: error.message,
    ...(error instanceof PythonFailure ? { token: error.token } : {}),
    ...(error.cause ? { cause: serialized(error.cause) } : {}),
    ...(error instanceof AggregateError ? { errors: error.errors.map(serialized) } : {}),
  };
}

let workflow = null;
const OPS = {
  coverage_prepare: prepareCoverage,
  coverage: takeCoverage,
  build: (args) => { workflow?.close(); workflow = new Workflow(args); return null; },
  restart: () => { workflow.restart(); return null; },
  invoke: (args) => workflow.invoke(args),
  snapshot: (args) => workflow.snapshot(args),
  heap: (args) => workflow.heap(args),
  close: () => { workflow?.close(); return null; },
};

serve(OPS, serialized);
