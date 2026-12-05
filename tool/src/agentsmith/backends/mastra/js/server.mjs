// The Mastra side of α-Smith's bridge. It builds a lowered program as Mastra workflows and runs it on request,
// one JSON line per message on stdin and stdout. Every payload, routing decision, join and map combination calls
// back to Python, which owns the semantics and the checks; this side only drives Mastra the way an application does.
import { PythonFailure, python, serve } from "../../bridge.mjs";
import { prepareCoverage, takeCoverage } from "../../coverage.mjs";
import { Agent } from "@mastra/core/agent";
import { Mastra } from "@mastra/core/mastra";
import { InMemoryStore } from "@mastra/core/storage";
import { createTool } from "@mastra/core/tools";
import * as defaultEngine from "@mastra/core/workflows";
import { getWorkflowSuspendedSteps, rehydrateWorkflow, toStorableGraph } from "@mastra/core/workflows";
import * as eventedEngine from "@mastra/core/workflows/evented";
import { LibSQLStore } from "@mastra/libsql";
import { z } from "zod";

// The program failures an error carries, as `contracts.failure_effects` reads them; null for others. Mastra hands
// a failed run's error back as a plain object keeping its name, message and the token Python gave it.
function effects(error) {
  if (error?.effects) return error.effects;
  if (error?.name === "InjectedFailure") return [error.message];
  return null;
}

const sleep = (seconds) => new Promise((resolve) => setTimeout(resolve, seconds * 1000));
const visible = (state) => Object.fromEntries(Object.entries(state ?? {}).filter(([key, value]) =>
  !key.startsWith("_") && value !== undefined));  // Reserved fields are not the program's.
const hidden = (state) => Object.fromEntries(Object.entries(state ?? {}).filter(([key]) => key.startsWith("_")));
const rounds = (node) => `_rounds_${node.uid.replaceAll(".", "_")}`;  // A dynamic workflow's loop counter.
const name = (node, suffix = "step") => `${node.uid.replaceAll(".", "_")}_${suffix}`;
const cell = (address) => JSON.stringify(address);  // A heap cell's key in the workflow state.
const ATOMS = new Set(["add", "assign", "render", "length", "fail", "flaky", "request", "put", "get", "store",
                       "invoke", "model"]);
const STATE = z.record(z.string(), z.any());
// A processor leaving the agent's messages, steps and streamed parts as they are.
const PASS_THROUGH = {
  id: "pass-through",
  processInput: async ({ messages }) => messages,
  processInputStep: async () => ({}),
  processOutputStream: async ({ part }) => part,
  processOutputStep: async ({ messages }) => messages,
  processOutputResult: async ({ messages }) => messages,
};
const LOOSE = z.object({}).passthrough();  // A tool step's object that is not a state: branch outputs, a mapping's.
// What a step that suspends declares, by option, as its suspend payload and its resume data (`suspendSchema`,
// `resumeSchema`): a request's pause and its reply, a model's pending tool call and its approval, and a step running a
// nested run the run's pauses it forwards and the resume of one, which reaches the step it names.
const FORWARDED = z.object({ request: z.string().optional(), approval: z.boolean(), path: z.array(z.string()),
                             wrap: z.array(z.array(z.string())) });
const PAUSES = {
  request: { suspendSchema: z.object({ request: z.string() }), resumeSchema: z.object({ value: z.number().int() }) },
  model: { suspendSchema: z.object({ request: z.string(), approval: z.object({ runId: z.string(),
                                                                            toolCallId: z.string() }) }),
           resumeSchema: z.object({ approve: z.boolean() }) },
  nested: { suspendSchema: z.object({ nested: z.string(), workflow: z.string(), phase: z.enum(["body", "handler"]),
                                      base: STATE, writes: STATE, start: STATE, forwarded: z.array(FORWARDED) }),
            resumeSchema: z.object({ step: z.array(z.string()), data: z.any() }) },
};

// A generated tool as an application declares one: typed parameters with their defaults; its body runs in Python.
const TYPES = { int: () => z.number().int(), bool: () => z.boolean(), str: () => z.string() };
// A model's tool leaves its defaults to the body, which takes them after the interceptor saw the call as made.
function generated(id, definition, run, defaults = true) {
  const typed = (key, type) => !(key in definition.defaults) ? TYPES[type]()
    : defaults ? TYPES[type]().default(definition.defaults[key]) : TYPES[type]().optional();
  const params = Object.entries(definition.params).map(([key, type]) => [key, typed(key, type)]);
  const schema = z.object(Object.fromEntries(params));
  return createTool({ id, description: "Generated deterministic tool.", inputSchema: schema, execute: run });
}

// A model replaying one script through the AI SDK's model interface (LanguageModelV2): Python derives each turn from
// the conversation the agent sends. Streamed, the answer comes per character and each call as a whole part.
const conversed = (message) => {
  const parts = typeof message.content === "string" ? [{ type: "text", text: message.content }] : message.content;
  const text = parts.filter((part) => part.type === "text").map((part) => part.text).join("");
  if (message.role === "tool") {
    return parts.filter((part) => part.type === "tool-result").map((part) => {
      const { type, value } = part.output ?? {};
      return { type: "tool", content: typeof value === "string" ? value : JSON.stringify(value), tool_calls: [],
               tool_call_id: part.toolCallId, name: part.toolName,
               status: type?.startsWith("error") ? "error" : "success" };
    });
  }
  const calls = parts.filter((part) => part.type === "tool-call").map((part) => ({
    id: part.toolCallId, name: part.toolName,
    args: typeof part.input === "string" ? JSON.parse(part.input) : part.input }));
  return [{ type: { user: "human", assistant: "ai", system: "system" }[message.role], content: text, tool_calls: calls,
            tool_call_id: null, name: null, status: null }];
};
function scripted(uid) {
  const usage = { inputTokens: 0, outputTokens: 0, totalTokens: 0 };
  const turn = async (options) => {
    const reply = await python({ call: "model", uid, messages: options.prompt.flatMap(conversed) });
    if (typeof reply === "string") return { content: [{ type: "text", text: reply }], finishReason: "stop" };
    return { content: reply.map((call) => ({ type: "tool-call", toolCallId: call.id, toolName: call.name,
                                             input: JSON.stringify(call.args) })), finishReason: "tool-calls" };
  };
  return {
    specificationVersion: "v2", provider: "agentsmith", modelId: "scripted", supportedUrls: {},
    async doGenerate(options) { return { ...await turn(options), usage, warnings: [] }; },
    async doStream(options) {
      const { content, finishReason } = await turn(options);
      const parts = [{ type: "stream-start", warnings: [] }];
      for (const part of content) {
        if (part.type !== "text") { parts.push(part); continue; }
        parts.push({ type: "text-start", id: "0" });
        for (const piece of [...part.text]) parts.push({ type: "text-delta", id: "0", delta: piece });
        parts.push({ type: "text-end", id: "0" });
      }
      parts.push({ type: "finish", finishReason, usage });
      const stream = new ReadableStream({ start(controller) {
        parts.forEach((part) => controller.enqueue(part));
        controller.close();
      } });
      return { stream };
    },
  };
}

// How to resume the suspended step at `path` with `data`; a step forwarding a nested run's pauses passes the inner
// step and its data on in the same form.
const resumeOf = (path, data) => ({ step: path, resumeData: data });

// One lowered program: its workflows registered on a Mastra over the case's storage, built again on a restart.
class Program {
  constructor({ program, outputs, options }) {
    Object.assign(this, { program, outputs, options });
    this.engine = options.engine === "evented" ? eventedEngine : defaultEngine;
    this.storage = options.storage === "libsql" ? this.libsql() : new InMemoryStore();
    this.slowed = new WeakSet();  // Storages whose writes wait, by option.
    this.finished = new Map();  // By run id, what the program's onFinish callback last received.
    this.heap = {};  // The workflow state the last run ended with, which the next call starts from.
    this.store = new Map();  // The application's own store, kept across calls and restarts, by option the heap.
  }

  libsql() {
    return new LibSQLStore({ id: "agentsmith", url: `file:${this.options.path}` });
  }

  async boot() {  // The workflows, and a Mastra holding them, as an application starts.
    await this.mastra?.stopWorkers?.();
    await this.slow(this.storage);
    this.workflows = {};
    this.agents = {};  // Model nodes' agents, registered so that a run awaiting approval resumes from the storage.
    this.tools = {};  // A dynamic workflow's steps, as tools it refers to by id.
    this.paths = {};  // Each atom's step path from the program's workflow, through the nested workflows around it.
    const lowering = new Lowering(this);
    lowering.flow(this.program.root, "program", false);
    const dynamic = this.options.definition !== "code";
    this.mastra = new Mastra({ workflows: dynamic ? {} : this.workflows, agents: this.agents, tools: this.tools,
                               storage: this.storage, logger: false });
    if (dynamic) {  // Stored as an application stores them, once; nested workflows before the workflows using them.
      // The state's JSON Schema allowing undeclared fields explicitly (`additionalProperties: true`), or by option as
      // zod exports it (`additionalProperties: {}`) with the heap any object.
      const exported = z.toJSONSchema(lowering.schema, { io: "input" }), open = this.options.schemas === "open";
      const schema = open ? { ...exported, additionalProperties: true } : exported;
      const heap = open ? { type: "object", additionalProperties: true } : { type: "object" };
      this.graphs ??= Object.values(this.workflows).map((workflow) => ({
        id: workflow.id, inputSchema: schema, outputSchema: schema, stateSchema: heap,
        graph: toStorableGraph(workflow.stepGraph) }));
      if (this.options.definition === "rehydrated") {
        for (const graph of this.graphs) {
          const { workflow } = await rehydrateWorkflow(graph, this.mastra, { engineType: this.options.engine });
          this.mastra.addWorkflow(workflow);
        }
      } else if (!this.stored) {  // Mastra keeps them in its storage and loads them as it starts its workers.
        await this.mastra.addDynamicWorkflows(this.graphs);
        this.stored = true;
      }
    }
    if (this.options.engine === "evented" || this.options.definition === "stored") await this.mastra.startWorkers();
  }

  // Storage on a slow disk, by option: each write of a run's snapshot, results or state first waits, while Mastra's
  // other work goes on.
  async slow(storage) {
    if (!this.options.storage_delay || this.slowed.has(storage)) return;
    this.slowed.add(storage);
    const workflows = await storage.getStore("workflows");
    for (const write of ["persistWorkflowSnapshot", "updateWorkflowResults", "updateWorkflowState"]) {
      const original = workflows[write].bind(workflows);
      workflows[write] = async (...args) => {
        await sleep(this.options.storage_delay);
        return original(...args);
      };
    }
  }

  async restart() {  // A fresh Mastra over what was saved, as after a process restart.
    await this.close();
    if (this.options.storage === "libsql") this.storage = this.libsql();
    await this.boot();
  }

  async close() {  // Its workers stopped and its database file's connections released; the InMemoryStore is shared.
    await this.mastra?.stopWorkers?.();
    if (this.options.storage === "libsql") await this.storage.close();
  }

  workflow(id) {
    return this.mastra.getWorkflow(id);
  }

  // A run's outcome as the driver reads it: its state, the pauses it waits on, or the error it failed with.
  async outcome(result, runId) {
    if (this.options.api === "stream") {  // Read to its end, as an application streaming a run does, then its result.
      for await (const _ of result.fullStream) { /* every chunk */ }
      result = await result.result;
    }
    // By option, the run as onFinish received it, or once settled as the storage kept it, which holds no state: its
    // state is then the returned one, and only then.
    const settled = ["success", "failed"].includes(result.status);
    const program = this.workflow("program");
    const reported = this.options.outcome === "callbacks" ? this.finished.get(runId)
      : this.options.outcome === "stored" && settled ? await program.getWorkflowRunById(runId) : result;
    this.finished.delete(runId);
    if (reported?.status !== result.status) {
      throw Object.assign(new Error(`the run ended ${result.status}, ${this.options.outcome} ${reported?.status}`),
                          { name: "RunStatus" });
    }
    const state = this.options.outcome === "stored" ? result.state : reported.state;
    result = { ...result, result: reported.result, error: reported.error, state };
    if (result.state) this.heap = result.state;  // A failed run keeps what it wrote too.
    if (result.status === "failed") {  // Kept for a resume of the failure, by time travel to the failed atom's step.
      const failed = (effects(result.error) ?? [])[0]?.replace(/:user$/, "");
      this.failed = { runId, step: this.paths[failed] ?? Object.entries(result.steps ?? {})
        .filter(([, step]) => step?.status === "failed").map(([id]) => id)[0] };
      throw rethrown(result.error);
    }
    // Its pauses as the run returned them, or by option as the storage keeps them, each with the step its resume
    // label names, if any.
    if (result.status === "suspended") {
      if (this.options.pauses !== "returned") {
        const stored = getWorkflowSuspendedSteps(await program.getWorkflowRunById(runId));
        return { status: "suspended", runId, pending: stored.flatMap((step) => {
          const [label] = Object.values(step.resumeLabels ?? {});
          return pauses(step.path, step.suspendPayload).map((pause) => ({ ...pause, target: label && [label.stepId] }));
        }) };
      }
      return { status: "suspended", runId, pending: suspensions(result) };
    }
    if (result.status !== "success") {
      throw Object.assign(new Error(`run ended ${result.status}`), { name: "RunStatus" });
    }
    return { status: "success", runId, state: visible(result.result) };
  }

  async start({ input }) {
    const run = await this.workflow("program").createRun();
    const args = { inputData: input, initialState: this.heap, outputOptions: { includeState: true } };
    const result = this.options.api === "stream" ? run.stream(args) : await run.start(args);
    return this.outcome(result, run.runId);
  }

  async resume({ runId, step, data }) {
    const run = await this.workflow("program").createRun({ runId });
    const args = { ...resumeOf(step, data), outputOptions: { includeState: true } };
    const result = this.options.api === "stream" ? run.resumeStream(args) : await run.resume(args);
    return this.outcome(result, runId);
  }

  async timeTravel() {  // Resume the failed run from its failed step, keeping what completed.
    const { runId, step } = this.failed;
    const run = await this.workflow("program").createRun({ runId });
    const args = { step, outputOptions: { includeState: true } };
    const result = this.options.api === "stream" ? run.timeTravelStream(args) : await run.timeTravel(args);
    return this.outcome(result, runId);
  }

  cells({ addresses }) {
    const cells = this.options.heap === "store" ? Object.fromEntries(this.store) : this.heap;
    return addresses.filter((address) => cell(address) in cells).map((address) => [address, cells[cell(address)]]);
  }
}

// The cells of `after` that differ from `before`.
const changed = (before, after) => Object.fromEntries(Object.entries(after).filter(([key, value]) =>
  JSON.stringify(before?.[key]) !== JSON.stringify(value)));

// The pauses of a suspended run as it returned them.
const suspensions = (result) =>
  result.suspended.flatMap((path) => pauses(path, result.steps?.[path[0]]?.suspendPayload));

// The pauses behind a suspended step: a request's own, or those a forwarding step carries, each with the resume
// data that reaches it from the step at `path`.
function pauses(path, payload) {
  if (payload?.forwarded) return payload.forwarded.map((item) => ({ ...item, path, wrap: [item.path, ...item.wrap] }));
  return [{ request: payload?.request, approval: Boolean(payload?.approval), path, wrap: [] }];
}

// The lowering of one program: atoms become steps calling back to Python, composites arrange them.
class Lowering {
  constructor(program) {
    Object.assign(this, { program, options: program.options, engine: program.engine });
    this.prefix = [];  // The nested workflows, used as steps, around the steps being built.
    // Per model node, its current run: a failure of a tool other than its own fails the node. A node's runs never
    // overlap, since a model consumes replies and so no map body holds one.
    this.runs = new Map();
    this.dynamic = this.options.definition !== "code";
    // A dynamic workflow's state as its schema declares it: the program's fields, and its loops' rounds.
    const nodes = [], walk = (node) => { nodes.push(node); node.children.forEach(walk); };
    walk(program.program.root);
    this.schema = z.object(Object.fromEntries([
      ...Object.entries(program.outputs.fields ?? {}).map(([field, type]) => [field, TYPES[type]().optional()]),
      ...nodes.filter((node) => ["repeat", "loop"].includes(node.op))
        .map((node) => [rounds(node), z.number().optional()]),
    ])).passthrough();
  }

  // A workflow as the lowering builds them: on the program's state, validating inputs by option, and retrying a step
  // that retries, `retries` times unless it says otherwise, after the configured delay.
  workflow(id, retries = 0) {
    const finished = id === "program" && this.options.outcome === "callbacks"
      ? { onFinish: (result) => { this.program.finished.set(result.runId, result); } } : {};
    // Snapshots persisted at every step, or by option only once a run settles (`shouldPersistSnapshot`).
    const persisted = this.options.persistence === "settled"
      ? { shouldPersistSnapshot: ({ workflowStatus }) => !["running", "pending"].includes(workflowStatus) } : {};
    return this.engine.createWorkflow({ id, inputSchema: STATE, outputSchema: STATE, stateSchema: STATE,
                                       options: { validateInputs: this.options.validation, ...finished, ...persisted },
                                       retryConfig: { attempts: retries, delay: this.options.retry_delay } });
  }

  register(workflow) {  // A committed workflow, registered under its id.
    this.program.workflows[workflow.id] = workflow;
    return workflow;
  }

  // A workflow of its own running `node`: a step of the workflow around it, or not.
  flow(node, id, nested = true, retries = 0) {
    if (nested) this.prefix.push(id);
    const workflow = this.chain(this.workflow(id, retries), node).commit();
    if (nested) this.prefix.pop();
    return this.register(workflow);
  }

  // A step running `node`: an atom's own step, or a composite's workflow used as a step.
  step(node) {
    return ATOMS.has(node.op) ? this.atom(node) : this.flow(node, name(node, "flow"));
  }

  chain(builder, node) {
    if (ATOMS.has(node.op)) return builder.then(this.atom(node));
    return this[node.op](builder, node);
  }

  // A step running `execute`, or in a dynamic workflow a step of a tool registered under its id, whose execution
  // context carries the workflow's.
  create(id, execute, extra = {}) {
    if (!this.dynamic) {
      return this.engine.createStep({ id, inputSchema: STATE, outputSchema: STATE, stateSchema: STATE,
                                      resumeSchema: z.any(), execute, ...extra });
    }
    // A state, or the schema the step declares: an object as it is, a map's instances as states, and anything else
    // (the outputs of branches, a mapping) as an object.
    const declared = (schema) => !schema ? this.schema : schema instanceof z.ZodObject ? schema
      : schema instanceof z.ZodArray ? z.array(this.schema) : LOOSE;
    const { retries, inputSchema, outputSchema, suspendSchema, resumeSchema } = extra;
    const tool = createTool({
      id, description: id, inputSchema: declared(inputSchema), outputSchema: declared(outputSchema),
      suspendSchema, resumeSchema,
      execute: (inputData, { workflow, writer }) => execute({
        inputData, state: workflow.state, setState: workflow.setState, resumeData: workflow.resumeData,
        suspendData: workflow.suspendPayload, suspend: workflow.suspend, writer }) });
    this.program.tools[id] = tool;
    return this.engine.createStep(tool, retries ? { retries } : {});
  }

  atom(node, retries = 0) {
    if (node.op === "model" && this.options.model_step === "agent_step") return this.agentStep(node);
    this.program.paths[node.uid] = [...this.prefix, name(node)];
    if (node.op === "model") this.program.agents[name(node, "agent")] = this.agent(node);
    return this.create(name(node), (params) => this.payload(node, params),
                       { ...(retries ? { retries } : {}), ...this.paused(node.op) });
  }

  paused(kind) {  // By option, the suspend payload and resume data a step of this kind declares.
    return this.options.pause_schemas ? PAUSES[kind] ?? {} : {};
  }

  label(node) {  // By option, a pause carries its node as its resume label.
    return this.options.pauses === "labels" ? { resumeLabel: node.uid } : undefined;
  }

  // A component's step starting on `inputData`: the program's fields of it, after the schedule's wait and, by option,
  // a progress event written into the run's stream, as an application reporting progress does.
  async enter(node, inputData, writer) {
    const shown = visible(inputData);
    if (this.options.schedule) await sleep(await python({ call: "delay", uid: node.uid, state: shown }));
    if (this.options.writer) await writer?.write({ type: "progress", uid: node.uid });
    return shown;
  }

  async payload(node, { inputData, state, setState, resumeData, suspendData, suspend, writer }) {
    const shown = await this.enter(node, inputData, writer), extra = {};
    if (node.op === "request") {
      if (resumeData === undefined) return suspend({ request: node.uid }, this.label(node));
      extra.reply = resumeData.value;
    }
    // The heap's cells: keys of the workflow state, or, by option, of the application's store.
    const store = this.options.heap === "store" ? this.program.store : null;
    const write = async (key, value) => {  // The application's store is on the same storage.
      if (!store) return setState({ [key]: value });
      if (this.options.storage_delay) await sleep(this.options.storage_delay);
      store.set(key, value);
    };
    const read = (key) => store ? store.get(key) : state?.[key];
    if (node.op === "put") await write(cell([node.params.namespace, node.params.key]), shown[node.params.src]);
    if (node.op === "get") {
      const value = read(cell([node.params.namespace, node.params.key]));
      if (value !== undefined) extra.heap = value;
    }
    if (node.op === "store") {
      const key = cell([...node.uid.split("."), "value"]);
      await write(key, shown[node.params.src]);
      extra.heap = store ? store.get(key) : shown[node.params.src];  // A step's own state is read at its start.
    }
    if (node.op === "model") {  // Its answer, or a tool call it asks to approve, approved on the step's resume.
      const approved = resumeData !== undefined ? suspendData?.approval : undefined;
      const { answer, approval } = await this.model(node, shown, approved, writer);
      if (approval) return suspend({ request: node.uid, approval }, this.label(node));
      extra.answer = answer;
    }
    if (node.op === "invoke") {
      const id = `tool_${node.uid.replaceAll(".", "_")}`;
      const tool = generated(id, node.params.call.tool,
                             (args) => python({ call: "tool", uid: node.uid, name: id, args }));
      extra.result = await tool.execute(await python({ call: "arguments", uid: node.uid, state: shown }), {});
    }
    return { ...inputData, ...await python({ call: "node", uid: node.uid, state: shown, ...extra }) };  // Its update.
  }

  // A model node's Agent over the scripted model and the node's tools, each behind the node's interceptor, which
  // sees a call as the model made it and may rewrite its arguments or answer it. A failure of a tool other than its
  // own (a broken contract) fails the node once the agent returns, rather than reaching the model as a result.
  agent(node) {
    const tools = Object.fromEntries(node.params.agent.tools.map((item) => [item.name, generated(
      item.name, item.definition, async (args) => {
        try {
          const intercepted = await python({ call: "intercept", uid: node.uid, name: item.name, args });
          if ("result" in intercepted) return intercepted.result;
          return await python({ call: "tool", uid: node.uid, name: item.name, args: intercepted.args });
        } catch (error) {
          if (error?.name !== "ToolFailure") this.runs.get(node.uid).broken ??= error;
          throw error;
        }
      }, false)]));
    // By option, input and output processors that pass everything on unchanged, at every hook they offer.
    const processors = this.options.processors
      ? { inputProcessors: [PASS_THROUGH], outputProcessors: [PASS_THROUGH] } : {};
    return new Agent({ id: name(node, "agent"), name: name(node, "agent"), instructions: "", model: scripted(node.uid),
                       tools, ...processors });
  }

  // A model node as Mastra's agent step (`.agent()`, a declarative entry a dynamic workflow keeps), which streams the
  // agent's run into the workflow's, in a workflow of its own: a step rendering the prompt, mappings handing the agent
  // its prompt and the next step the agent's text and the state the node started from, and a step taking the answer.
  agentStep(node) {
    const id = name(node, "model"), step = { id: name(node, "agent") };
    this.program.paths[node.uid] = [...this.prefix, id];
    const agent = this.program.agents[step.id] = this.agent(node);
    const prompt = this.create(name(node, "prompt"), async ({ inputData, writer }) => {
      const shown = await this.enter(node, inputData, writer);
      this.runs.set(node.uid, { broken: null });
      return { prompt: await python({ call: "prompt", uid: node.uid, state: shown }), state: inputData };
    }, { outputSchema: z.object({ prompt: z.string(), state: STATE }) });
    const answer = this.create(name(node, "answer"), async ({ inputData: { text, state } }) => {
      this.broken(node);
      const answer = { type: "ai", content: text, tool_calls: [] };
      return { ...state, ...await python({ call: "node", uid: node.uid, state: visible(state), answer }) };
    }, { inputSchema: z.object({ text: z.string(), state: STATE }) });
    return this.register(this.workflow(id).then(prompt).map({ prompt: { step: prompt, path: "prompt" } })
      .agent(agent, { maxSteps: 16, toolCallConcurrency: this.options.tool_concurrency }, { id: step.id })
      .map({ text: { step, path: "text" }, state: { step: prompt, path: "state" } })
      .then(answer).commit());
  }

  // A model node's run, from its prompt or, once its pending tool call is approved, from where it stopped: its
  // answer, or by option a tool call it asks to approve, with the agent run that resumes it.
  async model(node, state, approved, writer) {
    const agent = this.program.mastra.getAgent(name(node, "agent")), streaming = this.options.model_stream;
    this.runs.set(node.uid, { broken: null });
    let output;
    if (approved) {
      output = streaming ? await agent.approveToolCall(approved) : await agent.approveToolCallGenerate(approved);
    } else {
      const prompt = await python({ call: "prompt", uid: node.uid, state });
      const options = { maxSteps: 16, toolCallConcurrency: this.options.tool_concurrency,
                        ...(this.options.tool_approval ? { requireToolApproval: true } : {}) };
      output = streaming ? await agent.stream(prompt, options) : await agent.generate(prompt, options);
    }
    if (streaming) {  // Read to its end, or by option piped as text into the step's writer, into the workflow's stream.
      if (this.options.writer && writer) await output.textStream.pipeTo(writer);
      else for await (const _ of output.fullStream) { /* every chunk */ }
    }
    const [text, finishReason, pending] = await Promise.all([output.text, output.finishReason, output.suspendPayload]);
    this.broken(node);
    if (finishReason === "suspended") return { approval: { runId: output.runId, toolCallId: pending.toolCallId } };
    return { answer: { type: "ai", content: text, tool_calls: finishReason === "stop" ? [] : [{ finishReason }] } };
  }

  broken(node) {  // The failure a tool of the node's current run reported, if any.
    const { broken } = this.runs.get(node.uid);
    if (broken) throw broken;
  }

  chosen(node, state) {
    return python({ call: "chosen", uid: node.uid, state: visible(state) });
  }

  sequence(builder, node) {
    return this.chain(this.wait(this.chain(builder, node.children[0]), node), node.children[1]);
  }

  // By option, a sleep between a sequence's two parts, which passes its input on: `.sleep` for a millisecond, given
  // as a number or by a function, or `.sleepUntil` the date a function gives, a millisecond ahead.
  wait(builder, node) {
    const id = name(node, "sleep");
    if (this.options.sleep === "duration") return builder.sleep(1, { id });
    if (this.options.sleep === "function") return builder.sleep(async () => 1, { id });
    if (this.options.sleep === "date") return builder.sleepUntil(async () => new Date(Date.now() + 1), { id });
    return builder;
  }

  subgraph(builder, node) {
    if (this.options.subgraph === "inline") return this.chain(builder, node.children[0]);
    return builder.then(this.flow(node.children[0], name(node, "graph")));
  }

  // The output of the branch that ran, of a step's branches keyed by step id: a tool step reads the others as null.
  taken(node, ids) {
    return this.create(name(node, "join"), async ({ inputData }) =>
      inputData[ids.find((id) => inputData[id] != null)], { inputSchema: z.any() });
  }

  // The conditions of a branch on a node's predicate: closures asking Python, or by option declarative predicates
  // (`{ predicate }`) on the Boolean field the predicate reads.
  conditions(node) {
    if (this.options.conditions !== "declarative" && !this.dynamic) {
      return [async ({ inputData }) => await this.chosen(node, inputData),
              async ({ inputData }) => !await this.chosen(node, inputData)];
    }
    const value = { path: `inputData.${node.params.predicate}` };
    return [{ predicate: { op: "truthy", value } }, { predicate: { op: "falsy", value } }];
  }

  choice(builder, node) {
    const [left, right] = node.children.map((child) => this.step(child));
    const [holds, fails] = this.conditions(node);
    return builder.branch([[holds, left], [fails, right]]).then(this.taken(node, [left.id, right.id]));
  }

  repeat(builder, node) {
    const count = node.params.count;
    if (this.dynamic) {
      return builder.then(this.reset(node)).dountil(this.counted(node),
        { predicate: { op: "gte", left: { path: `inputData.${rounds(node)}` }, right: { literal: count } } });
    }
    return builder.dountil(this.step(node.children[0]), async ({ iterationCount }) => iterationCount >= count);
  }

  // A dynamic workflow's loop counts its rounds in a reserved field, as its predicates see no iteration count: set to
  // 0 on entry, and one more after each round of its body.
  reset(node) {
    return this.create(name(node, "reset"), async ({ inputData }) => ({ ...inputData, [rounds(node)]: 0 }));
  }

  counted(node) {
    const id = name(node, "round");
    this.prefix.push(id);
    const counter = this.create(name(node, "count"), async ({ inputData }) =>
      ({ ...inputData, [rounds(node)]: inputData[rounds(node)] + 1 }));
    const workflow = this.chain(this.workflow(id), node.children[0]).then(counter).commit();
    this.prefix.pop();
    return this.register(workflow);
  }

  loop(builder, node) {  // Enter while the predicate holds and the count allows, and go round as long.
    this.prefix.push(name(node, "rounds"));
    const count = node.params.count, body = this.dynamic ? this.counted(node) : this.step(node.children[0]);
    this.prefix.pop();
    const start = this.workflow(name(node, "rounds"));
    const round = this.register((this.dynamic
      ? start.then(this.reset(node)).dowhile(body, { predicate: { op: "and", args: [
          { op: "lt", left: { path: `inputData.${rounds(node)}` }, right: { literal: count } },
          { op: "truthy", value: { path: `inputData.${node.params.predicate}` } }] } })
      : start.dowhile(body, async ({ inputData, iterationCount }) =>
          iterationCount < count && await this.chosen(node, inputData))).commit());
    const skip = this.create(name(node, "skip"), async ({ inputData }) => inputData);
    const [holds, fails] = this.conditions(node);  // A loop's count is at least 1.
    return builder.branch([[holds, round], [fails, skip]]).then(this.taken(node, [round.id, skip.id]));
  }

  parallel(builder, node) {
    const branches = node.children.map((child) => this.step(child));
    const join = this.create(name(node, "join"), async ({ inputData }) => {
      const states = branches.map((branch) => inputData[branch.id]);
      return { ...hidden(states[0]), ...await python({ call: "join", uid: node.uid, states: states.map(visible) }) };
    }, { inputSchema: z.any() });
    return builder.parallel(branches).then(join);
  }

  map(builder, node) {  // Instances of the body in index order, combined into the state before the map.
    const base = this.create(name(node, "base"), async ({ inputData }) => inputData);
    const fan = this.create(name(node, "instances"), async ({ inputData }) =>
      (await python({ call: "instances", uid: node.uid, state: visible(inputData) })).map((item) =>
        ({ ...hidden(inputData), ...item })), { outputSchema: z.array(STATE) });
    // The state before the map, and the instances' states: a dynamic workflow's mapping hands both to the fold.
    const fold = this.create(name(node, "combine"), async ({ inputData, getStepResult }) => {
      const [before, after] = this.dynamic ? [inputData.base, inputData.updates] : [getStepResult(base.id), inputData];
      return { ...before, ...await python({ call: "combine", uid: node.uid, updates: after.map(visible) }) };
    }, { inputSchema: this.dynamic ? z.any() : z.array(STATE) });
    const body = this.step(node.children[0]);
    const each = builder.then(base).then(fan).foreach(body, { concurrency: this.options.concurrency });
    if (!this.dynamic) return each.then(fold);
    return each.map({ base: { step: base, path: "." }, updates: { step: body, path: "." } }).then(fold);
  }

  retry(builder, node) {
    const body = node.children[0], attempts = node.params.attempts;
    if (ATOMS.has(body.op)) {  // The step's retries, or by option a workflow of its own retrying its steps.
      if (this.options.retry !== "workflow") return builder.then(this.atom(body, attempts - 1));
      return builder.then(this.flow(body, name(node, "retried"), true, attempts - 1));
    }
    // A retry that cannot take effect (its body cannot fail, or one attempt) runs its body once.
    if (!this.program.outputs.retried.includes(node.uid)) return this.chain(builder, body);
    const workflow = this.flow(body, name(node, "attempts"), false);  // Run by the step, not a step itself.
    return builder.then(this.create(name(node, "attempt"), (params) => this.nested(workflow, params),
                                    { retries: attempts - 1, ...this.paused("nested") }));
  }

  // A step running `workflow` as a run of its own on the step's input and state, which takes back the cells its runs
  // wrote and only those, as a parallel sibling may have written others since. A step keeps only its last state
  // update, so each update carries every write of the step so far (`prior`: a failed body's, or those before a
  // pause), the later replacing the earlier. A pause of the nested run suspends the step with it, and the step's
  // resume resumes it.
  async nested(workflow, { inputData, state, setState, resumeData, suspendData, suspend }, phase = "body", prior = {}) {
    let run, result, base;
    const options = { outputOptions: { includeState: true } };
    if (resumeData !== undefined && suspendData?.nested) {
      run = await this.program.workflow(suspendData.workflow).createRun({ runId: suspendData.nested });
      result = await run.resume({ ...resumeOf(resumeData.step, resumeData.data), ...options });
      [base, prior] = [suspendData.base, suspendData.writes];
    } else {
      run = await this.program.workflow(workflow.id).createRun();
      result = await run.start({ inputData, initialState: state, ...options });
      base = state;
    }
    const writes = { ...prior, ...changed(base, result.state ?? {}) };
    if (Object.keys(writes).length) await setState(writes);
    if (result.status === "suspended") {
      return suspend({ nested: run.runId, workflow: suspendData?.workflow ?? workflow.id, phase, base: result.state,
                       writes, start: suspendData?.start ?? inputData, forwarded: suspensions(result) });
    }
    // A failure carries the state its run ended with, which a recovery's handler starts from, and the step's writes.
    if (result.status === "failed") throw Object.assign(rethrown(result.error), { state: result.state, writes });
    return { ...hidden(inputData), ...visible(result.result) };
  }

  // The body runs as a nested run; a declared failure continues with the handler from the recovery's start state.
  recover(builder, node) {
    const [body, handler] = node.children;
    const caught = new Set(this.program.outputs.raises[body.uid]);
    const bodyFlow = this.flow(body, name(node, "body"), false);
    const handlerFlow = this.flow(handler, name(node, "handler"), false);
    return builder.then(this.create(name(node), async (params) => {
      const phase = params.resumeData !== undefined ? params.suspendData?.phase : "body";
      if (phase === "handler") return this.nested(handlerFlow, params, "handler");
      try {
        return await this.nested(bodyFlow, params, "body");
      } catch (error) {
        const failed = effects(error);
        if (!failed || !failed.every((effect) => caught.has(effect))) throw error;
        const start = params.suspendData?.start ?? params.inputData;
        return this.nested(handlerFlow, { ...params, inputData: start, state: error.state ?? params.state,
                                          resumeData: undefined, suspendData: undefined }, "handler", error.writes);
      }
    }, this.paused("nested")));
  }
}

// An error of the same identity as `error`: the same Python failure, or an error of the same name and message.
function rethrown(error) {
  if (error?.token !== undefined) return new PythonFailure(error);
  return Object.assign(new Error(error?.message ?? String(error)), { name: error?.name ?? "Error" });
}

// An error as Python rebuilds it: the token of a Python failure, or the error's name and message.
function serialized(error) {
  return { name: error?.name ?? typeof error, message: error?.message ?? String(error),
           ...(error?.token !== undefined && error?.token !== null ? { token: error.token } : {}) };
}

let program = null;
const OPS = {
  coverage_prepare: prepareCoverage,
  coverage: takeCoverage,
  build: async (args) => { await program?.close(); program = new Program(args); await program.boot(); return null; },
  restart: async () => { await program.restart(); return null; },
  start: (args) => program.start(args),
  resume: (args) => program.resume(args),
  timeTravel: () => program.timeTravel(),
  heap: (args) => program.cells(args),
  close: async () => { await program?.close(); return null; },
};

serve(OPS, serialized);
