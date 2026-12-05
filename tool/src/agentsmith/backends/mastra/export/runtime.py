"""How an exported application is built and driven, as `runtime.py` and `Program` in `js/server.mjs` build and
drive the tool's.

The application owns its storage and boots a Mastra over it, again after a restart; the driver makes the calls in
order, a run per call, resumes a suspended run one step at a time, and travels back to the failed step of a run
whose failure the input resumes.
"""

from ....export import js_ending, js_literal as literal, js_nest as nest, resumed
from .actions import SCHEMAS
from .lowering import rounds

INCLUDED = "outputOptions: { includeState: true }"  # A run returns the workflow state it ended with.
STATUS = 'throw Object.assign(new Error(`{}`), {{ name: "RunStatus" }});'


def build(path) -> list[str]:
    """The storage, what makes a step and a workflow, the authoring's definitions, and `boot`, which makes the
    workflows and a Mastra that holds them, as an application starts."""
    option, case = path.option, path.case
    nodes = list(case.program.root.walk())
    libsql, slowed = option["storage"] == "libsql", option["latency"] == "slow"
    opened = ('new LibSQLStore({ id: "agentsmith", url: `file:${path.join(directory, "mastra.db")}` })' if libsql
              else "new InMemoryStore()")
    engine = "eventedEngine" if option["engine"] == "evented" else "defaultEngine"
    out = [f"const {{ createStep, createWorkflow }} = {engine};",
           *(['const directory = fs.mkdtempSync(path.join(os.tmpdir(), "agentsmith-"));'] if libsql else []),
           f"{'let' if libsql else 'const'} storage = {opened};", *(["await slow(storage);"] if slowed else []),
           *(["const store = new Map();  // The application's own store, which holds the heap."] if path.stored and (
               {"put", "get", "store"} & {node.op for node in nodes}) else []),
           "let mastra, workflows, agents, tools;",
           "let heap = {};  // The workflow state that the last run ended with, which the next call starts from.",
           *(["const finished = new Map();  // By run, what the program's onFinish callback last received."]
             if option["outcome"] == "callbacks" else []),
           *(["let graphs, kept = false;  // The workflows' stored graphs, and whether Mastra keeps them."]
             if path.dynamic else []), ""]
    settings = [f"validateInputs: {literal(bool(option['validation']))}",
                *(['...(id === "program" ? { onFinish: (result) => { finished.set(result.runId, result); } } : {})']
                  if option["outcome"] == "callbacks" else []),
                *(['shouldPersistSnapshot: ({ workflowStatus }) => !["running", "pending"].includes(workflowStatus)']
                  if option["persistence"] == "settled" else [])]
    out += ["// A workflow on the program's state, whose steps that fail are tried `retries` times more.",
            "const workflow = (id, retries = 0) => createWorkflow({",
            "  id, inputSchema: STATE, outputSchema: STATE, stateSchema: STATE,",
            f"  options: {{ {', '.join(settings)} }},",
            f"  retryConfig: {{ attempts: retries, delay: {option['retry_delay']} }},", "});", ""]
    if path.dynamic:  # A dynamic workflow's state as its schema declares it: the fields, and its loops' rounds.
        fields = [*(f"{field}: {SCHEMAS[dtype.value]}.optional()" for field,
                    dtype in path.analysis.final_schema.items()),
                  *(f"{rounds(node)}: z.number().optional()" for node in nodes if node.op in {"repeat", "loop"})]
        out += [f"const SCHEMA = z.object({{ {', '.join(fields)} }}).passthrough();",
                "const step = (id, execute, extra = {}) => toolStep(createStep, tools, SCHEMA, id, execute, extra);",
                ""]
    else:
        out += ["const step = (id, execute, extra = {}) => createStep({",
                "  id, inputSchema: STATE, outputSchema: STATE, stateSchema: STATE, resumeSchema: z.any(), execute,",
                "  ...extra,",
                "});", ""]
    out += ["function register(made) {", "  workflows[made.id] = made;", "  return made;", "}", "", *path.definitions()]
    boot = ["await mastra?.stopWorkers?.();", "workflows = {};", "agents = {};", "tools = {};", *path.made,
            f"mastra = new Mastra({{ workflows{': {}' if path.dynamic else ''}, agents, tools, storage, "
            "logger: false });"]
    if path.dynamic:  # Stored as an application stores them, once; a state's schema allows every field.
        opened_schema = option["schemas"] == "open"
        boot += ['const exported = z.toJSONSchema(SCHEMA, { io: "input" });',
                 f"const schema = {'{ ...exported, additionalProperties: true }' if opened_schema else 'exported'};",
                 f"const state = {{ type: \"object\"{', additionalProperties: true' if opened_schema else ''} }};",
                 "graphs ??= Object.values(workflows).map((made) => ({",
                 "  id: made.id, inputSchema: schema, outputSchema: schema, stateSchema: state,",
                 "  graph: toStorableGraph(made.stepGraph) }));"]
        if option["definition"] == "rehydrated":
            boot += ["for (const graph of graphs) {",
                     "  const { workflow: made } = await rehydrateWorkflow("
                     f'graph, mastra, {{ engineType: "{option["engine"]}" }});',
                     "  mastra.addWorkflow(made);", "}"]
        else:  # Mastra keeps them in its storage and loads them as it starts its workers.
            boot += ["if (!kept) {", "  await mastra.addDynamicWorkflows(graphs);", "  kept = true;", "}"]
    if option["engine"] == "evented" or option["definition"] == "stored":
        boot += ["await mastra.startWorkers();"]
    out += ["// The steps, the workflows and a Mastra that holds them, as an application starts.",
            "async function boot() {", *nest(boot), "}", ""]
    if path.suspends and option["resume"] == "restore":
        out += ["// A new Mastra over what was saved, as after a process restart.", "async function restart() {",
                "  await mastra.stopWorkers?.();",
                *(["  await storage.close();", f"  storage = {opened};",
                   *(["  await slow(storage);"] if slowed else [])]
                  if libsql else []), "  await boot();", "}", ""]
    return out


def outcome(path) -> list[str]:
    """`outcome`: a run's outcome as the driver reads it (its state, the pauses it waits on, or the error it failed
    with), and `start`, `resume` and `timeTravel`, which run the program's workflow."""
    option, stream = path.option, path.option["api"] == "stream"
    body = []
    if stream:  # Read to its end, as an application that streams a run does, then its result.
        body += ["for await (const _ of result.fullStream) { /* every chunk */ }", "result = await result.result;"]
    if option["outcome"] != "returned" or (path.suspends and option["pauses"] != "returned"):
        body += ['const program = mastra.getWorkflow("program");']
    if option["outcome"] != "returned":  # The run as onFinish received it, or once settled as the storage kept it.
        reported = ("finished.get(runId)" if option["outcome"] == "callbacks" else
                    '["success", "failed"].includes(result.status) ? await program.getWorkflowRunById(runId) : result')
        body += [f"const reported = {reported};",
                 *(["finished.delete(runId);"] if option["outcome"] == "callbacks" else []),
                 "if (reported?.status !== result.status)",
                 "  " + STATUS.format(f"the run ended ${{result.status}}, {option['outcome']} ${{reported?.status}}"),
                 # The storage keeps no state: the state is then the returned one.
                 f"result = {{ ...result, result: reported.result, error: reported.error"
                 f"{'' if option['outcome'] == 'stored' else ', state: reported.state'} }};"]
    body += ["if (result.state) heap = result.state;  // A failed run keeps what it wrote too."]
    if path.case.inputs.resumes:  # Kept for a resume of the failure, by time travel to the failed atom's step.
        body += ['if (result.status === "failed") {', "  const [failed] = failures(result.error) ?? [];",
                 "  travel = { runId, step: PATHS[failed] ?? Object.entries(result.steps ?? {})",
                 '    .filter(([, item]) => item?.status === "failed").map(([id]) => id)[0] };',
                 "  throw rethrown(result.error);", "}"]
    else:
        body += ['if (result.status === "failed") throw rethrown(result.error);']
    if not path.suspends:
        pass  # No step suspends, so a run that does not succeed ended otherwise.
    elif option["pauses"] != "returned":  # As the storage keeps them, each with the step that its resume label names.
        body += ['if (result.status === "suspended") {',
                 "  const stored = getWorkflowSuspendedSteps(await program.getWorkflowRunById(runId));",
                 '  return { status: "suspended", runId, pending: stored.flatMap((item) => {',
                 "    const [label] = Object.values(item.resumeLabels ?? {});",
                 "    const target = label && [label.stepId];",
                 "    return pauses(item.path, item.suspendPayload).map((pause) => ({ ...pause, target }));",
                 "  }) };", "}"]
    else:
        body += ['if (result.status === "suspended") '
                 'return { status: "suspended", runId, pending: suspensions(result) };']
    body += ['if (result.status !== "success") ' + STATUS.format("run ended ${result.status}"),
             'return { status: "success", runId, state: visible(result.result) };']
    ran = {"start": "run.stream(given)" if stream else "await run.start(given)",
           "resume": "run.resumeStream(given)" if stream else "await run.resume(given)",
           "timeTravel": "run.timeTravelStream(given)" if stream else "await run.timeTravel(given)"}
    out = ["// A run's outcome: its state, the pauses it waits on, or the error it failed with.",
           "async function outcome(result, runId) {", *nest(body), "}", "",
           "async function start(input) {", '  const run = await mastra.getWorkflow("program").createRun();',
           f"  const given = {{ inputData: input, initialState: heap, {INCLUDED} }};",
           f"  return outcome({ran['start']}, run.runId);", "}", ""]
    if path.suspends:
        out += ["async function resume(runId, step, data) {",
                '  const run = await mastra.getWorkflow("program").createRun({ runId });',
                f"  const given = {{ step, resumeData: data, {INCLUDED} }};",
                f"  return outcome({ran['resume']}, runId);", "}", ""]
    if path.case.inputs.resumes:
        out += ["let travel;  // The run that failed last, and its failed step.", "",
                "// Resume the failed run from its failed step, keeping what completed.",
                "async function timeTravel() {",
                '  const run = await mastra.getWorkflow("program").createRun({ runId: travel.runId });',
                f"  const given = {{ step: travel.step, {INCLUDED} }};",
                f"  return outcome({ran['timeTravel']}, travel.runId);", "}", ""]
    return out


def driver(path, addresses: list) -> list[str]:
    """The calls in order: a run per call, its suspended steps resumed one at a time (a request by its node's next
    reply, a model's pending tool call by an approval), and a failed run travelled back to as the input says."""
    option, inputs = path.option, path.case.inputs
    restore = ["await restart();"] if path.suspends and option["resume"] == "restore" else []
    libsql = option["storage"] == "libsql"
    out = []
    if inputs.resumes:
        out += [f"const RESUMES = {inputs.resumes};  // How often a failed call is resumed.",
                f"const RESUMABLE = {literal(resumed(path.case, path.analysis))};"
                "  // The failures that a call is resumed from.",
                f"const PATHS = {literal(path.paths)};  // Each atom's step, from the program's workflow.",
                "let resumed = 0;  // How often the current call was resumed.", "",
                "// Run, and travel back to the failed step after a failure that the input resumes.",
                "async function attempt(run) {", "  while (true) {", "    try {", "      return await run();",
                "    } catch (error) {", "      const failed = failures(error);",
                "      const resumable = failed?.every((uid) => RESUMABLE.includes(uid));",
                "      if (!resumable || resumed === RESUMES) throw error;",
                "    }", "    resumed += 1;", "    run = timeTravel;", *nest(nest(restore)), "  }", "}", ""]
    ran = (lambda call: f"await attempt(() => {call})") if inputs.resumes else (lambda call: f"await {call}")
    call = [f"let current = {ran('start(value)')};"]
    if path.suspends:  # Through every step that forwards the pause, to the step that paused.
        target = ("pause.wrap.length ? pause.path : pause.target" if option["pauses"] == "labels" else "pause.path")
        call += ['while (current.status === "suspended") {',
                 "  const pause = current.pending[0];  // Mastra resumes one suspended step at a time.",
                 "  let data = pause.approval ? { approve: true } : { value: reply(pause.request) };",
                 "  for (const inner of [...pause.wrap].reverse()) data = { step: inner, data };", *nest(restore),
                 f"  const run = current.runId, step = {target};", f"  current = {ran('resume(run, step, data)')};",
                 "}"]
    calls = ["for (const [index, value] of CALLS.entries()) {",
             *nest([*(["resumed = 0;"] if inputs.resumes else []), "try {", *nest(call),
                    "  observed.outputs.push(current.state);",
                    "} catch (error) {  // The workflow fails by design; no later call is made.",
                    "  if (!failures(error)) throw error;", "  observed.failure = [index, failures(error)];",
                    "  break;", "}"]), "}"]
    if addresses:  # The cells of the state that the last run ended with, or of the application's store.
        calls += [f"const cells = {'Object.fromEntries(store)' if path.stored else 'heap'};",
                  "for (const address of ADDRESSES)",
                  "  if (JSON.stringify(address) in cells) "
                  "observed.heap.push([address, cells[JSON.stringify(address)]]);"]
    closing = ["await mastra.stopWorkers?.();",
               *(["await storage.close();",
                  "fs.rmSync(directory, { recursive: true, force: true });"] if libsql else [])]
    return [*out, f"const CALLS = {literal(list(inputs.calls))};",
            *([f"const ADDRESSES = {literal(sorted(list(address) for address in addresses))};"] if addresses else []),
            "const observed = { outputs: [], failure: null, heap: [] };", "await boot();", "try {", *nest(calls),
            "} finally {", *nest(closing), "}"]


def body(path, expected: dict, addresses: list) -> list[str]:
    """Everything an application holds beside its parts and imports."""
    return build(path) + outcome(path) + driver(path, addresses) + js_ending(expected)
