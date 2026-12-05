"""How an exported application is built and driven, as `runtime.py` and `Workflow` in `js/server.mjs` build and
drive the tool's.

The application owns its store and its checkpointer and is built again after a restart; the driver makes the calls
in order, each by the test case's API, answers each pause, goes on past breakpoints, restarts the application where
the test case does, and resumes a failed call as often as the input says. Both authorings share all of it.
"""

from ....export import js_ending, js_literal as literal, js_nest as nest, resumed
from ...native import recursion_bound


def build(path, heap: bool) -> list[str]:
    """The storage, the authoring's definitions, and `restart`, which builds the application again over what was
    saved, as after a process restart."""
    option = path.option
    slow, sqlite = option["langgraphjs.storage"] == "slow", option["langgraphjs.saver"] == "sqlite"
    store = "new InMemoryStore()"
    if slow:  # A graph hands its store batches of operations; a batch with a put writes.
        store = f'slowed({store}, ["batch"], (operations) => operations.some((item) => "value" in item))'
    out = [f"const store = {store};", *(["const cache = new InMemoryCache();"] if option["langgraphjs.cache"] else [])]
    saver = "undefined"
    if option["langgraphjs.checkpointer"]:
        saver = ('SqliteSaver.fromConnString(path.join(directory, "checkpoints.sqlite"))' if sqlite else
                 "new MemorySaver()")
        saver = f'slowed({saver}, ["put", "putWrites"])' if slow else saver
    if sqlite:
        out += ['const directory = fs.mkdtempSync(path.join(os.tmpdir(), "agentsmith-"));']
    compiled = path.compiled()
    out += ["", *path.definitions()]
    if not option["langgraphjs.checkpointer"]:
        return [*out, f"const application = {compiled}();", ""]
    out += [f"let saver = {saver};", f"let application = {compiled}(saver);", ""]
    if option["langgraphjs.resume"] == "restore":
        reopened = (["  saver.db.close();  // A restarted application opens the same file again.",
                     f"  saver = {saver};"] if sqlite else [])
        out += ["// The application built again over what was saved, as after a process restart.",
                "function restart() {", *reopened, f"  application = {compiled}(saver);", "}", ""]
    return out


def run(path) -> list[str]:
    """`config` and `run`: one invocation by the test case's API, read as a state with the pauses it stopped at."""
    option, api = path.option, path.option["langgraphjs.api"]
    breakpoints, functional = option["langgraphjs.breakpoints"], option["langgraphjs.authoring"] == "functional"
    settings = ["configurable: { thread_id: thread }", f"recursionLimit: {recursion_bound(path.case.program.root)}",
                *([f'durability: "{option["langgraphjs.durability"]}"'] if option["langgraphjs.durability"] else []),
                *([f"maxConcurrency: {option['langgraphjs.max_concurrency']}"]
                  if option["langgraphjs.max_concurrency"] else []),
                # An entrypoint takes its static interrupts per run.
                *([f'interrupt{breakpoints.capitalize()}: "*"'] if functional and breakpoints != "none" else [])]
    out = [f"const config = (thread) => ({{ {', '.join(settings)} }});", "",
           "// One invocation: a state, with the interrupts it paused at.", "async function run(payload, thread) {"]
    if api == "invoke":
        return [*out, "  const result = await application.invoke(payload, config(thread));",
                "  return { state: plain(result), interrupts: pending(result?.[INTERRUPT]) };", "}", ""]
    # A stream emits every state channel unless asked for the output channels.
    streamed = "{ ...config(thread), outputKeys: application.outputChannels"
    if api == "stream_events_v3":
        return [*out, f'  const events = await application.streamEvents(payload, {streamed}, version: "v3" }});',
                "  const state = plain(await events.output);",
                "  const taken = (item) => ({ id: item.interruptId, value: item.payload });",
                "  return { state, interrupts: events.interrupts.map(taken) };",
                "}", ""]
    out += ["  let state = null, interrupts = [];"]
    if api == "stream_events_v2":  # The root run's output, and the interrupts that its chunks carry.
        return [*out,
                f'  for await (const event of application.streamEvents(payload, {streamed}, version: "v2" }})) {{',
                "    if (event.parent_ids?.length) continue;",
                '    if (event.event === "on_chain_stream" && event.data.chunk && INTERRUPT in event.data.chunk)',
                "      interrupts = interrupts.concat(pending(event.data.chunk[INTERRUPT]));",
                '    if (event.event === "on_chain_end") state = plain(event.data.output);', "  }",
                "  return { state, interrupts };", "}", ""]
    modes = "STREAM_MODES" if option["langgraphjs.stream_modes"] == "all" else '["values", "tasks"]'
    return [*out,
            f"  const stream = await application.stream(payload, {streamed}, streamMode: {modes}, subgraphs: true }});",
            "  for await (const [namespace, mode, data] of stream) {",
            '    if (mode !== "values" || namespace.length) continue;',
            "    if (data && INTERRUPT in data) interrupts = interrupts.concat(pending(data[INTERRUPT]));",
            "    else state = plain(data);", "  }", "  return { state, interrupts };", "}", ""]


def driver(path, addresses: list) -> list[str]:
    """The calls in order: each runs until it neither pauses nor stops at a breakpoint, a pause is answered by its
    node's next reply, and a failed call is resumed as often as the input says."""
    option, inputs = path.option, path.case.inputs
    restore = ["restart();"] if option["langgraphjs.resume"] == "restore" else []
    checkpointed, breakpoints = option["langgraphjs.checkpointer"], option["langgraphjs.breakpoints"]
    sqlite = checkpointed and option["langgraphjs.saver"] == "sqlite"
    out, runs = [], "run"
    if inputs.resumes:
        runs = "attempt"
        out += [f"const RESUMES = {inputs.resumes};  // How often a failed call is resumed.",
                f"const RESUMABLE = {literal(resumed(path.case, path.analysis))};"
                "  // The failures that a call is resumed from.",
                "let resumed = 0;  // How often the current call was resumed.", "",
                "// Run, and resume the call from its checkpoint after a failure that the input resumes.",
                "async function attempt(payload, thread) {", "  while (true) {", "    try {",
                "      return await run(payload, thread);", "    } catch (error) {",
                "      const failed = ended(error);",
                "      const resumable = failed?.every((uid) => RESUMABLE.includes(uid));",
                "      if (!resumable || resumed === RESUMES) throw error;",
                "    }", "    resumed += 1;", "    payload = null;", *nest(nest(restore)), "  }", "}", ""]
    pending = ("pending((await application.getState(config(thread))).tasks.flatMap((task) => task.interrupts ?? []))"
               if option["langgraphjs.interrupts"] == "state" else "current.interrupts")
    one = " && !Object.keys(answers).length" if option["langgraphjs.answers"] == "one" else ""
    rounds = [f"const interrupts = {pending};", "let resume;", "if (interrupts.length) {", "  const answers = {};",
              "  for (const item of interrupts)",
              f"    if (!(item.id in answers){one}) answers[item.id] = reply(item.value.request);",
              "  resume = new Command({ resume: answers });"]
    if breakpoints != "none":
        rounds += ["} else if ((await application.getState(config(thread))).next.length) {",
                   "  resume = null;  // Go on past a breakpoint."]
    rounds += ["} else {", "  break;", "}", *restore, f"current = await {runs}(resume, thread);"]
    paused = "request" in {node.op for node in path.case.program.root.walk()} or breakpoints != "none"
    call = [f"let current = await {runs}(value, thread);",
            *(["while (true) {", *nest(rounds), "}"] if paused else []), "observed.outputs.push(current.state);"]
    calls = ["for (const [index, value] of CALLS.entries()) {",
             *nest(["const thread = String(index);", *(["resumed = 0;"] if inputs.resumes else []), "try {",
                    *nest(call), "} catch (error) {  // The workflow fails by design; no later call is made.",
                    "  if (!ended(error)) throw error;", "  observed.failure = [index, ended(error).sort()];",
                    "  break;", "}"]), "}"]
    if addresses:
        calls += ["for (const address of ADDRESSES) {",
                  "  const item = await store.get(address.slice(0, -1), address.at(-1));",
                  "  if (item) observed.heap.push([address, item.value.value]);", "}"]
    if sqlite:  # However the calls end, the application closes its database.
        calls = ["try {", *nest(calls), "} finally {", "  if (saver.db?.open) saver.db.close();",
                 "  fs.rmSync(directory, { recursive: true, force: true });", "}"]
    return [*out, f"const CALLS = {literal(list(inputs.calls))};",
            *([f"const ADDRESSES = {literal(sorted(list(address) for address in addresses))};"] if addresses else []),
            "const observed = { outputs: [], failure: null, heap: [] };", *calls]


def body(path, expected: dict, addresses: list) -> list[str]:
    """Everything an application holds beside its parts and imports."""
    return build(path, bool(addresses)) + run(path) + driver(path, addresses) + js_ending(expected)
