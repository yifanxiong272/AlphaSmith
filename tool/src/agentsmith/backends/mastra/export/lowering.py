"""An application's workflows, as `Lowering` in `js/server.mjs` lowers a workflow.

Every atom is a step, and a composite arranges its children's steps with Mastra's own control flow (`then`, `branch`,
`dountil`, `dowhile`, `parallel`, `foreach`), a composite child as a workflow of its own used as a step. A recovery
and a retried composite run their bodies as runs of their own inside one step. The statements make the steps and the
workflows anew whenever the application boots: at the start and again after a restart.
"""

from ....export import js_literal as literal, js_nest as nest, name
from ....specs.core import MAP_LIMIT
from ..runtime import retried
from .actions import Atoms, step_name

PARAMETERS = ("held", "setState", "resumeData", "suspendData", "suspend", "writer")  # What a step's function may take.


def rounds(node) -> str:
    """The reserved field in which a dynamic workflow's loop counts its rounds."""
    return f"_rounds_{name(node)}"


def combined(outputs: dict, updates: str) -> str:
    """The items of a map's update: each output field of its body, combined over the instances' updates in order."""
    return ", ".join(
        f"{key}: {updates}.reduce((all, update) => all {'||' if dtype.value == 'bool' else '+'} update.{key}, "
        f"{literal(dtype.python_type())})" for key, dtype in outputs.items())


class Steps(Atoms):
    def __init__(self, case, analysis, option):
        super().__init__(case, analysis, option)
        self.dynamic = self.option["definition"] != "code"  # The workflows are stored graphs whose steps are tools.
        self.retried = retried(list(case.program.root.walk()), self.contracts)  # Retries of composites that count.
        self.functions: list[str] = []  # The atoms' functions.
        self.made: list[str] = []  # The statements that make the agents, the steps and the workflows.
        self.prefix: list[str] = []  # The workflows, used as steps, around the steps being made.
        self.paths: dict[str, list[str]] = {}  # Each atom's step path from the program's workflow.

    # --- Steps --------------------------------------------------------------------------------------------------------

    def function(self, called: str, body: list[str], parameters: str | None = None) -> str:
        """Define a step's function: over its input and what else it uses of the step's parameters."""
        if parameters is None:
            used = [item for item in PARAMETERS if any(item in line for line in body)]
            parameters = ", ".join(["inputData", *("state: held" if item == "held" else item for item in used)])
        self.functions += [f"async function {called}({{ {parameters} }}) {{", *nest(body), "}", ""]
        return called

    def create(self, made: str, execute: str, extra: list[str] = ()) -> str:
        """Make a step under its identity; returns the constant that holds it."""
        given = f", {{ {', '.join(extra)} }}" if extra else ""
        self.made.append(f'const {made} = step("{made}", {execute}{given});')
        return made

    def paused(self, kind: str) -> list[str]:
        """By option, the suspend payload and the resume data that a step of this kind declares."""
        return [f"...PAUSES.{kind}"] if self.option["pause_schemas"] and kind in {"request", "model", "nested"} else []

    def atom(self, node, retries: int = 0) -> str:
        """An atom's step: its function on the step's input, whose output is the input with the atom's update."""
        if node.op == "model" and self.option["model_step"] == "agent_step":
            return self.agent_step(node)
        self.paths[node.uid] = [*self.prefix, step_name(node)]
        if node.op == "model":  # Registered, so that a run awaiting approval resumes from the storage.
            self.made.append(f"agents.{step_name(node, 'agent')} = {self.agent(node)};")
        statements, update = super().atom(node)
        returned = f"{{ ...inputData, {update[2:-2]} }}" if update != "{}" else "{ ...inputData }"
        function = self.function(name(node), ["const state = visible(inputData);", *self.entering(node), *statements,
                                              f"return {returned};"])
        return self.create(step_name(node), function, [*([f"retries: {retries}"] if retries else []),
                                                       *self.paused(node.op)])

    def agent_step(self, node) -> str:
        """A model node as Mastra's agent step (`.agent()`), which streams the agent's run into the workflow's, in a
        workflow of its own: a step that renders the prompt, mappings that hand the agent its prompt and the next
        step the agent's text and the state the node started from, and a step that takes the answer."""
        me, agent, uid = step_name(node, "model"), step_name(node, "agent"), node.uid
        self.paths[uid] = [*self.prefix, me]
        self.made.append(f"agents.{agent} = {self.agent(node)};")
        prompt = self.create(step_name(node, "prompt"), self.function(f"prompt_{name(node)}", [
            "const state = visible(inputData);", *self.entering(node),
            f"return {{ prompt: {self.prompt(node)}, state: inputData }};"]),
            ["outputSchema: z.object({ prompt: z.string(), state: STATE })"])
        answer = self.create(step_name(node, "answer"), self.function(f"answer_{name(node)}", [
            f'seen["{uid}"] = (seen["{uid}"] ?? 0) + 1;',
            f'return {{ ...state, {node.params["agent"]["dst"]}: text }};'], "inputData: { text, state }"),
            ["inputSchema: z.object({ text: z.string(), state: STATE })"])
        return self.register(me, [
            f".then({prompt})", f'.map({{ prompt: {{ step: {prompt}, path: "prompt" }} }})',
            f".agent(agents.{agent}, {{ maxSteps: 16, toolCallConcurrency: {self.option['tool_concurrency']} }}, "
            f'{{ id: "{agent}" }})',
            f'.map({{ text: {{ step: {{ id: "{agent}" }}, path: "text" }}, '
            f'state: {{ step: {prompt}, path: "state" }} }})',
            f".then({answer})"])

    # --- Workflows ----------------------------------------------------------------------------------------------------

    def register(self, made: str, chain: list[str], retries: int = 0) -> str:
        """Make a workflow of a chain of builder calls, committed and registered under its identity."""
        given = f', {retries}' if retries else ""
        self.made += [f'const {made} = register(workflow("{made}"{given})', *nest(chain), "  .commit());"]
        return made

    def flow(self, node, made: str, nested: bool = True, retries: int = 0) -> str:
        """A workflow of its own that runs `node`: a step of the workflow around it, or not."""
        if nested:
            self.prefix.append(made)
        chain = self.chain(node)
        if nested:
            self.prefix.pop()
        return self.register(made, chain, retries)

    def step(self, node) -> str:
        """A step that runs `node`: an atom's own step, or a composite's workflow used as a step."""
        return self.atom(node) if not node.children else self.flow(node, step_name(node, "flow"))

    def chain(self, node) -> list[str]:
        """The builder calls that run `node` next."""
        return [f".then({self.atom(node)})"] if not node.children else getattr(self, node.op)(node)

    # --- Composites ---------------------------------------------------------------------------------------------------

    def sequence(self, node):
        """Its two parts back to back, or by option a sleep between them, which passes its input on."""
        first, sleep = self.chain(node.children[0]), self.option["sleep"]
        waits = {"duration": "sleep(1", "function": "sleep(async () => 1",
                 "date": "sleepUntil(async () => new Date(Date.now() + 1)"}
        wait = [f'.{waits[sleep]}, {{ id: "{step_name(node, "sleep")}" }})'] if sleep in waits else []
        return [*first, *wait, *self.chain(node.children[1])]

    def subgraph(self, node):
        if self.option["subgraph"] == "inline":
            return self.chain(node.children[0])
        return [f".then({self.flow(node.children[0], step_name(node, 'graph'))})"]

    def taken(self, node, ids: list[str]) -> str:
        """The output of the branch that ran, of a step's branches keyed by step: the others have none."""
        return self.create(step_name(node, "join"),
                           f"async ({{ inputData }}) => inputData[{literal(ids)}.find((id) => inputData[id] != null)]",
                           ["inputSchema: z.any()"])

    def conditions(self, node) -> tuple[str, str]:
        """The conditions of a branch on a node's predicate: closures, or by option and in a dynamic workflow
        declarative predicates on the field."""
        predicate = node.params["predicate"]
        if self.option["conditions"] != "declarative" and not self.dynamic:
            holds = f"async ({{ inputData }}) => inputData.{predicate}"
            return holds, f"async ({{ inputData }}) => !inputData.{predicate}"
        value = f'{{ path: "inputData.{predicate}" }}'
        holds = f'{{ predicate: {{ op: "truthy", value: {value} }} }}'
        return holds, f'{{ predicate: {{ op: "falsy", value: {value} }} }}'

    def choice(self, node):
        left, right = (self.step(child) for child in node.children)
        holds, fails = self.conditions(node)
        return [f".branch([[{holds}, {left}], [{fails}, {right}]])", f".then({self.taken(node, [left, right])})"]

    def reset(self, node) -> str:
        """A dynamic workflow's loop counts its rounds in a reserved field, as its predicates see no iteration
        count: set to 0 on entry, and one more after each round of its body."""
        return self.create(step_name(node, "reset"),
                           f"async ({{ inputData }}) => ({{ ...inputData, {rounds(node)}: 0 }})")

    def counted(self, node) -> str:
        me = step_name(node, "round")
        self.prefix.append(me)
        counter = self.create(step_name(node, "count"), f"async ({{ inputData }}) => "
                              f"({{ ...inputData, {rounds(node)}: inputData.{rounds(node)} + 1 }})")
        chain = [*self.chain(node.children[0]), f".then({counter})"]
        self.prefix.pop()
        return self.register(me, chain)

    def repeat(self, node):
        count = node.params["count"]
        if self.dynamic:
            return [f".then({self.reset(node)})",
                    f'.dountil({self.counted(node)}, {{ predicate: {{ op: "gte", '
                    f'left: {{ path: "inputData.{rounds(node)}" }}, right: {{ literal: {count} }} }} }})']
        return [f".dountil({self.step(node.children[0])}, async ({{ iterationCount }}) => iterationCount >= {count})"]

    def loop(self, node):
        """Enter while the predicate holds and the count allows, and go round as long."""
        me, count, predicate = step_name(node, "rounds"), node.params["count"], node.params["predicate"]
        self.prefix.append(me)
        body = self.counted(node) if self.dynamic else self.step(node.children[0])
        self.prefix.pop()
        if self.dynamic:
            going = [f".then({self.reset(node)})", f'.dowhile({body}, {{ predicate: {{ op: "and", args: [',
                     f'  {{ op: "lt", left: {{ path: "inputData.{rounds(node)}" }}, right: {{ literal: {count} }} }},',
                     f'  {{ op: "truthy", value: {{ path: "inputData.{predicate}" }} }}] }} }})']
        else:
            going = [f".dowhile({body}, async ({{ inputData, iterationCount }}) => "
                     f"iterationCount < {count} && inputData.{predicate})"]
        round_ = self.register(me, going)
        skip = self.create(step_name(node, "skip"), "async ({ inputData }) => inputData")
        holds, fails = self.conditions(node)
        return [f".branch([[{holds}, {round_}], [{fails}, {skip}]])", f".then({self.taken(node, [round_, skip])})"]

    def parallel(self, node):
        branches = [self.step(child) for child in node.children]
        written = literal([sorted(self.contracts[child.uid].outputs) for child in node.children])
        join = step_name(node, "join")
        self.made += [f'const {join} = step("{join}", async ({{ inputData }}) => {{',
                      f"  const states = {literal(branches)}.map((id) => inputData[id]);",
                      f"  return {{ ...hidden(states[0]), ...joined(states.map(visible), {written}) }};",
                      "}, { inputSchema: z.any() });"]
        return [f".parallel([{', '.join(branches)}])", f".then({step_name(node, 'join')})"]

    def map(self, node):
        """Instances of the body in index order, combined into the state before the map. A dynamic workflow's
        mapping hands that state and the instances' states to the step that combines them."""
        base, fan, fold = (step_name(node, suffix) for suffix in ("base", "instances", "combine"))
        self.create(base, "async ({ inputData }) => inputData")
        count = f"Math.max(0, Math.min(inputData.{node.params['count']}, {MAP_LIMIT}))"
        self.made += [f'const {fan} = step("{fan}", async ({{ inputData }}) => Array.from({{ length: {count} }},',
                      "  (_, index) => ({ ...hidden(inputData), ...visible(inputData), "
                      f"{node.params['index']}: index }})),",
                      "  { outputSchema: z.array(STATE) });"]
        update = combined(self.contracts[node.children[0].uid].outputs, "updates")
        if self.dynamic:
            taking = ["async ({ inputData }) => {",
                      "  const before = inputData.base, updates = inputData.updates.map(visible);"]
        else:
            taking = ["async ({ inputData, getStepResult }) => {",
                      f'  const before = getStepResult("{base}"), updates = inputData.map(visible);']
        self.made += [f'const {fold} = step("{fold}", {taking[0]}', taking[1], f"  return {{ ...before, {update} }};",
                      f"}}, {{ inputSchema: {'z.any()' if self.dynamic else 'z.array(STATE)'} }});"]
        body = self.step(node.children[0])
        mapping = ([f'.map({{ base: {{ step: {base}, path: "." }}, updates: {{ step: {body}, path: "." }} }})']
                   if self.dynamic else [])
        return [f".then({base})", f".then({fan})", f".foreach({body}, {{ concurrency: {self.option['concurrency']} }})",
                *mapping, f".then({fold})"]

    def retry(self, node):
        """An atom is retried by its step's retries, or by option as a workflow of its own that retries its steps.
        A composite that may fail runs as a run of its own inside a step that retries; one that cannot, once."""
        body, attempts = node.children[0], node.params["attempts"]
        if not body.children:
            if self.option["retry"] != "workflow":
                return [f".then({self.atom(body, attempts - 1)})"]
            return [f".then({self.flow(body, step_name(node, 'retried'), True, attempts - 1)})"]
        if node.uid not in self.retried:
            return self.chain(body)
        workflow = self.flow(body, step_name(node, "attempts"), False)
        attempt = self.create(step_name(node, "attempt"), f'(params) => nested("{workflow}", params)',
                              [f"retries: {attempts - 1}", *self.paused("nested")])
        return [f".then({attempt})"]

    def recover(self, node):
        """One step runs the body as a run of its own, and after a failure by design the handler as another."""
        body = self.flow(node.children[0], step_name(node, "body"), False)
        handler = self.flow(node.children[1], step_name(node, "handler"), False)
        step = self.create(step_name(node), f'(params) => recovered("{body}", "{handler}", params)',
                           self.paused("nested"))
        return [f".then({step})"]

    def definitions(self) -> list[str]:
        """Make the program's workflow; the tools and the atoms' functions come before the statements that make
        the steps and the workflows (`made`), which the application's `boot` runs."""
        self.flow(self.case.program.root, "program", False)
        return [*self.tools, *self.functions]
