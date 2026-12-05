"""The atoms of an exported application: what a step does with its input, as `Lowering.payload` in `js/server.mjs`
and `runtime.py` run it.

Each atom gives the JavaScript statements of a step's function over `state`, the workflow's fields in the step's
input, and the expression of the update that the step adds to its input.
"""

import json

from ....export import js_computed, js_literal as literal, js_operation, name
from ....tools import definition_type, tool_name
from ..runtime import MastraBackend

SCHEMAS = {"int": "z.number().int()", "bool": "z.boolean()", "str": "z.string()"}
DEFAULTS = {key.removeprefix("mastra."): values[0] for key, values in MastraBackend.options.items()}


def step_name(node, suffix="step") -> str:
    return f"{name(node)}_{suffix}"


def cell(address) -> str:
    """The literal of a heap cell's key: its address as JSON text."""
    return literal(json.dumps(list(address), ensure_ascii=False, separators=(",", ":")))


class Atoms:
    def __init__(self, case, analysis, option):
        self.case, self.analysis, self.contracts = case, analysis, analysis.node_contracts
        # The options by their short names, an option without effect at its default, as the backend builds with.
        self.option = {key.removeprefix("mastra."): DEFAULTS[key.removeprefix("mastra.")] if value is None else value
                       for key, value in option.items()}
        self.stored = self.option["heap"] == "store"  # The application's own store holds the heap, or the state.
        self.suspends = option["mastra.resume"] is not None  # Some step may suspend: a request, or an approval.
        self.approving = bool(option["mastra.tool_approval"])  # Some model asks to approve its tool calls.
        self.tools: list[str] = []  # Tools, before the steps that use them.

    def entering(self, node) -> list[str]:
        """What every atom's step starts with: under a perturbed schedule a wait, and by option a progress event
        written into the run's stream."""
        return [*([f'await sleep(wait("{node.uid}", state));'] if self.option["schedule"] == "perturbed" else []),
                *([f'await writer?.write({{ type: "progress", uid: "{node.uid}" }});']
                  if self.option["writer"] else [])]

    def label(self, node) -> str:
        """By option, a pause carries its node as its resume label."""
        return f', {{ resumeLabel: "{node.uid}" }}' if self.option["pauses"] == "labels" else ""

    def written(self, key: str, value: str) -> list[str]:
        """The statements that write a heap cell: a key of the workflow state, or of the application's store, which
        is on the same storage."""
        if not self.stored:
            return [f"await setState({{ [{key}]: {value} }});"]
        return [*(["await sleep(0.002);"] if self.option["latency"] == "slow" else []), f"store.set({key}, {value});"]

    def atom(self, node) -> tuple[list[str], str]:
        """An atom's statements and the expression of its update."""
        p, uid = node.params, node.uid
        if (shared := js_computed(node)) is not None:
            return shared
        if node.op == "request":
            return ([f'if (resumeData === undefined) return suspend({{ request: "{uid}" }}{self.label(node)});'],
                    f'{{ {p["dst"]}: resumeData.value }}')
        if node.op == "invoke":
            return self.invoke(node)
        if node.op == "model":
            return self.model(node)
        if node.op == "put":
            return self.written(cell((p["namespace"], p["key"])), f'state.{p["src"]}'), "{}"
        if node.op == "get":
            key = cell((p["namespace"], p["key"]))
            return ([f"const value = {'store.get(' + key + ')' if self.stored else 'held?.[' + key + ']'};"],
                    f'{{ {p["dst"]}: value !== undefined ? value : {literal(p["default"])} }}')
        key = cell((*uid.split("."), "value"))  # A store's private cell; a step's own state is read at its start.
        return (self.written(key, f'state.{p["src"]}'),
                f'{{ {p["dst"]}: {"store.get(" + key + ")" if self.stored else "state." + p["src"]} }}')

    def tool(self, definition, constant: str, called: str, interceptor: str | None = None) -> str:
        """A tool of the application, declared with its typed parameters; returns its name in the application. A
        tool that a workflow calls declares its defaults; a model's tool leaves them to its body, which takes them
        after the node's interceptor saw the call as the model made it."""
        params, output = definition_type(definition)
        defaults = definition["defaults"]
        if interceptor is None:
            schema = ", ".join(f"{key}: {SCHEMAS[dtype.value]}" + (
                f".default({literal(defaults[key])})" if key in defaults else "") for key, dtype in params.items())
            run = f"({{ {', '.join(params)} }}) => {js_operation(definition)}"
        else:
            schema = ", ".join(f"{key}: {SCHEMAS[dtype.value]}" + (".optional()" if key in defaults else "")
                               for key, dtype in params.items())
            given = ", ".join(f"{key} = {literal(defaults[key])}" if key in defaults else key for key in params)
            run = (f'intercepted("{interceptor}", {literal(output.python_type())}, '
                   f"({{ {given} }}) => {js_operation(definition)})")
        self.tools += [f"const {constant} = createTool({{",
                       f'  id: "{called}", description: "Generated deterministic tool.",',
                       f"  inputSchema: z.object({{ {schema} }}),", f"  execute: {run},", "});", ""]
        return constant

    def invoke(self, node) -> tuple[list[str], str]:
        call = node.params["call"]
        constant = self.tool(call["tool"], tool_name(node.uid), tool_name(node.uid))
        bound = ", ".join(f"{key}: " + (f'state.{value["var"]}' if isinstance(value, dict) else literal(value))
                          for key, value in call["args"].items())
        return [], f'{{ {call["dst"]}: await {constant}.execute({{ {bound} }}, {{}}) }}'

    def prompt(self, node) -> str:
        fields = ", ".join(f"{field}: state.{field}" for field in sorted(node.params["agent"]["prompt"]))
        return f"pyjson({{ {fields} }})"

    def agent(self, node) -> str:
        """The expression of a model node's Agent over the scripted model and the node's tools, each behind the
        node's interceptor; by option, with processors that pass everything on unchanged."""
        agent, me = node.params["agent"], step_name(node, "agent")
        returns = ", ".join(f'{tool["name"]}: "{definition_type(tool["definition"])[1].value}"'
                            for tool in agent["tools"])
        tools = ", ".join(f'{tool["name"]}: ' + self.tool(tool["definition"], f'{name(node)}_{tool["name"]}',
                                                           tool["name"], agent["interceptor"])
                          for tool in agent["tools"])
        processors = (", inputProcessors: [PASS_THROUGH], outputProcessors: [PASS_THROUGH]"
                      if self.option["processors"] else "")
        return (f'new Agent({{ id: "{me}", name: "{me}", instructions: "", '
                f'model: scripted("{node.uid}", {{ {returns} }}), tools: {{ {tools} }}{processors} }})')

    def model(self, node) -> tuple[list[str], str]:
        """One run of the node's agent on the model's next script, which the run consumes once it gives its answer;
        or, by option, a tool call that the run asks to approve, which suspends the step until its resume approves
        the call."""
        uid, option = node.uid, self.option
        settings = (f"{{ streaming: {literal(bool(option['model_stream']))}, "
                    f"approval: {literal(bool(option['tool_approval']))}, concurrency: {option['tool_concurrency']}, "
                    f"piped: {literal(bool(option['writer']))} }}")
        approved = "resumeData !== undefined ? suspendData?.approval : undefined" if self.approving else "undefined"
        asking = ([f'if (approval) return suspend({{ request: "{uid}", approval }}{self.label(node)});']
                  if self.approving else [])
        return ([f'const agent = mastra.getAgent("{step_name(node, "agent")}");',
                 f"const {{ text{', approval' if self.approving else ''} }} = await agentRun("
                 f"agent, {self.prompt(node)}, {approved}, {settings}, writer);", *asking,
                 f'seen["{uid}"] = (seen["{uid}"] ?? 0) + 1;'],
                f'{{ {node.params["agent"]["dst"]}: text }}')
