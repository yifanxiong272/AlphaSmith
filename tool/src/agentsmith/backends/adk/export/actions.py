"""The atoms of an exported application: what a node does with its state, as `lowering.py` and `tools.py` run it.

Each atom gives the statements of a node function over `state` and its context `ctx` (and `answer`, the reply to a
request), and the expression of the update; the authoring decides how the function is declared and what it gives.
"""

import ast

from ....export import computed, name
from ....tools import function_source, tool_name
from ..lowering import coroutines, key
from ..tools import OUTPUT

YIELDING = {"generator", "asyncgen"}  # The kinds of node function that yield their output.


class Atoms:
    def __init__(self, case, analysis, option):
        self.case, self.analysis, self.contracts, self.option = case, analysis, analysis.node_contracts, option
        self.artifacts = option["adk.heap"] == "artifact"  # Artifacts hold the heap's cells, or the session state.
        self.tools: list[str] = []  # Tool functions, before the nodes that use them.

    def cell(self, address) -> str:
        """The literal of a heap cell's name in the option's state scope."""
        return repr(key(tuple(address), self.option["adk.scope"] or "session"))

    def style(self, node) -> str:
        """How an atom's function is written: a coroutine, or by option a plain function or a generator; the atoms
        that await stay coroutines."""
        style = self.option["adk.functions"]
        return style if style not in (None, "async") and node.op not in coroutines(self.artifacts) else "async"

    def waiting(self, node) -> list[str]:
        """Under a perturbed schedule, the wait before an atom runs: asleep on the event loop or on its thread."""
        if self.option["adk.schedule"] != "perturbed":
            return []
        sleep = "await asyncio.sleep" if self.style(node) == "async" else "time.sleep"
        return [f'{sleep}(wait("{node.uid}", state))']

    def emitted(self, value: str, kind: str, route: str | None = None) -> list[str]:
        """The statements by which a node function gives its output, and its route if it routes: returned or
        yielded (in an Event with a route), or set on its context, which ADK emits once the function ends."""
        if self.option["adk.emit"] == "context":
            return [*([f"ctx.route = {route}"] if route else []), f"ctx.output = {value}",
                    *(["yield"] if kind in YIELDING else [])]
        value = f"Event(route={route}, output={value})" if route else value
        return [f"{'yield' if kind in YIELDING else 'return'} {value}"]

    def atom(self, node) -> tuple[list[str], str]:
        """An atom's statements and the expression of its update."""
        p = node.params
        if (shared := computed(node)) is not None:
            return shared
        if node.op == "request":
            return [], f'{{"{p["dst"]}": answer}}'
        if node.op == "invoke":
            return self.invoke(node)
        if node.op == "model":
            return self.model(node)
        cell = self.cell((*node.uid.split("."), "value") if node.op == "store" else (p["namespace"], p["key"]))
        write = (f'await ctx.save_artifact({cell}, types.Part.from_text(text=json.dumps(state["{p.get("src")}"])))'
                 if self.artifacts else f'ctx.state[{cell}] = state["{p.get("src")}"]')
        default = f', {p["default"]!r}' if node.op == "get" else ""
        read = f"await loaded(ctx, {cell}{default})" if self.artifacts else f"ctx.state.get({cell}{default})"
        if node.op == "put":
            return [write], "{}"
        return ([write] if node.op == "store" else []), f'{{"{p["dst"]}": {read}}}'

    def tool(self, definition, function: str) -> str:
        """A tool as a function of the application; returns the function's name."""
        self.tools += ast.unparse(function_source(definition, function)).split("\n") + ["", ""]
        return function

    def invoke(self, node) -> tuple[list[str], str]:
        """A FunctionTool run as a node of the workflow."""
        call = node.params["call"]
        function = self.tool(call["tool"], tool_name(node.uid))
        bound = ", ".join(f'"{key}": ' + (f'state["{value["var"]}"]' if isinstance(value, dict) else repr(value))
                          for key, value in call["args"].items())
        return [], f'{{"{call["dst"]}": await ctx.run_node(FunctionTool({function}), {{{bound}}})}}'

    def model(self, node) -> tuple[list[str], str]:
        """One run of an LlmAgent on the model's next script, which the run consumes once it gives its answer."""
        agent, uid, option = node.params["agent"], node.uid, self.option
        tools = ", ".join(f'"{tool["name"]}": ' + self.tool(tool["definition"], name(node) + "_" + tool["name"])
                          for tool in agent["tools"])
        given = [f"{key}=True" for key, setting in (("approval", "adk.tool_approval"), ("callbacks",
                                                                                        "adk.agent_callbacks"))
                 if option[setting]]
        if option["adk.output_key"]:
            given.append(f'output_key="{OUTPUT}{uid}"')
        prompt = ", ".join(f'"{field}": state["{field}"]' for field in sorted(agent["prompt"]))
        run = ", ".join(["ctx", f'"model_{tool_name(uid)}"', "script", "prompt", f"{{{tools}}}",
                         f'"{agent["interceptor"]}"', *given])
        return ([f'script = REPLIES["{uid}"][seen.get("{uid}", 0) % len(REPLIES["{uid}"])]',
                 f"prompt = json.dumps({{{prompt}}}, ensure_ascii=False, sort_keys=True)",
                 f"text = await agent_run({run})", f'seen["{uid}"] = seen.get("{uid}", 0) + 1'],
                f'{{"{agent["dst"]}": text}}')
