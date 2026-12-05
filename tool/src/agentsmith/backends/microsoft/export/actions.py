"""The atoms of an exported application: what a node does with its state, as `actions.py` and `tools.py` run it.

Each atom gives the statements of a coroutine over `state` and the workflow's context `ctx` (and `answer`, the reply
to a request), and the expression of the update it returns; the authoring path decides how the coroutine is declared
and how the update leaves it.
"""

import ast

from ....export import computed, name
from ....tools import function_source, tool_name


class Atoms:
    def __init__(self, case, analysis, option):
        self.case, self.analysis, self.contracts, self.option = case, analysis, analysis.node_contracts, option
        ops = {node.op for node in case.program.root.walk()}
        # The shared heap is a collection outside the workflow, or cells of the workflow's state.
        self.collection = bool(ops & {"put", "get"}) and option["microsoft.heap"] != "state"
        self.stateful = "store" in ops or option["microsoft.heap"] == "state"  # The workflow's state holds cells.
        self.agent = option["microsoft.surface"] == "agent"  # The workflow runs as an agent.
        self.given = "checkpoint_storage=storage" if option["microsoft.checkpoint"] == "builder" else ""
        self.tools: list[str] = []  # Tool functions, before the nodes that use them.

    def waiting(self, node) -> list[str]:
        """Under a perturbed schedule, the wait before an atom runs."""
        perturbed = self.option["microsoft.schedule"] == "perturbed"
        return [f'await asyncio.sleep(wait("{node.uid}", state))'] if perturbed else []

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
        if node.op == "store":  # A cell of the workflow's state, private to the node.
            key = f'cell({(*node.uid.split("."), "value")!r})'
            return [f'ctx.set_state({key}, state["{p["src"]}"])'], f'{{"{p["dst"]}": ctx.get_state({key})}}'
        address = (p["namespace"], p["key"])
        if node.op == "put":
            return ([f'await store.put({address!r}, state["{p["src"]}"])' if self.collection else
                     f'ctx.set_state(cell({address!r}), state["{p["src"]}"])'], "{}")
        return [], (f'{{"{p["dst"]}": await store.get({address!r}, {p["default"]!r})}}' if self.collection else
                    f'{{"{p["dst"]}": ctx.get_state(cell({address!r}), {p["default"]!r})}}')

    def tool(self, definition, function: str) -> str:
        """A tool as a function of the application; returns the function's name."""
        self.tools += ast.unparse(function_source(definition, function)).split("\n") + ["", ""]
        return function

    def invoke(self, node) -> tuple[list[str], str]:
        """A call of a FunctionTool, with its arguments as they are or as the tool's input model."""
        call = node.params["call"]
        function = self.tool(call["tool"], tool_name(node.uid))
        bound = ", ".join(f'"{key}": ' + (f'state["{value["var"]}"]' if isinstance(value, dict) else repr(value))
                          for key, value in call["args"].items())
        given = f"{{{bound}}}"
        if self.option["microsoft.tool_arguments"] == "model":
            given = f"tool.input_model.model_validate({given})"
        return ([f'tool = FunctionTool(name="{function}", description="Generated deterministic tool.", '
                 f"func={function})"],
                f'{{"{call["dst"]}": await tool.invoke(arguments={given}, skip_parsing=True)}}')

    def model(self, node) -> tuple[list[str], str]:
        """One run of the agent loop on the model's next script, which the run consumes once it gives its answer."""
        agent, uid, option = node.params["agent"], node.uid, self.option
        tools = ", ".join(f'"{tool["name"]}": '
                          + self.tool(tool["definition"], name(node) + "_" + tool["name"])
                          for tool in agent["tools"])
        settings = {"approval": option["microsoft.tool_approval"] == "auto", "stream": option["microsoft.model_stream"],
                    "passing": option["microsoft.middleware"], "provider": option["microsoft.provider"]}
        given = [f"{key}=True" for key, value in settings.items() if value]
        if option["microsoft.session"] not in (None, "none"):
            given.append(f'session="{option["microsoft.session"]}"')
        prompt = ", ".join(f'"{field}": state["{field}"]' for field in sorted(agent["prompt"]))
        run = ", ".join(["script", "prompt", f"{{{tools}}}", f'"{agent["interceptor"]}"', *given])
        return ([f'script = REPLIES["{uid}"][seen.get("{uid}", 0) % len(REPLIES["{uid}"])]',
                 f"prompt = json.dumps({{{prompt}}}, ensure_ascii=False, sort_keys=True)",
                 f"text = await agent_run({run})", f'seen["{uid}"] = seen.get("{uid}", 0) + 1'],
                f'{{"{agent["dst"]}": text}}')
