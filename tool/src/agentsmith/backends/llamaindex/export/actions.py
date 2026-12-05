"""The atoms of an exported application: what a step does with its state, as `lowering.py` and `tools.py` run it.

Each atom gives the statements of a step over `state`, with the heap as the step receives it (the resource `heap`,
or the run's context `ctx`), and the expression of the update.
"""

import ast

from ....export import computed, name
from ....tools import function_source, tool_name
from ...native import address_key
from ..lowering import HEAP, MEMORY, STATES


class Atoms:
    def __init__(self, case, analysis, option):
        self.case, self.analysis, self.contracts, self.option = case, analysis, analysis.node_contracts, option
        self.memory = bool({node.op for node in case.program.root.walk()} & MEMORY)  # The program uses the heap.
        self.typed = STATES.get(option["llamaindex.heap"])  # The run state's model, if it is typed.
        # The heap's cells live in a resource, or in the run's Context store.
        self.resource = self.memory and option["llamaindex.heap"] not in ("context", *STATES)
        self.timeout = option["llamaindex.timeout"]
        self.tools: list[str] = []  # Tool functions, before the steps that use them.

    def waiting(self, node) -> list[str]:
        """Under a perturbed schedule, the wait before an atom runs."""
        perturbed = self.option["llamaindex.schedule"] == "perturbed"
        return [f'await asyncio.sleep(wait("{node.uid}", state))'] if perturbed else []

    def written(self, cell: str, value: str) -> list[str]:
        """The statements that write a heap cell: into the resource's collection, or into the Context store, where
        it is a key of its own or, in a typed state, an entry of the declared field, edited in place or set by its
        store path."""
        if self.resource:
            return [f'await heap.aput({cell!r}, {{"value": {value}}}, collection="{HEAP}")']
        if self.typed and self.option["llamaindex.heap"] != "typed-path":
            return ["async with ctx.store.edit_state() as held:", f"    held.cells[{cell!r}] = {value}"]
        return [f"await ctx.store.set({('cells.' if self.typed else '') + cell!r}, {value})"]

    def read(self, cell: str, default) -> tuple[list[str], str]:
        """The statements and the expression that read a heap cell."""
        if self.resource:
            return ([f'item = await heap.aget({cell!r}, collection="{HEAP}")'],
                    f'{default!r} if item is None else item["value"]')
        if self.typed and self.option["llamaindex.heap"] != "typed-path":
            return [], f"(await ctx.store.get_state()).cells.get({cell!r}, {default!r})"
        return [], f"await ctx.store.get({('cells.' if self.typed else '') + cell!r}, default={default!r})"

    def atom(self, node) -> tuple[list[str], str]:
        """An atom's statements and the expression of its update; a request is a step of its own kind."""
        p = node.params
        if (shared := computed(node)) is not None:
            return shared
        if node.op == "invoke":
            return self.invoke(node)
        if node.op == "model":
            return self.model(node)
        cell = address_key((*node.uid.split("."), "value") if node.op == "store" else (p["namespace"], p["key"]))
        if node.op == "put":
            return self.written(cell, f'state["{p["src"]}"]'), "{}"
        statements, value = self.read(cell, p.get("default"))
        return ([*(self.written(cell, f'state["{p["src"]}"]') if node.op == "store" else []), *statements],
                f'{{"{p["dst"]}": {value}}}')

    def tool(self, definition, function: str) -> str:
        """A tool as a function of the application; returns the function's name."""
        self.tools += ast.unparse(function_source(definition, function)).split("\n") + ["", ""]
        return function

    def invoke(self, node) -> tuple[list[str], str]:
        """A call of a FunctionTool."""
        call = node.params["call"]
        function = self.tool(call["tool"], tool_name(node.uid))
        bound = ", ".join(f"{key}=" + (f'state["{value["var"]}"]' if isinstance(value, dict) else repr(value))
                          for key, value in call["args"].items())
        return ([f'tool = FunctionTool.from_defaults(fn={function}, name="{function}", '
                 'description="Generated deterministic tool.")', f"output = await tool.acall({bound})"],
                f'{{"{call["dst"]}": output.raw_output}}')

    def model(self, node) -> tuple[list[str], str]:
        """One run of the agent loop on the model's next script, which the run consumes once it gives its answer."""
        agent, uid, option = node.params["agent"], node.uid, self.option
        tools = ", ".join(f'"{tool["name"]}": ' + self.tool(tool["definition"], name(node) + "_" + tool["name"])
                          for tool in agent["tools"])
        given = ([f'loop="{option["llamaindex.agent"]}"'] if option["llamaindex.agent"] != "function" else []) + (
            [] if option["llamaindex.streaming"] else ["streaming=False"])
        prompt = ", ".join(f'"{field}": state["{field}"]' for field in sorted(agent["prompt"]))
        run = ", ".join(["script", "prompt", f"{{{tools}}}", f'"{agent["interceptor"]}"', *given])
        return ([f'script = REPLIES["{uid}"][seen.get("{uid}", 0) % len(REPLIES["{uid}"])]',
                 f"prompt = json.dumps({{{prompt}}}, ensure_ascii=False, sort_keys=True)",
                 f"text = await agent_run({run})", f'seen["{uid}"] = seen.get("{uid}", 0) + 1'],
                f'{{"{agent["dst"]}": text}}')
