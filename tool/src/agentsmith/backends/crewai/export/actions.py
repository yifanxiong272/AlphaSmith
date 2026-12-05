"""The atoms of an exported application: what a flow method does with the state, as `lowering.py` and `tools.py`
run it.

Each atom gives the statements of a method over `state`, the workflow's fields in the flow's state, and the
expression of the update that the method writes back.
"""

import ast

from ....export import computed, name
from ....tools import function_source, tool_name


class Atoms:
    def __init__(self, case, analysis, option):
        self.case, self.analysis, self.contracts, self.option = case, analysis, analysis.node_contracts, option
        self.tools: list[str] = []  # Tools, before the flows that use them.

    def waiting(self, node) -> list[str]:
        """Under a perturbed schedule, the wait before an atom runs."""
        perturbed = self.option["crewai.schedule"] == "perturbed"
        return [f'await asyncio.sleep(wait("{node.uid}", state))'] if perturbed else []

    def atom(self, node) -> tuple[list[str], str]:
        """An atom's statements and the expression of its update; a request is methods of its own kind. The heap
        is the application's own store, outside the flow."""
        p = node.params
        if (shared := computed(node)) is not None:
            return shared
        if node.op == "invoke":
            return self.invoke(node)
        if node.op == "model":
            return self.model(node)
        address = (*node.uid.split("."), "value") if node.op == "store" else (p["namespace"], p["key"])
        written = [f'HEAP[{address!r}] = state["{p.get("src")}"]']
        if node.op == "put":
            return written, "{}"
        if node.op == "store":
            return written, f'{{"{p["dst"]}": HEAP[{address!r}]}}'
        return [], f'{{"{p["dst"]}": HEAP.get({address!r}, {p["default"]!r})}}'

    def tool(self, definition, function: str, called: str) -> str:
        """A tool of the application, under the name it is called by; returns the name of the tool's function."""
        self.tools += [f'@tool("{called}")', *ast.unparse(function_source(definition, function)).split("\n"), "", ""]
        return function

    def invoke(self, node) -> tuple[list[str], str]:
        call = node.params["call"]
        function = self.tool(call["tool"], tool_name(node.uid), tool_name(node.uid))
        bound = ", ".join(f"{key}=" + (f'state["{value["var"]}"]' if isinstance(value, dict) else repr(value))
                          for key, value in call["args"].items())
        return [], f'{{"{call["dst"]}": {function}.run({bound})}}'

    def model(self, node) -> tuple[list[str], str]:
        """One run of the agent loop on the model's next script, which the run consumes once it gives its answer."""
        agent, uid = node.params["agent"], node.uid
        tools = ", ".join(self.tool(tool["definition"], name(node) + "_" + tool["name"], tool["name"])
                          for tool in agent["tools"])
        cache = [] if self.option["crewai.cache"] is not False else ["cache=False"]
        prompt = ", ".join(f'"{field}": state["{field}"]' for field in sorted(agent["prompt"]))
        run = ", ".join([f'"agent {uid}"', "script", "prompt", f"[{tools}]", f'"{agent["interceptor"]}"', *cache])
        return ([f'script = REPLIES["{uid}"][seen.get("{uid}", 0) % len(REPLIES["{uid}"])]',
                 f"prompt = json.dumps({{{prompt}}}, ensure_ascii=False, sort_keys=True)",
                 f"text = await agent_run({run})", f'seen["{uid}"] = seen.get("{uid}", 0) + 1'],
                f'{{"{agent["dst"]}": text}}')
