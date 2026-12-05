"""The atoms of an exported application: what a node does with its state, as `actions.py` and `tools.py` run it.

Each atom gives the statements of a node function over `state` and `runtime`, and the expression of the update it
returns; the authoring path decides how the function is declared and how the update leaves it.
"""

import ast

from ....export import computed, name
from ....tools import definition_type, function_source, tool_name

AGENTS = {"graph": "agent_graph", "create_agent": "created_agent"}  # The agent loop of each `langgraph.agent`.


class Atoms:
    def __init__(self, case, analysis, option):
        self.case, self.analysis, self.contracts, self.option = case, analysis, analysis.node_contracts, option
        self.asynchronous = option["langgraph.api"].startswith("a")  # The application runs on an event loop.
        self.tools: list[str] = []  # Tool functions, before the nodes that use them.

    def awaits(self, node) -> bool:
        """Whether the atom's function is a coroutine: under an asynchronous API, a model's run of its agent loop."""
        return self.asynchronous and node.op == "model"

    def waiting(self, node) -> list[str]:
        """Under a perturbed schedule, the wait before an atom runs: asleep on its thread or on the event loop."""
        if self.option["langgraph.schedule"] != "perturbed":
            return []
        sleep = "await asyncio.sleep" if self.awaits(node) else "time.sleep"
        return [f'{sleep}(wait("{node.uid}", state))']

    def atom(self, node) -> tuple[list[str], str]:
        """An atom's statements and the expression of its update."""
        p = node.params
        if (shared := computed(node)) is not None:
            return shared
        if node.op == "request":
            return [], f'{{"{p["dst"]}": interrupt({{"request": "{node.uid}"}})}}'
        if node.op == "invoke":
            return self.invoke(node)
        if node.op == "model":
            return self.model(node)
        if node.op == "put":
            return ([f'runtime.store.put(("{p["namespace"]}",), "{p["key"]}", {{"value": state["{p["src"]}"]}})'],
                    "{}")
        if node.op == "get":
            return ([f'item = runtime.store.get(("{p["namespace"]}",), "{p["key"]}")'],
                    f'{{"{p["dst"]}": {p["default"]!r} if item is None else item.value["value"]}}')
        space = tuple(node.uid.split("."))  # A store's private cell.
        return ([f'runtime.store.put({space!r}, "value", {{"value": state["{p["src"]}"]}})'],
                f'{{"{p["dst"]}": runtime.store.get({space!r}, "value").value["value"]}}')

    def tool(self, definition, function: str) -> str:
        """A tool as a function of the application; returns the function's name."""
        self.tools += ast.unparse(function_source(definition, function)).split("\n") + ["", ""]
        return function

    def invoke(self, node) -> tuple[list[str], str]:
        call = node.params["call"]
        function = self.tool(call["tool"], tool_name(node.uid))
        bound = ", ".join(f'"{key}": ' + (f'state["{value["var"]}"]' if isinstance(value, dict) else repr(value))
                          for key, value in call["args"].items())
        return ([f'tool = StructuredTool.from_function({function}, name="{function}")'],
                f'{{"{call["dst"]}": tool.invoke({{{bound}}})}}')

    def model(self, node) -> tuple[list[str], str]:
        """One run of the agent loop on the model's next script, which the run consumes once it gives its answer."""
        agent, uid, option = node.params["agent"], node.uid, self.option
        returns = {tool["name"]: definition_type(tool["definition"])[1].value for tool in agent["tools"]}
        tools = ", ".join(
            f'StructuredTool.from_function({self.tool(tool["definition"], name(node) + "_" + tool["name"])}, '
            f'name="{tool["name"]}")' for tool in agent["tools"])
        mode = agent["interceptor"]
        wrapper = "None" if mode == "none" else f'interceptor("{mode}", {returns!r})'
        invoked = "await agent.ainvoke" if self.asynchronous else "agent.invoke"
        asking = option["langgraph.tool_approval"]
        approval = f'("{asking}", "{uid}")' if asking not in (None, "none") else "None"
        prompt = ", ".join(f'"{field}": state["{field}"]' for field in sorted(agent["prompt"]))
        scripted = "Streaming" if option["langgraph.model_stream"] else "Scripted"
        return ([f'script = REPLIES["{uid}"][seen.get("{uid}", 0) % len(REPLIES["{uid}"])]',
                 f'model = {scripted}(turns=script["turns"], answer=script["answer"], returns={returns!r})',
                 f"agent = {AGENTS[option['langgraph.agent']]}(model, [{tools}], {wrapper}, {approval})",
                 f"prompt = HumanMessage(json.dumps({{{prompt}}}, ensure_ascii=False, sort_keys=True))",
                 f'result = {invoked}({{"messages": [prompt]}})', f'seen["{uid}"] = seen.get("{uid}", 0) + 1',
                 'answer = result["messages"][-1].content  # Text, or the text blocks of a streamed answer.'],
                f'{{"{agent["dst"]}": answer if isinstance(answer, str) else '
                '"".join(block["text"] for block in answer)}')
