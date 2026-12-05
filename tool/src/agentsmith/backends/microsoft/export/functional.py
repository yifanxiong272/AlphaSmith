"""An application as a functional workflow, as `functional.py` lowers a workflow.

Every atom is a step, a composite is the workflow function's own control flow, and a nested workflow is a step
around its own steps. A step is identified by its node and its path (the iterations, attempts and map instances it
runs in), so that a resumed run replays the steps that completed: the identity is given, as a replay key and as the
request's identity, or derived by the framework from the arguments of one durable step that every node runs through.
"""

from ....export import combined, indent, name
from ....specs.core import MAP_LIMIT
from .actions import Atoms


def tupled(path: list[str]) -> str:
    """The expression of a path, given its terms."""
    return "path" if path == ["*path"] else f"({', '.join(path)}{',' if len(path) == 1 else ''})"


class Functional(Atoms):
    def __init__(self, case, analysis, option):
        super().__init__(case, analysis, option)
        self.explicit = option["microsoft.identity"] != "automatic"  # Whether the application gives the identities.
        self.functions: dict[str, list[str]] = {}  # A step's or a coroutine's name -> its source.

    def step(self, node) -> None:
        """Define an atom or a nested workflow as a step, once."""
        uid = node.uid
        if node.op == "subgraph":
            body = self.inline(node.children[0], "state", ["*path"]) + [f"return u_{name(node.children[0])}"]
        else:
            statements, update = self.atom(node)
            identity = f', request_id=at("{uid}", path)' if self.explicit else ""
            asked = ([f'answer = await ctx.request_info(Pause("{uid}", Packet(state)), int{identity})']
                     if node.op == "request" else [])
            body = [*asked, *self.waiting(node), *statements, f"return {update}"]
        context = ", ctx: RunContext" if not self.explicit or any("ctx." in line for line in body) else ""
        head = [f'@step(replay_key=lambda state, path: at("{uid}", path))'] if self.explicit else []
        tail = [] if self.explicit else [f'LEAVES["{uid}"] = {name(node)}', "", ""]
        self.functions[name(node)] = [*head, f"async def {name(node)}(state, path{context}):", *indent(body), "", "",
                                      *tail]

    def call(self, node, state: str, path: list[str]) -> str:
        """The expression that starts the node on a state: a step, or for a composite a coroutine of its own."""
        if name(node) not in self.functions:
            if node.children and node.op != "subgraph":
                body = self.inline(node, "state", ["*path"]) + [f"return u_{name(node)}"]
                self.functions[name(node)] = [f"async def {name(node)}(state, path):", *indent(body), "", ""]
            else:
                self.step(node)
        step = not node.children or node.op == "subgraph"
        function = f'leaf("{node.uid}", ' if step and not self.explicit else f"{name(node)}("
        return f"{function}{state}, {tupled(path)})"

    def kept(self, node, state: str) -> str:
        """A composite's update when only some of its children ran: its output fields as they now are."""
        keys = "".join(f'"{key}", ' for key in self.contracts[node.uid].outputs)
        return f"u_{name(node)} = {{key: {{**{state}, **u_{name(node)}}}[key] for key in ({keys})}}"

    def inline(self, node, state: str, path: list[str]) -> list[str]:
        """Statements that leave the node's update in `u_<node>`, given the expressions of its state and its path."""
        me, kids, index = f"u_{name(node)}", node.children, f"i_{name(node)}"
        if not kids or node.op == "subgraph":
            return [f"{me} = await {self.call(node, state, path)}"]
        if node.op == "sequence":
            left, right = (f"u_{name(kid)}" for kid in kids)
            return [*self.inline(kids[0], state, path), *self.inline(kids[1], f"{{**{state}, **{left}}}", path),
                    f"{me} = {{**{left}, **{right}}}"]
        if node.op == "parallel":
            branches = ", ".join(self.call(kid, state, path) for kid in kids)
            return [f"updates = await asyncio.gather({branches})  # Both start from the same state.",
                    f"{me} = {{key: value for update in updates for key, value in update.items()}}"]
        if node.op == "choice":
            return [f'if {state}["{node.params["predicate"]}"]:',
                    *indent(self.inline(kids[0], state, path) + [f"{me} = u_{name(kids[0])}"]),
                    "else:", *indent(self.inline(kids[1], state, path) + [f"{me} = u_{name(kids[1])}"]),
                    self.kept(node, state)]
        inner = [*path, index]  # An iteration, an attempt or an instance has a path of its own.
        if node.op == "repeat":
            body = self.inline(kids[0], f"{{**{state}, **{me}}}", inner)
            return [f"{me} = {{}}", f"for {index} in range({node.params['count']}):",
                    *indent([*body, f"{me}.update(u_{name(kids[0])})"])]
        if node.op == "loop":
            current = f"s_{name(node)}"
            return [f"{current} = dict({state})", f"for {index} in range({node.params['count']}):",
                    *indent([f'if not {current}["{node.params["predicate"]}"]:', "    break",
                             *self.inline(kids[0], current, inner), f"{current}.update(u_{name(kids[0])})"]),
                    f"{me} = {current}", self.kept(node, state)]
        if node.op == "recover":
            return ["try:", *indent(self.inline(kids[0], state, path) + [f"{me} = u_{name(kids[0])}"]),
                    "except Failure:", f"    {me} = None", f"if {me} is None:  # The handler runs after the failure.",
                    *indent(self.inline(kids[1], state, path) + [f"{me} = u_{name(kids[1])}"]), self.kept(node, state)]
        if node.op == "retry":
            last = node.params["attempts"] - 1
            return [f"for {index} in range({node.params['attempts']}):", "    try:",
                    *indent(indent(self.inline(kids[0], state, inner) + [f"{me} = u_{name(kids[0])}", "break"])),
                    "    except Failure:", f"        if {index} == {last}:", "            raise"]
        count = f'range(max(0, min({state}["{node.params["count"]}"], {MAP_LIMIT})))'  # A map.
        instance = self.call(kids[0], f'{{**{state}, "{node.params["index"]}": {index}}}', inner)
        return [f"updates = await asyncio.gather(*({instance} for {index} in {count}))",
                f"{me} = {{{', '.join(combined(self.contracts[kids[0].uid].outputs))}}}"]

    def definitions(self) -> list[str]:
        """The tools, the steps and the workflow function."""
        root = self.case.program.root
        main = self.inline(root, "state", [])
        # Run as an agent, the workflow answers with its output's JSON text, which its agent passes on as it is.
        output = f"{{**state, **u_{name(root)}}}"
        returned = f"json.dumps({output})" if self.agent else f'Packet({output}, "output")'
        return [*self.tools, *(line for source in self.functions.values() for line in source),
                "@workflow", "async def agentsmith(packet: Packet):",
                *indent(["state = packet.data", *main, f"return {returned}"]), "", ""]

    def compiled(self) -> list[str]:
        """The statement that makes the application of the workflow function."""
        return [f"application = agentsmith.build({self.given})"]
