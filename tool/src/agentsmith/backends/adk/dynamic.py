"""The dynamic-node lowering: one orchestrator per workflow drives the IR through ctx.run_node.

Leaves are the graph lowering's own nodes, run as dynamic children with automatic
run ids. Sequence, choice and repeat are the orchestrator's control flow, subgraph
runs a nested orchestrated workflow, and parallel fans out through a parallel-worker
node, ADK's documented form of dynamic fan-out. Orchestrators rerun on resume, and
ADK rehydrates the children that already completed.
"""

from dataclasses import dataclass, field

from google.adk.workflow import START, FunctionNode, RetryConfig, Workflow
from google.adk.workflow import node as native_node

from ...functions import chosen
from ...ir import Node
from ..native import joined
from .lowering import ACTIONS, Compiler, mapped, retrying


# --- Composites: the orchestrator's own control flow over dynamic nodes -----------------------------------------------

async def _sequence(c, ctx, node, state):
    return await c.run(ctx, node.children[1], await c.run(ctx, node.children[0], state))


async def _parallel(c, ctx, node, state):
    outputs = await ctx.run_node(c.workers[node.uid], node_input=[{"branch": index, "state": state}
                                                                  for index in range(len(node.children))])
    return joined(node.uid, outputs, [c.analysis.node_contracts[child.uid].outputs for child in node.children])


async def _choice(c, ctx, node, state):
    return await c.run(ctx, node.children[0 if chosen(node, state) else 1], state)


async def _repeat(c, ctx, node, state):
    for _ in range(node.params["count"]):
        state = await c.run(ctx, node.children[0], state)
    return state


async def _loop(c, ctx, node, state):
    for _ in range(node.params["count"]):
        if not chosen(node, state):
            break
        state = await c.run(ctx, node.children[0], state)
    return state


async def _map(c, ctx, node, state):
    return await c.maps[node.uid](ctx, state)


async def _subgraph(c, ctx, node, state):
    return await ctx.run_node(c.workflows[node.uid], node_input=state)


# A retry is a nested workflow or action with a native policy.
COMPOSITES = {"sequence": _sequence, "parallel": _parallel, "choice": _choice, "repeat": _repeat, "loop": _loop,
              "retry": _subgraph, "subgraph": _subgraph, "map": _map}


# --- The compiler: a workflow tree to the framework's workflow --------------------------------------------------------

@dataclass
class DynamicCompiler(Compiler):
    leaves: dict = field(default_factory=dict)
    workers: dict = field(default_factory=dict)
    workflows: dict = field(default_factory=dict)
    maps: dict = field(default_factory=dict)

    async def run(self, ctx, node: Node, state: dict) -> dict:
        if node.op in ACTIONS:
            for leaf in self.leaves[node.uid]:
                state = await ctx.run_node(leaf, node_input=state)
            return state
        return await COMPOSITES[node.op](self, ctx, node, state)

    def define(self, node: Node):
        if node.op in ACTIONS:
            self.leaves[node.uid] = self.leaf(node)
        elif node.op == "parallel":
            async def branch(ctx, node_input: dict):
                return await self.run(ctx, node.children[node_input["branch"]], node_input["state"])
            self.workers[node.uid] = native_node(branch, name=self.name(node, "branches"), rerun_on_resume=True,
                                                 parallel_worker=True,
                                                 max_parallel_workers=self.option.get("adk.concurrency"))
        elif node.op == "map":
            async def instance(ctx, node_input: dict):
                return await self.run(ctx, node.children[0], node_input)
            self.maps[node.uid] = mapped(node, self, instance, self.name(node, "instances"))
        elif self.retried_action(node):
            self.workflows[node.uid] = self.action(node.children[0], retrying(node, self.backoff))
            return
        elif node.op in {"subgraph", "retry"}:
            self.workflows[node.uid] = self.nested().compile(node.children[0], self.name(node, "workflow"),
                                                             retry=retrying(node, self.backoff))
            return  # The nested compiler defines the subtree.
        for child in node.children:
            self.define(child)

    def compile(self, node: Node, name: str, retry: RetryConfig | None = None) -> Workflow:
        self.define(node)

        async def orchestrate(ctx, node_input: dict):
            return await self.run(ctx, node, node_input)
        return Workflow(name=name, edges=[(START, FunctionNode(func=orchestrate, name=self.name(node, "orchestrator"),
                                                                rerun_on_resume=True))], retry_config=retry,
                        timeout=self.timeout, max_concurrency=self.option.get("adk.concurrency"))
