"""The functional workflow lowering: leaves are steps; composites are the workflow's own control flow.

Every leaf, a pause included, is a `@step` identified by its node and loop iterations,
so a resumed run replays completed leaves and each resume answers only the new
requests, as with the graph lowering. The identity is either given (a replay key, and
the pause's request id) or derived by the framework (from a durable step's arguments,
and `auto::<index>` request ids in call order). Branching and parallelism use plain
Python and `asyncio.gather`, the documented idioms.
"""

import asyncio
import json
from dataclasses import dataclass, field
from functools import partial

from agent_framework import RunContext, step, workflow

from ...functions import chosen, combined, instances
from ...ir import Node
from ..native import declared
from .actions import ACTIONS
from .lowering import Compiler, Packet, Pause


# --- Composites: the workflow function's own control flow over steps --------------------------------------------------

async def _sequence(f, node, state, path):
    left = await f.run(node.children[0], state, path)
    right = await f.run(node.children[1], {**state, **left}, path)
    return {**left, **right}


async def _parallel(f, node, state, path):
    updates = await asyncio.gather(*(f.run(child, state, path) for child in node.children))
    return {key: value for update in updates for key, value in update.items()}


async def _choice(f, node, state, path):
    current = {**state, **await f.run(node.children[0 if chosen(node, state) else 1], state, path)}
    return {key: current[key] for key in f.analysis.node_contracts[node.uid].outputs}


async def _repeat(f, node, state, path):
    updates = {}
    for index in range(node.params["count"]):
        updates.update(await f.run(node.children[0], {**state, **updates}, (*path, index)))
    return updates


async def _loop(f, node, state, path):
    current = dict(state)
    for index in range(node.params["count"]):
        if not chosen(node, current):
            break
        current.update(await f.run(node.children[0], current, (*path, index)))
    return {key: current[key] for key in f.analysis.node_contracts[node.uid].outputs}


async def _recover(f, node, state, path):
    body, handler = node.children
    try:
        update = await f.run(body, state, path)
    except BaseException as exc:  # A pause is not a declared failure, so it passes through.
        if not declared(exc, f.analysis.node_contracts[body.uid].raises):
            raise
        update = None  # The handler runs outside the except block, its failures unchained.
    if update is None:
        update = await f.run(handler, state, path)
    current = {**state, **update}
    return {key: current[key] for key in f.analysis.node_contracts[node.uid].outputs}


async def _retry(f, node, state, path):
    body = node.children[0]
    for attempt in range(node.params["attempts"]):
        try:  # Each attempt has its own replay path: one run may not repeat a replay key.
            return await f.run(body, state, (*path, attempt))
        except BaseException as exc:  # A pause is not a declared failure, so it passes through.
            if not declared(exc, f.analysis.node_contracts[body.uid].raises) or attempt == node.params["attempts"] - 1:
                raise


async def _map(f, node, state, path):
    body = node.children[0]
    updates = await asyncio.gather(*(f.run(body, item, (*path, index))
                                     for index, item in enumerate(instances(node, state))))
    return combined(node.uid, f.analysis.node_contracts[body.uid].outputs, list(updates))


async def _subgraph(f, node, state, path):
    return await f.steps[node.uid](state, path)  # A step around the nested workflow's own steps.


COMPOSITES = {"sequence": _sequence, "parallel": _parallel, "choice": _choice, "repeat": _repeat, "loop": _loop,
              "recover": _recover, "retry": _retry, "map": _map, "subgraph": _subgraph}


# --- Leaves as steps, and the compiler --------------------------------------------------------------------------------

def replay_key(node: Node, path: tuple[int, ...]) -> str:
    return ".".join((node.uid, *map(str, path)))


LEAVES = {}  # The current compilation's leaves by node, for `leaf`.


@step
async def leaf(uid: str, state: dict, path: tuple, ctx: RunContext) -> dict:
    """Every leaf, when the framework derives step identity: a durable step (no closure), identified by
    its node, state and path; the path keeps iterations and map instances of one node apart."""
    return await LEAVES[uid](state, path, ctx)


@dataclass
class FunctionalCompiler(Compiler):
    steps: dict = field(default_factory=dict)
    identity: str = "explicit"  # Step replay keys and request ids given, or derived by the framework ("automatic").

    async def run(self, node: Node, state: dict, path: tuple[int, ...]) -> dict:
        if node.op in ACTIONS:
            return await self.steps[node.uid](state, path)
        return await COMPOSITES[node.op](self, node, state, path)

    def define(self, node: Node):
        explicit = self.identity != "automatic"
        if node.op == "subgraph":
            async def function(state, path, ctx: RunContext):
                return await self.run(node.children[0], state, path)
        elif node.op == "request":
            payload = ACTIONS[node.op](node, self)

            async def function(state, path, ctx: RunContext):
                reply = await ctx.request_info(Pause(node.uid, Packet(state)), int,
                                               request_id=replay_key(node, path) if explicit else None)
                return await self.checked(node, payload, state, ctx, reply)
        else:
            payload = ACTIONS[node.op](node, self)

            async def function(state, path, ctx: RunContext):
                return await self.checked(node, payload, state, ctx)
        if explicit:
            self.steps[node.uid] = step(function, name=self.name(node),
                                        replay_key=lambda state, path, node=node: replay_key(node, path))
        else:
            LEAVES[node.uid], self.steps[node.uid] = function, partial(leaf, node.uid)

    def compile(self, node: Node):
        for item in node.walk():
            if item.op in ACTIONS or item.op == "subgraph":
                self.define(item)

        async def agentsmith(packet: Packet):
            state = {**packet.data, **await self.run(node, dict(packet.data), ())}
            # Run as an agent, the workflow answers with its output's JSON text, the form its agent passes on as is.
            return json.dumps(state) if self.agent else Packet(state, "output")
        return workflow(agentsmith).build(checkpoint_storage=self.checkpoint_storage)
