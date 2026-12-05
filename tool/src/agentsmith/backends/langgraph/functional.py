"""The Functional API lowering: leaves are tasks; composites are the entrypoint's own control flow.

One evaluator serves both styles. It is a generator that yields batches of task
futures and receives their results (or their exception); a synchronous driver
resolves futures with `.result()`, an asynchronous one with `await`.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Any

from langgraph.func import entrypoint, task
from langgraph.runtime import get_runtime
from langgraph.types import CachePolicy

from ...analysis import Analysis
from ...events import Trace
from ...functions import chosen, combined, instances
from ...ir import Node, Program
from ..native import declared
from .actions import ActionFactory, checked_action
from .lowering import Compiler, retrying


# --- Composites: the entrypoint's own control flow over tasks ---------------------------------------------------------

def _sequence(f, node, state):
    left = yield from f.run(node.children[0], state)
    right = yield from f.run(node.children[1], {**state, **left})
    return {**left, **right}


def _parallel(f, node, state):
    # Both branches start from the same snapshot, as tasks running side by side.
    updates = yield [f.tasks[child.uid](state) for child in node.children]
    return {key: value for update in updates for key, value in update.items()}


def _choice(f, node, state):
    current = {**state, **(yield from f.run(node.children[0 if chosen(node, state) else 1], state))}
    return {key: current[key] for key in f.analysis.node_contracts[node.uid].outputs}


def _repeat(f, node, state):
    updates = {}
    for _ in range(node.params["count"]):
        updates.update((yield from f.run(node.children[0], {**state, **updates})))
    return updates


def _loop(f, node, state):
    current = dict(state)
    for _ in range(node.params["count"]):
        if not chosen(node, current):
            break
        current.update((yield from f.run(node.children[0], current)))
    return {key: current[key] for key in f.analysis.node_contracts[node.uid].outputs}


def _recover(f, node, state):
    body, handler = node.children
    try:
        (update,) = yield [f.tasks[body.uid](state)]  # The body task is the failure boundary.
    except BaseException as exc:
        if not declared(exc, f.analysis.node_contracts[body.uid].raises):
            raise
        update = None  # The handler runs outside the except block, its failures unchained.
    if update is None:
        update = yield from f.run(handler, state)
    current = {**state, **update}
    return {key: current[key] for key in f.analysis.node_contracts[node.uid].outputs}


def _retry(f, node, state):
    (update,) = yield [f.tasks[node.uid](state)]  # The retry's own task carries the policy.
    return update


def _map(f, node, state):
    body = node.children[0]
    updates = yield [f.tasks[body.uid](item) for item in instances(node, state)]
    return combined(node.uid, f.analysis.node_contracts[body.uid].outputs, updates)


def _subgraph(f, node, state):
    (update,) = yield [f.tasks[node.children[0].uid](state)]
    return update


COMPOSITES = {"sequence": _sequence, "parallel": _parallel, "choice": _choice, "repeat": _repeat, "loop": _loop,
              "recover": _recover, "retry": _retry, "map": _map, "subgraph": _subgraph}


# --- The compiler: a workflow tree to the framework's workflow --------------------------------------------------------

def _resolve(evaluation):
    result, error = None, None
    while True:
        try:
            batch = evaluation.throw(error) if error else evaluation.send(result)
        except StopIteration as stop:
            return stop.value
        try:
            result, error = [future.result() for future in batch], None
        except BaseException as exc:
            result, error = None, exc


async def _aresolve(evaluation):
    result, error = None, None
    while True:
        try:
            batch = evaluation.throw(error) if error else evaluation.send(result)
        except StopIteration as stop:
            return stop.value
        try:
            result, error = [await future for future in batch], None
        except BaseException as exc:
            result, error = None, exc


@dataclass
class FunctionalCompiler:
    program: Program
    analysis: Analysis
    actions: dict[str, ActionFactory]
    trace: Trace
    store: Any = None
    cache: Any = None
    asynchronous: bool = False
    timeout: Any = None  # A TimeoutPolicy of every task and of the entrypoint (async ones only).
    tasks: dict[str, Any] = field(init=False, default_factory=dict)

    def run(self, node: Node, state: dict):
        if node.op in self.actions:
            (update,) = yield [self.tasks[node.uid](state)]
            return update
        return (yield from COMPOSITES[node.op](self, node, state))

    def define(self, node: Node):
        """One task per node: a checked leaf, or a composite evaluated inside its own task."""
        if node.op in self.actions:
            checked = checked_action(self.actions[node.op](node), self.analysis.node_contracts[node.uid],
                                     node.uid, self.trace, lambda state, update: update,
                                     asynchronous=self.asynchronous)

            def leaf(state):
                return checked(state, get_runtime())

            async def aleaf(state):
                result = checked(state, get_runtime())
                return await result if inspect.isawaitable(result) else result
            function = aleaf if self.asynchronous else leaf
        else:
            # A retry's task evaluates its body, so that the policy reruns the body.
            evaluate = ((lambda state: self.run(node.children[0], state)) if node.op == "retry"
                        else (lambda state: COMPOSITES[node.op](self, node, state)))

            def composite(state):
                return _resolve(evaluate(state))

            async def acomposite(state):
                return await _aresolve(evaluate(state))
            function = acomposite if self.asynchronous else composite
        # Task caches are keyed by the qualified name, so every node needs its own.
        function.__name__ = function.__qualname__ = Compiler.name(node)
        cacheable = self.cache is not None and node.uid in self.analysis.cacheable
        self.tasks[node.uid] = task(function, cache_policy=CachePolicy() if cacheable else None,
                                    retry_policy=retrying(node, self.analysis) if node.op == "retry" else None,
                                    timeout=self.timeout)

    def compile(self, *, checkpointer=None, context_schema=None):
        for node in self.program.root.walk():
            self.define(node)
        root = self.program.root
        if self.asynchronous:
            async def workflow(state):
                return {**state, **await _aresolve(self.run(root, dict(state)))}
        else:
            def workflow(state):
                return {**state, **_resolve(self.run(root, dict(state)))}
        return entrypoint(checkpointer=checkpointer, store=self.store, cache=self.cache,
                          context_schema=context_schema, timeout=self.timeout)(workflow)
