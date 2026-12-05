"""Native leaf payloads and their checked callables.

Payloads return state updates; a supplied continuation receives checked results.
This layer does not interpret graph topology or routing.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from functools import wraps

from langgraph.runtime import Runtime
from langgraph.types import interrupt

from ...contracts import Contract, InjectedFailure
from ...events import Trace
from ...functions import FUNCTIONS
from ...ir import Node
from ..native import checked_span, checked_update
from .tools import invoke, model


def _function(factory):
    @wraps(factory)  # Report the shared function as the native binding.
    def action(node):
        function = factory(node)
        return lambda state, runtime: function(state)
    return action


def _request(node):
    return lambda state, runtime: {node.params["dst"]: interrupt({"request": node.uid})}


def _flaky(node):
    key = node.params["field"]

    def action(state, runtime):
        if runtime.context.replies.next(node.uid):
            raise InjectedFailure(f"{node.uid}:user")
        return {key: state[key]}
    return action


def _store(node):
    namespace = tuple(node.uid.split("."))

    def action(state, runtime):
        runtime.store.put(namespace, "value", {"value": state[node.params["src"]]})
        item = runtime.store.get(namespace, "value")
        return {node.params["dst"]: item.value["value"]}
    return action


def _put(node):
    namespace, key = (node.params["namespace"],), node.params["key"]

    def action(state, runtime):
        runtime.store.put(namespace, key, {"value": state[node.params["src"]]})
        return {}
    return action


def _get(node):
    namespace, key = (node.params["namespace"],), node.params["key"]

    def action(state, runtime):
        item = runtime.store.get(namespace, key)
        value = node.params["default"] if item is None else item.value["value"]
        return {node.params["dst"]: value}
    return action


ActionFactory = Callable[[Node], Callable]
ACTIONS: dict[str, ActionFactory] = {
    **{name: _function(factory) for name, factory in FUNCTIONS.items()},
    "store": _store, "put": _put, "get": _get, "request": _request, "flaky": _flaky,
    "invoke": invoke, "model": model,
}


def checked_action(action, contract: Contract, uid: str, trace: Trace, finish, *, role="node",
                   asynchronous=False):
    """Check the payload once, then hand its update to the compiler's continuation.

    Under an asynchronous API a payload's asynchronous form, if it has one, runs instead, so that
    framework work it starts (a nested graph, an agent loop) takes the framework's async path."""
    if asynchronous and hasattr(action, "asynchronous"):
        async def achecked(state: dict, runtime: Runtime):
            if trace.delay:
                await asyncio.sleep(trace.delay(uid, state))
            with checked_span(uid, contract, trace, state, role):
                output = checked_update(uid, contract, await action.asynchronous(state, runtime))
            return finish(state, output)
        return achecked

    def checked(state: dict, runtime: Runtime):
        if trace.delay:
            time.sleep(trace.delay(uid, state))
        with checked_span(uid, contract, trace, state, role):
            output = checked_update(uid, contract, action(state, runtime))
        return finish(state, output)
    return checked
