"""Payloads of Microsoft Agent Framework nodes, one factory per atomic component.

A payload receives the state, its workflow context and the reply that resumed it
(for a pausing node) and returns the state update; Compiler checks its contract.
"""

from collections.abc import Awaitable, Callable
from functools import wraps
from typing import Any

from agent_framework import WorkflowContext

from ...contracts import InjectedFailure
from ...functions import FUNCTIONS
from ...ir import Node
from ...models import render
from ...tools import arguments
from .tools import invoke_call, model_run


Payload = Callable[[dict[str, Any], WorkflowContext, Any], Awaitable[dict[str, Any]]]
STORE = "agentsmith:store:"  # Workflow-state key prefix of node-private heap cells.


def cell(address: tuple[str, ...]) -> str:
    return STORE + ":".join(address)


def _function(factory):
    @wraps(factory)  # Report the shared function as the native binding.
    def action(node, compiler) -> Payload:
        function = factory(node)

        async def payload(state, ctx, reply):
            return function(state)
        return payload
    return action


def _invoke(node, compiler) -> Payload:
    call, native = node.params["call"], invoke_call(node, model_arguments=compiler.model_arguments)

    async def payload(state, ctx, reply):
        return {call["dst"]: await native(arguments(call["args"], state))}
    return payload


def _model(node, compiler) -> Payload:
    agent, run = node.params["agent"], model_run(node.params["agent"], approval=compiler.approval,
                                              stream=compiler.model_stream, passing=compiler.middleware,
                                              session=compiler.session, provider=compiler.provider)

    async def payload(state, ctx, reply):
        prompt = render({field: state[field] for field in agent["prompt"]})
        answer = await run(compiler.replies.upcoming(node.uid), prompt)
        compiler.replies.delivered(node.uid)
        return {agent["dst"]: answer}
    return payload


def _request(node, compiler) -> Payload:
    async def payload(state, ctx, reply):
        return {node.params["dst"]: reply}
    return payload


def _flaky(node, compiler) -> Payload:
    key = node.params["field"]

    async def payload(state, ctx, reply):
        if compiler.replies.next(node.uid):
            raise InjectedFailure(f"{node.uid}:user")
        return {key: state[key]}
    return payload


def _store(node, compiler) -> Payload:
    key = cell((*node.uid.split("."), "value"))

    async def payload(state, ctx, reply):
        ctx.set_state(key, state[node.params["src"]])
        return {node.params["dst"]: ctx.get_state(key)}
    return payload


def _put(node, compiler) -> Payload:
    address = (node.params["namespace"], node.params["key"])

    async def payload(state, ctx, reply):  # Into the shared collection, or else the workflow's state.
        if compiler.store is None:
            ctx.set_state(cell(address), state[node.params["src"]])
        else:
            await compiler.store.put(address, state[node.params["src"]])
        return {}
    return payload


def _get(node, compiler) -> Payload:
    address = (node.params["namespace"], node.params["key"])

    async def payload(state, ctx, reply):
        if compiler.store is None:
            return {node.params["dst"]: ctx.get_state(cell(address), node.params["default"])}
        return {node.params["dst"]: await compiler.store.get(address, node.params["default"])}
    return payload


ACTIONS: dict[str, Callable[[Node, Any], Payload]] = {
    **{name: _function(factory) for name, factory in FUNCTIONS.items()},
    "invoke": _invoke, "model": _model, "request": _request, "flaky": _flaky,
    "store": _store, "put": _put, "get": _get,
}
