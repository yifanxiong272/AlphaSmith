"""Node functions of generated programs that use no framework resource.

Native backends register these as the program's node callbacks. The reference
evaluator keeps its own, independent rules.
"""

from collections.abc import Callable
from typing import Any

from .contracts import InjectedFailure, Schema, Type, project, read
from .ir import Node, State
from .specs.core import MAP_LIMIT


def _add(node):
    key, delta = node.params["field"], node.params["delta"]
    return lambda state: {key: state[key] + delta}


def _assign(node):
    return lambda state: {node.params["dst"]: node.params["value"]}


def _render(node):
    return lambda state: {node.params["dst"]: str(state[node.params["src"]])}


def _length(node):
    return lambda state: {node.params["dst"]: len(state[node.params["src"]])}


def _fail(node):
    key = node.params["field"]

    def function(state):
        if state[node.params["predicate"]]:
            raise InjectedFailure(f"{node.uid}:user")
        return {key: state[key]}
    return function


FUNCTIONS: dict[str, Callable[[Node], Callable[[State], dict[str, Any]]]] = {
    "add": _add, "assign": _assign, "render": _render, "length": _length, "fail": _fail,
}


def chosen(node: Node, state: State) -> bool:
    """A choice's predicate in a state a framework routes on."""
    return read(state, node.params["predicate"], Type.BOOL, f"{node.uid}: predicate")


def instances(node: Node, state: State) -> list[State]:
    """The states a map's instances start from, in index order."""
    count = max(0, min(read(state, node.params["count"], Type.INT, f"{node.uid}: count"), MAP_LIMIT))
    return [{**state, node.params["index"]: index} for index in range(count)]


def combined(uid: str, outputs: Schema, updates: list[State]) -> State:
    """A map's update: each output field combined over the instances' updates in index order."""
    result = {key: dtype.python_type() for key, dtype in outputs.items()}
    for update in updates:
        update = project(outputs, update, f"{uid}: map instance update")
        for key, dtype in outputs.items():
            result[key] = result[key] or update[key] if dtype is Type.BOOL else result[key] + update[key]
    return result
