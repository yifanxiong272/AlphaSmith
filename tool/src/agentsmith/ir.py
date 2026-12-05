"""The workflow language as data: what a test case is, and how a component is specified.

A test case (`Case`) is a workflow (`Program`: a state schema and a tree of `Node`s) with an input (`Inputs`: the
calls' initial states, the environment's replies, the framework's options and how often a failed call is resumed).
A component is specified by an `OpSpec`: its parameters, its arity, the rule that infers its contract from its
children's, the state each child sees, and the framework-specific conditions (`Condition`) some frameworks need.
The specifications themselves are in `specs/core.py`; `analysis.py` applies them and `generation.py` draws from them.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from random import Random
from typing import Any

from .contracts import Contract, Invalid, Schema, Type, require


# --- A test case: a workflow and its input ----------------------------------------------------------------------------

State = dict[str, Any]


def record(data, *keys) -> bool:
    """A JSON object with exactly these keys."""
    return isinstance(data, dict) and set(data) == set(keys)


@dataclass(frozen=True)
class Node:
    op: str
    params: dict[str, Any] = field(default_factory=dict)
    children: tuple[Node, ...] = ()
    uid: str = "r"

    def to_dict(self) -> dict[str, Any]:
        return {"op": self.op, "params": self.params, "children": [c.to_dict() for c in self.children], "uid": self.uid}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Node:
        require(record(data, "op", "params", "children", "uid") and isinstance(data["op"], str)
                and isinstance(data["params"], dict) and all(isinstance(key, str) for key in data["params"])
                and isinstance(data["children"], list) and isinstance(data["uid"], str), "malformed node")
        return cls(data["op"], data["params"], tuple(cls.from_dict(c) for c in data["children"]), data["uid"])

    def walk(self):
        yield self
        for child in self.children:
            yield from child.walk()


@dataclass(frozen=True)
class Program:
    """What a developer writes: the state schema and the workflow, including its tools."""

    schema: Schema
    root: Node

    def to_dict(self) -> dict[str, Any]:
        return {"schema": dict(self.schema), "root": self.root.to_dict()}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Program:
        require(record(data, "schema", "root") and isinstance(data["schema"], dict)
                and all(isinstance(k, str) and v in tuple(Type) for k, v in data["schema"].items()), "malformed program")
        return cls({k: Type(v) for k, v in data["schema"].items()}, Node.from_dict(data["root"]))


MAX_RESUMES = 2  # How often a failed call is resumed at most.


@dataclass(frozen=True)
class Inputs:
    """What the environment supplies when the program runs."""

    calls: tuple[State, ...]  # Initial states of successive invocations of one built workflow.
    replies: dict[str, tuple[Any, ...]] = field(default_factory=dict)  # Per pausing node, by occurrence.
    config: dict[str, Any] = field(default_factory=dict)  # Native build/run options; omitted ones default.
    resumes: int = 0  # How often the application resumes a call that failed resumably (`resumable`) before giving up.

    def to_dict(self) -> dict[str, Any]:
        data = {"calls": [dict(c) for c in self.calls],
                "replies": {uid: list(values) for uid, values in self.replies.items()}, "config": dict(self.config)}
        return {**data, "resumes": self.resumes} if self.resumes else data  # Inputs without resumes read as before.

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Inputs:
        require((record(data, "calls", "replies", "config") or record(data, "calls", "replies", "config", "resumes"))
                and isinstance(data["calls"], list)
                and all(isinstance(call, dict) for call in data["calls"]) and isinstance(data["replies"], dict)
                and all(isinstance(v, list) for v in data["replies"].values()) and isinstance(data["config"], dict),
                "malformed inputs")
        return cls(tuple(data["calls"]), {uid: tuple(v) for uid, v in data["replies"].items()}, dict(data["config"]),
                   data.get("resumes", 0))


@dataclass(frozen=True)
class Case:
    program: Program
    inputs: Inputs

    def to_dict(self) -> dict[str, Any]:
        return {"program": self.program.to_dict(), "inputs": self.inputs.to_dict()}

    def digest(self) -> str:
        """A short content hash identifying the case."""
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:16]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Case:
        require(record(data, "program", "inputs"), "malformed case")
        try:
            return cls(Program.from_dict(data["program"]), Inputs.from_dict(data["inputs"]))
        except RecursionError:
            raise Invalid("program nested too deeply") from None


# --- The specification of a component ---------------------------------------------------------------------------------

@dataclass(frozen=True)
class Context:
    state: Schema
    updated: dict = field(default_factory=dict)  # State fields written before this node, with their types.
    # Fields a write here is expected to go to: the other branch's outputs for the second branch of
    # a choice or recover; a loop's predicate in its body.
    targets: dict = field(default_factory=dict)
    heap: dict = field(default_factory=dict)  # Cells accessed before this node, with their types.
    params: dict = field(default_factory=dict)  # The parameters of this node chosen before the one at hand.
    registry: Registry = field(default_factory=dict, repr=False, compare=False)  # Active specs, including extensions.


@dataclass(frozen=True)
class SampledDomain:
    """A structured parameter domain with explicit generation and membership."""

    sample: Callable[[Random, Context], Any]
    accepts: Callable[[Any, Context], bool]


@dataclass(frozen=True)
class ReplyDomain:
    """What the environment may answer when a node pauses or consults a model; may depend on the node."""

    sample: Callable[[Random, Node], Any]
    accepts: Callable[[Any, Node], bool]


Domain = Callable[[Context], tuple[Any, ...]] | SampledDomain
Infer = Callable[[Context, Node, tuple[Contract, ...]], Contract]
Predicate = Callable[[Context, Node, tuple[Contract, ...]], bool]
ChildContext = Callable[[Context, Node, tuple[Contract, ...]], Context]


@dataclass(frozen=True)
class Condition:
    """A framework-specific condition that only frameworks whose documented behavior differs from the reference's
    need, named by that behavior: on the compositions of one component (`holds`), on the components a node of it
    shares a program with (`excludes`, where `excluding` holds of the node in the program), or on a call that may
    be resumed, whether resuming it redoes the work around a node of the component observably (`resumed`, of the
    node in the program, does not hold then). A campaign keeps the conditions its frameworks need."""

    name: str
    holds: Predicate = lambda context, node, children: True
    excludes: frozenset[str] = frozenset()
    excluding: Callable[[Node, Node], bool] = lambda node, root: True
    resumed: Callable[[Node, Node, Registry, dict[str, Contract], frozenset[str]], bool] = (
        lambda node, root, registry, contracts, sources: True)


@dataclass(frozen=True)
class OpSpec:
    name: str
    params: dict[str, Domain]
    infer: Infer
    arity: int = 0
    child_context: ChildContext = lambda context, node, previous: context
    reply: ReplyDomain | None = None  # The environment's replies to this node, consumed by occurrence.
    cacheable: bool = True  # Payload may be skipped on a cache hit (never when it accesses the heap).
    excludes: frozenset[str] = frozenset()  # Components that may not occur in the same program.
    conditions: tuple[Condition, ...] = ()  # Framework-specific conditions that some frameworks need.
    # When the composite can take effect (a recovery whose body may fail), from its children's
    # contracts; a legal composite that cannot is generated half as often. Legality is unchanged.
    effective: Predicate = lambda context, node, children: True


Registry = dict[str, OpSpec]


def under(registry: Registry, conditions: frozenset[str]) -> Registry:
    """The registry with only the named conditions in force."""
    return {name: replace(spec, conditions=tuple(item for item in spec.conditions if item.name in conditions))
            for name, spec in registry.items()}
