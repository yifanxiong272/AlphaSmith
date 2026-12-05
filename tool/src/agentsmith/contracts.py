"""Types, schemas and contracts: what a node of a workflow may read, write and raise.

A contract is the paper's (I, O, E, R, D): the fields a node reads and writes with their types, the program
failures that may escape it, and the heap addresses it may read and write. This module defines these notions
as plain data with the checks over them. It imports no framework.

In order: the errors, the value types with their ranges, schemas of typed fields, the field names generation
draws from, contracts, and program failures.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from random import Random
from typing import Any, TypeVar


# --- Errors: what a specification, a framework's state or a program's own computation may violate ---------------------

class Invalid(ValueError):
    """A specification, wiring or generated input is outside the language."""


class SchemaViolation(Exception):
    """An observed component boundary does not conform to its inferred contract."""


class OutOfRange(Exception):
    """A value the program itself computed has its type but lies outside its range.

    Such a program is not a valid input, which says nothing about any framework. It is
    raised where the program computes values: node updates and tool results.
    """


def require(condition: bool, message: str) -> None:
    if not condition:
        raise Invalid(message)


# --- Value ranges -----------------------------------------------------------------------------------------------------
#
# An int is a signed 64-bit integer, the range every Python backend's persistence represents (msgpack, JSON,
# SQLite), or, under `use_ints`, the narrower range that all selected backends store exactly. A str is Unicode
# text of at most MAX_TEXT characters, which keeps every execution's memory bounded. The range is checked on
# every input, update and heap value, so a program whose computation leaves it is an invalid input, and the
# reference reports it first.

INT64 = range(-2**63, 2**63)
INTS = INT64
MAX_TEXT = 2**16
BOUNDARIES = (2**31 - 1, -2**31, 2**53 + 1, -(2**53 + 1), 2**62, 2**63 - 1, -2**63)
INT_BINS = (range(-3, 4), range(-100, 101), BOUNDARIES)
TEXT_BINS = (  # One more bin, past the end, draws long concatenations of these.
    ("", " ", "hello", "a b"),
    ("中文", "☃", "😀", "é", "​"),  # Multi-byte, astral, combining, invisible.
    ("a\n\tb", "\r\n", "\x00", "\x1b[0m"),  # Control characters.
    ('{"a": 1}', '"', "\\", "{x}", "null", "</s>"),  # Serialization and template syntax.
)


def use_ints(ints: range):
    """Make `ints` the integers values may take, and draw boundary values within it, up to its ends."""
    global INTS, INT_BINS
    edges = tuple(value for value in BOUNDARIES if value in ints)
    INTS, INT_BINS = ints, (range(-3, 4), range(-100, 101),
                            edges + tuple(value for value in (ints[-1], ints[0]) if value not in edges))


def text(value: str) -> bool:
    """Unicode text: every code point encodable, so no lone surrogate."""
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


# --- Types: the three types of a value --------------------------------------------------------------------------------

class Type(StrEnum):
    INT = "int"
    BOOL = "bool"
    STR = "str"

    @property
    def python_type(self) -> type:
        return {Type.INT: int, Type.BOOL: bool, Type.STR: str}[self]

    def accepts(self, value: Any, *, bounded: bool = True) -> bool:
        if type(value) is not self.python_type or self is Type.STR and not text(value):
            return False
        return not bounded or (value in INTS if self is Type.INT else len(value) <= MAX_TEXT if self is Type.STR
                               else True)

    def check(self, value: Any, what: str):
        """Raise OutOfRange for a well-typed value outside its range, SchemaViolation for any other misfit."""
        if not self.accepts(value):
            raise (OutOfRange if self.accepts(value, bounded=False) else SchemaViolation)(what)

    def sample(self, rng: Random) -> Any:
        """A value bin first, then a value inside it, in the style of NNSmith's attribute binning."""
        if self is Type.INT:
            return rng.choice(rng.choice(INT_BINS))
        if self is Type.BOOL:
            return bool(rng.getrandbits(1))
        index = rng.randint(0, len(TEXT_BINS))
        if index < len(TEXT_BINS):
            return rng.choice(TEXT_BINS[index])
        return "".join(rng.choice(rng.choice(TEXT_BINS)) for _ in range(rng.randint(64, 512)))


# --- Schemas: typed fields of a state, and typed addresses of the heap ------------------------------------------------

Schema = dict[str, Type]
Address = tuple[str, ...]  # Namespace components followed by a key.
Heap = dict[Address, Any]
Key = TypeVar("Key")


def plain_name(name) -> bool:
    """State fields, tool names and call ids: identifiers outside the `_` names frameworks and adapters reserve."""
    return isinstance(name, str) and name.isidentifier() and not name.startswith("_")


def merge(*schemas: dict[Key, Type]) -> dict[Key, Type]:
    result: dict[Key, Type] = {}
    for schema in schemas:
        for key, dtype in schema.items():
            require(isinstance(dtype, Type), f"unmodeled type for {key}: {dtype!r}")
            require(key not in result or result[key] == dtype, f"incompatible type: {key}")
            result[key] = dtype
    return result


def compatible(available: Schema, required: Schema) -> bool:
    return all(available.get(key) == dtype for key, dtype in required.items())


def matches(schema: Schema, value: Any, *, exact: bool = False, bounded: bool = True) -> bool:
    return (
        isinstance(value, Mapping)
        and all(key in value and dtype.accepts(value[key], bounded=bounded) for key, dtype in schema.items())
        and (not exact or set(value) == set(schema))
    )


def conform(schema: Schema, value: Any, what: str):
    """Check a computed update: OutOfRange if only a range is exceeded, SchemaViolation otherwise."""
    if not matches(schema, value, exact=True):
        raise (OutOfRange if matches(schema, value, exact=True, bounded=False) else SchemaViolation)(what)


def project(schema: Schema, state: Any, what: str) -> dict:
    """The schema's fields of a state a framework produced, which must hold them all, well typed."""
    if not isinstance(state, dict):
        raise SchemaViolation(f"{what}: not a state")
    if missing := schema.keys() - state.keys():
        raise SchemaViolation(f"{what}: missing {sorted(missing)}")
    selected = {key: state[key] for key in schema}
    conform(schema, selected, what)
    return selected


def read(state: Any, key: str, dtype: Type, what: str) -> Any:
    """One field of a state a framework produced, which must hold it, well typed."""
    return project({key: dtype}, state, what)[key]


def sample(schema: Schema, rng: Random) -> dict[str, Any]:
    return {key: dtype.sample(rng) for key, dtype in schema.items()}


# --- Field names ------------------------------------------------------------------------------------------------------
#
# An initial state holds, per type, the required names and up to two more (`choice` and `fail` need a bool).
# A write goes to a field of its type or introduces a name the state lacks.

INITIAL = ((Type.INT, ("x", "x2", "x3"), 1), (Type.BOOL, ("flag", "flag2", "flag3"), 1), (Type.STR, ("text", "text2"), 0))
NAMES = (*(name for _, names, _ in INITIAL for name in names), "y", "size", "label", "result", "slot")


def preferred(names: list[str], targets) -> list[str]:
    """Candidates, those among the targets weighing as much as all the rest together; repeats weigh,
    and keep their proportions within each kind."""
    chosen, rest = [name for name in names if name in targets], [name for name in names if name not in targets]
    return rest * len(chosen) + chosen * len(rest) if chosen and rest else names


def writable(dtype: Type, available: Schema, targets=()) -> list[str]:
    """Where a write of a value of the type may go: a field of the type or a new name, each kind
    equally likely, so that parallel siblings can introduce distinct fields; fields the context
    expects written (`Context.targets`) weigh more."""
    fields, new = [k for k, t in available.items() if t == dtype], [k for k in NAMES if k not in available]
    return preferred(fields * max(1, len(new)) + new * max(1, len(fields)), targets)


# --- Contracts: what a node reads, writes and raises ------------------------------------------------------------------

@dataclass(frozen=True)
class MemoryEffects:
    """The heap footprint (R, D): the typed addresses a node may read and may write, whatever the heap holds."""

    reads: dict[Address, Type] = field(default_factory=dict)
    writes: dict[Address, Type] = field(default_factory=dict)

    def __post_init__(self):
        merge(self.reads, self.writes)

    @property
    def schema(self) -> dict[Address, Type]:
        return merge(self.reads, self.writes)

    def union(self, other: MemoryEffects) -> MemoryEffects:
        return MemoryEffects(merge(self.reads, other.reads), merge(self.writes, other.writes))

    def independent(self, other: MemoryEffects) -> bool:
        return (set(self.writes).isdisjoint(other.schema)
                and set(other.writes).isdisjoint(self.schema))

    def to_dict(self) -> dict[str, list[dict[str, Any]]]:
        return {kind: [{"address": list(address), "type": dtype}
                       for address, dtype in sorted(footprint.items())]
                for kind, footprint in (("reads", self.reads), ("writes", self.writes))}


@dataclass(frozen=True)
class Contract:
    """A node's contract (I, O, E, R, D)."""

    inputs: Schema  # I: the fields the node reads.
    outputs: Schema  # O: the fields of the update it produces when it completes.
    raises: frozenset[str]  # E: the program failures that may escape it, each named after the node that raises it.
    memory: MemoryEffects = field(default_factory=MemoryEffects)  # R and D.

    def to_dict(self) -> dict[str, Any]:
        return {"inputs": dict(self.inputs), "outputs": dict(self.outputs), "raises": sorted(self.raises),
                "memory": self.memory.to_dict()}


# --- Program failures: the failures a workflow raises by design -------------------------------------------------------

class InjectedFailure(Exception):
    """A program failure: the one a `fail` or `flaky` node raises by design, carrying its name."""

    def __init__(self, effect: str):
        self.effect = effect
        super().__init__(effect)


def failure_effects(exc: BaseException) -> frozenset[str] | None:
    """The program failures an exception stands for, or None if it is not one: a framework's own exception is
    none, also when a program failure caused it."""
    if isinstance(exc, InjectedFailure):
        return frozenset((exc.effect,))
    if isinstance(exc, BaseExceptionGroup):
        children = [failure_effects(child) for child in exc.exceptions]
        if all(child is not None for child in children):
            return frozenset().union(*children)
    return None
