"""Shared by the native backends: contract-checked payloads, bounded resumption and scripted models."""

import asyncio
import functools
import hashlib
import inspect
import json
import re
import threading
import time
from collections import Counter
from contextlib import contextmanager

from ..analysis import LOOPS, pauses
from ..contracts import Address, Contract, SchemaViolation, Type, conform, failure_effects, matches, project
from ..events import Trace
from ..ir import Node
from ..models import ERROR, render
from ..tools import definition_type


# --- Contract checks at a component's boundary ------------------------------------------------------------------------

def checked_inputs(uid: str, contract: Contract, state: dict) -> dict:
    """A state a node reads, which must hold its contract's inputs."""
    if not matches(contract.inputs, state):
        raise SchemaViolation(f"{uid}: input schema mismatch")
    return state


@contextmanager
def checked_span(uid: str, contract: Contract, trace: Trace, state: dict, role: str = "node"):
    """Check inputs and program failure effects at the payload boundary; check updates inside."""
    checked_inputs(uid, contract, state)
    with trace.node(uid, role, {key: state[key] for key in contract.inputs}):
        try:
            yield
        except BaseException as exc:
            effects = failure_effects(exc)
            if effects is not None and not effects <= contract.raises:
                raise SchemaViolation(f"{uid}: undeclared failure effects: {sorted(effects - contract.raises)}") from exc
            raise


def checked_update(uid: str, contract: Contract, update) -> dict:
    """A payload's update must be exactly its contract's output schema."""
    conform(contract.outputs, update, f"{uid}: update schema mismatch")
    return update


def declared(exc: BaseException, raises: frozenset) -> bool:
    """Whether a failure is one a body declares (`raises`): what a retry repeats and a recovery handles."""
    effects = failure_effects(exc)
    return bool(effects) and effects <= raises


def joined(uid: str, branches: list[dict], outputs: list) -> dict:
    """A parallel's state from its branches' states: each branch's outputs, and the fields no branch
    writes, which every branch must carry unchanged."""
    written = {field for fields in outputs for field in fields}
    passed = [{key: value for key, value in state.items() if key not in written} for state in branches]
    if any(state != passed[0] for state in passed[1:]):
        raise SchemaViolation(f"{uid}: branches disagree on fields neither writes")
    return {**passed[0], **{field: value for state, fields in zip(branches, outputs, strict=True)
                            for field, value in project(fields, state, f"{uid}: branch state").items()}}


# --- Perturbations that must not change the result: schedules and slow storage ----------------------------------------

class Schedule:
    """A perturbed schedule: a short wait before each component runs, so that parallel branches and the
    framework's own background work interleave differently. A workflow well formed for the framework does not
    depend on the interleaving, so every schedule must give the reference observation. The wait of each run of a
    component is fixed by the case, the state it runs on, and how often it ran on that state before, so a
    replay waits alike: runs at once of one component (a map's instances) differ in their state."""

    WAITS = (0.0, 0.0, 0.001, 0.003, 0.01)  # Seconds; asynchronous payloads yield even on a zero wait.

    def __init__(self, seed: str):
        self.seed, self.runs, self.lock = seed, Counter(), threading.Lock()  # Payloads may run on threads.

    def __call__(self, uid: str, state: dict) -> float:
        key = f"{self.seed}:{uid}:{json.dumps(state, sort_keys=True)}"
        with self.lock:
            self.runs[key] += 1
            run = self.runs[key]
        return self.WAITS[hashlib.sha256(f"{key}:{run}".encode()).digest()[0] % len(self.WAITS)]


STORAGE_DELAY = 0.002  # Seconds each write to a framework's persistent storage takes on slow storage.


def slowed(cls: type, *writes: str) -> type:
    """`cls` on slow storage: each of its `writes` first waits STORAGE_DELAY, asleep on its thread or, for a
    coroutine, on its event loop, while the framework's other work goes on. Documented behavior never depends
    on how fast storage is, so slow storage must give the reference observation."""
    def slow(write):
        if inspect.iscoroutinefunction(write):
            async def waited(self, *args, **kwargs):
                await asyncio.sleep(STORAGE_DELAY)
                return await write(self, *args, **kwargs)
        else:
            def waited(self, *args, **kwargs):
                time.sleep(STORAGE_DELAY)
                return write(self, *args, **kwargs)
        return functools.wraps(write)(waited)
    return type(f"Slow{cls.__name__}", (cls,), {name: slow(getattr(cls, name)) for name in writes})


# --- Names and bounds that the drivers share --------------------------------------------------------------------------

def address_key(address: Address) -> str:
    """A heap address as one string, for stores keyed by strings."""
    return json.dumps(address, ensure_ascii=False, separators=(",", ":"))


NAMED = re.compile(r"(?<![A-Za-z0-9])r((?:_\d+)*)(?![A-Za-z0-9])")


def component(name: str) -> str | None:
    """The program node a native node, step or task was named after: every lowering names it by the
    node's uid with `_` for `.`, so a framework's report of a run can name the component it ran."""
    match = NAMED.search(name)
    return match and "r" + match.group(1).replace("_", ".")


def recursion_bound(root: Node) -> int:
    """A LangGraph run's step limit, well above the steps the program's graph takes: a few per node, per iteration."""
    def steps(node):
        children = sum(steps(child) for child in node.children)
        return 2 + node.params["count"] * children if node.op in LOOPS else 2 + children
    return 8 * steps(root) + 16


def resumptions(root: Node, stops: int = 0):
    """Rounds of one call: each answers a pause or continues one of `stops` breakpoints, and one more sees it finish."""
    yield from range(pauses(root) + stops + 1)
    raise SchemaViolation("workflow did not finish within its request bound")


# --- The scripted model: its next reply, from the conversation a framework sends --------------------------------------

INTEGER = re.compile(r"-?(?:0|[1-9][0-9]*)")


def typed(text: str, dtype: Type, booleans: tuple[str, str] = ("false", "true")):
    """A tool result as a framework's tool message carries it, read back as a value of its type: an integer's
    digits, a Boolean as the framework spells it (`booleans`: false, then true), or the text itself."""
    if dtype is Type.INT:
        if not INTEGER.fullmatch(text):
            raise SchemaViolation("a tool returned a non-integer result")
        return int(text)
    if dtype is Type.BOOL:
        if text not in booleans:
            raise SchemaViolation("a tool returned a non-boolean result")
        return text == booleans[1]
    return text


def pieces(text: str) -> list[str]:
    """A streamed text, one character per chunk; an empty text still streams one chunk."""
    return list(text) or [""]


def model_reply(agent: dict, script: dict, prompt: str, history: list, results: dict, answered: bool):
    """A scripted model's next reply, derived only from the conversation the framework sent.

    `history` lists the earlier assistant tool-call turns as [(call id, tool name, arguments)],
    `results` maps call ids to (tool name, typed value), and `answered` says whether the
    conversation already holds a final answer. Returns the next turn's calls, or the answer text.
    """
    turns = script["turns"]
    if answered:
        raise SchemaViolation("the framework consulted the model after its final answer")
    expected = [[(call["id"], call["name"], call["args"]) for call in turn] for turn in turns[:len(history)]]
    if len(history) > len(turns) or render(history) != render(expected):
        raise SchemaViolation("the conversation does not carry the model's earlier tool calls")
    # Every consultation, not only the last, carries a result for each earlier call and the prompt.
    definitions = {tool["name"]: tool["definition"] for tool in agent["tools"]}
    calls = [call for turn in turns[:len(history)] for call in turn]
    if set(results) != {call["id"] for call in calls}:
        raise SchemaViolation("tool results do not answer exactly the model's calls")
    for call in calls:
        name, value = results[call["id"]]
        if name != call["name"]:
            raise SchemaViolation(f"tool result for {call['id']} lost its tool identity")
        if value is not ERROR:
            definition_type(definitions[name])[1].check(value, f"tool result for {call['id']}")
    try:
        values = json.loads(prompt)
    except (TypeError, ValueError) as exc:
        raise SchemaViolation("the model received an unreadable prompt") from exc
    if not isinstance(values, dict) or set(values) != set(agent["prompt"]):
        raise SchemaViolation("the model received a different prompt")
    if len(history) < len(turns):
        return turns[len(history)]
    return render([results[ref["call"]][1] if "call" in ref else values[ref["field"]] for ref in script["answer"]])
