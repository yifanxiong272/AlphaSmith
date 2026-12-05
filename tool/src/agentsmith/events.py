"""The trace of one execution: the calls made, the nodes run with their inputs, cache activity, and what a driver
observes of the framework's protocol (`protocol.py` checks the latter as it is reported)."""

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Any, Literal


Phase = Literal["start", "ok", "raise"]
Role = Literal["node", "handler"]


@dataclass(frozen=True)
class CallEvent:
    call: int
    phase: Phase = "start"
    kind: Literal["call"] = field(default="call", init=False)


@dataclass(frozen=True)
class NodeEvent:
    call: int
    uid: str
    role: Role
    inputs: dict
    phase: Phase = "start"
    kind: Literal["node"] = field(default="node", init=False)


@dataclass(frozen=True)
class CacheEvent:
    call: int
    operation: Literal["hit", "miss", "set"]
    items: int = 1
    kind: Literal["cache"] = field(default="cache", init=False)


@dataclass(frozen=True)
class ProtocolEvent:
    """What a driver observes of the framework's protocol, for the monitor of `protocol`: a pause read
    (uid, identity), an answer delivered (identity), a restore (identities pending), saved progress
    missing, an output, a step run reported complete, the call's end (whether the run is unfinished), or how
    often each model node may ask approval of its tool calls."""
    call: int
    name: Literal["pause", "answer", "unresumable", "output", "report", "end", "approving"]
    data: Any = None
    kind: Literal["protocol"] = field(default="protocol", init=False)


Event = CallEvent | NodeEvent | CacheEvent | ProtocolEvent


@dataclass
class Trace:
    """Owned by one observation; node spans capture their call before execution."""
    events: list[Event] = field(default_factory=list)
    call_index: int = 0
    monitor: Callable[[ProtocolEvent], None] | None = field(default=None, repr=False, compare=False)
    # Seconds to wait before a component runs, by uid and state, under a perturbed schedule (`native.Schedule`).
    delay: Callable[[str, dict], float] | None = field(default=None, repr=False, compare=False)

    @contextmanager
    def span(self, event: CallEvent | NodeEvent):
        self.events.append(event)
        try:
            yield
        except BaseException:
            self.events.append(replace(event, phase="raise"))
            raise
        else:
            self.events.append(replace(event, phase="ok"))

    def call(self, index: int):
        self.call_index = index
        return self.span(CallEvent(index))

    def node(self, uid: str, role: Role, inputs: dict):
        return self.span(NodeEvent(self.call_index, uid, role, dict(inputs)))

    def cache(self, operation, items=1):
        self.events.append(CacheEvent(self.call_index, operation, items))

    def protocol(self, name, data=None):
        """Report a protocol event; the monitor raises a violation as soon as an invariant breaks."""
        event = ProtocolEvent(self.call_index, name, data)
        self.events.append(event)
        if self.monitor is not None:
            self.monitor(event)
