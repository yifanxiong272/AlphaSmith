"""Invariants of the reference's executions that hold whatever the data and the schedule, checked on the
protocol events every driver reports (`Trace.protocol`). Drivers only map what the framework does to
these events; the invariants are stated here once, for every framework.

- Interaction: a pause names a request node of the program, or a model node asking to approve a tool
  call, and carries an identity; a request node pauses anew at most once per run of it in a call (once
  for each iteration of its enclosing loops and each attempt of its enclosing retries whose body may
  fail), and a model node at most once per tool call it may make;
  a run restored over saved progress pauses again only where it was pending; saved progress covers
  every pending pause. A driver whose models ask approval reports how often each may ask (`approving`).
- Linearity: a call ends with its run finished, nothing pending, and exactly one output, a state; no run of a step
  is reported complete twice. A report names the component the run belongs to and the framework's
  identity of the run.

The checks at component boundaries (inputs, updates, failure effects, joins, model consultations) live
in the wrappers every lowering shares (`backends.native`), and the bound on rounds in `resumptions`.
"""

from collections import Counter

from .analysis import reruns
from .contracts import SchemaViolation
from .events import ProtocolEvent
from .ir import Node


class Monitor:
    def __init__(self, root: Node, contracts: dict | None = None):
        # Request node -> how often it runs in one call; model node -> how many tool calls it may ask to approve,
        # as its driver reports where models ask approval (`approving`).
        self.runs = {}

        def visit(node, times):
            if node.op == "request":
                self.runs[node.uid] = times
            for child in node.children:
                visit(child, times * reruns(node, contracts))
        visit(root, 1)
        self.start()

    def start(self):
        """A call's state: pending pauses by identity, new pauses per request node, outputs, reports."""
        self.pending, self.paused, self.outputs, self.reports = {}, Counter(), [], Counter()

    def __call__(self, event: ProtocolEvent):
        getattr(self, event.name)(event.data)

    def approving(self, bounds):
        self.runs.update(bounds)

    def pause(self, data):
        uid, identity = data
        if uid not in self.runs:
            raise SchemaViolation(f"a pause names no request node, nor a model asking approval: {uid!r}")
        if not isinstance(identity, str) or not identity:
            raise SchemaViolation(f"a pause of {uid} has no identity")
        if identity not in self.pending:  # A new pause, not one still awaiting its answer.
            self.paused[uid] += 1
            if self.paused[uid] > self.runs[uid]:
                raise SchemaViolation(f"{uid} paused anew {self.paused[uid]} times in a call that runs it {self.runs[uid]}")
        self.pending[identity] = uid

    def answer(self, identity):
        self.pending.pop(identity, None)

    def unresumable(self, _):
        raise SchemaViolation(f"no saved progress resumes the pending pauses at {sorted(set(self.pending.values()))}")

    def output(self, value):
        self.outputs.append(value)

    def report(self, data):
        if data[0] is None:  # A framework's own step (an agent's middleware, say), not a component of the program:
            return  # its identity need not be unique to one run, e.g. under per-thread subgraphs.
        self.reports[data] += 1  # (component, the framework's identity of the run)
        if self.reports[data] > 1:  # At once: a call that then fails never reaches its end.
            raise SchemaViolation(f"step runs of {[str(data[0])]} reported complete more than once")

    def end(self, unfinished):
        try:
            if unfinished:
                raise SchemaViolation("the call returned with its run unfinished")
            if self.pending:
                raise SchemaViolation(f"the call returned with pauses pending at {sorted(set(self.pending.values()))}")
            if len(self.outputs) != 1 or not isinstance(self.outputs[0], dict):
                raise SchemaViolation(f"the call returned {len(self.outputs)} outputs, not one state")
        finally:
            self.start()
