"""The protocol monitor: every invariant on its own, through the events a driver reports."""

from dataclasses import replace

import pytest

from agentsmith.analysis import analyze, approvals, pauses
from agentsmith.contracts import SchemaViolation, Type
from agentsmith.events import Trace
from agentsmith.ir import Case, Inputs, Node, Program, under
from agentsmith.protocol import Monitor
from agentsmith.specs.core import REGISTRY


ROOT = Node("parallel", {}, (Node("request", {"dst": "y"}, uid="r.0"), Node("assign", {"dst": "z", "value": 0}, uid="r.1")))
LOOPED = Node("repeat", {"count": 2}, (Node("request", {"dst": "y"}, uid="r.0"),), uid="r")


def trace():
    return Trace(monitor=Monitor(ROOT))


def test_a_protocol_that_keeps_every_invariant_passes():
    t = trace()
    t.protocol("pause", ("r.0", "id-1"))
    t.protocol("pause", ("r.0", "id-1"))  # Raised again, as after a restore, while it is pending.
    t.protocol("answer", "id-1")
    t.protocol("report", ("r.1", "run-a"))
    t.protocol("report", (None, "run-b"))  # A framework's own step, whose identity may recur.
    t.protocol("report", (None, "run-b"))
    t.protocol("output", {"y": 1})
    t.protocol("end", False)
    t.protocol("output", {"y": 2})  # The next call starts afresh.
    t.protocol("end", False)


@pytest.mark.parametrize("events, message", [
    ([("pause", ("r.1", "id"))], "names no request node"),
    ([("pause", (None, "id"))], "names no request node"),
    ([("pause", ("r.0", ""))], "has no identity"),
    ([("pause", ("r.0", "a")), ("pause", ("r.0", "b"))], "paused anew 2 times"),  # A second pause of a request run once.
    ([("pause", ("r.0", "a")), ("unresumable", None)], "no saved progress"),
    ([("output", {"y": 1}), ("end", True)], "unfinished"),
    ([("report", ("r.1", "run")), ("report", ("r.1", "run")), ("output", {}), ("end", False)], r"of \['r.1'\] .* more than once"),
    ([("report", ("r.1", "run")), ("report", ("r.1", "run"))], "more than once"),  # At once: the call may then fail.
    ([("pause", ("r.0", "a")), ("answer", "a"), ("pause", ("r.0", "a"))], "paused anew 2 times"),  # Asked again.
    ([("end", False)], "0 outputs"),
    ([("output", {}), ("output", {}), ("end", False)], "2 outputs"),
    ([("output", "text"), ("end", False)], "not one state"),
])
def test_each_broken_invariant_is_a_violation(events, message):
    t = trace()
    with pytest.raises(SchemaViolation, match=message):
        for name, data in events:
            t.protocol(name, data)


def test_a_restored_run_may_pause_where_its_live_run_had_not():
    """A restored run continues the run: a request its live run had not reached yet is a new pause, within its bound."""
    t = Trace(monitor=Monitor(LOOPED))
    t.protocol("pause", ("r.0", "a"))
    t.protocol("pause", ("r.0", "b"))


def test_a_request_pauses_anew_once_per_run_of_it():
    t = Trace(monitor=Monitor(LOOPED))
    for identity in ("a", "b"):  # The two iterations of the repeat.
        t.protocol("pause", ("r.0", identity))
        t.protocol("pause", ("r.0", identity))  # Still pending: listed again, not a new pause.
        t.protocol("answer", identity)
    with pytest.raises(SchemaViolation, match="paused anew 3 times in a call that runs it 2"):
        t.protocol("pause", ("r.0", "c"))


def test_a_request_in_a_retried_body_pauses_anew_once_per_attempt():
    retried = Node("retry", {"attempts": 2}, (Node("sequence", {}, (
        Node("request", {"dst": "x"}, uid="r.0.0"), Node("flaky", {"field": "x"}, uid="r.0.1")), uid="r.0"),), uid="r")
    assert pauses(retried) == 2
    t = Trace(monitor=Monitor(retried))
    for identity in ("a", "b"):  # The failed attempt asked, and the next asks again.
        t.protocol("pause", ("r.0.0", identity))
        t.protocol("answer", identity)
    with pytest.raises(SchemaViolation, match="paused anew 3 times in a call that runs it 2"):
        t.protocol("pause", ("r.0.0", "c"))


def identified(node, uid="r"):
    return replace(node, uid=uid, children=tuple(identified(child, f"{uid}.{index}")
                                                 for index, child in enumerate(node.children)))


REQUEST, FLAKY, ADD = Node("request", {"dst": "x"}), Node("flaky", {"field": "x"}), Node("add", {"field": "x", "delta": 1})


@pytest.mark.parametrize("inner, outer, runs", [
    (FLAKY, None, 2 * 3 * 2),  # Both retries' bodies may fail.
    (ADD, None, 2),            # Neither may: each runs its body once.
    (ADD, FLAKY, 2 * 3)])      # Only the outer one may: an effective retry around an ineffective one.
def test_retries_multiply_the_runs_of_a_request_where_their_body_may_fail(inner, outer, runs):
    """Nested retries in a repeat: each retry whose body may fail runs it up to its attempts; one whose body
    cannot fail runs it once."""
    nested = Node("retry", {"attempts": 2}, (Node("sequence", {}, (REQUEST, inner)),))
    tree = identified(Node("repeat", {"count": 2}, (Node("retry", {"attempts": 3}, (
        nested if outer is None else Node("sequence", {}, (nested, outer)),)),)))
    replies = {item.uid: (True, False) if item.op == "flaky" else (1,) for item in tree.walk()
               if item.op in {"flaky", "request"}}
    case = Case(Program({"x": Type.INT}, tree), Inputs(({"x": 0},), replies, {}))
    contracts = analyze(case, under(REGISTRY, frozenset())).node_contracts
    request = next(item.uid for item in tree.walk() if item.op == "request")
    assert Monitor(tree, contracts).runs == {request: runs}


def test_a_model_asks_to_approve_each_tool_call_it_may_make_at_most_once():
    looped = Node("repeat", {"count": 2}, (Node("model", {"agent": {}}, uid="r.0"),), uid="r")
    call = {"name": "t0", "args": {}}
    scripts = ({"turns": [[{**call, "id": "a"}, {**call, "id": "b"}]], "answer": []},
               {"turns": [[{**call, "id": "a"}]], "answer": []})
    t = Trace(monitor=Monitor(looped))  # Two runs, each of at most two calls.
    with pytest.raises(SchemaViolation, match="nor a model asking approval"):  # Unless its driver says models ask.
        t.protocol("pause", ("r.0", "id-0"))
    t.protocol("approving", approvals(looped, {"r.0": scripts}))
    for identity in ("id-1", "id-2", "id-3", "id-4"):
        t.protocol("pause", ("r.0", identity))
        t.protocol("answer", identity)
    with pytest.raises(SchemaViolation, match="r.0 paused anew 5 times"):
        t.protocol("pause", ("r.0", "id-5"))
