"""Step runs a streamed Microsoft functional workflow reports complete, checked by the protocol monitor."""

from types import SimpleNamespace

import pytest
from environment import requires

from agentsmith.backends.catalog import select


requires("microsoft")

from agentsmith.backends.microsoft.runtime import Reports
from agentsmith.backends.reference import ReferenceBackend
from agentsmith.contracts import SchemaViolation, Type
from agentsmith.events import ProtocolEvent, Trace
from agentsmith.ir import Case, Inputs, Node, Program
from agentsmith.protocol import Monitor
from agentsmith.runner import Runner
from agentsmith.specs.core import REGISTRY


def event(kind, executor, *args):
    return SimpleNamespace(type=kind, executor_id=executor, data={"args": args, "kwargs": {}} if args else None)


def test_runs_of_a_step_are_reported_once_all_that_ran_beside_them_completed():
    trace = Trace()
    reports = Reports(trace)
    for item in (event("executor_invoked", "n_a", {"x": 1}, (0,)), event("executor_invoked", "n_a", {"x": 1}, (1,)),
                 event("executor_bypassed", "n_b"), event("executor_completed", "n_a"),
                 event("executor_completed", "n_a"), event("executor_completed", "n_c")):
        reports(item)
    assert [e.data for e in trace.events if isinstance(e, ProtocolEvent)] == [(None, "n_a:(0,)"), (None, "n_a:(1,)")]


def test_runs_beside_one_a_failure_cut_short_are_not_reported():
    """A completion names only its step: when one of two runs side by side never completes, which of them did
    is unknown, so neither is reported, and the run that resuming executes again is not counted twice."""
    trace = Trace(monitor=Monitor(Node("assign", {"dst": "y", "value": 0})))
    reports = Reports(trace)
    for item in (event("executor_invoked", "n_a", {"x": 1}, (0,)), event("executor_invoked", "n_a", {"x": 1}, (1,)),
                 event("executor_completed", "n_a")):  # The run of (0,) is cut short and (1,) completes.
        reports(item)
    reports = Reports(trace)  # The resumed run replays (1,) and executes (0,) again.
    for item in (event("executor_bypassed", "n_a"), event("executor_invoked", "n_a", {"x": 1}, (0,)),
                 event("executor_completed", "n_a")):
        reports(item)
    assert [e.data for e in trace.events if isinstance(e, ProtocolEvent)] == [(None, "n_a:(0,)")]
    trace.protocol("output", {"y": 0})
    trace.protocol("end", False)


def test_a_run_after_a_handled_failure_of_its_step_is_reported():
    trace = Trace()
    reports = Reports(trace)
    for item in (event("executor_invoked", "n_a", {"x": 1}, (0,)), event("executor_failed", "n_a"),
                 event("executor_invoked", "n_a", {"x": 1}, (1,)), event("executor_completed", "n_a"),
                 event("executor_invoked", "n_a", {"x": 1}, (2,)), event("executor_invoked", "n_a", {"x": 1}, (3,)),
                 event("executor_failed", "n_a"), event("executor_completed", "n_a")):
        reports(item)
    # The failed attempt is not reported, the retry that completed is, and neither run beside a failure is.
    assert [e.data for e in trace.events if isinstance(e, ProtocolEvent)] == [(None, "n_a:(1,)")]


def test_a_step_run_completed_twice_in_a_call_is_a_violation():
    trace = Trace(monitor=Monitor(Node("assign", {"dst": "y", "value": 0})))
    with pytest.raises(SchemaViolation, match=r"of \['r.0'\] .* more than once"):
        for _ in range(2):  # Two runs of the workflow in one call, each executing the same step live.
            reports = Reports(trace)
            reports(event("executor_invoked", "n_r_0_node", "r.0", {"x": 1}, ()))
            reports(event("executor_completed", "n_r_0_node"))


def build(op, params=None, *children, uid="r"):
    return Node(op, params or {}, tuple(child(f"{uid}.{index}") for index, child in enumerate(children)), uid)


def shape(op, params=None, *children):
    return lambda uid: build(op, params, *children, uid=uid)


# A pausing branch beside a nested workflow, repeated: steps complete in every iteration and round.
ROOT = shape("repeat", {"count": 2}, shape("parallel", None, shape("request", {"dst": "y"}),
                                            shape("subgraph", None, shape("add", {"field": "x", "delta": 1}))))("r")


@pytest.mark.parametrize("resume", ["live", "restore", "restore-in-place", "restore-two-step"])
@pytest.mark.parametrize("identity", ["explicit", "automatic"])
def test_streamed_functional_runs_with_explicit_identity_report_each_step_run_once(resume, identity):
    backends, registry = select(("microsoft",), REGISTRY)
    case = Case(Program({"x": Type.INT, "flag": Type.BOOL}, ROOT),
                Inputs(({"x": 1, "flag": True}, {"x": 2, "flag": False}), {"r.0.0": (5,)},
                       {"microsoft.authoring": "functional", "microsoft.stream": True, "microsoft.resume": resume,
                        "microsoft.identity": identity, "microsoft.checkpoint": "memory"}))
    result = Runner(registry, backends, ReferenceBackend(), 30, isolated=False).run(case)
    native = result.natives["microsoft-agent-framework"]
    assert result.decision.verdict == "passed", result.to_dict()
    reports = [(e.call, e.data) for e in native.events if isinstance(e, ProtocolEvent) and e.name == "report"]
    if identity == "explicit":  # Per call, two iterations of the request, the nested workflow and the add.
        assert len(reports) >= 2 * 2 * 3 and len(reports) == len(set(reports))
    else:  # One step runs every node, nested in itself, so completions are not attributed.
        assert not reports


def test_graph_executors_are_not_reported():
    backends, registry = select(("microsoft",), REGISTRY)
    case = Case(Program({"x": Type.INT, "flag": Type.BOOL}, ROOT),
                Inputs(({"x": 1, "flag": True},), {"r.0.0": (5,)},
                       {"microsoft.authoring": "graph", "microsoft.stream": True}))
    result = Runner(registry, backends, ReferenceBackend(), 30, isolated=False).run(case)
    native = result.natives["microsoft-agent-framework"]
    assert result.decision.verdict == "passed", result.to_dict()
    assert not [e for e in native.events if isinstance(e, ProtocolEvent) and e.name == "report"]
