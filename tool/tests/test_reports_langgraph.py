"""LangGraph streams report completed task runs, and the monitor checks that each is reported once."""

import pytest

from agentsmith.backends.catalog import select
from agentsmith.backends.langgraph.runtime import _last
from agentsmith.backends.reference import ReferenceBackend
from agentsmith.contracts import SchemaViolation, Type
from agentsmith.events import ProtocolEvent, Trace
from agentsmith.ir import Case, Inputs, Node, Program
from agentsmith.protocol import Monitor
from agentsmith.runner import Runner
from agentsmith.specs.core import REGISTRY


def node(op, params=None, *children, uid="r"):
    return Node(op, params or {}, tuple(child for child in children), uid)


SCHEMA = {"x": Type.INT, "flag": Type.BOOL}
# repeat 2 (par(sub(add), request)): a loop of task runs, a nested graph and a pause beside a completed sibling.
ROOT = node("repeat", {"count": 2}, node("parallel", None,
                                          node("subgraph", None, node("add", {"field": "x", "delta": 5}, uid="r.0.0.0"), uid="r.0.0"),
                                          node("request", {"dst": "y"}, uid="r.0.1"), uid="r.0"))


def reports(observation):
    return [event.data for event in observation.events if isinstance(event, ProtocolEvent) and event.name == "report"]


@pytest.mark.parametrize("config", [
    {"langgraph.api": "stream"}, {"langgraph.api": "astream"},
    {"langgraph.api": "stream", "langgraph.stream_modes": "all"},
    {"langgraph.api": "stream", "langgraph.resume": "restore"},
    {"langgraph.api": "stream", "langgraph.breakpoints": "before"},
    {"langgraph.api": "stream", "langgraph.authoring": "functional"},
    {"langgraph.api": "stream", "langgraph.cache": True},
])
def test_streams_report_each_task_run_once(config):
    backends, registry = select(("langgraph",), REGISTRY)
    case = Case(Program(SCHEMA, ROOT), Inputs(({"x": 1, "flag": True}, {"x": 1, "flag": True}), {"r.0.1": (7,)}, config))
    result = Runner(registry, backends, ReferenceBackend(), 30).run(case)
    assert result.decision.verdict == "passed", result.to_dict()
    runs = reports(result.natives["langgraph"])
    assert runs and len(runs) == len(set(runs))


def test_a_task_run_reported_twice_is_a_violation():
    trace = Trace(monitor=Monitor(ROOT))
    result = {"id": "t1", "name": "r_0_0_0", "error": None, "interrupts": [], "result": {}}
    chunks = (chunk for chunk in [("tasks", result), ("values", {"x": 1}), ("tasks", result), ("values", {"x": 2})])
    with pytest.raises(SchemaViolation, match=r"of \['r.0.0.0'\] .* more than once"):
        _last(chunks, trace)
    assert next(chunks, None) is None  # The stream is closed, as an application stops reading it.


@pytest.mark.parametrize("api", ["stream", "astream"])
def test_a_stream_reports_the_runs_before_a_failure(api):
    """A run completed before a failure is reported, so that the resumed call's runs are checked against it."""
    tree = node("sequence", None, node("add", {"field": "x", "delta": 1}, uid="r.0"), node("flaky", {"field": "x"}, uid="r.1"))
    case = Case(Program(SCHEMA, tree), Inputs(({"x": 1, "flag": True},), {"r.1": (True, False)}, {"langgraph.api": api},
                                              resumes=1))
    backends, registry = select(("langgraph",), REGISTRY)
    result = Runner(registry, backends, ReferenceBackend(), 30).run(case)
    assert result.decision.verdict == "passed", result.to_dict()
    assert [uid for uid, _ in reports(result.natives["langgraph"])] == ["r.0", "r.1"]


def test_only_completed_task_results_are_reports():
    trace = Trace()
    started = {"id": "t0", "name": "n", "input": {}, "triggers": []}
    failed = {"id": "t1", "name": "n", "error": "boom", "interrupts": [], "result": {}}
    paused = {"id": "t2", "name": "n", "error": None, "interrupts": [{"value": 1}], "result": {}}
    done = {"id": "t3", "name": "r_1_node", "error": None, "interrupts": [], "result": {}}
    state = _last([("tasks", started), ("tasks", failed), ("tasks", paused), (("sub:1",), "tasks", done),
                   ("values", {"x": 2})], trace)
    assert state == {"x": 2}
    assert [event.data for event in trace.events] == [("r.1", "sub:1/t3")]  # Named after its node.
