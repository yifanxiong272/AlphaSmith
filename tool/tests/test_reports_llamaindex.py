"""Why LlamaIndex reports no step runs to the protocol monitor (notes/trace-invariants.md, phase 2).

The linearity invariant counts reports of completed step runs by run identity, as ADK names each run
(`output_for`). LlamaIndex's event stream reports step executions only as `StepStateChanged`, whose
fields identify the step and its worker slot but not the run: two runs of one step report identical
events, and one run reports several (a pausing step ends once when it waits, again when a restore
re-runs it, and once more when it is answered). No mapping to run identities is sound, so the invariant
has nothing to check on LlamaIndex. These tests pin that evidence; if a release adds a run identity,
they fail and the mapping should be reconsidered.
"""

import pytest
from environment import requires


requires("llamaindex")

from workflows import handler
from workflows.events import StepState, StepStateChanged

from agentsmith.analysis import analyze
from agentsmith.backends.catalog import select
from agentsmith.contracts import Type
from agentsmith.execution import observe
from agentsmith.ir import Case, Inputs, Node, Program
from agentsmith.specs.core import REGISTRY


@pytest.fixture
def streamed(monkeypatch):
    """The step state changes LlamaIndex streams to the application while a case runs."""
    items, stream = [], handler.WorkflowHandler.stream_events

    def recorded(self, *args, **kwargs):
        async def events():
            async for item in stream(self, *args, **kwargs):
                if isinstance(item, StepStateChanged) and item.step_state == StepState.NOT_RUNNING:
                    items.append(item)
                yield item
        return events()
    monkeypatch.setattr(handler.WorkflowHandler, "stream_events", recorded)

    def run(root, replies, config):
        case = Case(Program({"x": Type.INT, "flag": Type.BOOL}, root),
                    Inputs(({"x": 1, "flag": True},), replies, {"llamaindex.api": "stream", **config}))
        backends, registry = select(("llamaindex",), REGISTRY)
        assert observe(backends[0], case, analyze(case, registry), 30).status == "ok"
        return items
    return run


def test_step_state_changes_carry_no_run_identity():
    assert set(StepStateChanged.model_fields) == {"name", "step_state", "worker_id", "input_event_name", "output_event_name"}


def test_two_runs_of_a_step_report_alike(streamed):
    add = Node("add", {"field": "x", "delta": 5}, (), "r.0.0.0")
    root = Node("repeat", {"count": 2}, (Node("parallel", {}, (
        Node("subgraph", {}, (add,), "r.0.0"), Node("render", {"src": "x", "dst": "label"}, (), "r.0.1")), "r.0"),), "r")
    ends = [item.model_dump() for item in streamed(root, {}, {}) if item.name == "r__r_0_0_0__run"]
    assert len(ends) == 2 and ends[0] == ends[1]  # The two iterations' runs cannot be told apart.


def test_one_run_of_a_pausing_step_ends_more_than_once(streamed):
    root = Node("parallel", {}, (Node("request", {"dst": "y"}, (), "r.0"),
                                 Node("subgraph", {}, (Node("add", {"field": "x", "delta": 5}, (), "r.1.0"),), "r.1")), "r")
    ends = [item for item in streamed(root, {"r.0": (7,)}, {"llamaindex.resume": "restore"}) if item.name == "r__r_0__run"]
    # Waiting, re-run by the restore, answered: one activation, three ends, one of them with an output.
    assert [item.output_event_name is not None for item in ends] == [False, False, True]
