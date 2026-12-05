"""CrewAI Flows: driver paths that restore flows, run in workers, as campaigns run them."""

from dataclasses import replace

import pytest
from environment import requires


requires("crewai")

from test_contracts import add, fail, make_case, node, recover, request

from agentsmith.backends.catalog import select
from agentsmith.backends.reference import ReferenceBackend
from agentsmith.contracts import Type
from agentsmith.runner import Runner
from agentsmith.specs.core import REGISTRY


SCHEMA = {"x": Type.INT, "y": Type.INT, "flag": Type.BOOL}
INPUT = {"x": 1, "y": 0, "flag": True}


@pytest.fixture(scope="module")
def crewai():
    backends, registry = select(("crewai",), REGISTRY)
    runner = Runner(registry, backends, ReferenceBackend(), 60)
    yield registry, runner
    runner.close()


def resumed(case, resumes=1):
    return replace(case, inputs=replace(case.inputs, resumes=resumes))


def test_a_blocking_application_keeps_each_call_in_its_own_context(crewai):
    """Under the blocking API every flow of a call is built and run on one thread, so the second call's
    checkpoint restores its own flow, not the first call's."""
    _, runner = crewai
    tree = node("sequence", {}, add(1, "y"), node("flaky", {"field": "y"}))
    case = resumed(make_case(tree, schema=SCHEMA, calls=[INPUT, {**INPUT, "y": 10}], replies={"r.1": (False, True, False)},
                             config={"crewai.api": "sync"}))
    result = runner.run(case)
    assert result.decision.verdict == "passed", result.to_dict()


def test_a_flow_resumed_from_a_pause_keeps_its_method_bound(crewai):
    """Four nested loops run their innermost router more often than CrewAI's default bound of 100 calls."""
    _, runner = crewai
    loops = add(1, "y")
    for _ in range(4):
        loops = node("repeat", {"count": 3}, loops)
    case = make_case(node("sequence", {}, request("x"), loops), schema=SCHEMA, inputs=INPUT, replies={"r.0": (5,)},
                     config={"crewai.feedback": "pause"})
    result = runner.run(case)
    assert result.decision.verdict == "passed", result.to_dict()
    assert result.natives["crewai"].outputs == [{"x": 5, "y": 81, "flag": True}]


@pytest.mark.parametrize("flag", [True, False])
def test_a_request_in_a_recovered_body_is_answered_while_the_flow_waits(crewai, flag):
    """A recovery's body runs as a nested flow, whose pause would not be its parent's."""
    _, runner = crewai
    tree = recover(node("sequence", {}, request("y"), fail("x")),
                   node("sequence", {}, node("assign", {"dst": "y", "value": 13}), add(5)))
    case = make_case(tree, schema=SCHEMA, inputs={**INPUT, "flag": flag}, replies={"r.0.0": (7,)},
                     config={"crewai.feedback": "pause"})
    result = runner.run(case)
    assert result.decision.verdict == "passed", result.to_dict()
    assert result.natives["crewai"].config["crewai.feedback"] == "provider"


@pytest.mark.parametrize("state", ["dict", "model"])
def test_program_fields_keep_names_the_flow_state_has_a_use_for(crewai, state):
    """A field named like a loop's counter, like CrewAI's own `id`, or as Pydantic reserves (`model_config`)."""
    _, runner = crewai
    schema = {"r_count": Type.INT, "id": Type.INT, "model_config": Type.INT, "flag": Type.BOOL}
    body = node("sequence", {}, add(1, "r_count"), node("sequence", {}, add(1, "id"), add(1, "model_config")))
    case = make_case(node("repeat", {"count": 2}, body), schema=schema,
                     inputs={"r_count": 10, "id": 0, "model_config": 5, "flag": True}, config={"crewai.state": state})
    result = runner.run(case)
    assert result.decision.verdict == "passed", result.to_dict()
    assert result.natives["crewai"].outputs == [{"r_count": 12, "id": 2, "model_config": 7, "flag": True}]


@pytest.mark.parametrize("restore", ["checkpoint", "fork"])
def test_a_failed_call_resumes_with_the_applications_own_persistence(crewai, restore):
    """The in-memory FlowPersistence survives a checkpoint restore, by either restore path."""
    _, runner = crewai
    tree = node("sequence", {}, add(), node("sequence", {}, node("flaky", {"field": "x"}), add()))
    case = make_case(tree, schema=SCHEMA, inputs=INPUT, replies={"r.1.0": (True, False)},
                     config={"crewai.persist": True, "crewai.persistence": "memory", "crewai.restore": restore})
    result = runner.run(resumed(case))
    assert result.decision.verdict == "passed", result.to_dict()
    assert result.natives["crewai"].config["crewai.persistence"] == "memory"
