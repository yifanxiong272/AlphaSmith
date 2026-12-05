"""Distribution controls preserve the language and keep native capabilities out of the search loop."""

from dataclasses import replace
from random import Random
from types import SimpleNamespace

import pytest

from agentsmith.analysis import analyze, redone
from agentsmith.backends.catalog import select
from agentsmith.contracts import INT64, Invalid
from agentsmith.fuzzing.campaign import Campaign, draw_case
from agentsmith.generation import generate_program, meet_conditions, sample_inputs
from agentsmith.ir import Case, under
from agentsmith.specs.core import REGISTRY


@pytest.mark.parametrize("minimum,maximum", [(0, 5), (2, 1), (1.5, 5), (1, True)])
def test_node_bounds_are_validated(minimum, maximum):
    with pytest.raises(Invalid, match="node bounds"):
        generate_program(REGISTRY, Random(0), maximum, minimum)
    with pytest.raises(ValueError, match="node bounds"):
        Campaign(min_nodes=minimum, max_nodes=maximum)


@pytest.mark.parametrize("project", ["langgraph", "microsoft", "adk", "llamaindex", "langgraphjs", "crewai", "mastra"])
def test_required_model_occurs_in_every_workflow(project):
    registry = select((project,), REGISTRY)[1]
    for seed in range(200):
        program = generate_program(registry, Random(seed), 30, swarmed=True, need="model")
        assert any(node.op == "model" for node in program.root.walk())


@pytest.mark.parametrize("project", ["langgraph", "mastra"])
def test_required_model_is_drawn_again_from_the_same_seed(project):
    backends, registry = select((project,), REGISTRY)
    runner = SimpleNamespace(ints=INT64, backends=backends, registry=registry,
                             options={key: values for backend in backends for key, values in backend.options.items()})
    config = Campaign(max_nodes=20, require_model=True, max_invocations=5)
    for seed in range(8):
        case = draw_case(runner, config, Random(seed), seed)
        assert any(node.op == "model" for node in case.program.root.walk())
        assert draw_case(runner, config, Random(seed), seed) == case


def test_a_backend_runs_a_case_the_conditions_exclude_where_none_is_in_force():
    """Without the framework-specific conditions (`--no-conditions`), a backend's own choices of native path read
    contracts only."""
    (backend,), registry = select(("mastra",), REGISTRY)
    free = under(registry, frozenset())
    for seed in range(2000):
        program = generate_program(free, Random(seed), 30, swarmed=True, need="model")
        case = Case(program, sample_inputs(program, free, Random(seed), 5, resuming=True))
        try:
            analyze(case, registry)
        except Invalid:
            backend.effective(case)
            return
    pytest.fail("no case the conditions exclude")


def test_construction_meets_the_framework_specific_conditions_at_every_node():
    registry = select(("langgraph",), REGISTRY)[1]
    free, steered = under(registry, frozenset()), 0
    for seed in range(300):
        program = generate_program(registry, Random(seed), 30, swarmed=True)
        steered += program != generate_program(free, Random(seed), 30, swarmed=True)
        inputs = sample_inputs(program, free, Random(seed), 5, resuming=True)
        analyze(meet_conditions(Case(program, inputs), registry), registry)
    assert steered  # Contracts alone would keep compositions the conditions exclude; construction redraws them.


@pytest.mark.requires("microsoft")
def test_the_block_keeps_exactly_the_resumptions_the_conditions_allow():
    registry = select(("microsoft",), REGISTRY)[1]
    free, kept, dropped = under(registry, frozenset()), 0, 0
    for seed in range(400):
        rng = Random(seed)
        program = generate_program(registry, rng, 20, swarmed=True)
        drawn = Case(program, sample_inputs(program, free, rng, 5, resuming=True))
        if not drawn.inputs.resumes:
            continue
        contracts = analyze(replace(drawn, inputs=replace(drawn.inputs, resumes=0)), registry).node_contracts
        met = meet_conditions(drawn, registry)
        if redone(program.root, registry, contracts):
            assert met.inputs.resumes == 0  # Resuming could redo work observably: the test resumes no call.
            dropped += 1
        else:
            assert met == drawn
            kept += 1
        analyze(met, registry)
    assert kept and dropped


@pytest.mark.requires("microsoft")
def test_unconditioned_case_stream_preserves_the_existing_draw_order():
    from agentsmith.fuzzing.campaign import options_for
    (backend,), registry = select(("microsoft",), REGISTRY)
    runner = SimpleNamespace(ints=INT64, backends=(backend,), registry=registry, options=backend.options)
    config = Campaign(max_nodes=10, max_invocations=5)
    for seed in range(10):
        old = Random(seed)
        program = generate_program(registry, old, 10, swarmed=True)
        inputs = sample_inputs(program, under(registry, frozenset()), old, 5, resuming=True)
        options = options_for(runner.options, seed)
        expected = meet_conditions(Case(program, replace(inputs, config=options)), registry)
        new = Random(seed)
        assert draw_case(runner, config, new, seed) == expected
        assert new.getstate() == old.getstate()


def test_diagnostics_distinguish_requested_paths_and_planned_from_entered_calls():
    from test_contracts import add, make_case, with_calls, with_config

    from agentsmith.events import CallEvent
    from agentsmith.execution import Observation
    from agentsmith.fuzzing.diagnostics import Diagnostics
    from agentsmith.oracles import Decision
    from agentsmith.runner import RunResult

    case = with_config(with_calls(make_case(add()), ({"x": 1, "flag": True},) * 5), **{"native.mode": "a"})
    reference = Observation("declared_failure", events=[CallEvent(0), CallEvent(0, "raise")])
    native = Observation("declared_failure", config={"native.mode": "b"}, events=list(reference.events))
    diagnostics = Diagnostics()
    diagnostics.add(case.program, RunResult(case, {}, Decision("passed"), reference=reference, natives={"native": native}))
    summary = diagnostics.summary()
    assert summary["input_sequences"] == [{"calls": 5, "distinct_states": 1, "count": 1}]
    assert summary["requested_effective_options"] == [
        {"framework": "native", "option": "native.mode", "requested": '"a"', "effective": '"b"', "count": 1}]
    assert diagnostics.calls == {("reference", "start"): 1, ("reference", "raise"): 1,
                                 ("native", "start"): 1, ("native", "raise"): 1}
