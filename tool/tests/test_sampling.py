"""The inputs of a test case: the calls' initial states and the replies."""

import json
import os
import subprocess
import sys
from dataclasses import replace
from random import Random
from types import SimpleNamespace

import pytest

from agentsmith.analysis import analyze
from agentsmith.contracts import INT64, Invalid, Type, sample
from agentsmith.execution import Observation
from agentsmith.fuzzing.campaign import Campaign, diverted, options_for, run_campaign
from agentsmith.fuzzing.diagnostics import Diagnostics
from agentsmith.generation import generate_program, sample_calls, sample_inputs, sample_replies
from agentsmith.ir import Case
from agentsmith.oracles import judge
from agentsmith.runner import RunResult
from agentsmith.specs.core import REGISTRY


def test_inputs_draw_a_pool_of_states_then_the_calls_then_the_replies():
    for seed in range(30):
        program = generate_program(REGISTRY, Random(seed), 10)
        old, new = Random(seed), Random(seed)
        states = [sample(program.schema, old) for _ in range(old.randint(1, 5))]
        calls = tuple(dict(states[old.randint(0, len(states) - 1)]) for _ in range(old.randint(1, 5)))
        replies = sample_replies(program, REGISTRY, old)
        inputs = sample_inputs(program, REGISTRY, new, 5)
        assert (inputs.calls, inputs.replies) == (calls, replies)
        assert old.getstate() == new.getstate()


@pytest.mark.parametrize("count", range(1, 6))
def test_every_call_owns_its_state(monkeypatch, count):
    from agentsmith import generation

    sampled = []
    def draw(schema, rng):
        state = {"x": len(sampled)}
        sampled.append(state)
        return state
    monkeypatch.setattr(generation, "sample", draw)
    calls = sample_calls({"x": Type.INT}, Random(7), count, min_calls=count)
    assert len(calls) == len({id(value) for value in calls}) == count
    calls[0]["x"] = -1
    assert all(value["x"] >= 0 for value in calls[1:])


@pytest.mark.parametrize("minimum,maximum", [(0, 5), (2, 1), (1, 6), (1.5, 5), (1, True), (None, 5)])
def test_call_bounds_are_validated_at_both_entry_points(minimum, maximum):
    with pytest.raises(Invalid, match="calls"):
        sample_calls({}, Random(0), maximum, min_calls=minimum)
    with pytest.raises(ValueError, match="invocations"):
        Campaign(min_invocations=minimum, max_invocations=maximum)


def test_inputs_are_legal_and_drawn_again_from_the_same_seed():
    def draw(seed):
        rng = Random(seed)
        program = generate_program(REGISTRY, rng, 15, swarmed=True)
        inputs = sample_inputs(program, REGISTRY, rng, 5, min_calls=3)
        case = Case(program, replace(inputs, config=options_for({"a": (False, True), "b": (1, 2, 3)}, seed)))
        analyze(case, REGISTRY)
        return case
    for seed in range(15):
        case = draw(seed)
        assert 3 <= len(case.inputs.calls) <= 5
        assert draw(seed) == case


def test_campaign_records_and_applies_the_call_bounds(tmp_path):
    seen = []
    def run(case):
        analyze(case, REGISTRY)
        seen.append(case)
        reference = Observation("ok")
        return RunResult(case, {}, judge({}, reference), reference=reference)
    checked = SimpleNamespace(ints=INT64, registry=REGISTRY, options={}, meter=None, workers=None, backends=(),
                              timeout=1, hang_oracle=False, confirmation_share=1.0, stall_window=None, close=lambda: None, run=run)
    config = Campaign(max_nodes=8, max_cases=4, min_invocations=5, max_invocations=5)
    summary = run_campaign(checked, config, tmp_path)
    assert not summary["harness_errors"] and len(seen) == 4
    assert summary["budget"]["min_invocations"] == 5
    assert all(len(case.inputs.calls) == 5 for case in seen)
    shapes = summary["diagnostics"]["input_sequences"]
    assert sum(row["count"] for row in shapes) == 4


def test_a_campaign_keeps_what_the_frameworks_print_in_its_folder(tmp_path, capfd):
    with diverted(tmp_path / "stderr.log") as terminal:
        os.write(2, b"a framework's warning\n")
        subprocess.run([sys.executable, "-c", "import sys; sys.stderr.write('and of a process it starts\\n')"], check=True)
        print("the campaign's progress", file=terminal, flush=True)
    os.write(2, b"the campaign's own\n")
    assert (tmp_path / "stderr.log").read_text() == "a framework's warning\nand of a process it starts\n"
    assert capfd.readouterr().err == "the campaign's progress\nthe campaign's own\n"


@pytest.mark.parametrize("errors, code", [([], 1), ([{"attempt": 0}], 3)])
def test_cli_forwards_the_call_bounds_and_ends_a_campaign_with_its_report(tmp_path, monkeypatch, capsys, errors, code):
    from agentsmith import cli

    seen = []
    def run(checked, config, directory, progress):
        seen.append(config)
        assert progress({"duration_s": 60.2, "outcomes": {"verdict": {"passed": 2}}, "cases": 2, "findings": {}}) == (
            '{"elapsed_s": 60, "signatures": 0, "test_cases": 2, "verdicts": {"passed": 2}}')
        (directory / "finding-a").mkdir()
        (directory / "finding-a" / "t.json").write_text('{"verdict": "crash"}')
        (directory / "finding-a" / "seen").write_text("1 t.json")
        return {"harness_errors": errors, "outcomes": {"verdict": {"crash": 1}}, "cases": 1, "findings": {"a": {}}}
    monkeypatch.setattr(cli, "select", lambda *args: ((), REGISTRY))
    monkeypatch.setattr(cli, "Runner", lambda *args, **kwargs: None)
    monkeypatch.setattr(cli, "meter", lambda *args: None)
    monkeypatch.setattr(cli.signal, "signal", lambda *args: None)
    monkeypatch.setattr(cli, "run_campaign", run)
    assert cli.main(["--corpus", str(tmp_path), "run", "langgraph", "--max-cases", "1",
                     "--min-invocations", "5", "--max-invocations", "5"]) == code
    assert seen[0].min_invocations == seen[0].max_invocations == 5
    out, err = capsys.readouterr()
    assert ("errors of α-Smith itself: 1" in err) == bool(errors)  # Said beside the result, which keeps its form.
    assert json.loads(out) == {"test_cases": 1, "verdicts": {"crash": 1}, "signatures": 1, "reported": 1,
                               "report": str(tmp_path / "condensed.tsv"), "summary": str(tmp_path / "summary.json")}
    assert (tmp_path / "condensed.tsv").read_text().splitlines()[1] == "a\tearliest\tcrash\tfinding-a/t.json"


def test_input_diagnostics_distinguish_values_from_dictionary_order():
    program = generate_program(REGISTRY, Random(0), 1)
    inputs = sample_inputs(program, REGISTRY, Random(0))
    state = inputs.calls[0]
    case = Case(program, replace(inputs, calls=(state, dict(reversed(list(state.items()))))))
    reference = Observation("declared_failure")
    result = RunResult(case, {}, judge({}, reference), reference=reference)
    diagnostics = Diagnostics()
    diagnostics.add(program, result)
    # These describe planned inputs even when execution ends early.
    assert diagnostics.summary()["input_sequences"] == [{"calls": 2, "distinct_states": 1, "count": 1}]


def test_repeated_inputs_do_not_reset_reply_consumption():
    from agentsmith.backends.reference import ReferenceBackend
    from agentsmith.execution import observe
    from agentsmith.ir import Node, Program

    program = Program({"x": Type.INT}, Node("request", {"dst": "x"}))
    inputs = sample_inputs(program, REGISTRY, Random(0), 5, min_calls=5)
    case = Case(program, replace(inputs, replies={"r": (10, 20, 30)}))
    observation = observe(ReferenceBackend(), case, analyze(case, REGISTRY), 2)
    assert observation.status == "ok"
    assert [state["x"] for state in observation.outputs] == [10, 20, 30, 10, 20]
    assert observation.replies == {"r": 5}


@pytest.mark.parametrize("project", ["langgraph", "microsoft", "adk", "llamaindex"])
def test_five_ordinary_calls_run_on_each_framework(project):
    from agentsmith.backends.catalog import select
    from agentsmith.backends.reference import ReferenceBackend
    from agentsmith.ir import Node, Program
    from agentsmith.runner import Runner

    backends, registry = select((project,), REGISTRY)
    program = Program({"x": Type.INT}, Node("sequence", children=(
        Node("render", {"src": "x", "dst": "text"}, uid="r.0"),
        Node("length", {"src": "text", "dst": "size"}, uid="r.1"),
    )))
    inputs = sample_inputs(program, registry, Random(7), 5, min_calls=5)
    original = inputs.to_dict()
    expected = [{**state, "text": str(state["x"]), "size": len(str(state["x"]))} for state in inputs.calls]
    checked = Runner(registry, backends, ReferenceBackend(), timeout=10, hang_oracle=False)
    try:
        result = checked.run(Case(program, inputs))
        assert result.decision.verdict == "passed", result.to_dict()
        assert result.reference.outputs == expected
        assert all(native.outputs == expected for native in result.natives.values())
        assert inputs.to_dict() == original
        assert not checked.workers.incidents
    finally:
        checked.close()
