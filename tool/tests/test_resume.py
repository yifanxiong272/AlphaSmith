"""Resuming a call that failed: what completed is kept, and the failed atom runs again."""

import shutil
from dataclasses import replace

import pytest
from test_contracts import add, apart, fail, identity, make_case, node, recover, with_config

from agentsmith.analysis import analyze, resumable
from agentsmith.backends.catalog import select
from agentsmith.backends.langgraphjs.bridge import HERE as JS
from agentsmith.backends.reference import ReferenceBackend
from agentsmith.contracts import INT64, Invalid, use_ints
from agentsmith.execution import observe
from agentsmith.ir import Inputs, under
from agentsmith.runner import Runner
from agentsmith.specs.core import REGISTRY


FLAKY = node("flaky", {"field": "x"})
PUT = node("put", {"namespace": "shared", "key": "a", "src": "x"})
SIZE = node("assign", {"dst": "size", "value": 13})
# A failure after a heap write, beside a sibling, in a loop, in a nested workflow, and after a recovery
# that handled a failure the data decides.
SHAPES = {
    "sequence": node("sequence", {}, PUT, node("sequence", {}, add(), FLAKY)),
    "parallel": node("parallel", {}, node("sequence", {}, add(), FLAKY), SIZE),
    "loop": node("repeat", {"count": 2}, node("sequence", {}, add(), FLAKY)),
    "subgraph": node("sequence", {}, node("subgraph", {}, node("sequence", {}, add(), PUT)),
                     node("subgraph", {}, node("sequence", {}, add(5), FLAKY))),
    "recover": node("sequence", {}, recover(node("sequence", {}, add(5), fail()), add(-1)),
                    node("sequence", {}, add(), FLAKY)),
}
CONFIGS = {"langgraph": [{}, {"langgraph.authoring": "functional"}, {"langgraph.resume": "restore"},
                         {"langgraph.api": "astream", "langgraph.saver": "sqlite"}, {"langgraph.durability": "exit"},
                         {"langgraph.subgraph_checkpointer": "per-thread"}],
           "adk": [{}, {"adk.authoring": "dynamic"}, {"adk.resume": "restore"}, {"adk.sessions": "sqlite"}],
           "microsoft": [{}, {"microsoft.authoring": "functional"}, {"microsoft.checkpoint": "file"},
                         {"microsoft.checkpoint": "builder"}, {"microsoft.stream": True}],
           "llamaindex": [{}, {"llamaindex.subgraph": "nested"}, {"llamaindex.workers": 1},
                          {"llamaindex.serializer": "pickle"}, {"llamaindex.join": "collect"},
                          {"llamaindex.validation": "graph"}],
           # Not LangGraph.js's stream API: its tasks stream reports a failed task as finished, so a task that a
           # resumed call runs again is reported twice (LangGraph.js #3083).
           "langgraphjs": [{}, {"langgraphjs.resume": "restore", "langgraphjs.saver": "sqlite"},
                           {"langgraphjs.durability": "exit"}],
           "crewai": [{}, {"crewai.api": "sync"}, {"crewai.methods": "sync"}, {"crewai.subgraph": "nested"},
                      {"crewai.state": "model", "crewai.persist": True}]}
# Resumptions a framework gets wrong under every configuration, by framework and test program: they must show.
ROUTED = "CrewAI #8437: a flow restored from a checkpoint stops at a completed router (a loop's or a recovery's)"
KNOWN = {("crewai", "loop"): ROUTED, ("crewai", "recover"): ROUTED, ("crewai", "resumed-recovered-failures"): ROUTED,
         ("crewai", "pause"): "CrewAI #8438: a call's checkpoints list the earlier call's flow first, which is restored"}


def expected(project, program) -> str:
    return "finding" if (project, program) in KNOWN else "passed"


def resumed(tree, resumes=2, **config):
    """Each flaky atom fails on its first run only."""
    flaky = [item.uid for item in identity(tree).walk() if item.op == "flaky"]
    case = make_case(tree, replies=dict.fromkeys(flaky, (True, False)), config=config)
    return replace(case, inputs=replace(case.inputs, resumes=resumes))


def test_inputs_without_resumes_serialize_as_before():
    inputs = Inputs(({"x": 1},), {}, {})
    assert inputs.to_dict() == {"calls": [{"x": 1}], "replies": {}, "config": {}}
    assert Inputs.from_dict(replace(inputs, resumes=2).to_dict()).resumes == 2


def test_only_failures_outside_retries_and_recoveries_are_resumable():
    tree = node("sequence", {}, recover(fail(), add()), node("sequence", {}, add(), FLAKY))
    assert resumable(identity(tree)) & analyze(resumed(tree), REGISTRY).contract.raises == {"r.1.1:user"}


def test_a_resumed_call_may_not_redo_a_failure_a_reply_decides_under_a_retry():
    retried = node("sequence", {}, node("retry", {"attempts": 2}, FLAKY), node("sequence", {}, add(), FLAKY))
    analyze(resumed(retried, resumes=0), REGISTRY)
    with pytest.raises(Invalid, match="redo work"):
        analyze(resumed(retried), REGISTRY)


def test_a_resumed_call_may_not_redo_a_nested_workflow_observably():
    """A nested workflow some frameworks run again from its start: here its earlier iterations would ask
    their replies again."""
    looped = node("subgraph", {}, node("repeat", {"count": 2}, node("sequence", {}, add(), FLAKY)))
    analyze(resumed(SHAPES["subgraph"]), REGISTRY)
    with pytest.raises(Invalid, match="redo work"):
        analyze(resumed(looped), REGISTRY)


@pytest.mark.parametrize("resumes, outcome, runs", [(0, "declared_failure", 1), (1, "declared_failure", 3),
                                                    (2, "ok", 4)])
def test_the_reference_keeps_what_completed_and_runs_the_failure_again(resumes, outcome, runs):
    backends, registry = select(("langgraph",), REGISTRY)
    result = Runner(registry, backends, ReferenceBackend(), 30).run(resumed(SHAPES["loop"], resumes))
    # The atom fails on every other run: in the first iteration, then, once that completed and is kept, in
    # the second.
    assert result.reference.status == outcome
    assert result.reference.replies == {"r.0.1": runs}


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("project", CONFIGS)
def test_frameworks_resume_a_failed_call_as_the_reference_does(project, shape):
    if project == "langgraphjs" and not (shutil.which("node") and (JS / "node_modules").exists()):
        pytest.skip("Node or the LangGraph.js packages are not installed")
    backends, registry = select((project,), REGISTRY)
    if any(item.op not in registry for item in SHAPES[shape].walk()):
        pytest.skip(f"{project} expresses no {shape}")

    def check():
        runner = Runner(registry, backends, ReferenceBackend(), 60, isolated=False)
        try:
            for config in CONFIGS[project]:
                result = runner.run(resumed(SHAPES[shape], **config))
                assert result.reference.status == "ok"
                assert result.decision.verdict == expected(project, shape), (config, result.to_dict())
        finally:
            use_ints(INT64)
    apart(project, check)


# Work a resumed call may redo, each beside a later failure that ends the call: a failure a retry or a
# recovery handled, and a nested workflow around the failure. A framework that redoes more than the reference
# asks the unreliable service again, and it needs the condition named; one that does not agrees with the reference.
HANDLED = {"resumed-retried-failures": node("sequence", {}, node("retry", {"attempts": 2}, FLAKY),
                                            node("sequence", {}, add(), FLAKY)),
           "resumed-recovered-failures": node("sequence", {}, recover(FLAKY, add(-1)), node("sequence", {}, add(), FLAKY)),
           "resumed-nested": node("subgraph", {}, node("repeat", {"count": 2}, node("sequence", {}, add(), FLAKY)))}
# The configurations that redo more, for the frameworks that declare each condition.
REDOING = {("resumed-retried-failures", "microsoft"): {"microsoft.authoring": "functional"},
           ("resumed-recovered-failures", "microsoft"): {"microsoft.authoring": "functional"},
           ("resumed-recovered-failures", "langgraph"): {"langgraph.authoring": "functional"},
           ("resumed-nested", "microsoft"): {"microsoft.authoring": "graph"},
           ("resumed-nested", "llamaindex"): {"llamaindex.subgraph": "nested"},
           ("resumed-nested", "langgraph"): {"langgraph.subgraph_checkpointer": "none"},
           ("resumed-nested", "crewai"): {"crewai.subgraph": "nested"}}


def test_the_reference_keeps_a_failure_a_retry_handled():
    case, registry = resumed(HANDLED["resumed-retried-failures"], resumes=1), under(REGISTRY, frozenset())
    result = observe(ReferenceBackend(), case, analyze(case, registry), 30)
    assert result.status == "ok"
    assert result.replies == {"r.0.0": 2, "r.1.1": 2}


@pytest.mark.parametrize("name", HANDLED)
@pytest.mark.parametrize("project", CONFIGS)
def test_a_framework_declares_a_resumption_condition_exactly_where_it_redoes_more(project, name):
    if project == "langgraphjs" and not (shutil.which("node") and (JS / "node_modules").exists()):
        pytest.skip("Node or the LangGraph.js packages are not installed")
    backends, registry = select((project,), REGISTRY)
    tree = HANDLED[name]
    if any(item.op not in registry for item in tree.walk()):
        pytest.skip(f"{project} expresses no {name}")
    flaky = [item.uid for item in identity(tree).walk() if item.op == "flaky"]
    # The handled failure fails once; the nested workflow fails in its second iteration.
    outcomes = (False, True, False, False) if name == "resumed-nested" else (True, False, False, False)
    case = make_case(tree, replies=dict.fromkeys(flaky, outcomes))
    case = replace(case, inputs=replace(case.inputs, resumes=1))
    declared = name in {item.name for spec in registry.values() for item in spec.conditions}
    assert declared == ((name, project) in REDOING)

    def check():
        try:
            if declared:
                with pytest.raises(Invalid, match="redo work"):
                    analyze(case, registry)
                relaxed = Runner(under(registry, frozenset()), backends, ReferenceBackend(), 60, isolated=False)
                result = relaxed.run(with_config(case, **REDOING[name, project]))
                assert result.decision.verdict == "finding", result.to_dict()
                return
            runner = Runner(registry, backends, ReferenceBackend(), 60, isolated=False)
            for config in CONFIGS[project]:
                result = runner.run(with_config(case, **config))
                assert result.decision.verdict == expected(project, name), (config, result.to_dict())
        finally:
            use_ints(INT64)
    apart(project, check)


@pytest.mark.parametrize("project", CONFIGS)
def test_a_resumed_run_may_pause(project):
    """After a failed call is resumed, the run pauses at a later request and the driver answers it."""
    if project == "langgraphjs" and not (shutil.which("node") and (JS / "node_modules").exists()):
        pytest.skip("Node or the LangGraph.js packages are not installed")
    backends, registry = select((project,), REGISTRY)
    tree = node("sequence", {}, FLAKY, node("sequence", {}, node("request", {"dst": "y"}), node("request", {"dst": "size"})))
    case = make_case(tree, replies={"r.0": (True, False), "r.1.0": (5, 6), "r.1.1": (7,)},
                     calls=[{"x": 1, "flag": True}, {"x": 2, "flag": False}])
    case = replace(case, inputs=replace(case.inputs, resumes=1))

    def check():
        runner = Runner(registry, backends, ReferenceBackend(), 60, isolated=False)  # No retry or recovery handles it.
        try:
            for config in CONFIGS[project]:
                result = runner.run(with_config(case, **config))
                assert result.reference.status == "ok" and result.decision.verdict == expected(project, "pause"), (
                    config, result.to_dict())
        finally:
            use_ints(INT64)
    apart(project, check)


@pytest.mark.parametrize("project", ["langgraph", "microsoft"])
def test_a_failure_handled_after_the_resumed_one_is_not_redone(project):
    """Resuming redoes only handled failures that ran before the failure resumed from."""
    backends, registry = select((project,), REGISTRY)
    handlers = (recover(FLAKY, add(-1)),) + ((node("retry", {"attempts": 2}, FLAKY),) if project == "microsoft" else ())
    runner = Runner(registry, backends, ReferenceBackend(), 60, isolated=False)
    try:
        for handler in handlers:
            tree = node("sequence", {}, node("sequence", {}, add(), FLAKY), handler)
            case = make_case(tree, replies={item.uid: (True, False, False) for item in identity(tree).walk()
                                            if item.op == "flaky"})
            case = replace(case, inputs=replace(case.inputs, resumes=1))
            result = runner.run(with_config(case, **REDOING["resumed-recovered-failures", project]))
            assert result.decision.verdict == "passed", result.to_dict()
    finally:
        use_ints(INT64)


@pytest.mark.parametrize("tree", [
    node("sequence", {}, FLAKY, node("sequence", {}, node("retry", {"attempts": 2}, FLAKY), add())),  # add cannot fail
    node("sequence", {}, node("retry", {"attempts": 1}, FLAKY), FLAKY),  # one attempt handles nothing
    node("subgraph", {}, node("sequence", {}, FLAKY, node("retry", {"attempts": 2}, FLAKY)))])  # only one is resumable
@pytest.mark.requires("microsoft")
def test_only_failures_a_call_may_be_resumed_from_constrain_its_resumption(tree):
    backends, registry = select(("microsoft",), REGISTRY)
    case = make_case(tree, replies={item.uid: (True, False, False) for item in identity(tree).walk() if item.op == "flaky"})
    case = replace(case, inputs=replace(case.inputs, resumes=1))
    runner = Runner(registry, backends, ReferenceBackend(), 60, isolated=False)
    try:
        for config in ({"microsoft.authoring": "functional"}, {}):
            result = runner.run(with_config(case, **config))
            assert result.decision.verdict == "passed", (config, result.to_dict())
    finally:
        use_ints(INT64)


@pytest.mark.parametrize("project", ["langgraph", "microsoft"])
def test_a_failure_in_a_recovery_handler_is_not_one_it_handled(project):
    """Resuming redoes only failures a recovery's body raised, so one its handler raised may decide a resumed call."""
    backends, registry = select((project,), REGISTRY)
    tree = node("sequence", {}, recover(fail(), FLAKY), node("sequence", {}, add(), FLAKY))
    case = make_case(tree, replies={"r.0.1": (True, False, False), "r.1.1": (True, False, False)})
    case = replace(case, inputs=replace(case.inputs, resumes=1))
    runner = Runner(registry, backends, ReferenceBackend(), 60, isolated=False)
    try:
        result = runner.run(with_config(case, **REDOING["resumed-recovered-failures", project]))
        assert result.decision.verdict == "passed", result.to_dict()
    finally:
        use_ints(INT64)
