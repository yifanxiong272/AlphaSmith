"""Every native option is semantics-preserving: each value must agree with the reference."""

import sys
from itertools import count, product
from pathlib import Path

import pytest
from test_contracts import add, fail, first_call, forked, identity, make_case, node, recover, with_calls, with_config

from agentsmith.analysis import analyze
from agentsmith.artifacts import load
from agentsmith.backends.catalog import select
from agentsmith.backends.langgraph import LangGraphBackend
from agentsmith.backends.langgraph.runtime import deadlocks
from agentsmith.backends.reference import ReferenceBackend
from agentsmith.contracts import Invalid
from agentsmith.execution import observe
from agentsmith.generation import generate
from agentsmith.oracles import INVALID_REFERENCE
from agentsmith.runner import Runner
from agentsmith.specs.core import REGISTRY


def request(dst="y"):
    return node("request", {"dst": dst})


def negate(field):
    tool = {"params": {"p0": "bool"}, "defaults": {}, "body": {"op": "not", "args": [{"var": "p0"}]}}
    return node("invoke", {"call": {"tool": tool, "args": {"p0": {"var": field}}, "dst": field}})


# Shapes that random seeds reach rarely: routing, pauses beside siblings, handled failures.
# A handler inside a subgraph is left to the issue #9202 regression test.
SHAPES = [
    (node("choice", {"predicate": "flag"}, add(1), add(5)), ()),
    (node("repeat", {"count": 2}, node("choice", {"predicate": "flag"}, request(), node("assign", {"dst": "y", "value": 13}))),
     ("r.0.0",)),
    (node("parallel", {}, request(), node("assign", {"dst": "size", "value": 13})), ("r.0",)),
    (node("subgraph", {}, node("sequence", {}, add(), node("subgraph", {}, request()))), ("r.0.1.0",)),
    (node("repeat", {"count": 2}, recover(fail(), request("x"))), ("r.0.1",)),
    # Recoveries of a failure inside a map or a parallel branch, after a pause in the same body.
    (recover(node("sequence", {}, request(), node("map", {"count": "x", "index": "i"}, fail())),
             node("sequence", {}, node("assign", {"dst": "y", "value": 13}), add(5))), ("r.0.0",)),
    (recover(node("parallel", {}, node("sequence", {}, request(), fail()), node("assign", {"dst": "size", "value": 13})),
             node("sequence", {}, node("assign", {"dst": "y", "value": 13}),
                  node("sequence", {}, add(5), node("assign", {"dst": "size", "value": 0})))), ("r.0.0.0",)),
    # A map whose body rewrites its own index: instances keep their positions.
    (node("map", {"count": "x", "index": "i"}, node("add", {"field": "i", "delta": 1})), ()),
    # A loop running its bound, not at all, or until its body clears the predicate; and one pausing.
    (node("loop", {"count": 3, "predicate": "flag"}, add(1)), ()),
    (node("loop", {"count": 3, "predicate": "flag"}, node("sequence", {}, add(5), negate("flag"))), ()),
    (node("parallel", {}, node("loop", {"count": 2, "predicate": "flag"}, request("x")),
          node("assign", {"dst": "size", "value": 13})), ("r.0.0",)),
]


def valid(case, registry) -> bool:
    try:
        analyze(case, registry)
        return True
    except Invalid:
        return False


def single_option_configs(options):
    """Defaults, then each non-default value of one option at a time."""
    yield {}
    for key, values in options.items():
        for value in values[1:]:
            yield {key: value}


def option_cases(registry):
    """The rare shapes, then twelve generated programs the reference accepts, called with both flag values."""
    calls = ({"x": 3, "flag": True}, {"x": -4, "flag": False}, {"x": 3, "flag": True})
    shapes = [case for case in (make_case(tree, calls=calls, replies=dict.fromkeys(uids, (5, -6)))
                                 for tree, uids in SHAPES if all(item.op in registry for item in identity(tree).walk()))
              if valid(case, registry)]
    # Drawn under every framework's specific conditions, so that the pinned cases of known issues stay put.
    drawn, generated, seeds = {name: REGISTRY[name] for name in registry}, [], count()
    while len(generated) < 12:
        case = generate(drawn, next(seeds), 14, 6)
        initial = first_call(case)
        case = with_calls(case, (initial, {**initial, "flag": not initial["flag"]}, initial))
        if observe(ReferenceBackend(), case, analyze(case, registry), 30).status not in INVALID_REFERENCE:
            generated.append(case)
    return (*shapes, *generated)


@pytest.mark.parametrize("project", ["langgraph", "microsoft", "llamaindex", "adk", "crewai"])
def test_every_option_value_matches_the_reference_on_generated_programs(project):
    backends, registry = select((project,), REGISTRY)
    runner = Runner(registry, backends, ReferenceBackend(), 30)
    configs = list(single_option_configs(runner.options))
    assert len(configs) == 1 + sum(len(values) - 1 for values in runner.options.values())
    for case in option_cases(registry):
        for config in configs:
            configured = with_config(case, **config)
            result = runner.run(configured)
            if configured.digest() in KNOWN.get(project, {}):
                issue, expected = KNOWN[project][configured.digest()]
                assert outcome(result) == expected or (
                    configured.digest() in RACING and result.decision.verdict == "passed"), (issue, result.to_dict())
                continue
            assert result.decision.verdict == "passed", (config, result.to_dict())
            assert "reference" in result.checks


@pytest.mark.parametrize("api", ["invoke", "stream", "ainvoke", "astream"])
def test_functional_authoring_matches_the_reference_under_every_api(api):
    backends, registry = select(("langgraph",), REGISTRY)
    runner = Runner(registry, backends, ReferenceBackend(), 30)
    for case in option_cases(registry):
        result = runner.run(with_config(case, **{"langgraph.authoring": "functional", "langgraph.api": api}))
        assert result.decision.verdict == "passed", result.to_dict()


def test_unknown_or_ill_typed_options_make_the_case_invalid():
    backends, registry = select(("langgraph",), REGISTRY)
    runner = Runner(registry, backends, ReferenceBackend(), 30)
    case = generate(registry, 0, 6, 2)
    for config in ({"langgraph.api": "missing"}, {"langgraph.cache": 1}, {"langgraph.missing": True}):
        result = runner.run(with_config(case, **config))
        assert result.decision.verdict == "invalid"
        assert not result.natives
    # Options of a framework this runner does not run, as in replaying a three-framework case here.
    assert runner.run(with_config(case, **{"microsoft.stream": True})).decision.verdict == "passed"


SCENARIOS = Path(__file__).parent / "scenarios"


def outcome(result):
    """A verdict, the reference differential, and how each framework ended."""
    return (result.decision.verdict, result.decision.reference_differential,
            {name: (native.status, native.error and native.error.exception, native.error and native.error.message)
             for name, native in result.natives.items()})


# Configured option cases on which a reported issue shows, each pinned to exactly how it shows.
HANDLER_PAUSE = "LangGraph #9345: an interrupt raised in an error handler is missing from get_state()"
EVENTS = "LangGraph #4084 (#9284 inside graph nodes): under astream_events an awaited task resolves to None"
CONFIRMED = "ADK #7650: after a tool confirmation, an LlmAgent node's model receives the workflow's message"


PAUSED_BRANCH = "CrewAI #8439: a pause for human feedback in one of two concurrent listeners loses the other listener"
# Pinned cases on which the issue shows only under some interleavings of the branches with the pause.
RACING = {"56001a283f0fd0fc", "27a652adcd3490ed"}
KNOWN = {  # By framework: the same program and options may show an issue on one framework alone.
    "adk": {
        **dict.fromkeys(("f0f3507e951dc89f", "1c54b0ee4c9214ce"), (CONFIRMED, ("finding", {"adk": "termination_mismatch"}, {
            "adk": ("schema_violation", "agentsmith.contracts.SchemaViolation", "the model received a different prompt")}))),
    },
    "crewai": {  # A pausing request beside a parallel sibling; the pause loses the sibling and their join.
        **dict.fromkeys(("f202b06a584cd17a", "56001a283f0fd0fc", "27a652adcd3490ed"), (PAUSED_BRANCH, (
            "finding", {"crewai": "termination_mismatch"}, {"crewai": (
                "schema_violation", "agentsmith.contracts.SchemaViolation", "a state is ill-typed")}))),
    },
    "langgraph": {
        "ad46193290d7adba": (HANDLER_PAUSE, ("finding", {"langgraph": "termination_mismatch"},
                                             {"langgraph": ("schema_violation", "agentsmith.contracts.SchemaViolation",
                                                            "the call returned with its run unfinished")})),
    },
}


@pytest.mark.requires("microsoft")
def test_issue_9268_a_model_beside_a_pausing_branch_runs_once():
    """Microsoft #9268, fixed in 1.22.0: a step still running beside a gather branch that paused runs once."""
    backends, registry = select(("microsoft",), REGISTRY)
    result = Runner(registry, backends, ReferenceBackend(), 30).run(load(SCENARIOS / "microsoft-9268.json"))
    assert result.decision.verdict == "passed", result.to_dict()


@pytest.mark.requires("microsoft")
def test_issue_9270_a_restored_sub_workflow_retires_both_answered_requests():
    """Microsoft #9270, fixed in 1.22.0: a restored sub-workflow retires both parallel requests answered together."""
    backends, registry = select(("microsoft",), REGISTRY)
    result = Runner(registry, backends, ReferenceBackend(), 30).run(load(SCENARIOS / "microsoft-9270.json"))
    assert result.decision.verdict == "passed", result.to_dict()


@pytest.mark.requires("microsoft")
def test_automatic_request_ids_deliver_each_answer_to_its_request():
    """Microsoft #9544 as it shows on 1.20 and 1.21: with in-memory storage, automatic request ids follow the
    same call order on the replay as on the first run since 1.22.0 (file storage still reorders it)."""
    backends, registry = select(("microsoft",), REGISTRY)
    result = Runner(registry, backends, ReferenceBackend(), 30).run(load(SCENARIOS / "microsoft-auto-request-ids.json"))
    assert result.decision.verdict == "passed", result.to_dict()


@pytest.mark.xfail(strict=True, reason="LangGraph #9280: a Functional API task waiting on a child task holds a "
                                       "concurrency slot the child needs, so nested tasks deadlock under max_concurrency; once "
                                       "fixed, give its entry of the known defects the fixing version")
def test_issue_9280_nested_functional_tasks_finish_under_a_concurrency_limit():
    backends, registry = select(("langgraph",), REGISTRY)
    result = Runner(registry, backends, ReferenceBackend(), 30).run(load(SCENARIOS / "langgraph-9280.json"))
    assert result.decision.verdict == "passed", result.to_dict()


def test_a_campaign_redraws_a_program_that_could_only_deadlock_and_keeps_its_configuration():
    from random import Random

    from agentsmith.fuzzing.campaign import Campaign, draw_case
    backend, deadlocking = LangGraphBackend(), load(SCENARIOS / "langgraph-9280.json")
    assert deadlocks(backend, deadlocking)  # Two tasks wait on their children and leave a sync run two slots.
    assert not deadlocks(backend, with_config(deadlocking, **{"langgraph.api": "ainvoke"}))
    assert not deadlocks(backend, with_config(deadlocking, **{"langgraph.max_concurrency": None}))
    drawn = {}
    for avoid in (frozenset(), None):  # No known defect avoided, then all of them.
        backends, registry = select(("langgraph",), REGISTRY)
        backends[0].avoid = avoid
        runner = Runner(registry, backends, ReferenceBackend(), 30)
        drawn[avoid] = [draw_case(runner, Campaign(), Random(seed), seed) for seed in range(300)]
    assert any(deadlocks(backend, case) for case in drawn[frozenset()])
    assert not any(deadlocks(backend, case) for case in drawn[None])
    assert [case.inputs.config for case in drawn[frozenset()]] == [case.inputs.config for case in drawn[None]]


@pytest.mark.xfail(strict=True, reason="LangGraph #8834: a failure cancels an asynchronous sibling between its update and "
                                       "its route, the checkpoint keeps the update as finished, so a resumed run never routes on")
def test_issue_8834_a_resumed_run_routes_on_from_a_sibling_cancelled_by_the_failure():
    backends, registry = select(("langgraph",), REGISTRY)
    runner, case = Runner(registry, backends, ReferenceBackend(), 30), load(SCENARIOS / "langgraph-8834.json")
    assert runner.run(with_config(case, **{"langgraph.api": "invoke"})).decision.verdict == "passed"
    result = runner.run(case)
    assert result.decision.verdict == "passed", result.to_dict()


@pytest.mark.xfail(strict=True, reason="LangGraph #8748: a barrier's checkpoint is its live set of names, so a run ending at an "
                                       "interrupt saves a later join's name and the join never runs on resuming")
def test_issue_8748_a_join_pending_at_an_interrupt_runs_on_resuming():
    backends, registry = select(("langgraph",), REGISTRY)
    runner, case = Runner(registry, backends, ReferenceBackend(), 30), load(SCENARIOS / "langgraph-8748.json")
    assert runner.run(with_config(case, **{"langgraph.durability": "sync"})).decision.verdict == "passed"
    result = runner.run(case)
    assert result.decision.verdict == "passed", result.to_dict()


@pytest.mark.xfail(strict=True, reason="LangGraph #9397: under exit durability a node still running when its sibling "
                                       "fails finishes, but its writes are not saved, so resuming runs it again; slow "
                                       "storage shows it on every run")
def test_issue_9397_a_sibling_finishing_beside_a_failure_keeps_its_writes():
    backends, registry = select(("langgraph",), REGISTRY)
    runner = Runner(registry, backends, ReferenceBackend(), 30)
    case = with_config(load(SCENARIOS / "langgraph-9397.json"), **{"langgraph.storage": "slow"})
    assert runner.run(with_config(case, **{"langgraph.durability": "sync"})).decision.verdict == "passed"
    result = runner.run(case)
    assert result.decision.verdict == "passed", result.to_dict()


@pytest.mark.xfail(strict=True, reason="LangGraph #6446: under astream_events a compiled subgraph writes channels outside "
                                       "its output schema, so a parallel sibling's write raises InvalidUpdateError")
def test_issue_6446_a_subgraph_writes_only_its_outputs_under_astream_events():
    backends, registry = select(("langgraph",), REGISTRY)
    result = Runner(registry, backends, ReferenceBackend(), 30).run(load(SCENARIOS / "langgraph-6446.json"))
    assert result.decision.verdict == "passed", result.to_dict()


@pytest.mark.xfail(strict=True, reason="LangGraph #9353 (since 1.2.13): a checkpointed subgraph of a retried node keeps the "
                                       "attempt's numeric namespace segment, so its Command.PARENT leaks as ParentCommand")
def test_issue_9353_a_retried_subgraph_routes_to_its_parent():
    backends, registry = select(("langgraph",), REGISTRY)
    result = Runner(registry, backends, ReferenceBackend(), 30).run(load(SCENARIOS / "langgraph-9353.json"))
    assert result.decision.verdict == "passed", result.to_dict()


@pytest.mark.xfail(strict=True, reason=EVENTS)
def test_issue_4084_functional_tasks_return_their_values_under_astream_events():
    backends, registry = select(("langgraph",), REGISTRY)
    case = with_config(option_cases(registry)[0], **{"langgraph.authoring": "functional",
                                                     "langgraph.api": "astream_events"})
    result = Runner(registry, backends, ReferenceBackend(), 30).run(case)
    assert result.decision.verdict == "passed", result.to_dict()


@pytest.mark.xfail(strict=True, reason="LlamaIndex Workflows (fix proposed in run-llama/llama-agents#813): two steps "
                                       "resolving one async Resource at once raise 'Circular resource dependency detected'")
def test_concurrent_steps_resolve_one_async_resource():
    backends, registry = select(("llamaindex",), REGISTRY)
    result = Runner(registry, backends, ReferenceBackend(), 30).run(load(SCENARIOS / "llamaindex-813.json"))
    assert result.decision.verdict == "passed", result.to_dict()


@pytest.mark.requires("llamaindex")
def test_a_workflow_without_validation_still_recovers():
    """disable_validation skips graph validation only (LlamaIndex #23601, fixed in 2.26.1)."""
    backends, registry = select(("llamaindex",), REGISTRY)
    result = Runner(registry, backends, ReferenceBackend(), 30).run(load(SCENARIOS / "llamaindex-23601.json"))
    assert result.decision.verdict == "passed", result.to_dict()


@pytest.mark.requires("llamaindex")
def test_a_restored_run_that_fails_fails_the_call():
    """#813 fails a restored run before its requests are answered; the call must report that failure."""
    backends, registry = select(("llamaindex",), REGISTRY)
    result = Runner(registry, backends, ReferenceBackend(), 30).run(load(SCENARIOS / "llamaindex-813-restore.json"))
    error = result.natives["llamaindex"].error
    assert error is None or "no saved progress" not in error.message, result.to_dict()


@pytest.mark.requires("llamaindex")
def test_a_run_that_fails_before_it_is_restored_fails_the_call():
    """#23601 fails a run while its requests are pending; the restore must report that failure, not hide it."""
    backends, registry = select(("llamaindex",), REGISTRY)
    result = Runner(registry, backends, ReferenceBackend(), 30).run(load(SCENARIOS / "llamaindex-23601-restore.json"))
    error = result.natives["llamaindex"].error
    assert error is None or "no saved progress" not in error.message, result.to_dict()


def test_issue_8608_a_handled_failure_stays_handled_when_streaming_every_mode():
    """LangGraph #8608, fixed in 1.2.18 by #9408: a node's handled failure stays handled when streaming every mode."""
    backends, registry = select(("langgraph",), REGISTRY)
    result = Runner(registry, backends, ReferenceBackend(), 30).run(load(SCENARIOS / "langgraph-8608.json"))
    assert result.decision.verdict == "passed", result.to_dict()


def test_answered_interrupts_are_no_longer_pending():
    """LangGraph, fixed in 1.2.13 by #9103: get_state() no longer lists an interrupt answered by a completed task."""
    backends, registry = select(("langgraph",), REGISTRY)
    result = Runner(registry, backends, ReferenceBackend(), 30).run(load(SCENARIOS / "langgraph-9103.json"))
    assert result.decision.verdict == "passed", result.to_dict()


@pytest.mark.xfail(strict=True, reason="LangGraph #9345: an interrupt raised in an error handler is missing "
                                       "from get_state(), so a run resumed from the pending interrupts stays paused")
def test_an_error_handler_pause_is_pending():
    backends, registry = select(("langgraph",), REGISTRY)
    result = Runner(registry, backends, ReferenceBackend(), 30).run(load(SCENARIOS / "langgraph-9345.json"))
    assert result.decision.verdict == "passed", result.to_dict()


@pytest.mark.xfail(strict=True, reason="LangGraph #9346: a subgraph compiled with checkpointer=True and "
                                       "called again right after a breakpoint resumes its finished run instead of reading its input")
def test_a_per_thread_subgraph_reads_its_input_after_a_breakpoint():
    backends, registry = select(("langgraph",), REGISTRY)
    result = Runner(registry, backends, ReferenceBackend(), 30).run(load(SCENARIOS / "langgraph-9346.json"))
    assert result.decision.verdict == "passed", result.to_dict()


def langgraph_in_process():
    backends, registry = select(("langgraph",), REGISTRY)
    return Runner(registry, backends, ReferenceBackend(), 30, isolated=False)


@pytest.mark.parametrize("project", ["langgraph", "microsoft", "llamaindex", "adk", "crewai"])
def test_a_perturbed_schedule_waits_before_every_component_and_alike_on_replay(monkeypatch, project):
    from agentsmith.backends.native import Schedule
    runs = [("a", {"x": 1}), ("b", {"x": 1}), ("a", {"x": 1}), ("a", {"x": 2}), ("a", {"x": 1})]
    first, replay = Schedule("case"), Schedule("case")
    waits = [first(uid, state) for uid, state in runs]
    assert [replay(uid, state) for uid, state in runs] == waits and set(waits) <= set(Schedule.WAITS)
    assert any(Schedule(str(seed))("a", {}) for seed in range(20))
    # Runs at once of one component, a map's instances, wait as their states decide, whatever their order.
    instances, forward, backward = [{"i": i} for i in range(3)], Schedule("case"), Schedule("case")
    assert ({state["i"]: forward("a", state) for state in instances}
            == {state["i"]: backward("a", state) for state in reversed(instances)})
    waited = []
    call = Schedule.__call__
    monkeypatch.setattr(Schedule, "__call__", lambda self, uid, state: waited.append(uid) or call(self, uid, state))
    tree = node("parallel", {}, node("sequence", {}, add(), request()), node("assign", {"dst": "size", "value": 13}))
    uids = {item.uid for item in identity(tree).walk() if not item.children}
    def check():
        backends, registry = select((project,), REGISTRY)
        runner = Runner(registry, backends, ReferenceBackend(), 30, isolated=False)
        # CrewAI answers while the flow waits: a pause would lose the sibling (PAUSED_BRANCH).
        answered = {"crewai.feedback": "provider"} if project == "crewai" else {}
        result = runner.run(make_case(tree, replies={"r.0.1": (5,)},
                                      config={f"{project}.schedule": "perturbed", **answered}))
        assert result.decision.verdict == "passed", (project, result.to_dict())
        assert set(waited) >= uids, project
    forked(check)


STORAGE = {  # A framework's configuration that keeps persistent storage, and the writes to that storage.
    "langgraph": ({}, (("langgraph.checkpoint.memory", "InMemorySaver", "put"),
                       ("langgraph.checkpoint.memory", "InMemorySaver", "put_writes"),
                       ("langgraph.store.memory", "InMemoryStore", "put"))),
    "microsoft": ({"microsoft.checkpoint": "memory"}, (("agent_framework", "InMemoryCheckpointStorage", "save"),)),
    "adk": ({}, (("google.adk.sessions", "InMemorySessionService", "create_session"),
                 ("google.adk.sessions", "InMemorySessionService", "append_event"))),
    "crewai": ({"crewai.persist": True}, (("crewai.flow.persistence", "SQLiteFlowPersistence", "save_state"),
                                          ("crewai.flow.persistence", "SQLiteFlowPersistence", "save_pending_feedback"))),
}


@pytest.mark.parametrize("project", STORAGE)
def test_slow_storage_waits_before_every_write_to_persistent_storage(monkeypatch, project):
    """Each write to a framework's checkpoints, store or sessions first waits STORAGE_DELAY, and without slow
    storage nothing waits so long; a pausing program with a heap cell writes every storage."""
    import asyncio
    import importlib
    import inspect
    import time

    from agentsmith.backends.native import STORAGE_DELAY
    waits, writes = [], []
    sleep, asleep = time.sleep, asyncio.sleep

    async def waited(seconds, *args, **kwargs):
        waits.extend([seconds] if seconds == STORAGE_DELAY else [])
        return await asleep(seconds, *args, **kwargs)
    monkeypatch.setattr(asyncio, "sleep", waited)
    monkeypatch.setattr(time, "sleep", lambda seconds: waits.extend([seconds] if seconds == STORAGE_DELAY else [])
                        or sleep(seconds))
    config, targets = STORAGE[project]
    for module, cls_name, name in targets:
        cls = getattr(importlib.import_module(module), cls_name)
        write = getattr(cls, name)
        if inspect.iscoroutinefunction(write):
            async def counted(self, *args, write=write, **kwargs):
                writes.append(write.__qualname__)
                return await write(self, *args, **kwargs)
        else:
            def counted(self, *args, write=write, **kwargs):
                writes.append(write.__qualname__)
                return write(self, *args, **kwargs)
        monkeypatch.setattr(cls, name, counted)
    tree = node("sequence", {}, node("put", {"namespace": "shared", "key": "a", "src": "x"}), request())

    def check(storage):
        backends, registry = select((project,), REGISTRY)
        runner = Runner(registry, backends, ReferenceBackend(), 30, isolated=False)
        case = make_case(tree, replies={"r.1": (5,)}, config={**config, f"{project}.storage": storage})
        result = runner.run(case)
        assert result.decision.verdict == "passed", (project, result.to_dict())
        assert next(iter(result.natives.values())).config[f"{project}.storage"] == storage
        assert writes and len(waits) == (len(writes) if storage == "slow" else 0), (project, storage, writes)
    for storage in ("as-is", "slow"):
        forked(lambda: check(storage))


def test_langgraph_resume_protocols_match_the_reference(monkeypatch):
    """Interrupts answered all at once or one per resumption, taken from the result or from get_state(),
    where pauses meet in one step, in successive steps, in a child graph and in a loop."""
    from langgraph.pregel import Pregel

    from agentsmith.backends.langgraph import runtime
    resumed, reads = [], []
    class Recorded(runtime.Command):
        def __init__(self, **kwargs):
            resumed.append(kwargs["resume"])
            super().__init__(**kwargs)
    monkeypatch.setattr(runtime, "Command", Recorded)
    get_state = Pregel.get_state
    monkeypatch.setattr(Pregel, "get_state", lambda self, *args, **kwargs: reads.append(1) or get_state(self, *args, **kwargs))
    runner = langgraph_in_process()
    par = lambda left, right: node("parallel", {}, left, right)
    later = node("sequence", {}, node("assign", {"dst": "size", "value": 13}), request("result"))
    trees = ((par(request("y"), request("size")), 2), (node("repeat", {"count": 2}, par(request("y"), later)), 1),
             (node("subgraph", {}, par(request("y"), request("size"))), 2),
             (par(node("loop", {"count": 2, "predicate": "flag"}, request("x")), request("y")), 1))
    calls = ({"x": 3, "flag": True}, {"x": -4, "flag": False})
    for tree, together in trees:
        pausing = [item.uid for item in identity(tree).walk() if item.op == "request"]
        counts = {}
        for config in ({}, {"langgraph.answers": "one"}, {"langgraph.interrupts": "state"}):
            resumed.clear(), reads.clear()
            case = make_case(tree, calls=calls, replies=dict.fromkeys(pausing, (5, -6, 9)), config=config)
            result = runner.run(case)
            assert result.decision.verdict == "passed", (config, result.to_dict())
            assert {key: result.natives["langgraph"].config[key] for key in config} == config
            assert all(len(answers) == 1 for answers in resumed) or config != {"langgraph.answers": "one"}
            counts[tuple(config)] = (max(map(len, resumed)), len(reads))
        assert counts[()][0] == together  # Pauses pending at once are answered together by default.
        assert counts[("langgraph.interrupts",)][1] > counts[()][1]  # Read from the checkpointer.


def test_langgraph_child_graph_checkpointers_match_the_reference(monkeypatch):
    """Child graphs inheriting the checkpointer, keeping their own per thread, or keeping none: reentered
    by repeats, loops and retries, beside and around pauses and breakpoints, and forced back where invalid."""
    from langgraph.checkpoint.memory import InMemorySaver
    namespaces = set()
    put = InMemorySaver.put
    def recorded(self, config, *args, **kwargs):
        namespaces.add(config["configurable"].get("checkpoint_ns", ""))
        return put(self, config, *args, **kwargs)
    monkeypatch.setattr(InMemorySaver, "put", recorded)
    runner = langgraph_in_process()
    sub = lambda body: node("subgraph", {}, body)
    twice = lambda body: node("repeat", {"count": 2}, body)
    steps = node("sequence", {}, add(), add(5))
    # Each with the value it rules out: a child graph that pauses needs a checkpointer, and map
    # instances running one graph side by side cannot share a per-thread one.
    trees = ((twice(sub(node("sequence", {}, add(), request("y")))), "none"),
             (sub(twice(node("sequence", {}, add(), sub(request("y"))))), "none"),
             (node("loop", {"count": 3, "predicate": "flag"}, sub(steps)), None),
             (twice(recover(node("retry", {"attempts": 3}, sub(node("sequence", {}, add(), fail()))), add(5))), None),
             (node("sequence", {}, request("y"), twice(sub(steps))), None),
             (node("map", {"count": "x", "index": "i"}, sub(add(1, "i"))), "per-thread"))
    calls = ({"x": 3, "flag": True}, {"x": -4, "flag": False}, {"x": 3, "flag": True})
    for tree, invalid in trees:
        pausing = [item.uid for item in identity(tree).walk() if item.op == "request"]
        for persistence, breakpoints in product(("inherit", "per-thread", "none"), ("none", "after")):
            if (persistence, breakpoints) == ("per-thread", "after") and invalid != "per-thread":
                continue  # Reentered past a breakpoint, see test_a_per_thread_subgraph_reads_its_input_after_a_breakpoint.
            namespaces.clear()
            case = make_case(tree, calls=calls, replies=dict.fromkeys(pausing, (5, -6)),
                             config={"langgraph.checkpointer": True, "langgraph.subgraph_checkpointer": persistence,
                                     "langgraph.breakpoints": breakpoints})
            result = runner.run(case)
            assert result.decision.verdict == "passed", (persistence, result.to_dict())
            used = result.natives["langgraph"].config["langgraph.subgraph_checkpointer"]
            assert used == ("inherit" if persistence == invalid else persistence)
            nested = namespaces - {""}
            # Inherited checkpoints are kept per task, per-thread ones per node, and none are kept without one.
            assert {"inherit": nested and all(":" in ns for ns in nested), "none": not nested,
                    "per-thread": nested and not any(":" in ns for ns in nested)}[used], (used, namespaces)


def test_langgraph_resumes_by_checkpoint_id_match_the_reference(monkeypatch):
    """Answering interrupts on the thread's latest checkpoint named by its id: pauses in repeats, parallels,
    recoveries and subgraphs, beside breakpoints and failed calls resumed (which name no checkpoint: a named one
    would be replayed), live or over a restored graph, under every API and both authorings."""
    from dataclasses import replace

    from langgraph.pregel import Pregel

    from agentsmith.contracts import Type
    named = []
    stream, astream = Pregel.stream, Pregel.astream
    monkeypatch.setattr(Pregel, "stream", lambda self, payload, config=None, **kwargs: named.append(
        (config or {}).get("configurable", {}).get("checkpoint_id")) or stream(self, payload, config, **kwargs))
    monkeypatch.setattr(Pregel, "astream", lambda self, payload, config=None, **kwargs: named.append(
        (config or {}).get("configurable", {}).get("checkpoint_id")) or astream(self, payload, config, **kwargs))
    runner = langgraph_in_process()
    par = lambda left, right: node("parallel", {}, left, right)
    seq = lambda first, second: node("sequence", {}, first, second)
    trees = (node("repeat", {"count": 2}, seq(request("y"), add(1))), par(request("y"), seq(request("size"), add(1))),
             recover(seq(request("x"), fail()), add(5)), node("subgraph", {}, seq(request("y"), add(1))),
             seq(request("y"), seq(add(1), fail())))
    calls = ({"x": 3, "flag": True, "size": 0}, {"x": 2, "flag": False, "size": 1})
    for tree, api, resume, authoring in product(trees, ("invoke", "stream", "ainvoke", "astream", "astream_events"),
                                                ("live", "restore"), ("graph", "functional")):
        pausing = [item.uid for item in identity(tree).walk() if item.op == "request"]
        config = {"langgraph.checkpoint": "id", "langgraph.api": api, "langgraph.resume": resume,
                  "langgraph.authoring": authoring, "langgraph.breakpoints": "before"}
        case = make_case(tree, calls=calls, replies=dict.fromkeys(pausing, (2, -1, 3)), config=config,
                         schema={"x": Type.INT, "flag": Type.BOOL, "size": Type.INT})
        case = replace(case, inputs=replace(case.inputs, resumes=1))
        if api == "astream_events" and LangGraphBackend().effective(case)["langgraph.authoring"] == "functional":
            continue  # Pinned by the test of #4084.
        named.clear()
        result = runner.run(case)
        assert result.decision.verdict == "passed", (config, result.to_dict())
        assert result.natives["langgraph"].config["langgraph.checkpoint"] == "id"
        if api != "astream_events":
            assert any(named), config


def test_langgraph_map_collectors_in_delta_channels_and_overwrite_resets_match_the_reference(monkeypatch):
    """A map collecting in a DeltaChannel, whose checkpoints replay its writes, and clearing its collection with an
    Overwrite: in repeats, subgraphs, retries and recoveries, beside pauses resumed live or over a restored graph,
    with memory or SQLite checkpoints under every durability and API; each takes its native path."""
    from langgraph.types import Overwrite

    from agentsmith.backends.langgraph import lowering
    from agentsmith.contracts import Type
    delta, overwrites = [], []
    schema, cleared = lowering._schema, lowering.Compiler.cleared
    monkeypatch.setattr(lowering, "_schema", lambda *args: len(args) > 2 and delta.append(args[3]) or schema(*args))
    monkeypatch.setattr(lowering.Compiler, "cleared", lambda self: (value := cleared(self), overwrites.append(
        isinstance(value, Overwrite)))[0])
    runner = langgraph_in_process()
    par = lambda left, right: node("parallel", {}, left, right)
    seq = lambda first, second: node("sequence", {}, first, second)
    each = node("map", {"count": "x", "index": "i"}, node("add", {"field": "i", "delta": 1}))
    trees = (node("repeat", {"count": 2}, seq(each, add(1))),
             par(node("subgraph", {}, seq(each, add(1, "size"))), request("y")),
             seq(request("y"), node("retry", {"attempts": 2}, seq(each, node("map", {"count": "y", "index": "j"}, add(1))))),
             recover(seq(each, fail()), seq(each, add(5))),
             node("repeat", {"count": 2}, par(each, request("y"))))
    calls = ({"x": 3, "flag": True, "size": 0}, {"x": 2, "flag": False, "size": 1})
    configs = [{"langgraph.checkpointer": True, "langgraph.saver": saver, "langgraph.durability": durability,
                "langgraph.resume": resume} for saver in ("memory", "sqlite") for durability in ("async", "sync", "exit")
               for resume in ("live", "restore")]
    configs += [{"langgraph.api": api} for api in LangGraphBackend.options["langgraph.api"]]
    for tree, config, (collector, reset) in product(trees, configs, (("delta", "none"), ("delta", "overwrite"),
                                                                     ("reducer", "overwrite"))):
        pausing = [item.uid for item in identity(tree).walk() if item.op == "request"]
        config = {**config, "langgraph.collector": collector, "langgraph.reset": reset, "langgraph.authoring": "graph"}
        case = make_case(tree, calls=calls, replies=dict.fromkeys(pausing, (2, -1, 3)), config=config,
                         schema={"x": Type.INT, "flag": Type.BOOL, "size": Type.INT})
        delta.clear(), overwrites.clear()
        result = runner.run(case)
        assert result.decision.verdict == "passed", (config, result.to_dict())
        used = result.natives["langgraph"].config
        assert (used["langgraph.collector"], used["langgraph.reset"]) == (collector, reset)
        assert set(delta) == {collector == "delta"} and set(overwrites) == {reset == "overwrite"}


def test_langgraph_deferred_joins_timeouts_and_encrypted_checkpoints_match_the_reference(monkeypatch):
    """Joins and exits deferred until nothing else is pending, a step timeout and node timeouts that never
    fire, and encrypted checkpoints, on branches of uneven length, choices, maps, loops, recovered failures
    and pauses, under every API and both authorings; each takes its native path where it takes effect."""
    from langgraph.graph import StateGraph
    from langgraph.pregel import _retry
    from langgraph.pregel._runner import PregelRunner

    from agentsmith.backends.langgraph import runtime
    deferred, timeouts, timed, encrypted = [], [], [], []
    run_timed, encrypt = _retry._arun_with_timeout, runtime.Masked.encrypt
    monkeypatch.setattr(_retry, "_arun_with_timeout", lambda *args, **kwargs: timed.append(1) or run_timed(*args, **kwargs))
    monkeypatch.setattr(runtime.Masked, "encrypt", lambda self, data: encrypted.append(1) or encrypt(self, data))
    add_node = StateGraph.add_node
    monkeypatch.setattr(StateGraph, "add_node", lambda self, *args, defer=False, **kwargs: deferred.append(defer)
                        or add_node(self, *args, defer=defer, **kwargs))
    tick, atick = PregelRunner.tick, PregelRunner.atick
    monkeypatch.setattr(PregelRunner, "tick", lambda self, tasks, **kwargs: timeouts.append(kwargs.get("timeout"))
                        or tick(self, tasks, **kwargs))
    monkeypatch.setattr(PregelRunner, "atick", lambda self, tasks, **kwargs: timeouts.append(kwargs.get("timeout"))
                        or atick(self, tasks, **kwargs))
    runner = langgraph_in_process()
    par = lambda left, right: node("parallel", {}, left, right)
    size = node("assign", {"dst": "size", "value": 13})
    trees = (par(node("sequence", {}, add(), add(5)), size),
             par(node("choice", {"predicate": "flag"}, add(1), node("sequence", {}, add(5), add(1))),
                 node("sequence", {}, size, node("add", {"field": "size", "delta": 1}))),
             par(node("map", {"count": "x", "index": "i"}, node("add", {"field": "i", "delta": 1})), size),
             node("repeat", {"count": 2}, par(request("y"), node("sequence", {}, size, request("result")))),
             par(node("loop", {"count": 3, "predicate": "flag"}, add(1)), node("subgraph", {}, node("sequence", {}, size, add(1, "size")))),
             recover(par(node("sequence", {}, request("y"), fail()), size),
                     node("sequence", {}, node("assign", {"dst": "y", "value": 13}),
                          node("sequence", {}, add(5), node("assign", {"dst": "size", "value": 0})))))
    calls = ({"x": 3, "flag": True}, {"x": -4, "flag": False})
    for tree in trees:
        pausing = [item.uid for item in identity(tree).walk() if item.op == "request"]
        options = ({"langgraph.defer": True}, {"langgraph.step_timeout": 3600}, {"langgraph.timeout": "run"},
                   {"langgraph.timeout": "idle"}, {"langgraph.serde": "encrypted", "langgraph.checkpointer": True})
        for option, api, authoring in product(options, LangGraphBackend.options["langgraph.api"], ("graph", "functional")):
            deferred.clear(), timeouts.clear(), timed.clear(), encrypted.clear()
            config = {**option, "langgraph.api": api, "langgraph.authoring": authoring}
            case = make_case(tree, calls=calls, replies=dict.fromkeys(pausing, (5, -6)), config=config)
            if api == "astream_events" and LangGraphBackend().effective(case)["langgraph.authoring"] == "functional":
                continue  # Pinned by the test of #4084.
            result = runner.run(case)
            assert result.decision.verdict == "passed", (config, result.to_dict())
            used = result.natives["langgraph"].config
            graph = used["langgraph.authoring"] == "graph"
            if "langgraph.defer" in option:
                assert used["langgraph.defer"] is (True if graph else None) and any(deferred) is graph
            elif "langgraph.step_timeout" in option:
                assert used["langgraph.step_timeout"] == 3600 and timeouts and set(timeouts) == {3600}
            elif "langgraph.timeout" in option:  # Timed nodes need an async API.
                asynchronous = api in {"ainvoke", "astream", "astream_events"}
                assert used["langgraph.timeout"] == (option["langgraph.timeout"] if asynchronous else None)
                assert bool(timed) is asynchronous
            else:
                assert used["langgraph.serde"] == "encrypted" and encrypted


@pytest.mark.requires("microsoft")
def test_observations_record_the_options_a_case_actually_ran_with():
    backends, registry = select(("langgraph", "microsoft"), REGISTRY)
    runner = Runner(registry, backends, ReferenceBackend(), 30)
    paused = make_case(request(), replies={"r": (5,)}, config={"langgraph.checkpointer": False})
    assert runner.run(paused).natives["langgraph"].config["langgraph.checkpointer"] is True  # Pauses need one.
    recovered = make_case(recover(fail(), add()), config={"microsoft.authoring": "graph", "microsoft.resume": "restore"})
    config = runner.run(recovered).natives["microsoft-agent-framework"].config
    assert config["microsoft.authoring"] == "functional" and config["microsoft.resume"] is None  # Nothing pauses.


@pytest.mark.requires("microsoft")
def test_options_without_effect_on_a_program_are_recorded_as_none():
    backends, registry = select(("langgraph", "microsoft"), REGISTRY)
    runner = Runner(registry, backends, ReferenceBackend(), 30)
    config = {"langgraph.stream_modes": "all", "langgraph.durability": "sync", "langgraph.routing": "command",
              "langgraph.answers": "one", "langgraph.interrupts": "state", "langgraph.defer": True,
              "langgraph.subgraph_checkpointer": "none", "langgraph.step_timeout": 3600,
              "langgraph.storage": "slow", "microsoft.routing": "targeted", "microsoft.resume": "restore",
              "microsoft.storage": "slow"}
    plain = runner.run(make_case(add(), config=config))
    assert {key: plain.natives["langgraph"].config[key] for key in config if key.startswith("langgraph")} == {
        "langgraph.stream_modes": None, "langgraph.durability": None, "langgraph.routing": None,
        "langgraph.answers": None, "langgraph.interrupts": None, "langgraph.defer": None,
        "langgraph.subgraph_checkpointer": None, "langgraph.step_timeout": 3600,  # Every step has a timeout.
        "langgraph.storage": None}  # Nothing is saved.
    assert plain.natives["microsoft-agent-framework"].config["microsoft.resume"] is None
    assert plain.natives["microsoft-agent-framework"].config["microsoft.storage"] is None
    routed = runner.run(make_case(node("choice", {"predicate": "flag"}, add(1), add(5)), config=config))
    assert routed.natives["langgraph"].config["langgraph.routing"] == "command"
    assert routed.natives["langgraph"].config["langgraph.defer"] is True  # The choice's join.
    assert routed.natives["microsoft-agent-framework"].config["microsoft.routing"] == "targeted"


@pytest.mark.requires("microsoft")
def test_microsoft_step_identity_and_storage_take_effect_where_the_program_needs_them():
    from agentsmith.backends.microsoft import MicrosoftBackend
    backend = MicrosoftBackend()
    config = {"microsoft.identity": "automatic", "microsoft.resume": "restore-two-step"}
    effective = lambda tree, **more: backend.effective(make_case(tree, replies={"r": (5,)} if tree.op == "request" else {},
                                                                 config={**config, **more}))
    assert effective(add(), **{"microsoft.authoring": "functional"})["microsoft.identity"] is None  # No step replays.
    assert effective(request())["microsoft.identity"] is None  # Graph authoring has no steps.
    paused = effective(request(), **{"microsoft.authoring": "functional"})
    assert paused["microsoft.identity"] == "automatic"
    assert paused["microsoft.checkpoint"] == "memory"  # A restore needs a checkpoint.
    assert effective(request(), **{"microsoft.checkpoint": "file"})["microsoft.checkpoint"] == "file"
    assert effective(add(), **{"microsoft.checkpoint": "builder"})["microsoft.checkpoint"] == "builder"


MICROSOFT_PATHS = [{"microsoft.resume": resume} for resume in ("live", "restore", "restore-in-place", "restore-two-step")] + [
    {"microsoft.checkpoint": "file"}, {"microsoft.checkpoint": "builder"}, {"microsoft.identity": "automatic"},
    {"microsoft.checkpoint": "file", "microsoft.resume": "restore-two-step", "microsoft.identity": "automatic"},
    {"microsoft.requests": "intercept"}, {"microsoft.requests": "intercept", "microsoft.resume": "restore-two-step"}]


def microsoft_pausing(config):
    """Pauses in sequences, loops, nested workflows and recoveries, beside a quiet branch and before a private cell,
    over several calls, as cases under `config`."""
    from agentsmith.contracts import Type
    trees = (node("sequence", {}, node("sequence", {}, request(), node("store", {"src": "x", "dst": "result"})),
                  node("sequence", {}, request("size"), add(1, "y"))),
             node("repeat", {"count": 2}, node("sequence", {}, request(), add())),
             node("subgraph", {}, node("sequence", {}, add(), node("subgraph", {}, node("parallel", {}, request(),
                                                                                       add(1, "x2"))))),
             recover(node("sequence", {}, request(), fail()), node("sequence", {}, node("assign", {"dst": "y", "value": 13}),
                                                                   add(5))))
    for tree in trees:
        pausing = [item.uid for item in identity(tree).walk() if item.op == "request"]
        yield tree, make_case(tree, calls=({"x": 2, "x2": 0, "flag": True}, {"x": -3, "x2": 1, "flag": False}),
                              schema={"x": Type.INT, "x2": Type.INT, "flag": Type.BOOL},
                              replies=dict.fromkeys(pausing, (4, -9, 12)), config=config)


@pytest.mark.parametrize("authoring", ["graph", "functional"])
@pytest.mark.parametrize("config", MICROSOFT_PATHS, ids=lambda config: "+".join(map(str, config.values())))
@pytest.mark.requires("microsoft")
def test_microsoft_resumptions_identities_and_storages_run_natively_and_match_the_reference(monkeypatch, authoring, config):
    """Pauses in sequences, loops, nested workflows and recoveries, beside a quiet branch and before a
    private cell, over several calls: each path is the one asked for, and agrees with the reference."""
    from agent_framework import FileCheckpointStorage, InMemoryCheckpointStorage, RunContext, Workflow
    from agent_framework._workflows._functional import FunctionalWorkflow

    # Runs the adapter starts (not nested workflows), storages saved to, and the step and request identities used.
    runs, saved, identities = [], set(), set()

    def spied(original):
        def run(self, *args, **kwargs):
            if sys._getframe(1).f_code.co_filename.endswith("runtime.py"):
                runs.append((self, kwargs.get("checkpoint_id") is not None, kwargs.get("responses") is not None,
                             kwargs.get("checkpoint_storage")))
            return original(self, *args, **kwargs)
        return run
    for kind in (Workflow, FunctionalWorkflow):
        monkeypatch.setattr(kind, "run", spied(kind.run))
    for storage in (FileCheckpointStorage, InMemoryCheckpointStorage):
        monkeypatch.setattr(storage, "save", lambda self, checkpoint, original=storage.save: saved.add(type(self))
                            or original(self, checkpoint))
    monkeypatch.setattr(RunContext, "request_info", lambda self, *args, original=RunContext.request_info, **kwargs:
                        identities.add(("request", kwargs.get("request_id") is None)) or original(self, *args, **kwargs))
    for derived in (True, False):
        name = f"_get_{'automatic' if derived else 'explicit'}_step_cache_key"
        monkeypatch.setattr(RunContext, name, lambda self, *args, original=getattr(RunContext, name), derived=derived:
                            identities.add(("step", derived)) or original(self, *args))
    backends, registry = select(("microsoft",), REGISTRY)
    runner = Runner(registry, backends, ReferenceBackend(), 30, isolated=False)
    for tree, case in microsoft_pausing({"microsoft.authoring": authoring, **config}):
        runs.clear(), saved.clear(), identities.clear()
        result = runner.run(case)
        assert result.decision.verdict == "passed", (config, result.to_dict())
        used = result.natives["microsoft-agent-framework"].config
        resume, kind = used["microsoft.resume"], used["microsoft.checkpoint"]
        restores = [index for index, (_, restored, _, _) in enumerate(runs) if restored]
        assert bool(restores) == (resume != "live")
        for index in restores:
            paused, (workflow, _, answered, _) = runs[index - 1][0], runs[index]
            assert (workflow is paused) == (resume == "restore-in-place")
            assert answered == (resume != "restore-two-step")
            if resume == "restore-two-step":  # The re-emitted requests are answered by the restored workflow.
                assert runs[index + 1][0] is workflow and runs[index + 1][1:3] == (False, True)
        nested = any(item.op == "request" for sub in tree.walk() if sub.op == "subgraph" for item in sub.walk())
        intercepted = used["microsoft.authoring"] == "graph" and nested  # Parents intercept sub-workflow requests.
        assert used["microsoft.requests"] == (config.get("microsoft.requests", "propagate") if intercepted else None)
        assert all((storage is None) == (kind in ("none", "builder")) for *_, storage in runs)
        assert saved == (set() if kind == "none" else {FileCheckpointStorage if kind == "file" else InMemoryCheckpointStorage})
        if used["microsoft.authoring"] == "functional":
            derived = used["microsoft.identity"] == "automatic"
            assert identities == {("request", derived), ("step", derived)}


@pytest.mark.parametrize("config", [{"microsoft.resume": resume, "microsoft.stream": stream}
                                    for resume in ("live", "restore", "restore-in-place") for stream in (False, True)]
                         + [{"microsoft.resume": "restore-two-step", "microsoft.identity": "automatic"}]
                         + [{"microsoft.requests": "intercept"}, {"microsoft.checkpoint": "builder", "microsoft.resume":
                                                                  "restore"}, {"microsoft.outputs": "designated"}],
                         ids=lambda config: "+".join(map(str, config.values())))
@pytest.mark.parametrize("authoring", ["graph", "functional"])
@pytest.mark.requires("microsoft")
def test_microsoft_workflows_run_as_agents_match_the_reference(monkeypatch, config, authoring):
    """A workflow run as an agent (`as_agent`): every call and every answer goes through the agent's run."""
    from agent_framework import FunctionalWorkflowAgent, WorkflowAgent
    runs = []
    for kind in (WorkflowAgent, FunctionalWorkflowAgent):
        monkeypatch.setattr(kind, "run", lambda self, *args, original=kind.run, **kwargs: runs.append(type(self))
                            or original(self, *args, **kwargs))
    backends, registry = select(("microsoft",), REGISTRY)
    runner = Runner(registry, backends, ReferenceBackend(), 30, isolated=False)
    for tree, case in microsoft_pausing({"microsoft.authoring": authoring, "microsoft.surface": "agent", **config}):
        runs.clear()
        result = runner.run(case)
        assert result.decision.verdict == "passed", (config, result.to_dict())
        used = result.natives["microsoft-agent-framework"].config
        graph = used["microsoft.authoring"] == "graph"  # WorkflowAgent does not re-emit a restored graph's requests.
        assert used["microsoft.surface"] == (None if graph and used["microsoft.resume"] == "restore-two-step" else "agent")
        assert set(runs) == (set() if used["microsoft.surface"] is None else {WorkflowAgent if graph else
                                                                               FunctionalWorkflowAgent})


@pytest.mark.requires("microsoft")
def test_microsoft_agents_take_effect_only_where_they_can_continue_a_run():
    from agentsmith.backends.microsoft import MicrosoftBackend
    backend = MicrosoftBackend()
    surface = lambda tree, **config: backend.effective(make_case(tree, config={"microsoft.surface": "agent", **config}))[
        "microsoft.surface"]
    assert surface(add()) == surface(request(), **{"microsoft.resume": "restore"}) == "agent"
    assert surface(request(), **{"microsoft.resume": "restore-two-step"}) is None  # Nothing re-emitted to answer.
    assert surface(request(), **{"microsoft.resume": "restore-two-step", "microsoft.authoring": "functional"}) == "agent"


@pytest.mark.requires("llamaindex")
def test_llamaindex_joins_and_contexts_match_the_reference():
    """Fan-outs joined from a returned list, received whole or by `Collect(Take(n))`, or by
    `collect_events` in a buffer per activation (maps of parallels run concurrent activations), and
    calls in fresh or one shared context, under every resumption: each agrees with the reference,
    also where a failed branch leaves its collection partial."""
    from itertools import product

    from test_contracts import request

    from agentsmith.contracts import Type
    backends, registry = select(("llamaindex",), REGISTRY)
    runner = Runner(registry, backends, ReferenceBackend(), 30)
    schema = {"x": Type.INT, "y": Type.INT, "flag": Type.BOOL, "s": Type.STR}
    calls = ({"x": 2, "y": 0, "flag": False, "s": ""}, {"x": 3, "y": 1, "flag": True, "s": "a"},
             {"x": 1, "y": 2, "flag": False, "s": "b"})
    par = lambda left, right: node("parallel", {}, left, right)
    mapped = lambda body, index="i": node("map", {"count": "x", "index": index}, body)
    render = lambda src: node("render", {"src": src, "dst": "s"})
    handler = node("sequence", {}, add(5), node("assign", {"dst": "y", "value": 0}))
    slow = node("sequence", {}, add(1, "y"), add(1, "y"))  # Its branch's sibling arrives first.
    trees = (mapped(par(slow, render("i"))), mapped(mapped(par(slow, render("j")), "j")),
             node("repeat", {"count": 3}, par(add(1), node("assign", {"dst": "y", "value": 13}))),
             par(mapped(add(5, "y")), render("x")), recover(par(fail(), node("assign", {"dst": "y", "value": 13})), handler),
             node("sequence", {}, mapped(par(add(1, "y"), render("i"))), request("y")),
             recover(node("sequence", {}, request("y"), par(fail(), render("y"))),
                     node("sequence", {}, add(5), node("sequence", {}, node("assign", {"dst": "y", "value": 0}), render("x")))),
             recover(node("sequence", {}, request("y"), mapped(fail())), handler))
    for tree in trees:
        pausing = [item.uid for item in identity(tree).walk() if item.op == "request"]
        # A recovery whose body may pause and holds a fan-out gathers by collect_events whatever is asked.
        gathering = any(item.op == "recover" and any(inner.op == "request" for inner in item.children[0].walk())
                        and any(inner.op in ("parallel", "map") for inner in item.children[0].walk())
                        for item in tree.walk())
        # A slot join pairs a parallel's branches in arrival order: no parallel under a map joins so.
        unpaired = any(item.op == "map" and any(inner.op == "parallel" for inner in item.walk()) for item in tree.walk())
        for join, context, resume in product(("list", "collect", "take", "slots"), ("fresh", "shared"),
                                             ("live", "restore", "journal")):
            if resume != "live" and not pausing:
                continue
            case = make_case(tree, calls=calls, schema=schema, replies=dict.fromkeys(pausing, (4, -9, 12)),
                             config={"llamaindex.join": join, "llamaindex.context": context, "llamaindex.resume": resume})
            result = runner.run(case)
            assert result.decision.verdict == "passed", (join, context, resume, result.to_dict())
            used = result.natives["llamaindex"].config
            assert (used["llamaindex.join"], used["llamaindex.context"]) == (
                "collect" if gathering else "list" if join == "slots" and unpaired else join, context)


@pytest.mark.requires("llamaindex")
def test_llamaindex_resources_validation_and_retry_waits_match_the_reference():
    """The heap from an async resource factory (resolved in parallels, maps and nested workflows once
    a first step has resolved it), workflows that skip validation or only its graph checks, retries
    that wait a negligible delay, contexts saved by the pickle serializer, and a heap in the Context
    store the calls share, alone and together, under every join and resumption: each agrees with the
    reference."""
    from itertools import product

    from test_contracts import request

    from agentsmith.contracts import Type
    backends, registry = select(("llamaindex",), REGISTRY)
    runner = Runner(registry, backends, ReferenceBackend(), 30)
    schema = {"x": Type.INT, "y": Type.INT, "flag": Type.BOOL, "s": Type.STR}
    calls = ({"x": 2, "y": 0, "flag": False, "s": ""}, {"x": 3, "y": 1, "flag": True, "s": "a"})
    seq = lambda first, second: node("sequence", {}, first, second)
    par = lambda left, right: node("parallel", {}, left, right)
    put = lambda key, src="x": node("put", {"namespace": "shared", "key": key, "src": src})
    get = lambda key, dst="y": node("get", {"namespace": "shared", "key": key, "default": 0, "dst": dst})
    flaky = node("flaky", {"field": "y"})
    retry = lambda body: node("retry", {"attempts": 3}, body)
    trees = (seq(put("a"), par(get("a"), put("b"))), seq(get("a"), node("map", {"count": "x", "index": "i"}, get("a"))),
             seq(put("a"), retry(seq(get("a"), flaky))), seq(retry(flaky), par(add(1), node("render", {"src": "y", "dst": "s"}))),
             node("map", {"count": "x", "index": "i"}, retry(fail())),
             seq(recover(retry(fail()), add(5)), seq(request("y"), get("a"))))
    configs = ({"llamaindex.resource": "async"}, {"llamaindex.validation": False}, {"llamaindex.retry": "fixed"},
               {"llamaindex.retry": "backoff"}, {"llamaindex.retry": "backoff", "llamaindex.resume": "journal"},
               {"llamaindex.resource": "async", "llamaindex.validation": False, "llamaindex.retry": "fixed"},
               {"llamaindex.resource": "async", "llamaindex.retry": "fixed", "llamaindex.resume": "restore"},
               {"llamaindex.validation": "graph", "llamaindex.resume": "restore", "llamaindex.serializer": "pickle"},
               *({"llamaindex.heap": heap, "llamaindex.context": "shared", "llamaindex.resume": resume,
                  "llamaindex.serializer": serializer} for heap in ("context", "typed", "typed-path")
                 for resume, serializer in (("live", "json"), ("restore", "pickle"), ("journal", "json"))),
               *({"llamaindex.events": "typed", "llamaindex.context": "shared", "llamaindex.resume": resume}
                 for resume in ("live", "restore", "journal")),
               {"llamaindex.events": "typed", "llamaindex.subgraph": "nested", "llamaindex.resume": "restore",
                "llamaindex.serializer": "pickle"})
    for tree, config, join in product(trees, configs, ("list", "collect", "take", "slots")):
        nodes = list(identity(tree).walk())
        if "recover" in {item.op for item in nodes} and config.get("llamaindex.validation") is False:
            continue  # Disables the recovery's handler: test_a_workflow_without_validation_still_recovers.
        replies = {item.uid: (4, -9) if item.op == "request" else (True, True, False)
                   for item in nodes if item.op in {"request", "flaky"}}
        case = make_case(tree, calls=calls, schema=schema, replies=replies, config={**config, "llamaindex.join": join})
        result = runner.run(case)
        assert result.decision.verdict == "passed", (config, join, result.to_dict())
        used = result.natives["llamaindex"].config
        assert all(used[key] in (value, None) for key, value in config.items()), used


@pytest.mark.requires("llamaindex")
def test_llamaindex_options_take_their_native_paths(monkeypatch):
    """Each value runs its own native path: the heap's factory is a coroutine, workflows skip
    validation, a retry is scheduled after a delay, and `Take` releases a join on its last arrival;
    and options without effect on a program are recorded as None."""
    from collections import defaultdict

    from workflows import Workflow
    from workflows.resource import _Resource
    from workflows.runtime.control_loop import reduce
    from workflows.runtime.control_loop import runner as loop

    from agentsmith.contracts import Type
    seen = defaultdict(list)
    resolve, validate = _Resource.resolve, Workflow._validate
    delay, release = loop._decide_retry_delay, reduce._release_on_item
    async def resolving(self, manager):
        seen["async"].append(self._is_async)
        return await resolve(self, manager)
    def validating(self, **kwargs):
        seen["validated"].append(not self._disable_validation)
        return validate(self, **kwargs)
    def delaying(*args, **kwargs):
        wait = delay(*args, **kwargs)
        seen["delays"].append(wait)
        return wait
    def releasing(*args):
        events = release(*args)
        seen["taken"].append(events is not None)
        return events
    monkeypatch.setattr(_Resource, "resolve", resolving)
    monkeypatch.setattr(Workflow, "_validate", validating)
    monkeypatch.setattr(loop, "_decide_retry_delay", delaying)
    monkeypatch.setattr(reduce, "_release_on_item", releasing)
    backends, registry = select(("llamaindex",), REGISTRY)
    runner = Runner(registry, backends, ReferenceBackend(), 30, isolated=False)
    tree = node("sequence", {}, node("put", {"namespace": "shared", "key": "a", "src": "x"}),
                node("sequence", {}, node("retry", {"attempts": 3}, node("flaky", {"field": "x"})),
                     node("parallel", {}, node("get", {"namespace": "shared", "key": "a", "default": 0, "dst": "y"}),
                          node("render", {"src": "x", "dst": "s"}))))
    options = {"llamaindex.resource": "async", "llamaindex.validation": False, "llamaindex.retry": "fixed",
               "llamaindex.join": "take"}
    for config in ({}, options):
        seen.clear()
        case = make_case(tree, schema={"x": Type.INT, "y": Type.INT, "flag": Type.BOOL, "s": Type.STR},
                         inputs={"x": 7, "y": 0, "flag": True, "s": ""}, replies={"r.1.0.0": (True, False)}, config=config)
        assert runner.run(case).decision.verdict == "passed"
        chosen = config == options
        assert seen["async"] and set(seen["async"]) == {chosen}
        assert seen["validated"] and set(seen["validated"]) == {not chosen}
        assert len(seen["delays"]) == 1 and (seen["delays"][0] > 0) == chosen  # One failure, then a retry.
        assert any(seen["taken"]) == chosen
    seen.clear()
    case = make_case(tree, schema={"x": Type.INT, "y": Type.INT, "flag": Type.BOOL, "s": Type.STR},
                     inputs={"x": 7, "y": 0, "flag": True, "s": ""}, replies={"r.1.0.0": (True, False)},
                     config={"llamaindex.retry": "backoff"})
    assert runner.run(case).decision.verdict == "passed"
    assert len(seen["delays"]) == 1 and 0 < seen["delays"][0] <= 0.004  # A negligible jittered backoff.
    plain = runner.run(make_case(add(), config=options)).natives["llamaindex"].config
    assert {key: plain[key] for key in options} == {**dict.fromkeys(options), "llamaindex.validation": False}


@pytest.mark.requires("llamaindex")
def test_llamaindex_graph_checks_and_serializer_take_their_native_paths(monkeypatch):
    """Skipping the graph checks still validates and wires recovery handlers, and a restored context
    is saved and rebuilt by the workflow's pickle serializer."""
    from typing import get_args

    from workflows import Context, Workflow
    from workflows.context import PickleSerializer
    from workflows.decorators import WorkflowGraphCheck
    seen = {"skipped": [], "serializers": []}
    validate, rebuild = Workflow._validate, Context.from_dict.__func__
    def validating(self, **kwargs):
        seen["skipped"].append(self._skip_graph_checks)
        return validate(self, **kwargs)
    def rebuilding(cls, workflow, data, serializer=None):
        seen["serializers"].append(type(workflow.serializer))
        return rebuild(cls, workflow, data, serializer)
    monkeypatch.setattr(Workflow, "_validate", validating)
    monkeypatch.setattr(Context, "from_dict", classmethod(rebuilding))
    backends, registry = select(("llamaindex",), REGISTRY)
    runner = Runner(registry, backends, ReferenceBackend(), 30, isolated=False)
    tree = node("sequence", {}, recover(fail(), add(5)), request())
    case = make_case(tree, replies={"r.1": (4,)}, config={"llamaindex.validation": "graph", "llamaindex.resume": "restore",
                                                         "llamaindex.serializer": "pickle"})
    result = runner.run(case)
    assert result.decision.verdict == "passed", result.to_dict()  # The failure was recovered.
    assert seen["skipped"] and all(skipped == set(get_args(WorkflowGraphCheck)) for skipped in seen["skipped"])
    assert seen["serializers"] == [PickleSerializer]
    assert runner.run(make_case(add(), config={"llamaindex.serializer": "pickle"})).natives["llamaindex"].config[
        "llamaindex.serializer"] is None  # Nothing is restored.


@pytest.mark.requires("llamaindex")
def test_llamaindex_a_run_refused_at_start_reports_its_own_error_in_a_shared_context(monkeypatch):
    from workflows import Workflow
    from workflows.errors import WorkflowValidationError

    def refused(self, *args, **kwargs):
        raise WorkflowValidationError("refused")
    monkeypatch.setattr(Workflow, "run", refused)
    backends, registry = select(("llamaindex",), REGISTRY)
    case = make_case(add(), calls=({"x": 1, "flag": True}, {"x": 2, "flag": False}), config={"llamaindex.context": "shared"})
    error = Runner(registry, backends, ReferenceBackend(), 30, isolated=False).run(case).natives["llamaindex"].error
    assert error.exception.endswith("WorkflowValidationError") and error.message == "refused"


@pytest.mark.parametrize("subgraph", ["inline", "nested"])
@pytest.mark.requires("llamaindex")
def test_llamaindex_typed_events_start_and_stop_every_run(monkeypatch, subgraph):
    from workflows import Workflow

    from agentsmith.backends.llamaindex.lowering import Begin, End
    starts, stops, run = [], [], Workflow.run

    def recorded(self, *args, start_event=None, **kwargs):
        starts.append(type(start_event).__name__ if start_event is not None else None)
        return run(self, *args, start_event=start_event, **kwargs)
    monkeypatch.setattr(Workflow, "run", recorded)
    monkeypatch.setattr(End, "__init__", lambda self, **data: stops.append(1) or super(End, self).__init__(**data))
    backends, registry = select(("llamaindex",), REGISTRY)
    case = make_case(node("subgraph", {}, node("sequence", {}, add(1), add(5))), calls=({"x": 1, "flag": True},),
                     config={"llamaindex.events": "typed", "llamaindex.subgraph": subgraph})
    result = Runner(registry, backends, ReferenceBackend(), 30, isolated=False).run(case)
    assert result.decision.verdict == "passed", result.to_dict()
    runs = 2 if subgraph == "nested" else 1  # A nested subgraph is a run of its own.
    assert starts == [Begin.__name__] * runs and len(stops) == runs


def dict_state_heap(calls, config):
    from agentsmith.contracts import Type
    backends, registry = select(("llamaindex",), REGISTRY)
    runner = Runner(registry, backends, ReferenceBackend(), 30)
    heap = node("sequence", {}, node("get", {"namespace": "shared", "key": "a", "default": 0, "dst": "y"}),
                node("sequence", {}, node("put", {"namespace": "shared", "key": "a", "src": "x"}),
                     node("store", {"src": "x", "dst": "y"})))
    case = make_case(heap, schema={"x": Type.INT, "y": Type.INT, "flag": Type.BOOL}, calls=calls,
                     config={"llamaindex.heap": "typed-dict", **config})
    return runner.run(case)


@pytest.mark.requires("llamaindex")
def test_llamaindex_heap_in_a_dict_state_subclass_within_one_run():
    result = dict_state_heap(({"x": 2, "y": 0, "flag": True},), {})
    assert result.decision.verdict == "passed", result.to_dict()
    assert result.natives["llamaindex"].config["llamaindex.heap"] == "typed-dict"


@pytest.mark.xfail(strict=True, reason="LlamaIndex #23972: a typed state subclassing DictState comes back as a "
                                       "plain DictState, without its declared fields, when a later run reuses the context")
def test_llamaindex_heap_in_a_dict_state_subclass_across_a_shared_context():
    result = dict_state_heap(({"x": 2, "y": 0, "flag": True}, {"x": 5, "y": 0, "flag": False}),
                             {"llamaindex.context": "shared"})
    assert result.decision.verdict == "passed", result.to_dict()


@pytest.mark.parametrize("kind", ("context", "typed", "typed-path"))
@pytest.mark.requires("llamaindex")
def test_llamaindex_heap_lives_in_the_resource_or_the_context_store(monkeypatch, kind):
    """Under "context", "typed" and "typed-path", heap cells are written to the run's Context store, as keys of their
    own, by editing its typed state or by store paths into it, and never to the resource, wherever every call shares one context and every heap
    access runs in the root workflow; elsewhere the option has no effect, and the resource holds the heap."""
    from llama_index.core.storage.kvstore import SimpleKVStore
    from workflows.context.state_store import StateStoreFacade

    from agentsmith.contracts import Type
    seen = {"resource": 0, "context": 0, "typed": 0, "typed-path": 0}
    aput, store, edit = SimpleKVStore.aput, StateStoreFacade.set, StateStoreFacade.edit_state
    async def putting(self, *args, **kwargs):
        seen["resource"] += 1
        return await aput(self, *args, **kwargs)
    async def setting(self, path, value):
        seen["context"] += path.startswith("[")  # A cell's address, not a recovery's record.
        seen["typed-path"] += path.startswith("cells.[")
        return await store(self, path, value)
    monkeypatch.setattr(SimpleKVStore, "aput", putting)
    def editing(self):
        seen["typed"] += 1
        return edit(self)
    monkeypatch.setattr(StateStoreFacade, "set", setting)
    monkeypatch.setattr(StateStoreFacade, "edit_state", editing)
    backends, registry = select(("llamaindex",), REGISTRY)
    runner = Runner(registry, backends, ReferenceBackend(), 30, isolated=False)
    schema = {"x": Type.INT, "y": Type.INT, "flag": Type.BOOL}
    calls = ({"x": 2, "y": 0, "flag": True}, {"x": 5, "y": 0, "flag": False})
    heap = node("sequence", {}, node("get", {"namespace": "shared", "key": "a", "default": 0, "dst": "y"}),
                node("sequence", {}, node("put", {"namespace": "shared", "key": "a", "src": "x"}),
                     node("store", {"src": "x", "dst": "y"})))
    context = {"llamaindex.heap": kind}
    shared = {**context, "llamaindex.context": "shared"}
    failing = node("sequence", {}, heap, fail())
    handler = node("sequence", {}, node("assign", {"dst": "y", "value": 13}), add(5))
    for tree, calls, config, path in (
            (heap, calls, {"llamaindex.context": "shared"}, "resource"), (heap, calls, shared, "context"),
            (heap, calls[:1], context, "context"),
            (heap, calls, context, "resource"),  # Each call's context would hold a heap of its own.
            # A nested workflow runs in a context of its own: a subgraph's, a recovery's body, a retried body.
            (node("subgraph", {}, heap), calls, {**shared, "llamaindex.subgraph": "nested"}, "resource"),
            (node("subgraph", {}, heap), calls, shared, "context"),
            (recover(failing, handler), calls, shared, "resource"),
            (recover(failing, handler), calls, {**shared, "llamaindex.recovery": "inline"}, "context"),
            (node("retry", {"attempts": 2}, failing), calls, shared, "resource")):
        seen.update(resource=0, context=0, typed=0, **{"typed-path": 0})
        result = runner.run(make_case(tree, schema=schema, calls=calls, config=config))
        assert result.decision.verdict == "passed", (config, result.to_dict())
        used = result.natives["llamaindex"].config
        assert (used["llamaindex.heap"], used["llamaindex.resource"]) == (
            (kind, None) if path == "context" else (None if "llamaindex.heap" in config else "resource", "sync")), used
        held = kind if path == "context" else "resource"
        assert seen[held] and not any(count for name, count in seen.items() if name != held), (config, seen)
    serialized = lambda calls, **config: runner.run(make_case(heap, schema=schema, calls=calls, config=config)).natives[
        "llamaindex"].config["llamaindex.serializer"]
    # A later call in a shared context reads the heap back through the serializer.
    assert serialized(calls, **shared, **{"llamaindex.serializer": "pickle"}) == "pickle"
    assert serialized(calls, **{"llamaindex.context": "shared", "llamaindex.serializer": "pickle"}) is None
    assert serialized(calls[:1], **context, **{"llamaindex.serializer": "pickle"}) is None


@pytest.mark.requires("llamaindex")
def test_llamaindex_collects_each_fan_out_activation_in_a_buffer_of_its_own(monkeypatch):
    """Steps that never await run one instance after another, so a shared buffer would pass by luck;
    where steps await, activations interleave, and only a buffer per activation pairs them right."""
    from workflows.context import internal_context

    from agentsmith.contracts import Type
    buffers = []
    original = internal_context.InternalContext.collect_events
    def collect(self, ev, expected, buffer_id=None):
        buffers.append((buffer_id, len(expected)))
        return original(self, ev, expected, buffer_id)
    monkeypatch.setattr(internal_context.InternalContext, "collect_events", collect)
    backends, registry = select(("llamaindex",), REGISTRY)
    runner = Runner(registry, backends, ReferenceBackend(), 30, isolated=False)
    tree = node("map", {"count": "x", "index": "i"},
                node("parallel", {}, add(1, "y"), node("render", {"src": "i", "dst": "s"})))
    case = make_case(tree, calls=[{"x": 3, "y": 0, "flag": True, "s": ""}], config={"llamaindex.join": "collect"},
                     schema={"x": Type.INT, "y": Type.INT, "flag": Type.BOOL, "s": Type.STR})
    assert runner.run(case).decision.verdict == "passed"
    joins = {buffer for buffer, expected in buffers if expected == 2}  # One per instance's parallel.
    folds = {buffer for buffer, expected in buffers if expected == 4}  # The map: the state before it, three instances.
    assert len(joins) == 3 and len(folds) == 1 and not joins & folds


@pytest.mark.xfail(strict=True, reason="LlamaIndex #23662: PickleSerializer reads a JSON-serialized text as a pickle when it "
                                       "happens to decode as one, so a heap cell holding \"SwEu\" comes back as 1")
def test_issue_23662_a_context_heap_keeps_its_text_values_under_the_pickle_serializer():
    backends, registry = select(("llamaindex",), REGISTRY)
    runner, case = Runner(registry, backends, ReferenceBackend(), 30), load(SCENARIOS / "llamaindex-23662.json")
    assert runner.run(with_config(case, **{"llamaindex.serializer": "json"})).decision.verdict == "passed"
    result = runner.run(case)
    assert result.decision.verdict == "passed", result.to_dict()


@pytest.mark.xfail(strict=True, reason="LlamaIndex #23661: a context BasicRuntime.restore() rebuilds from the journal drops "
                                       "its waiters' requirements, so one answer resolves every waiter of its type")
def test_issue_23661_a_run_restored_from_its_journal_answers_each_waiter_its_own_reply():
    backends, registry = select(("llamaindex",), REGISTRY)
    runner, case = Runner(registry, backends, ReferenceBackend(), 30), load(SCENARIOS / "llamaindex-23661.json")
    assert runner.run(with_config(case, **{"llamaindex.resume": "restore"})).decision.verdict == "passed"
    result = runner.run(case)
    assert result.decision.verdict == "passed", result.to_dict()


@pytest.mark.requires("llamaindex")
def test_a_run_reports_idle_only_once_every_fanned_out_request_is_waiting():
    """A run saved when idle holds every request its fan-out sent (LlamaIndex #23583, fixed in 2.26.1)."""
    backends, registry = select(("llamaindex",), REGISTRY)
    result = Runner(registry, backends, ReferenceBackend(), 30).run(load(SCENARIOS / "llamaindex-23583.json"))
    assert result.decision.verdict == "passed", result.to_dict()


@pytest.mark.requires("llamaindex")
def test_llamaindex_gathers_by_collect_events_where_a_pausing_recovery_holds_a_fan_out():
    """`catch_error` keeps a handler's path in the failed member's stream, so a list join around an
    inlined recovery with a fan-out in its body would miss the handler's result."""
    from test_contracts import request

    from agentsmith.contracts import Type
    backends, registry = select(("llamaindex",), REGISTRY)
    runner = Runner(registry, backends, ReferenceBackend(), 30)
    body = node("sequence", {}, request("x"), node("map", {"count": "x", "index": "i"}, fail()))
    tree = node("parallel", {}, recover(body, add(5)), node("assign", {"dst": "y", "value": 13}))
    for join in ("list", "take", "collect", "slots"):
        case = make_case(tree, calls=[{"x": 0, "flag": True}], replies={"r.0.0.0": (2,)},
                         schema={"x": Type.INT, "flag": Type.BOOL}, config={"llamaindex.join": join})
        result = runner.run(case)
        assert result.decision.verdict == "passed", (join, result.to_dict())
        assert result.natives["llamaindex"].config["llamaindex.join"] == "collect"


@pytest.mark.requires("llamaindex")
def test_llamaindex_recovery_covers_a_nested_run_of_its_body_or_its_inlined_steps(monkeypatch):
    """A body that cannot pause runs as a nested workflow, or, inlined, gathers its fan-out by
    `collect_events`; one that may pause is always inlined, so the option has no effect on it."""
    from test_contracts import request
    from workflows import Workflow

    from agentsmith.contracts import Type
    runs, run = [], Workflow.run
    monkeypatch.setattr(Workflow, "run", lambda self, *args, **kwargs: runs.append(type(self).__name__)
                        or run(self, *args, **kwargs))
    backends, registry = select(("llamaindex",), REGISTRY)
    runner = Runner(registry, backends, ReferenceBackend(), 30, isolated=False)
    handler = node("sequence", {}, add(5), node("assign", {"dst": "y", "value": 0}))
    body = node("parallel", {}, fail(), node("assign", {"dst": "y", "value": 13}))
    schema, calls = {"x": Type.INT, "y": Type.INT, "flag": Type.BOOL}, ({"x": 1, "y": 0, "flag": True}, {"x": 2, "y": 0, "flag": False})
    for recovery, join in product(("nested", "inline"), ("list", "take", "collect", "slots")):
        runs.clear()
        case = make_case(recover(body, handler), schema=schema, calls=calls,
                         config={"llamaindex.recovery": recovery, "llamaindex.join": join})
        result = runner.run(case)
        assert result.decision.verdict == "passed", (recovery, join, result.to_dict())
        used = result.natives["llamaindex"].config
        assert (used["llamaindex.recovery"], used["llamaindex.join"]) == (recovery, "collect" if recovery == "inline" else join)
        assert set(runs) == {"r_workflow", *(("r__r_0__workflow_workflow",) if recovery == "nested" else ())}
    runs.clear()
    case = make_case(recover(node("sequence", {}, request(), fail()), handler), schema=schema, calls=calls,
                     replies={"r.0.0": (4,)}, config={"llamaindex.recovery": "nested"})
    result = runner.run(case)
    assert result.decision.verdict == "passed", result.to_dict()
    assert result.natives["llamaindex"].config["llamaindex.recovery"] is None and set(runs) == {"r_workflow"}


@pytest.mark.requires("llamaindex")
def test_llamaindex_journal_restores_a_paused_run_from_its_ticks(monkeypatch):
    """`BasicRuntime.restore` folds the ticks `BasicRuntime.journal` yielded onto the context the
    run started from: none for a call's fresh context, the shared context a later call starts in,
    or the context an earlier restore rebuilt."""
    from workflows.plugins import BasicRuntime
    restores, restore = [], BasicRuntime.restore
    def restoring(self, workflow, snapshot, records, serializer=None):
        records = list(records)
        restores.append((snapshot is None, records[0].seq == 0))
        return restore(self, workflow, snapshot, records, serializer)
    monkeypatch.setattr(BasicRuntime, "restore", restoring)
    backends, registry = select(("llamaindex",), REGISTRY)
    runner = Runner(registry, backends, ReferenceBackend(), 30, isolated=False)
    tree = node("sequence", {}, recover(fail(), add(5)), node("repeat", {"count": 2}, node("request", {"dst": "x"})))
    for context in ("fresh", "shared"):
        restores.clear()
        case = make_case(tree, calls=({"x": 1, "flag": True}, {"x": 2, "flag": False}), replies={"r.1.0": (4, -9)},
                         config={"llamaindex.resume": "journal", "llamaindex.context": context})
        result = runner.run(case)
        assert result.decision.verdict == "passed", (context, result.to_dict())
        assert result.natives["llamaindex"].config["llamaindex.resume"] == "journal"
        started = [True, False, context == "fresh", False]  # Two pauses in each call.
        assert restores == list(zip(started, started))


@pytest.mark.requires("llamaindex")
def test_llamaindex_requests_returned_and_answered_by_steps_match_the_reference(monkeypatch):
    """A request returned as an `InputRequiredEvent` and answered to a step taking `HumanResponseEvent`s agrees with
    the reference wherever a request may pause: in loops, in both branches of a parallel, in a recovery's body, under a
    retry, answered live, after a restore or from the journal, in fresh or shared contexts, beside a heap in the
    run's store and with typed start and stop events; no step waits for an event."""
    from agentsmith.contracts import Type
    from workflows import Context

    def waits(*args, **kwargs):
        raise AssertionError("a step waits for its answer")
    monkeypatch.setattr(Context, "wait_for_event", waits)
    backends, registry = select(("llamaindex",), REGISTRY)
    runner = Runner(registry, backends, ReferenceBackend(), 30)
    schema = {"x": Type.INT, "y": Type.INT, "flag": Type.BOOL}
    calls = ({"x": 2, "y": 0, "flag": False}, {"x": 3, "y": 1, "flag": True})
    seq = lambda first, second: node("sequence", {}, first, second)
    put = node("put", {"namespace": "shared", "key": "a", "src": "y"})
    get = node("get", {"namespace": "shared", "key": "a", "default": 0, "dst": "x"})
    trees = (node("repeat", {"count": 2}, seq(request("y"), add(1))),
             node("parallel", {}, request("y"), seq(request("x"), add(1))),
             seq(recover(seq(request("y"), fail()), add(5)), request("x")),
             seq(node("retry", {"attempts": 2}, request("y")), seq(put, get)),
             node("loop", {"count": 3, "predicate": "flag"}, seq(request("y"), node("parallel", {}, add(1, "y"), request("x")))))
    configs = [{"llamaindex.resume": resume, "llamaindex.context": context}
               for resume in ("live", "restore", "journal") for context in ("fresh", "shared")]
    configs += [{"llamaindex.heap": "typed", "llamaindex.context": "shared", "llamaindex.resume": "restore",
                 "llamaindex.serializer": "pickle"},
                {"llamaindex.events": "typed", "llamaindex.resume": "journal", "llamaindex.join": "collect"},
                {"llamaindex.recovery": "inline", "llamaindex.join": "slots", "llamaindex.workers": 1}]
    for tree, config in product(trees, configs):
        nodes = list(identity(tree).walk())
        replies = {item.uid: (4, -9, 6, 1, -2, 8) for item in nodes if item.op == "request"}
        case = make_case(tree, calls=calls, schema=schema, replies=replies,
                         config={**config, "llamaindex.requests": "steps"})
        result = runner.run(case)
        assert result.decision.verdict == "passed", (tree.op, config, result.to_dict())
        assert result.natives["llamaindex"].config["llamaindex.requests"] == "steps"


@pytest.mark.xfail(strict=True, reason="LangGraph #9267: durability='sync' without a checkpointer raises AttributeError "
                                       "'_put_checkpoint_fut', also in a child graph compiled with checkpointer=False")
def test_issue_9267_a_child_without_checkpointer_runs_under_sync_durability():
    backends, registry = select(("langgraph",), REGISTRY)
    result = Runner(registry, backends, ReferenceBackend(), 30).run(load(SCENARIOS / "langgraph-9267.json"))
    assert result.decision.verdict == "passed", result.to_dict()


@pytest.mark.xfail(strict=True, reason="Microsoft #9516 (since 1.22.0): a nested gather of steps beside a pausing request "
                                       "ends the run with a bare CancelledError instead of pausing")
def test_issue_9516_a_nested_gather_beside_a_request_pauses():
    backends, registry = select(("microsoft",), REGISTRY)
    result = Runner(registry, backends, ReferenceBackend(), 30).run(load(SCENARIOS / "microsoft-9516.json"))
    assert result.decision.verdict == "passed", result.to_dict()


@pytest.mark.xfail(strict=True, reason="Microsoft #9517 (since 1.22.0): a cached step beside a paused request is charged its "
                                       "sibling's automatic request id, so the answered request is asked again as auto::1")
def test_issue_9517_automatic_request_ids_survive_a_cached_sibling():
    backends, registry = select(("microsoft",), REGISTRY)
    result = Runner(registry, backends, ReferenceBackend(), 30).run(load(SCENARIOS / "microsoft-9517.json"))
    assert result.decision.verdict == "passed", result.to_dict()


@pytest.mark.xfail(strict=True, reason="Microsoft #9541 (since 1.22.0): a step entered after a sibling branch paused stops "
                                       "before taking its response, so an answered request is asked again")
def test_issue_9541_an_answered_request_is_not_asked_again_after_a_sibling_pauses():
    backends, registry = select(("microsoft",), REGISTRY)
    result = Runner(registry, backends, ReferenceBackend(), 30).run(load(SCENARIOS / "microsoft-9541.json"))
    assert result.decision.verdict == "passed", result.to_dict()


@pytest.mark.xfail(strict=True, reason="Microsoft #9549 (since 1.22.0): a step failure the workflow handles is re-raised "
                                       "when a sibling branch pauses, judged unhandled because the innermost gather failed")
def test_issue_9549_a_handled_step_failure_stays_handled_when_a_sibling_pauses():
    backends, registry = select(("microsoft",), REGISTRY)
    result = Runner(registry, backends, ReferenceBackend(), 30).run(load(SCENARIOS / "microsoft-9549.json"))
    assert result.decision.verdict == "passed", result.to_dict()


@pytest.mark.xfail(strict=True, reason="Microsoft #9612 (since 1.22.0): a pause after the workflow caught a gather's failure "
                                       "raises the failure of a gathered step that finished after the gather")
def test_issue_9612_a_failure_a_caught_gather_discarded_stays_discarded_when_the_workflow_pauses():
    backends, registry = select(("microsoft",), REGISTRY)
    runner = Runner(registry, backends, ReferenceBackend(), 30)
    case = load(SCENARIOS / "microsoft-9612.json")
    assert runner.run(with_config(case, **{"microsoft.schedule": "as-is"})).decision.verdict == "passed"
    result = runner.run(case)
    assert result.decision.verdict == "passed", result.to_dict()


@pytest.mark.xfail(strict=True, reason="Microsoft #9615: a sibling's failure cancels a finished step's checkpoint save, so "
                                       "resuming the failed call from the latest checkpoint runs that step again")
def test_issue_9615_a_finished_step_stays_finished_when_a_sibling_fails_during_its_save():
    backends, registry = select(("microsoft",), REGISTRY)
    runner, case = Runner(registry, backends, ReferenceBackend(), 30), load(SCENARIOS / "microsoft-9615.json")
    assert runner.run(with_config(case, **{"microsoft.storage": "as-is"})).decision.verdict == "passed"
    result = runner.run(case)
    assert result.decision.verdict == "passed", result.to_dict()


@pytest.mark.xfail(strict=True, reason="Microsoft #9544: automatic request ids follow the call order, which a live step's file "
                                       "checkpoint save reorders against its replay, so an answer reaches another request")
def test_issue_9544_automatic_request_ids_name_the_same_requests_with_file_storage():
    backends, registry = select(("microsoft",), REGISTRY)
    result = Runner(registry, backends, ReferenceBackend(), 30).run(load(SCENARIOS / "microsoft-9544.json"))
    assert result.decision.verdict == "passed", result.to_dict()
