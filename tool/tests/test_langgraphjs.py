"""LangGraph.js through the bridge: components, options, failures and integers, against the reference."""

import re
import shutil
import subprocess
import time

import pytest
from test_contracts import add, fail, make_case, node, recover, request, with_config
from test_model import ANSWERS, FAILED, FAILING, GUARD, INCREMENT, SCRIPT, agent, model
from test_options import option_cases, outcome, single_option_configs

from agentsmith.backends.catalog import select
from agentsmith.backends.langgraphjs.bridge import BRIDGE, HERE, JsError, cpu_seconds
from agentsmith.backends.reference import ReferenceBackend
from agentsmith.contracts import INT64, Type, use_ints
from agentsmith.models import render
from agentsmith.runner import Runner
from agentsmith.specs.core import REGISTRY


pytestmark = pytest.mark.skipif(not shutil.which("node") or not (HERE / "node_modules").exists(),
                                reason="Node or the LangGraph.js packages are not installed")

CALLS = ({"x": 2, "flag": True}, {"x": 3, "flag": False})
SHAPES = {
    "sequence": (node("sequence", {}, add(), add(5)), None),
    "parallel": (node("parallel", {}, add(), node("assign", {"dst": "size", "value": 13})), None),
    "choice": (node("choice", {"predicate": "flag"}, add(1), add(5)), None),
    "repeat": (node("repeat", {"count": 3}, add()), None),
    "loop": (node("loop", {"count": 2, "predicate": "flag"}, add()), None),
    "map": (node("map", {"count": "x", "index": "i"}, add()), None),
    "subgraph": (node("subgraph", {}, node("sequence", {}, add(), add(5))), None),
    "recover": (recover(fail(), add(-1)), None),
    "recover-composite": (recover(node("sequence", {}, add(), fail()), node("sequence", {}, add(-1), add(5))), None),
    "retry": (node("retry", {"attempts": 2}, node("flaky", {"field": "x"})), {"r.0": (True, False)}),
    "request": (node("sequence", {}, request(), add()), {"r.0": (5, 6)}),
    "heap": (node("sequence", {}, node("put", {"namespace": "shared", "key": "a", "src": "x"}),
                  node("get", {"namespace": "shared", "key": "a", "default": 0, "dst": "size"})), None),
    "store": (node("store", {"src": "x", "dst": "size"}), None),
    "invoke-default": (node("invoke", {"call": {"tool": INCREMENT, "args": {}, "dst": "size"}}), None),
    "invoke-bound": (node("invoke", {"call": {"tool": INCREMENT, "args": {"p0": {"var": "x"}}, "dst": "x"}}), None),
    "model-parallel": (node("parallel", {}, model(), node("assign", {"dst": "size", "value": 13})),
                       {"r.0": (SCRIPT, {"turns": [], "answer": []})}),
    "model-subgraph": (node("subgraph", {}, node("sequence", {}, add(), model(prompt=("x", "flag")))),
                       {"r.0.1": (SCRIPT,)}),
    "model-pause": (node("sequence", {}, request(), model()), {"r.0": (5, 6), "r.1": (SCRIPT,)}),
}
CONFIGS = ({}, {"langgraphjs.api": "stream"}, {"langgraphjs.api": "stream", "langgraphjs.stream_modes": "all"},
           {"langgraphjs.api": "stream_events_v2"}, {"langgraphjs.api": "stream_events_v3"},
           {"langgraphjs.model_stream": True}, {"langgraphjs.model_stream": True, "langgraphjs.api": "stream_events_v2"},
           {"langgraphjs.saver": "sqlite", "langgraphjs.resume": "restore"},
           {"langgraphjs.breakpoints": "before"}, {"langgraphjs.routing": "command"},
           {"langgraphjs.schedule": "perturbed"}, {"langgraphjs.storage": "slow"},
           *({"langgraphjs.authoring": "functional", **config} for config in (
               {}, {"langgraphjs.api": "stream"}, {"langgraphjs.saver": "sqlite", "langgraphjs.resume": "restore"},
               {"langgraphjs.breakpoints": "before"}, {"langgraphjs.breakpoints": "after"},
               {"langgraphjs.cache": True, "langgraphjs.cache_key": "reads"},
               {"langgraphjs.api": "stream_events_v2"}, {"langgraphjs.api": "stream_events_v3"},
               {"langgraphjs.api": "stream", "langgraphjs.stream_modes": "all"})),
           {"langgraphjs.cache": True, "langgraphjs.cache_key": "reads"})
# Configured option cases on which a reported defect shows, pinned to how it shows.
HANDLER_PAUSE = ("LangGraph.js #3070: getState() omits an interrupt raised in an errorHandler, as LangGraph #9345 "
                 "does in Python")
CONCURRENCY_ONE = "LangGraph.js #2656: under maxConcurrency 1, a step starts only its first task"
CALLED_FAILURE = ("LangGraph.js #3195: a called task's failure fails the run however its caller handles it, with an "
                  "AggregateError beside the aborted tasks, whose number varies")
AGGREGATE = ('AggregateError: Multiple errors occurred during superstep 0. See the "errors" field of this exception '
             'for more details.')
INTERRUPT_PER_LEVEL = "LangGraph.js #3198: streamEvents v3 lists a subgraph's interrupt once per graph level"
KNOWN = {
    "fbfefd0dcd9c15a4": (HANDLER_PAUSE, ("finding", {"langgraphjs": "interaction_mismatch"},
                                         {"langgraphjs": ("ok", None, None)})),
    "0753b9aa766f9a4b": (CONCURRENCY_ONE, ("finding", {"langgraphjs": "termination_mismatch"},
                         {"langgraphjs": ("schema_violation", "agentsmith.contracts.SchemaViolation",
                                          "a state is ill-typed")})),
    "138ecd1c1c779621": (CONCURRENCY_ONE, ("finding", {"langgraphjs": "termination_mismatch"},
                         {"langgraphjs": ("schema_violation", "agentsmith.contracts.SchemaViolation",
                                          "the call returned with its run unfinished")})),
    "13a18254b28a9290": (CONCURRENCY_ONE, ("finding", {"langgraphjs": "termination_mismatch"},
                         {"langgraphjs": ("schema_violation", "agentsmith.contracts.SchemaViolation",
                                          "a state is ill-typed")})),
    "2f8c7e520e4c353c": (CONCURRENCY_ONE, ("finding", {"langgraphjs": "termination_mismatch"},
                         {"langgraphjs": ("schema_violation", "agentsmith.contracts.SchemaViolation",
                                          "the call returned with its run unfinished")})),
    "3d2a9b7048a8912e": (CONCURRENCY_ONE, ("finding", {"langgraphjs": "termination_mismatch"},
                         {"langgraphjs": ("schema_violation", "agentsmith.contracts.SchemaViolation",
                                          "a state is ill-typed")})),
    "42f1bdc6e35bf1ed": (CONCURRENCY_ONE, ("finding", {"langgraphjs": "termination_mismatch"},
                         {"langgraphjs": ("schema_violation", "agentsmith.contracts.SchemaViolation",
                                          "a state is ill-typed")})),
    "463d70d990984e9b": (CONCURRENCY_ONE, ("finding", {"langgraphjs": "termination_mismatch"},
                         {"langgraphjs": ("schema_violation", "agentsmith.contracts.SchemaViolation",
                                          "a state is ill-typed")})),
    "136547e4523455e3": (CALLED_FAILURE, ("crash", {"langgraphjs": "termination_mismatch"},
                         {"langgraphjs": ("unexpected_exception", "builtins.ExceptionGroup",
                                          AGGREGATE)})),
    "20b7ee420f4f5953": (CALLED_FAILURE, ("crash", {"langgraphjs": "termination_mismatch"},
                         {"langgraphjs": ("unexpected_exception", "builtins.ExceptionGroup",
                                          AGGREGATE)})),
    "66404e2c4840ce3e": (CALLED_FAILURE, ("crash", {"langgraphjs": "termination_mismatch"},
                         {"langgraphjs": ("unexpected_exception", "builtins.ExceptionGroup",
                                          AGGREGATE)})),
    "8894b3cb7836b81b": (CALLED_FAILURE, ("crash", {"langgraphjs": "termination_mismatch"},
                         {"langgraphjs": ("unexpected_exception", "builtins.ExceptionGroup",
                                          AGGREGATE)})),
    "e2bde301c372a63e": (CALLED_FAILURE, ("crash", {"langgraphjs": "termination_mismatch"},
                         {"langgraphjs": ("unexpected_exception", "builtins.ExceptionGroup",
                                          AGGREGATE)})),
    "4048d2471dfe94f8": (INTERRUPT_PER_LEVEL, ("finding", {"langgraphjs": "termination_mismatch"},
                         {"langgraphjs": ("schema_violation", "agentsmith.contracts.SchemaViolation",
                                          "r.0.1.0 paused anew 2 times in a call that runs it 1")})),
    "6d0df8d32906109b": (INTERRUPT_PER_LEVEL, ("finding", {"langgraphjs": "termination_mismatch"},
                         {"langgraphjs": ("schema_violation", "agentsmith.contracts.SchemaViolation",
                                          "r.0.0.0 paused anew 2 times in a call that runs it 1")})),
    "d6ec6f0f5bf6c78a": (INTERRUPT_PER_LEVEL, ("finding", {"langgraphjs": "termination_mismatch"},
                         {"langgraphjs": ("schema_violation", "agentsmith.contracts.SchemaViolation",
                                          "r.0.0 paused anew 2 times in a call that runs it 1")})),
}


def stable(observed):
    """An outcome without the number of an AggregateError's sub-exceptions, which depends on the aborted tasks."""
    verdict, differential, natives = observed
    return verdict, differential, {
        name: (status, exception, re.sub(r" \(\d+ sub-exceptions\)$", "", message or "") or message)
        for name, (status, exception, message) in natives.items()}


@pytest.fixture(autouse=True)
def int64_afterwards():
    """A LangGraph.js runner narrows the integers for the process; later tests expect 64 bits."""
    yield
    use_ints(INT64)


def runner(isolated=False):
    backends, registry = select(("langgraphjs",), REGISTRY)
    return Runner(registry, backends, ReferenceBackend(), 30, isolated=isolated)


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("loop", ["graph", "react"])
@pytest.mark.parametrize("mode", ["none", "forward", "shift_int", "zero"])
def test_models_run_langgraph_js_agent_loops_with_every_interceptor(loop, mode, streaming):
    run, config = runner().run, {"langgraphjs.agent": loop, "langgraphjs.model_stream": streaming}
    result = run(make_case(model(mode), replies={"r": (SCRIPT,)}, config=config))
    assert result.natives["langgraphjs"].outputs[0]["label"] == render(ANSWERS[mode]), result.to_dict()
    failing = {**agent(mode), "tools": [{"name": "t3", "definition": GUARD}, {"name": "t0", "definition": INCREMENT}]}
    result = run(make_case(node("model", {"agent": failing}), replies={"r": (FAILING,)}, config=config))
    assert result.decision.verdict == "passed" and result.reference.outputs[0]["label"] == render(FAILED[mode])


CALLER_HANDLES = {"recover", "recover-composite", "retry"}  # Shapes whose failures a functional caller handles.


@pytest.mark.parametrize("shape", SHAPES)
def test_every_component_runs_as_the_reference_under_the_main_options(shape):
    tree, replies = SHAPES[shape]
    run = runner().run
    for config in CONFIGS:
        result = run(make_case(tree, replies=replies, calls=CALLS, config=config))
        if shape in CALLER_HANDLES and config.get("langgraphjs.authoring") == "functional":
            error = result.natives["langgraphjs"].error
            assert error is not None and error.message.startswith("AggregateError"), (CALLED_FAILURE, result.to_dict())
        else:
            assert result.decision.verdict == "passed", (config, result.to_dict())


def test_map_collectors_in_delta_channels_and_overwrite_resets_match_the_reference():
    """As in the Python lowering: a map collecting in a DeltaChannel and clearing its collection with an Overwrite, in
    repeats, subgraphs, retries and recoveries, beside pauses resumed live or over a restored graph, with memory or
    SQLite checkpoints under every durability and API."""
    from itertools import product
    par = lambda left, right: node("parallel", {}, left, right)
    seq = lambda first, second: node("sequence", {}, first, second)
    each = node("map", {"count": "x", "index": "i"}, node("add", {"field": "i", "delta": 1}))
    trees = (node("repeat", {"count": 2}, seq(each, add(1))),
             par(node("subgraph", {}, seq(each, add(1, "size"))), request("y")),
             seq(request("y"), node("retry", {"attempts": 2}, seq(each, node("map", {"count": "y", "index": "j"}, add(1))))),
             recover(seq(each, fail()), seq(each, add(5))),
             node("repeat", {"count": 2}, par(each, request("y"))))
    calls = ({"x": 3, "flag": True, "size": 0}, {"x": 2, "flag": False, "size": 1})
    configs = [{"langgraphjs.checkpointer": True, "langgraphjs.saver": saver, "langgraphjs.durability": durability,
                "langgraphjs.resume": resume} for saver in ("memory", "sqlite") for durability in ("async", "sync", "exit")
               for resume in ("live", "restore")]
    configs += [{"langgraphjs.api": api} for api in ("invoke", "stream", "stream_events_v2", "stream_events_v3")]
    run = runner().run
    for tree, config, (collector, reset) in product(trees, configs, (("delta", "none"), ("delta", "overwrite"),
                                                                     ("reducer", "overwrite"))):
        pausing = [item.uid for item in make_case(tree).program.root.walk() if item.op == "request"]
        config = {**config, "langgraphjs.collector": collector, "langgraphjs.reset": reset}
        case = make_case(tree, calls=calls, replies=dict.fromkeys(pausing, (2, -1, 3)), config=config,
                         schema={"x": Type.INT, "flag": Type.BOOL, "size": Type.INT})
        result = run(case)
        assert result.decision.verdict == "passed", (config, result.to_dict())
        used = result.natives["langgraphjs"].config
        assert (used["langgraphjs.collector"], used["langgraphjs.reset"]) == (collector, reset)


def test_every_option_value_matches_the_reference_on_generated_programs():
    run = runner(isolated=True)
    for case in option_cases(run.registry):
        for config in single_option_configs(run.options):
            configured = with_config(case, **config)
            result = run.run(configured)
            if configured.digest() in KNOWN:
                issue, expected = KNOWN[configured.digest()]
                assert stable(outcome(result)) == expected, (issue, result.to_dict())
            else:
                assert result.decision.verdict == "passed", (config, result.to_dict())


@pytest.mark.xfail(reason="LangGraph.js #3069: resuming a failed run loses the routing of a node that completed "
                          "in the failed step, so a loop beside the failure never goes on (the step's timing decides)")
def test_a_loop_beside_a_resumed_failure_goes_on():
    from dataclasses import replace
    tree = node("parallel", {}, node("loop", {"count": 2, "predicate": "flag"}, add()), node("flaky", {"field": "size"}))
    case = make_case(tree, replies={"r.1": (True, False)}, config={"langgraphjs.routing": "edges"},
                     calls=({"x": 1, "size": 0, "flag": True},), schema={"x": Type.INT, "size": Type.INT, "flag": Type.BOOL})
    result = runner().run(replace(case, inputs=replace(case.inputs, resumes=1)))
    assert result.decision.verdict == "passed", result.to_dict()


@pytest.mark.xfail(strict=True, reason="LangGraph.js #3083: the tasks stream reports a failed task's result without its "
                                       "error, so a task that a resumed call runs again is reported finished twice")
def test_a_failed_task_is_not_reported_finished():
    from dataclasses import replace
    case = make_case(node("sequence", {}, add(), node("flaky", {"field": "x"})), replies={"r.1": (True, False)},
                     config={"langgraphjs.api": "stream"})
    result = runner().run(replace(case, inputs=replace(case.inputs, resumes=1)))
    assert result.decision.verdict == "passed", result.to_dict()


@pytest.mark.xfail(strict=True, reason="LangGraph.js #3078: a sibling aborted by another node's failure is "
                                       "checkpointed as failed, and on resume its errorHandler runs instead of the node")
def test_a_sibling_aborted_by_a_failure_runs_again_on_resume():
    from agentsmith.ir import Case, Inputs, Program
    program = Program.from_dict({"schema": {"flag": "bool", "flag2": "bool", "x": "int", "x2": "int"}, "root": {
        "op": "map", "params": {"count": "x2", "index": "i"}, "uid": "r", "children": [{
            "op": "parallel", "params": {}, "uid": "r.0", "children": [
                {"op": "fail", "params": {"field": "x", "predicate": "flag"}, "children": [], "uid": "r.0.0"},
                {"op": "recover", "params": {}, "uid": "r.0.1", "children": [
                    {"op": "fail", "params": {"field": "i", "predicate": "flag2"}, "children": [], "uid": "r.0.1.0"},
                    {"op": "get", "params": {"default": 13, "dst": "i", "key": "a", "namespace": "other"},
                     "children": [], "uid": "r.0.1.1"}]}]}]}})
    case = Case(program, Inputs(({"flag": True, "flag2": False, "x": -59, "x2": 3},), {}, {}, resumes=2))
    result = runner().run(case)
    assert result.decision.verdict == "passed", result.to_dict()


@pytest.mark.xfail(strict=True, reason="LangGraph.js #3068: getState() keeps listing an answered interrupt after a "
                                       "partial resume, as LangGraph did in Python before 1.2.13")
def test_an_answered_interrupt_is_no_longer_pending():
    tree = node("parallel", {}, request("x"), request("size"))
    result = runner().run(make_case(tree, replies={"r.0": (5,), "r.1": (6,)}, calls=({"x": 1, "size": 0, "flag": True},),
                                    schema={"x": Type.INT, "size": Type.INT, "flag": Type.BOOL},
                                    config={"langgraphjs.answers": "one", "langgraphjs.interrupts": "state"}))
    assert result.decision.verdict == "passed", result.to_dict()


def test_slow_storage_waits_before_every_checkpoint_and_store_write(monkeypatch):
    """Node is told the delay, and a run of four puts, each awaited and checkpointed before the next step
    (sync durability), waits for every put and at least one checkpoint per step."""
    from agentsmith.backends.native import STORAGE_DELAY
    delays, invoked, call = [], [], BRIDGE.call

    def timed(op, handle, **args):
        delays.extend([args["options"]["storage_delay"]] if op == "build" else [])
        start = time.perf_counter()
        result = call(op, handle, **args)
        invoked.extend([time.perf_counter() - start] if op == "invoke" else [])
        return result
    monkeypatch.setattr(BRIDGE, "call", timed)
    a, b, c, d = (node("put", {"namespace": namespace, "key": key, "src": "x"}) for namespace in ("shared", "other")
                  for key in "ab")
    puts = node("sequence", {}, node("sequence", {}, a, b), node("sequence", {}, c, d))
    for storage in ("as-is", "slow"):
        result = runner().run(make_case(puts, config={
            "langgraphjs.checkpointer": True, "langgraphjs.durability": "sync", "langgraphjs.storage": storage}))
        assert result.decision.verdict == "passed", result.to_dict()
    assert delays == [0, STORAGE_DELAY] and invoked[1] >= 9 * STORAGE_DELAY


def test_a_rewritten_tool_argument_outside_the_integers_makes_the_case_invalid():
    script = {"turns": [[{"id": "a", "name": "t0", "args": {"p0": 2**53 - 1}}]], "answer": [{"call": "a"}]}
    result = runner().run(make_case(model("shift_int"), replies={"r": (script,)}))
    assert result.decision.verdict == "invalid"


@pytest.mark.xfail(strict=True, reason=HANDLER_PAUSE)
def test_an_error_handler_pause_is_pending_in_get_state():
    tree = node("repeat", {"count": 2}, recover(fail(), request("x")))
    result = runner().run(make_case(tree, replies={"r.0.1": (5, -6)}, calls=({"x": 3, "flag": True},),
                                    config={"langgraphjs.interrupts": "state"}))
    assert result.decision.verdict == "passed", result.to_dict()


def test_failures_keep_their_identity_through_javascript():
    """A program failure crosses LangGraph.js as the exception that raised it, which the retry and the
    recovery above already rely on; an error of JavaScript's own comes back with its name, which failures
    report, and Node's death within an execution is an error, not masked by a fresh process."""
    from agentsmith.execution import failure
    result = runner().run(make_case(fail(), calls=CALLS))
    assert result.reference.status == result.natives["langgraphjs"].status == "declared_failure"
    with pytest.raises(JsError, match="TypeError") as raised:
        BRIDGE.call("unknown", lambda message: None)
    assert failure(raised.value).exception.endswith("JsError.TypeError")
    BRIDGE.process.kill()
    BRIDGE.process.wait()
    with pytest.raises(JsError, match="exited"):
        BRIDGE.call("unknown", lambda message: None)


def test_a_task_that_outlives_its_run_does_not_reach_the_next_case():
    """LangGraph.js ends a step on its first failure while sibling tasks go on: map instances that fail
    one by one, under waits, outlive the run, and their callbacks must not run the next case's nodes."""
    run = runner().run
    failing = make_case(node("map", {"count": "x", "index": "i"}, node("map", {"count": "x", "index": "j"}, fail())),
                        calls=({"x": 3, "flag": True},), config={"langgraphjs.schedule": "perturbed"})
    next_case = make_case(node("sequence", {}, node("sequence", {}, node("flaky", {"field": "x"}), add()), add()),
                          replies={"r.0.0": (False, True)}, calls=({"x": 1, "flag": True},))
    for _ in range(5):
        run(failing)
        result = run(next_case)
        assert result.decision.verdict == "passed", result.to_dict()


def test_an_undeclared_failure_of_a_recovered_body_propagates(monkeypatch):
    """The error handler rethrows a failure it does not catch as a fresh error of the same identity:
    LangGraph.js swallows the very error object it handed the handler."""
    from agentsmith.backends.langgraphjs import runtime
    from agentsmith.contracts import SchemaViolation

    def undeclared(node, state, extra, replies):
        raise SchemaViolation(f"{node.uid}: undeclared")
    monkeypatch.setitem(runtime.PAYLOADS, "fail", undeclared)
    tree = node("sequence", {}, recover(node("sequence", {}, add(), fail()), add(-1)), add(5))
    result = runner().run(make_case(tree, calls=({"x": 1, "flag": False},)))
    assert result.natives["langgraphjs"].status == "schema_violation", result.to_dict()


def test_integers_are_those_javascript_holds_exactly():
    run = runner()
    assert run.run(make_case(add(), calls=({"x": 2**53 - 2, "flag": True},))).decision.verdict == "passed"
    assert run.run(make_case(add(), calls=({"x": 2**53 - 1, "flag": True},))).decision.verdict == "invalid"
    from random import Random
    rng = Random(0)
    assert all(abs(Type.INT.sample(rng)) < 2**53 for _ in range(2000))


def test_each_runner_judges_within_its_own_integers():
    """The integers are the runner's, whichever runner the process built since."""
    javascript, wide = runner(), make_case(add(), calls=({"x": 2**53 + 1, "flag": True},))
    backends, registry = select(("langgraph",), REGISTRY)
    python = Runner(registry, backends, ReferenceBackend(), 30, isolated=False)
    assert python.run(wide).decision.verdict == "passed"
    assert javascript.run(wide).decision.verdict == "invalid"
    assert python.run(wide).decision.verdict == "passed"


def test_a_campaign_draws_and_judges_within_its_runners_integers(tmp_path):
    """Generation, the reference and the frameworks all use the campaign's runner's integers."""
    from random import Random

    from agentsmith.fuzzing.campaign import Campaign, draw_case, run_campaign
    backends, registry = select(("langgraph",), REGISTRY)
    python = Runner({"add": registry["add"]}, backends, ReferenceBackend(), 30, isolated=False)
    config = Campaign(max_nodes=1, swarm=False, max_cases=1, start_seed=6)
    alone = draw_case(python, config, Random(6), 0)
    runner()  # Another runner in the process, with JavaScript's integers.
    assert draw_case(python, config, Random(6), 0) == alone
    assert run_campaign(python, config, tmp_path / "campaign")["outcomes"]["verdict"] == {"passed": 1}


def test_the_node_process_counts_as_progress():
    child = subprocess.Popen(["node", "-e", "const t = Date.now(); while (Date.now() - t < 1500) {}"])
    try:
        time.sleep(0.2)
        before = cpu_seconds(child.pid)
        time.sleep(0.8)
        assert cpu_seconds(child.pid) - before > 0.5
    finally:
        child.wait()
