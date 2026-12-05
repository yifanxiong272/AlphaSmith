"""Mastra through the Node bridge: every component and every option against the reference."""

import shutil
from dataclasses import replace

import pytest
from test_contracts import add, fail, make_case, node, recover, with_config
from test_model import ANSWERS, FAILED, FAILING, GUARD, INCREMENT, SCRIPT, agent, model
from test_options import option_cases, outcome, request, single_option_configs

from agentsmith.backends.catalog import select
from agentsmith.backends.mastra.runtime import HERE
from agentsmith.backends.reference import ReferenceBackend
from agentsmith.contracts import Type
from agentsmith.models import render
from agentsmith.runner import Runner
from agentsmith.specs.core import REGISTRY

pytestmark = pytest.mark.skipif(not shutil.which("node") or not (HERE / "node_modules").exists(),
                                reason="Node or the Mastra packages are not installed")

CALLS = ({"x": 2, "flag": True, "size": 0}, {"x": 3, "flag": False, "size": 1})
seq = lambda first, second: node("sequence", {}, first, second)
par = lambda left, right: node("parallel", {}, left, right)
SHAPES = {
    "sequence": (seq(add(), add(5)), None),
    "parallel": (par(add(), node("assign", {"dst": "size", "value": 13})), None),
    "choice": (node("choice", {"predicate": "flag"}, add(1), add(5)), None),
    "repeat": (node("repeat", {"count": 3}, add()), None),
    "loop": (node("loop", {"count": 2, "predicate": "flag"}, add()), None),
    "map": (node("map", {"count": "x", "index": "i"}, add()), None),
    "map-composite": (node("map", {"count": "x", "index": "i"}, seq(add(), node("add", {"field": "i", "delta": 1}))), None),
    "subgraph": (node("subgraph", {}, seq(add(), add(5))), None),
    "recover": (recover(fail(), add(-1)), None),
    "recover-composite": (recover(seq(add(), fail()), seq(add(-1), add(5))), None),
    "retry": (node("retry", {"attempts": 2}, node("flaky", {"field": "x"})), {"r.0": (True, False)}),
    "retry-composite": (node("retry", {"attempts": 3}, seq(add(), node("flaky", {"field": "x"}))),
                        {"r.0.1": (True, True, False)}),
    "request": (seq(request(), add()), {"r.0": (5, 6)}),
    "requests-parallel": (par(request("y"), seq(request("size"), add())), {"r.0": (5, 6), "r.1.0": (7, 8)}),
    "request-loop": (node("repeat", {"count": 2}, seq(request(), add())), {"r.0.0": (5, 6, 7, 8)}),
    "request-subgraph": (node("subgraph", {}, seq(request(), add())), {"r.0.0": (5, 6)}),
    "request-recovered": (recover(seq(request("x"), fail()), seq(request("size"), add(5))),
                          {"r.0.0": (5, 6), "r.1.0": (7, 8)}),
    "heap": (seq(node("put", {"namespace": "shared", "key": "a", "src": "x"}),
                 node("get", {"namespace": "shared", "key": "a", "default": 0, "dst": "size"})), None),
    "store": (node("store", {"src": "x", "dst": "size"}), None),
    "heap-recovered": (recover(seq(node("put", {"namespace": "shared", "key": "a", "src": "x"}), fail()),
                               node("get", {"namespace": "shared", "key": "a", "default": 0, "dst": "size"})), None),
    "heap-recovered-both": (seq(recover(seq(node("put", {"namespace": "shared", "key": "a", "src": "x"}), fail()),
                                        node("put", {"namespace": "shared", "key": "b", "src": "x"})),
                                seq(node("get", {"namespace": "shared", "key": "a", "default": 0, "dst": "size"}),
                                    node("get", {"namespace": "shared", "key": "b", "default": 0, "dst": "y"}))), None),
    # The handler puts back the value the failed body replaced.
    "heap-restored": (seq(node("put", {"namespace": "shared", "key": "a", "src": "x"}),
                          seq(recover(seq(node("put", {"namespace": "shared", "key": "a", "src": "size"}), fail()),
                                      node("put", {"namespace": "shared", "key": "a", "src": "x"})),
                              node("get", {"namespace": "shared", "key": "a", "default": 0, "dst": "y"}))), None),
    "heap-nested": (seq(node("repeat", {"count": 2}, node("put", {"namespace": "shared", "key": "a", "src": "x"})),
                        node("get", {"namespace": "shared", "key": "a", "default": 0, "dst": "size"})), None),
    "invoke-default": (node("invoke", {"call": {"tool": INCREMENT, "args": {}, "dst": "size"}}), None),
    "invoke-bound": (node("invoke", {"call": {"tool": INCREMENT, "args": {"p0": {"var": "x"}}, "dst": "x"}}), None),
    "model-parallel": (par(model(), node("assign", {"dst": "size", "value": 13})),
                       {"r.0": (SCRIPT, {"turns": [], "answer": []})}),
    "model-subgraph": (node("subgraph", {}, seq(add(), model(prompt=("x", "flag")))), {"r.0.1": (SCRIPT,)}),
    "model-pause": (seq(request(), model()), {"r.0": (5, 6), "r.1": (SCRIPT,)}),
    "model-recovered": (recover(seq(model(), fail()), model("zero")), {"r.0.0": (SCRIPT,), "r.1": (SCRIPT,)}),
    "model-repeat": (node("repeat", {"count": 2}, model()), {"r.0": (SCRIPT,)}),
}
CONFIGS = ({}, {"mastra.engine": "evented"}, {"mastra.model_stream": True}, {"mastra.api": "stream"}, {"mastra.resume": "restore"},
           {"mastra.storage": "libsql", "mastra.resume": "restore"}, {"mastra.subgraph": "inline"},
           {"mastra.concurrency": 4}, {"mastra.validation": False}, {"mastra.schedule": "perturbed"},
           {"mastra.heap": "store"}, {"mastra.heap": "store", "mastra.resume": "restore", "mastra.storage": "libsql"},
           {"mastra.engine": "evented", "mastra.storage": "libsql", "mastra.resume": "restore", "mastra.api": "stream"},
           {"mastra.tool_approval": True}, {"mastra.tool_approval": True, "mastra.model_stream": True},
           {"mastra.tool_approval": True, "mastra.resume": "restore", "mastra.storage": "libsql"},
           {"mastra.tool_approval": True, "mastra.engine": "evented", "mastra.concurrency": 4},
           {"mastra.tool_concurrency": 1}, {"mastra.model_step": "agent_step", "mastra.api": "stream"},
           {"mastra.model_step": "agent_step", "mastra.engine": "evented", "mastra.resume": "restore"},
           {"mastra.retry": "workflow"}, {"mastra.retry": "workflow", "mastra.engine": "evented", "mastra.api": "stream"},
           {"mastra.conditions": "declarative"}, {"mastra.conditions": "declarative", "mastra.engine": "evented"},
           {"mastra.definition": "stored", "mastra.resume": "restore", "mastra.storage": "libsql"},
           {"mastra.definition": "rehydrated", "mastra.engine": "evented", "mastra.resume": "restore"},
           {"mastra.definition": "rehydrated", "mastra.api": "stream", "mastra.tool_approval": True},
           {"mastra.definition": "stored", "mastra.model_step": "agent_step", "mastra.resume": "restore"},
           {"mastra.pauses": "stored", "mastra.resume": "restore", "mastra.tool_approval": True},
           {"mastra.pauses": "stored", "mastra.engine": "evented", "mastra.storage": "libsql", "mastra.resume": "restore"},
           {"mastra.latency": "slow"}, {"mastra.latency": "slow", "mastra.engine": "evented", "mastra.storage": "libsql",
                                        "mastra.resume": "restore", "mastra.heap": "store"},
           {"mastra.retry_delay": 5}, {"mastra.retry_delay": 5, "mastra.engine": "evented", "mastra.retry": "workflow"},
           {"mastra.outcome": "callbacks", "mastra.resume": "restore"},
           {"mastra.outcome": "callbacks", "mastra.engine": "evented", "mastra.api": "stream", "mastra.heap": "store"},
           {"mastra.persistence": "settled", "mastra.resume": "restore", "mastra.storage": "libsql"},
           {"mastra.persistence": "settled", "mastra.engine": "evented", "mastra.resume": "restore"},
           {"mastra.writer": True, "mastra.api": "stream", "mastra.model_stream": True},
           {"mastra.writer": True, "mastra.definition": "stored", "mastra.api": "stream"},
           {"mastra.pauses": "labels", "mastra.resume": "restore", "mastra.tool_approval": True},
           {"mastra.pauses": "labels", "mastra.engine": "evented", "mastra.definition": "rehydrated"},
           {"mastra.outcome": "stored", "mastra.resume": "restore", "mastra.storage": "libsql"},
           {"mastra.sleep": "duration"}, {"mastra.sleep": "function", "mastra.engine": "evented"},
           {"mastra.sleep": "date", "mastra.resume": "restore", "mastra.storage": "libsql"},
           {"mastra.sleep": "date", "mastra.engine": "evented", "mastra.resume": "restore", "mastra.api": "stream"},
           {"mastra.sleep": "duration", "mastra.definition": "stored", "mastra.resume": "restore", "mastra.storage": "libsql"},
           {"mastra.pause_schemas": True}, {"mastra.pause_schemas": True, "mastra.engine": "evented", "mastra.resume": "restore"},
           {"mastra.pause_schemas": True, "mastra.tool_approval": True, "mastra.model_stream": True},
           {"mastra.pause_schemas": True, "mastra.definition": "stored", "mastra.resume": "restore", "mastra.storage": "libsql"},
           {"mastra.pause_schemas": True, "mastra.pauses": "labels", "mastra.validation": False})


# Shapes and options on which a reported defect shows; each has a test of its own below.
LOOP_RESUME = ("Mastra #29727: on the evented engine, a loop whose nested-workflow body suspends restarts "
               "its iteration count at every resume and never ends")
NESTED_PAYLOAD = ("Mastra #29728: on the evented engine, a nested workflow suspended inside .branch() or .parallel() "
                  "reports no suspendPayload")
NESTED_TIME_TRAVEL = "Mastra #29735: on the evented engine, timeTravel() to a nested workflow's step runs it with {}"
# Mastra #29781: on the default engine, resuming one of several suspended steps clears the others' resume labels.
LABELS_DROPPED = "Mastra #29781: the default engine clears every resume label once one suspended step is resumed"
LABELS_NESTED = "Mastra #29782: a nested step's resume label names only its workflow; two suspended there fail the run"
STORED_RESULT = "Mastra #29759: the evented engine stores a run's result as its last step's result record"
SCHEMA_STRIP = "Mastra #29758: a dynamic workflow's { type: 'object' } state schema strips a nested workflow's state"
GAPS = {("request-loop", "evented"), ("requests-parallel", "labels")}
NESTED_FAILURE = node("choice", {"predicate": "flag"}, add(), seq(request("size"), node("flaky", {"field": "x"})))
FAILED_NESTED_STATE = ("Mastra #29733: on the default engine, a failed nested workflow drops the state its completed "
                       "steps set (on this release only while inputs are validated)")
STEP_RETRIES = ("Mastra #29165 (fixed in 1.82.0): the evented createStep(tool) stores a step without its retries, so a "
                "stored workflow on the evented engine never retries it")
SLEEP_WAITING = ("Mastra #30008: on the evented engine, a finished sleep stays 'waiting' without its output, so time "
                 "travel to the step after it runs that step with {}")


def violation(message):
    return "finding", {"mastra": "termination_mismatch"}, {"mastra": ("schema_violation",
                                                                      "agentsmith.contracts.SchemaViolation", message)}


# Configured cases on which a reported defect shows, pinned to how it shows: #29733's and #29165's pass on a copy of
# Mastra with the defect patched; #29728's suspend in a branch of a nested workflow (a choice in a loop's body; a loop's entry)
# and lose the payload, #29727's is a loop whose nested body suspends and restarts its count.
KNOWN = {
    "7da8c631fea8906d": (NESTED_PAYLOAD, violation("a pause names no request node, nor a model asking approval: None")),
    "af20fe15717aab46": (NESTED_PAYLOAD, violation("a pause names no request node, nor a model asking approval: None")),
    "a239efe2b6325631": (LOOP_RESUME, violation("r.0.1 paused anew 3 times in a call that runs it 2")),
    **dict.fromkeys(
        ("90ba43455f4aa9a6", "6bc86c1770b0e631", "47545117e87c1306", "f01c8630c673ac72", "0389f20d4ad0196f",
         "81af785155f3fc47", "3a87b8421ba2b27b", "5da679eeecacad14", "008a61a582a0ac3b",
         "bca88bb530106e58", "53a2daa7c637c003", "633e3eeabc2144f3", "369aca59c429057b", "3b118c2bdfdf9da6",
         "273a79a2921216e5", "abfce73d351cd721", "4047a038de7c7155", "1394f2c21c04e3a9", "8b1e1779eb8b79af",
         "5487d8351595d2b1", "d10420b304543754", "8864283933fe7e82", "c1a92ffd6cd33951", "731b974559fb8350",
         "49ebac375a76b469", "86b251f3266bb14c", "9e99404ea61abb3e", "169557694bedd523", "9109b13634f9096d"),
        (FAILED_NESTED_STATE, ("finding", {"mastra": "heap_mismatch"},
                               {"mastra": ("declared_failure", "agentsmith.contracts.InjectedFailure", "r.0.1:user")}))),
    **{digest: (SLEEP_WAITING, violation(f"{uid}: input schema mismatch"))
       for digest, uid in (("f48e2569298c085d", "r.1"), ("34849f4aa80d745e", "r.1.1"), ("2c469796d3fb8e10", "r.1"),
                           ("dfa6521533a8da23", "r.1.1"))},
    **{digest: (STEP_RETRIES, ("finding", {"mastra": "termination_mismatch"},
                               {"mastra": ("declared_failure", "agentsmith.contracts.InjectedFailure", failed)}))
       for digest, failed in (("97f7df413b42dd66", "r.0:user"), ("3c8f6544b24a7afc", "r.0:user"),
                              ("1fcaf4ff9164cdf1", "r.0.1:user"), ("60a9ab66608bb1f9", "r.0.1:user"))},
}


def runner(isolated=False):
    backends, registry = select(("mastra",), REGISTRY)
    return Runner(registry, backends, ReferenceBackend(), 30, isolated=isolated)


def case(tree, replies, **config):
    return make_case(tree, calls=CALLS, replies=replies or {}, config=config,
                     schema={"x": Type.INT, "flag": Type.BOOL, "size": Type.INT})


def test_mastra_executes_every_core_component():
    backends, registry = select(("mastra",), REGISTRY)
    assert set(registry) == set(REGISTRY)


@pytest.mark.parametrize("approval,concurrency,step,processors", [
    (False, 10, "call", False), (True, 10, "call", False), (False, 1, "call", False), (False, 10, "agent_step", False),
    (False, 10, "call", True), (True, 10, "call", True), (False, 10, "agent_step", True)])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("mode", ["none", "forward", "shift_int", "zero"])
def test_models_run_mastra_agents_with_every_interceptor(mode, streaming, approval, concurrency, step, processors):
    """An Agent over the scripted model, run in the node's step or as an agent step: the interceptor sees each call
    as the model made it, before the tool's defaults; a failing tool answers the model with an error result. Under
    approval, each call waits for it; the calls of a turn run at once or one by one."""
    run, config = runner().run, {"mastra.model_stream": streaming, "mastra.tool_approval": approval,
                                 "mastra.tool_concurrency": concurrency, "mastra.model_step": step,
                                 "mastra.processors": processors}
    result = run(make_case(model(mode), replies={"r": (SCRIPT,)}, config=config))
    assert result.decision.verdict == "passed", result.to_dict()
    assert result.natives["mastra"].outputs[0]["label"] == render(ANSWERS[mode])
    assert result.natives["mastra"].config["mastra.tool_approval"] == (approval or None)
    failing = {**agent(mode), "tools": [{"name": "t3", "definition": GUARD}, {"name": "t0", "definition": INCREMENT}]}
    result = run(make_case(node("model", {"agent": failing}), replies={"r": (FAILING,)}, config=config))
    assert result.decision.verdict == "passed" and result.reference.outputs[0]["label"] == render(FAILED[mode])


@pytest.mark.parametrize("step", ["call", "agent_step"])
def test_a_tool_failing_outside_its_contract_fails_the_model_node(monkeypatch, step):
    """A tool raising an error other than its declared failure is not the model's tool result: the node fails with
    it, on either path of the agent's run."""
    from agentsmith.backends.mastra import runtime

    def broken(node, name, args):
        raise ValueError("tool:failed")  # Same text as ToolFailure, different provenance.

    monkeypatch.setattr(runtime, "tool_call", broken)
    script = {"turns": [[{"id": "a", "name": "t0", "args": {"p0": 4}}]], "answer": [{"call": "a"}]}
    result = runner().run(make_case(model(), replies={"r": (script,)}, config={"mastra.model_step": step}))
    observation = result.natives["mastra"]
    assert observation.error.exception == "builtins.ValueError", result.to_dict()
    assert result.decision.verdict == "crash"


@pytest.mark.parametrize("shape", SHAPES)
def test_every_component_runs_as_the_reference_under_every_option(shape):
    tree, replies = SHAPES[shape]
    run = runner().run
    for config in CONFIGS:
        labels = "labels" if config.get("mastra.pauses") == "labels" and config.get("mastra.engine") != "evented" else None
        if (shape, config.get("mastra.engine")) in GAPS or (shape, labels) in GAPS:
            continue
        configured = case(tree, replies, **config)
        result = run(configured)
        if configured.digest() in KNOWN:
            issue, expected = KNOWN[configured.digest()]
            assert outcome(result) == expected, (issue, result.to_dict())
        else:
            assert result.decision.verdict == "passed", (config, result.to_dict())


def test_a_retried_composite_body_keeps_the_heap_writes_of_its_failed_attempts():
    """A step's state updates take effect when it completes, so a retried step running a composite body as a nested
    run would drop what a failed attempt wrote: such a program keeps the heap in the application's store."""
    tree = node("retry", {"attempts": 2}, seq(node("put", {"namespace": "shared", "key": "a", "src": "x"}),
                                                 node("flaky", {"field": "x"})))
    result = runner().run(case(tree, {"r.0.1": (True, True)}))
    assert result.decision.verdict == "passed", result.to_dict()
    assert result.natives["mastra"].config["mastra.heap"] == "store"


@pytest.mark.parametrize("engine", ["default", "evented"])
def test_a_recovery_whose_handler_fails_keeps_the_heap_writes_of_its_nested_runs(engine):
    """A recovery's step fails when its handler fails, and a failing step's state updates are discarded: what its
    nested runs wrote to the heap, in the handler or in the body before it, stays only in the application's store."""
    put = node("put", {"namespace": "shared", "key": "a", "src": "x"})
    for tree in (recover(fail(), seq(put, fail())), recover(seq(put, fail()), fail())):
        result = runner().run(case(tree, None, **{"mastra.engine": engine}))
        assert result.decision.verdict == "passed", result.to_dict()
        assert result.natives["mastra"].config["mastra.heap"] == "store"


def test_a_model_in_a_retried_composite_body_asks_no_approval():
    """A retry runs a composite body that may fail as a nested run inside a retried step, where no pause may wait
    (`retried-steps`): a model there runs its tool calls at once, and one elsewhere asks approval."""
    retried_model = node("retry", {"attempts": 2}, seq(model(), node("flaky", {"field": "x"})))
    result = runner().run(case(retried_model, {"r.0.0": (SCRIPT,), "r.0.1": (True, False)},
                               **{"mastra.tool_approval": True}))
    assert result.decision.verdict == "passed", result.to_dict()
    assert result.natives["mastra"].config["mastra.tool_approval"] is None
    beside = seq(model(), node("retry", {"attempts": 2}, seq(add(), node("flaky", {"field": "x"}))))
    result = runner().run(case(beside, {"r.0": (SCRIPT,), "r.1.0.1": (True, False)}, **{"mastra.tool_approval": True}))
    assert result.decision.verdict == "passed", result.to_dict()
    assert result.natives["mastra"].config["mastra.tool_approval"] is True


@pytest.mark.xfail(strict=True, reason=NESTED_TIME_TRAVEL)
def test_a_failure_in_a_nested_workflow_resumes_on_the_evented_engine():
    resumed = case(NESTED_FAILURE, {"r.1.1": (True, False), "r.1.0": (5, 6)}, **{"mastra.engine": "evented"})
    result = runner().run(replace(resumed, inputs=replace(resumed.inputs, resumes=1)))
    assert result.decision.verdict == "passed", result.to_dict()


@pytest.mark.xfail(strict=True, reason=LOOP_RESUME)
def test_a_loop_around_a_pausing_nested_workflow_ends_on_the_evented_engine():
    tree, replies = SHAPES["request-loop"]
    result = runner().run(case(tree, replies, **{"mastra.engine": "evented"}))
    assert result.decision.verdict == "passed", result.to_dict()


@pytest.mark.xfail(strict=True, reason=LABELS_DROPPED)
def test_parallel_pauses_keep_their_resume_labels():
    tree, replies = SHAPES["requests-parallel"]
    result = runner().run(case(tree, replies, **{"mastra.pauses": "labels"}))
    assert result.decision.verdict == "passed", result.to_dict()


@pytest.mark.xfail(strict=True, reason="Mastra #29347 (fixed in 1.83.0-alpha.2): a parallel branch writes its stale state back")
def test_a_recovery_beside_a_writer_keeps_the_writer_heap_write():
    """A recovery reaching its handler, in parallel with a branch writing the heap: the branch's write survives. On
    1.83.0-alpha.2 this passes, with the nested runs writing back only the cells they changed."""
    slow = seq(add(), seq(add(), seq(add(), add())))
    tree = seq(seq(node("put", {"namespace": "shared", "key": "a", "src": "x"}),
                   par(node("put", {"namespace": "shared", "key": "a", "src": "size"}), recover(seq(slow, fail()), add(5)))),
               node("get", {"namespace": "shared", "key": "a", "default": 0, "dst": "y"}))
    result = runner().run(case(tree, None))
    assert result.decision.verdict == "passed", result.to_dict()


@pytest.mark.xfail(strict=True, reason=STORED_RESULT)
def test_a_run_read_back_from_the_storage_has_its_output_on_the_evented_engine():
    tree, replies = SHAPES["sequence"]
    result = runner().run(case(tree, replies, **{"mastra.outcome": "stored", "mastra.engine": "evented"}))
    assert result.decision.verdict == "passed", result.to_dict()


@pytest.mark.xfail(strict=True, reason=SCHEMA_STRIP)
def test_a_dynamic_workflow_with_exported_schemas_keeps_a_nested_workflow_state():
    tree, replies = SHAPES["heap-nested"]
    result = runner().run(case(tree, replies, **{"mastra.definition": "stored", "mastra.schemas": "exported"}))
    assert result.decision.verdict == "passed", result.to_dict()


@pytest.mark.xfail(strict=True, reason=LABELS_NESTED)
def test_pauses_in_a_nested_parallel_resume_by_their_labels():
    tree = node("subgraph", {}, par(request("y"), seq(request("size"), add())))
    result = runner().run(case(tree, {"r.0.0": (5, 6), "r.0.1.0": (7, 8)}, **{"mastra.pauses": "labels"}))
    assert result.decision.verdict == "passed", result.to_dict()


@pytest.mark.xfail(strict=True, reason=NESTED_PAYLOAD)
def test_a_pause_inside_a_nested_branch_names_its_request_on_the_evented_engine():
    tree = node("subgraph", {}, node("choice", {"predicate": "flag"}, request(), add()))
    result = runner().run(case(tree, {"r.0.0": (5, 6)}, **{"mastra.engine": "evented"}))
    assert result.decision.verdict == "passed", result.to_dict()


@pytest.mark.parametrize("config", CONFIGS)
def test_a_failed_call_resumes_from_its_failed_step(config):
    """Time travel to the failed step reruns it and keeps what completed: a sibling branch, earlier steps, and the
    answers of earlier pauses."""
    run = runner().run
    trees = (seq(add(), node("flaky", {"field": "x"})), par(add(), node("flaky", {"field": "size"})),
             seq(request(), seq(add(), node("flaky", {"field": "x"}))),
             # A failure inside a nested workflow the lowering made (a branch's composite): time travel goes to the atom.
             *((NESTED_FAILURE,) if config.get("mastra.engine") != "evented" else ()))
    for tree in trees:
        flaky = [item.uid for item in make_case(tree).program.root.walk() if item.op == "flaky"][0]
        pausing = {item.uid: (5, 6) for item in make_case(tree).program.root.walk() if item.op == "request"}
        resumed = case(tree, {flaky: (True, False, False, False), **pausing},
                       **config)
        resumed = replace(resumed, inputs=replace(resumed.inputs, resumes=1))
        result = run(resumed)
        if resumed.digest() in KNOWN:
            issue, expected = KNOWN[resumed.digest()]
            assert outcome(result) == expected, (issue, result.to_dict())
        else:
            assert result.decision.verdict == "passed", (config, result.to_dict())


def test_every_option_value_matches_the_reference_on_generated_programs():
    run = runner(isolated=True)
    for generated in option_cases(run.registry):
        for config in single_option_configs(run.options):
            configured = with_config(generated, **config)
            result = run.run(configured)
            if configured.digest() in KNOWN:
                issue, expected = KNOWN[configured.digest()]
                assert outcome(result) == expected, (issue, result.to_dict())
            else:
                assert result.decision.verdict in ("passed", "invalid"), (config, result.to_dict())
