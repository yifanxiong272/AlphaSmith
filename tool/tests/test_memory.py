"""Shared-store semantics, composition safety, and oracle sensitivity."""

import inspect
import json
from dataclasses import replace
from pathlib import Path

import pytest
from test_contracts import add, fail, make_case, node, recover, with_config
from test_runtime import runner

from agentsmith.analysis import analyze
from agentsmith.artifacts import load, save_finding
from agentsmith.backends.langgraph import LangGraphBackend
from agentsmith.backends.langgraph.actions import ACTIONS
from agentsmith.contracts import Invalid, MemoryEffects, Type
from agentsmith.events import CacheEvent, NodeEvent
from agentsmith.execution import observe
from agentsmith.ir import Case
from agentsmith.specs.core import REGISTRY


def put(src="x", *, namespace="shared", key="a"):
    return node("put", {"namespace": namespace, "key": key, "src": src})


def get(dst="y", default=0, *, namespace="shared", key="a"):
    return node("get", {"namespace": namespace, "key": key, "dst": dst, "default": default})


def sequence(*children):
    if len(children) == 1:
        return children[0]
    return node("sequence", {}, children[0], sequence(*children[1:]))


def assert_passed(result, heap):
    assert result.decision.verdict == "passed", result.to_dict()
    assert result.reference.heap == heap
    assert all(value.heap == heap for value in result.natives.values())


@pytest.mark.parametrize("src,dtype,value,default", [
    ("x", Type.INT, 0, 13), ("x", Type.INT, -17, 13),
    ("flag", Type.BOOL, False, True), ("flag", Type.BOOL, True, False),
    ("text", Type.STR, "", "missing"), ("text", Type.STR, "中文☃", "missing"),
])
def test_typed_values_survive_shared_store_and_nested_return(src, dtype, value, default):
    tree = sequence(put(src), node("subgraph", {}, get(src, default)))
    case = make_case(tree, schema={src: dtype}, inputs={src: value})
    result = runner().run(case)
    assert_passed(result, {("shared", "a"): value})
    assert all(obs.outputs == [{src: value}] for obs in result.natives.values())


@pytest.mark.parametrize("default", [0, 13, False, True, "", "missing"])
def test_missing_read_returns_default_without_inserting(default):
    case = make_case(get("y", default), schema={}, inputs={})
    result = runner().run(case)
    assert_passed(result, {})
    assert all(obs.outputs == [{"y": default}] for obs in result.natives.values())


def test_namespace_isolation_and_sequential_overwrite():
    tree = sequence(put(), add(5), put(), get(), get("size", 13, namespace="other"))
    result = runner().run(make_case(tree))
    assert_passed(result, {("shared", "a"): 12})
    assert all(obs.outputs[0]["y"] == 12 and obs.outputs[0]["size"] == 13
               for obs in result.natives.values())


@pytest.mark.parametrize("wrap", [False, True])
def test_heap_persists_across_five_calls_but_is_fresh_for_each_execution_and_replay(wrap):
    tree = sequence(get(), put())
    if wrap:
        tree = node("subgraph", {}, tree)
    calls = tuple({"x": value, "flag": False} for value in (4, 4, -2, 8, 8))
    case = make_case(tree, cache=True, calls=calls)
    r = runner()
    result = r.run(case)
    assert_passed(result, {("shared", "a"): 8})
    for obs in (result.reference, *result.natives.values()):
        assert [state["y"] for state in obs.outputs] == [0, 4, 4, -2, 8]
    # Repeated native executions must not expose a previous execution's heap.
    info = analyze(case, REGISTRY)
    for lowering in reversed(LangGraphBackend.options["langgraph.lowering"]):
        obs = observe(LangGraphBackend(), with_config(case, **{"langgraph.lowering": lowering}), info, 30)
        assert obs.outputs[0]["y"] == 0
        assert obs.heap == result.natives["langgraph"].heap
    assert r.run(case).reference == result.reference


def test_checkpoint_resume_does_not_repeat_completed_heap_effects():
    body = sequence(get("x"), add(), put(), node("request", {"dst": "y"}))
    tree = node("subgraph", {}, node("repeat", {"count": 2}, body))
    case = make_case(tree, cache=True, replies={"r.0.0.1.1.1": (19,)}, calls=[{"x": 7, "flag": True}] * 3)
    result = runner().run(case)
    assert_passed(result, {("shared", "a"): 6})
    for observation in (result.reference, *result.natives.values()):
        assert [output["x"] for output in observation.outputs] == [2, 4, 6]
        assert all(output["y"] == 19 for output in observation.outputs)


@pytest.mark.parametrize("right", [get(), put("flag"), node("subgraph", {}, get())])
def test_parallel_write_read_and_write_write_conflicts_are_rejected(right):
    with pytest.raises(Invalid):
        analyze(make_case(node("parallel", {}, put(), right)), REGISTRY)
    with pytest.raises(Invalid):
        analyze(make_case(node("parallel", {}, right, put())), REGISTRY)


@pytest.mark.parametrize("tree,heap", [
    (node("parallel", {}, get(), get("size")), {}),
    (node("parallel", {}, put(), put("flag", key="b")), {("shared", "a"): 7, ("shared", "b"): True}),
    (node("parallel", {}, sequence(put(), get()), sequence(put(key="b"), get("size", key="b"))),
     {("shared", "a"): 7, ("shared", "b"): 7}),
])
def test_parallel_read_sharing_and_disjoint_writes_are_order_independent(tree, heap):
    forward = runner().run(make_case(tree))
    reverse = runner().run(make_case(replace(tree, children=tuple(reversed(tree.children)))))
    assert_passed(forward, heap)
    assert_passed(reverse, heap)
    assert forward.reference.outputs == reverse.reference.outputs


def test_nested_recovery_footprint_is_not_erased_when_exception_effects_are_caught():
    body = sequence(put(), fail())
    protected = recover(body, get("x"))
    info = analyze(make_case(protected), REGISTRY)
    assert not info.contract.raises
    assert info.contract.memory == MemoryEffects({("shared", "a"): Type.INT}, {("shared", "a"): Type.INT})
    with pytest.raises(Invalid):
        analyze(make_case(node("parallel", {}, protected, get())), REGISTRY)


@pytest.mark.parametrize("tree", [sequence(put(), get(default=False)), sequence(put(), put("flag"))])
def test_one_address_cannot_change_type(tree):
    with pytest.raises(Invalid):
        analyze(make_case(tree), REGISTRY)


def test_recovery_reads_heap_writes_from_a_failed_body():
    body = sequence(add(5), put(), fail())
    result = runner().run(make_case(recover(body, get("x"))))
    assert_passed(result, {("shared", "a"): 12})
    assert all(obs.outputs[0]["x"] == 12 for obs in result.natives.values())


def test_unhandled_failure_preserves_completed_writes_in_the_observation():
    calls = ({"x": 1, "flag": False}, {"x": 9, "flag": True})
    result = runner().run(make_case(sequence(node("subgraph", {}, put()), fail()), calls=calls))
    assert_passed(result, {("shared", "a"): 9})
    for obs in (result.reference, *result.natives.values()):
        assert obs.status == "declared_failure"
        assert obs.effects == ["r.1:user"]
        assert obs.outputs == [{"x": 1, "flag": False}]
        assert obs.failed_call == 1


def test_cache_skips_only_actions_without_memory_effects():
    case = make_case(sequence(put(), get(), add()), cache=True, calls=[{"x": 7, "flag": True}] * 5)
    result = runner().run(case)
    assert_passed(result, {("shared", "a"): 7})
    for obs in result.natives.values():
        starts = [event.uid for event in obs.events if isinstance(event, NodeEvent) and event.phase == "start"]
        assert starts.count("r.0") == starts.count("r.1.0") == 5
        assert starts.count("r.1.1") == 1
        assert sum(event.items for event in obs.events if isinstance(event, CacheEvent) and event.operation == "hit") == 4


@pytest.mark.parametrize("fails", [False, True])
def test_reference_oracle_detects_a_dropped_native_write_even_without_a_reader(fails, tmp_path):
    actions = {**ACTIONS, "put": lambda n: lambda state, runtime: {}}
    tree = sequence(put(), fail()) if fails else put()
    case = make_case(tree)
    r = runner(LangGraphBackend(actions=actions))
    result = r.run(case)
    assert result.decision.verdict == "finding"
    assert not result.decision.contract_violations
    assert set(result.decision.reference_differential.values()) == {"heap_mismatch"}
    assert all(obs.heap == {} for obs in result.natives.values())
    _, path = save_finding(result, tmp_path)
    assert r.run(load(path)).decision.reference_differential == result.decision.reference_differential
    report = json.loads(path.read_text())
    assert "format" not in report and "format" not in report["case"]
    assert report["reference"]["heap"] == [{"address": ["shared", "a"], "value": 7}]
    assert Case.from_dict(json.loads(json.dumps(case.to_dict()))) == case


@pytest.mark.parametrize("bad_value", [True, "bad"])
def test_heap_type_violation_is_a_contract_failure(bad_value):
    def bad_put(n):
        def action(state, runtime):
            runtime.store.put((n.params["namespace"],), n.params["key"], {"value": bad_value})
            return {}
        return action
    backend = LangGraphBackend(actions={**ACTIONS, "put": bad_put})
    result = runner(backend).run(make_case(put()))
    assert result.decision.contract_violations == ["langgraph"]
    assert all(obs.status == "schema_violation" for obs in result.natives.values())


@pytest.mark.parametrize("fails", [False, True])
def test_coverage_excludes_heap_inspection_on_normal_and_exceptional_returns(fails):
    pytest.importorskip("coverage")
    from langgraph.store.memory import InMemoryStore

    from agentsmith.coverage import meter as measuring

    case = make_case(sequence(fail(), put()) if fails else put())
    meter = measuring(("langgraph",), "statements")
    # Measured in a worker process, whose coverage the checking process merges.
    r, measuring = replace(runner(), timeout=30), replace(runner(), timeout=30, meter=meter, isolated=True)
    ordinary = r.run(case)
    measured = measuring.run(case)
    assert measured.decision == ordinary.decision
    for name, observation in measured.natives.items():
        baseline = ordinary.natives[name]
        assert (observation.status, observation.outputs, observation.effects, observation.heap, observation.failed_call) == (
            baseline.status, baseline.outputs, baseline.effects, baseline.heap, baseline.failed_call)
        assert observation.heap == ({} if fails else {("shared", "a"): 7})
    source, line = inspect.getsourcelines(InMemoryStore.get)
    filename = str(Path(inspect.getsourcefile(InMemoryStore.get)).resolve())
    executed = set(meter.collector.get_data().lines(filename) or ())
    # Neither workflow executes get; only the result observer reads the heap.
    assert executed.isdisjoint(range(line, line + len(source)))
    measuring.run(make_case(get()))
    assert set(meter.collector.get_data().lines(filename)) & set(range(line, line + len(source)))
