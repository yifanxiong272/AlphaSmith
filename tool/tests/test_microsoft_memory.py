"""Shared resource lifetime and native collection access, not workflow-local state."""

import inspect
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import pytest
from environment import requires


requires("microsoft")

from agent_framework import InMemoryCollection
from test_contracts import add, fail, make_case, node
from test_memory import get, put, sequence
from test_multiframe import configured

from agentsmith.analysis import analyze
from agentsmith.backends.microsoft import MicrosoftBackend
from agentsmith.backends.native import address_key
from agentsmith.backends.reference import ReferenceBackend
from agentsmith.contracts import Type
from agentsmith.execution import observe
from agentsmith.runner import Runner


def checked(case, *, heap, isolated=True):
    result = configured(isolated).run(case)
    assert result.decision.verdict == "passed", result.to_dict()
    observations = (result.reference, *result.natives.values())
    assert all(value.heap == heap for value in observations)
    return observations


@pytest.mark.parametrize("value,dtype,default", [
    (0, Type.INT, 13), (-17, Type.INT, 13),
    (False, Type.BOOL, True), (True, Type.BOOL, False),
    ("", Type.STR, "missing"), ("中文☃", Type.STR, "missing"),
])
@pytest.mark.parametrize("direction", ["into", "out", "siblings"])
def test_typed_heap_crosses_graph_boundaries(value, dtype, default, direction):
    writer, reader = put(), get("x", default)
    if direction in {"out", "siblings"}:
        writer = node("subgraph", {}, writer)
    if direction in {"into", "siblings"}:
        reader = node("subgraph", {}, node("subgraph", {}, reader))
    case = make_case(sequence(writer, reader), schema={"x": dtype}, inputs={"x": value})
    observations = checked(case, heap={("shared", "a"): value})
    assert all(obs.outputs == [{"x": value}] for obs in observations)


@pytest.mark.parametrize("default", [0, 13, False, True, "", "missing"])
def test_missing_reads_do_not_insert(default):
    observations = checked(make_case(get("y", default), schema={}, inputs={}), heap={})
    assert all(obs.outputs == [{"y": default}] for obs in observations)


def test_namespace_isolation_and_overwrite():
    tree = sequence(put(), add(5), put(), get(), get("size", 13, namespace="other"))
    observations = checked(make_case(tree), heap={("shared", "a"): 12})
    assert all(obs.outputs[0]["y"] == 12 and obs.outputs[0]["size"] == 13 for obs in observations)


def test_collection_is_shared_across_five_calls_but_not_cases_or_executions():
    tree = node("subgraph", {}, sequence(get(), put()))
    calls = tuple({"x": value, "flag": False} for value in (4, 4, -2, 8, 8))
    case = make_case(tree, cache=True, calls=calls)
    observations = checked(case, heap={("shared", "a"): 8})
    assert all([value["y"] for value in obs.outputs] == [0, 4, 4, -2, 8] for obs in observations)
    info = analyze(case, configured().registry)
    for _ in range(2):
        observation = observe(MicrosoftBackend(), case, info, 30)
        assert observation.outputs[0]["y"] == 0
        assert observation.heap == {("shared", "a"): 8}


def test_loop_and_choice_observe_the_last_completed_write():
    body = sequence(get("x"), add(), put())
    branch = node("choice", {"predicate": "flag"},
                  node("repeat", {"count": 3}, node("subgraph", {}, body)), get("x"))
    calls = tuple({"x": 0, "flag": flag} for flag in (True, False, True, False, True))
    observations = checked(make_case(branch, calls=calls), heap={("shared", "a"): 9})
    assert all([value["x"] for value in obs.outputs] == [3, 3, 6, 6, 9] for obs in observations)


@pytest.mark.parametrize("shared_reads", [False, True])
def test_parallel_noninterfering_accesses_are_independent_of_branch_order(shared_reads):
    left = get() if shared_reads else sequence(put(), get())
    right = get("size") if shared_reads else sequence(put(key="b"), get("size", key="b"))
    tree = node("parallel", {}, node("subgraph", {}, left), node("subgraph", {}, right))
    heap = {} if shared_reads else {("shared", "a"): 7, ("shared", "b"): 7}
    forward = checked(make_case(tree), heap=heap)
    reverse = checked(make_case(replace(tree, children=tuple(reversed(tree.children)))), heap=heap)
    assert forward[0].outputs == reverse[0].outputs


def test_failure_preserves_completed_private_and_shared_writes_and_call_prefix():
    tree = sequence(node("store", {"src": "x", "dst": "y"}),
                    node("subgraph", {}, put()), fail())
    calls = ({"x": 1, "flag": False}, {"x": 9, "flag": True})
    observations = checked(make_case(tree, calls=calls), heap={("r", "0", "value"): 9, ("shared", "a"): 9})
    for obs in observations:
        assert obs.status == "declared_failure"
        assert obs.failed_call == 1
        assert obs.outputs == [{"x": 1, "flag": False, "y": 1}]


def test_native_collection_receives_each_generated_write(monkeypatch):
    writes = []
    original = InMemoryCollection.upsert

    async def upsert(self, records, **kwargs):
        writes.extend(records)
        assert kwargs == {"generate_vectors": False}
        return await original(self, records, **kwargs)

    monkeypatch.setattr(InMemoryCollection, "upsert", upsert)
    case = make_case(node("subgraph", {}, sequence(put(), get())), cache=True, calls=[{"x": 7, "flag": True}] * 5)
    checked(case, heap={("shared", "a"): 7}, isolated=False)
    assert writes == [{"address": address_key(("shared", "a")), "value": 7}] * 5


@pytest.mark.parametrize("fails", [False, True])
def test_final_heap_comes_from_native_storage_not_a_successful_write_log(monkeypatch, fails):
    async def drop_write(self, records, **kwargs):
        return [record["address"] for record in records]

    monkeypatch.setattr(InMemoryCollection, "upsert", drop_write)
    tree = sequence(put(), fail()) if fails else put()
    registry = configured().registry
    runner = Runner(registry, (MicrosoftBackend(),), ReferenceBackend(), 30)
    result = runner.run(make_case(tree))
    assert result.decision.verdict == "finding"
    assert result.decision.reference_differential == {"microsoft-agent-framework": "heap_mismatch"}
    assert result.natives["microsoft-agent-framework"].heap == {}


@pytest.mark.parametrize("bad_value", [True, "bad"])
def test_native_heap_types_are_checked_even_without_a_reader(monkeypatch, bad_value):
    original = InMemoryCollection.upsert

    async def corrupt(self, records, **kwargs):
        return await original(self, [{**record, "value": bad_value} for record in records], **kwargs)

    monkeypatch.setattr(InMemoryCollection, "upsert", corrupt)
    registry = configured().registry
    result = Runner(registry, (MicrosoftBackend(),), ReferenceBackend(), 30).run(make_case(put()))
    assert result.decision.contract_violations == ["microsoft-agent-framework"]
    assert result.natives["microsoft-agent-framework"].status == "schema_violation"


@pytest.mark.parametrize("fails", [False, True])
def test_native_heap_observation_is_outside_implementation_measurement(fails):
    coverage = pytest.importorskip("coverage")
    meter = coverage.Coverage(data_file=None, include=["*/agent_framework/*"])
    @contextmanager
    def collect():
        meter.start()
        try:
            yield
        finally:
            meter.stop()

    registry = configured().registry

    def observed(case):
        return observe(MicrosoftBackend(), case, analyze(case, registry), 30, scope=collect)
    observation = observed(make_case(sequence(put(), fail()) if fails else put()))
    assert observation.heap == {("shared", "a"): 7}, observation
    method = InMemoryCollection.get
    source, line = inspect.getsourcelines(method)
    filename = str(Path(inspect.getsourcefile(method)).resolve())
    lines = set(range(line, line + len(source)))
    assert set(meter.get_data().lines(filename) or ()).isdisjoint(lines)
    assert observed(make_case(get())).status == "ok"
    assert set(meter.get_data().lines(filename) or ()) & lines


def test_private_cells_are_read_back_from_native_checkpoints_of_nested_workflows(monkeypatch):
    from agent_framework import InMemoryCheckpointStorage

    loads = []
    original = InMemoryCheckpointStorage.load

    async def load(self, checkpoint_id):
        loads.append(checkpoint_id)
        return await original(self, checkpoint_id)

    monkeypatch.setattr(InMemoryCheckpointStorage, "load", load)
    tree = node("subgraph", {}, sequence(node("subgraph", {}, node("store", {"src": "x", "dst": "y"})), fail()))
    calls = ({"x": 3, "flag": False}, {"x": 5, "flag": True})
    observations = checked(make_case(tree, calls=calls), heap={("r", "0", "0", "0", "value"): 5}, isolated=False)
    assert loads, "the heap must be read from the framework's checkpoint, not mirrored by the adapter"
    for obs in observations:
        assert obs.status == "declared_failure" and obs.failed_call == 1
