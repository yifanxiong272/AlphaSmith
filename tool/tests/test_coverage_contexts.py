"""The context meter: what is an edge, what is its context, and a missing measurement is not an empty one."""
import asyncio
import os

import pytest

from agentsmith.coverage import contexts
from agentsmith.coverage.contexts import Contexts


@pytest.fixture
def traced(tmp_path, monkeypatch):
    monkeypatch.setattr(contexts, "ROOTS", (str(tmp_path) + os.sep,))

    def compiled(source):
        namespace = {"__name__": "package.sample", "asyncio": asyncio}
        exec(compile(source, str(tmp_path / "package/sample.py"), "exec"), namespace)
        return namespace["sample"], Contexts({"package": ("package/",)})
    return compiled


@pytest.mark.parametrize("end", ["exhaust", "close", "throw"])
def test_generator_suspension_is_not_exit_but_closing_or_throwing_is(traced, end):
    sample, meter = traced("def sample():\n    yield None\n    yield 2\n")
    with meter.execution():
        iterator = sample()
        next(iterator)
        assert not any(after == -1 for _, _, after in meter.seen)
        if end == "exhaust":
            list(iterator)
        elif end == "close":
            iterator.close()
        else:
            with pytest.raises(ValueError):
                iterator.throw(ValueError())
    arcs = {(before, after) for _, before, after in meter.seen}
    assert arcs == ({(-1, 2), (2, 3), (3, -1)} if end == "exhaust" else {(-1, 2), (2, -1)})


def test_awaiting_twice_on_one_line_does_not_create_exit_edges(traced):
    sample, meter = traced("async def sample():\n    await asyncio.sleep(0); await asyncio.sleep(0)\n    return 2\n")
    with meter.execution():
        asyncio.run(sample())
    arcs = {(before, after) for _, before, after in meter.seen}
    assert (2, -1) not in arcs and (3, -1) in arcs


def test_an_edge_reached_from_two_call_sites_is_one_edge_in_two_contexts(traced):
    sample, meter = traced("def leaf():\n    return 1\n\ndef sample():\n    leaf()\n    leaf()\n")
    with meter.execution():
        sample()
    meter.merge(meter.executed())
    in_leaf = [(chain, before, after) for chain, before, after in meter.seen if chain[0].endswith(":leaf")]
    assert len({(before, after) for _, before, after in in_leaf}) * 2 == len(in_leaf)
    counts = meter.snapshot()
    assert counts["contexts"] == counts["edges"] + len(in_leaf) // 2


def test_a_missing_measurement_is_not_an_execution_that_covered_nothing(traced):
    _, meter = traced("def sample():\n    return 1\n")
    meter.merge({})
    assert meter.snapshot() == {"executions": 0, "edges": 0, "contexts": 0}
    meter.merge({"edges": set()})
    assert meter.snapshot(detail=True) == {"executions": 1, "edges": 0, "contexts": 0, "growth": [(0, 0)]}
