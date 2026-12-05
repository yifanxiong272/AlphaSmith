"""The validation boundary: any malformed case is Invalid, never a crash of the analyzer."""

import json
from random import Random

import pytest

from agentsmith.analysis import analyze
from agentsmith.contracts import Invalid, Type
from agentsmith.generation import generate
from agentsmith.ir import Case
from agentsmith.specs.core import REGISTRY


JUNK = (None, [], {}, [{}], [[]], {"x": 1}, {"var": 3}, {"var": "nope"}, 1.5, "", "zz", True, -1, 2**70, [1, "a"])


def slots(value, path=()):
    """Every position inside a JSON value, as a path from its root."""
    yield path
    if isinstance(value, dict):
        for key, item in value.items():
            yield from slots(item, (*path, key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from slots(item, (*path, index))


def replaced(value, path, junk):
    if not path:
        return junk
    copy = json.loads(json.dumps(value))
    parent = copy
    for step in path[:-1]:
        parent = parent[step]
    parent[path[-1]] = junk
    return copy


def test_malformed_cases_are_invalid_never_a_crash():
    rng, registry = Random(0), REGISTRY
    for seed in range(40):
        data = generate(registry, seed, 12, 4).to_dict()
        positions = list(slots(data))
        for _ in range(60):
            mutated = replaced(data, rng.choice(positions), rng.choice(JUNK))
            try:
                analyze(Case.from_dict(mutated), registry)
            except Invalid:
                pass
            except Exception as exc:
                raise AssertionError(f"{type(exc).__name__}: {exc}\n{json.dumps(mutated)[:600]}") from exc


def eight_turns():
    tool = lambda k: {"params": {"p0": "int"}, "defaults": {}, "body": {"op": "add", "args": [{"var": "p0"}, k]}}
    agent = {"tools": [{"name": f"t{i}", "definition": tool(i)} for i in range(3)], "interceptor": "none",
             "prompt": ["x"], "dst": "answer"}
    turns = [[{"id": f"c{t}_{j}", "name": f"t{j}", "args": {"p0": t}} for j in range(3)] for t in range(8)]
    answer = [{"call": f"c{t}_{j}"} for t in range(8) for j in range(3)] + [{"field": "x"}]
    return agent, {"turns": turns, "answer": answer}


def test_generation_budgets_are_not_legality_bounds():
    from agentsmith.models import MAX_TURNS, check_script, valid_agent
    agent, script = eight_turns()  # Three tools, eight turns of three calls, a long answer.
    assert valid_agent(agent, {"x": Type.INT}) and len(script["turns"]) == MAX_TURNS
    check_script(script, agent)
    with pytest.raises(Invalid):
        check_script({**script, "turns": script["turns"] + script["turns"][:1]}, agent)


def test_generated_cases_survive_a_sorted_json_round_trip():
    """Saved reports sort their keys; a parameter domain that depends on earlier parameters must not care."""
    for seed in range(300):
        case = generate(REGISTRY, seed, 12, 4)
        reloaded = Case.from_dict(json.loads(json.dumps(case.to_dict(), sort_keys=True)))
        analyze(reloaded, REGISTRY)
        assert reloaded == case
