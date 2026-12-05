"""Generated definitions, real binding, native execution, and oracle sensitivity."""

import copy
import inspect
import json
from collections import Counter
from random import Random

import pytest
from test_contracts import add, fail, make_case, node, recover

from agentsmith.analysis import analyze
from agentsmith.backends.langgraph import LangGraphBackend
from agentsmith.backends.langgraph.tools import materialize_tool
from agentsmith.backends.reference import ReferenceBackend
from agentsmith.contracts import Invalid, Type
from agentsmith.generation import generate
from agentsmith.ir import Case, OpSpec, SampledDomain
from agentsmith.runner import Runner
from agentsmith.specs.core import REGISTRY, pure
from agentsmith.tools import (FAILING, FUNCTIONS, ToolFailure, arguments, build_callable, evaluate, generate_call,
                              infer_call, run)


def call(op="add", dtype="int", default=1, dst="x"):
    return {"tool": {"params": {"p0": dtype, "p1": dtype}, "defaults": {"p1": default},
                     "body": {"op": op, "args": [{"var": "p0"}, {"var": "p1"}]}},
            "args": {"p0": {"var": "x"}}, "dst": dst}


@pytest.mark.parametrize("op,dtype,default,value,expected", [
    ("add", "int", 3, 7, 10),
    ("add", "int", 0, -2, -2),
    ("concat", "str", "", "中文\n", "中文\n"),
    ("eq", "bool", False, True, False),
])
def test_defaults_reach_a_real_signature_and_native_apis(op, dtype, default, value, expected):
    c = call(op, dtype, default)
    fn = build_callable(c["tool"])
    assert inspect.signature(fn).parameters["p1"].default == default
    assert arguments(c["args"], {"x": value}) == {"p0": value}
    assert evaluate(c, {"x": value}) == {"x": expected}
    tool = materialize_tool(c["tool"], "test_tool")
    assert tool.invoke({"p0": value}) == expected
    # Explicit false/zero/empty values must not be confused with absence.
    c["args"]["p1"] = value
    assert tool.invoke(arguments(c["args"], {"x": value})) == evaluate(c, {"x": value})["x"]


@pytest.mark.parametrize("mutate", [
    lambda c: c["args"].clear(),
    lambda c: c["args"].update(p0=True),
    lambda c: c["args"].update(extra=1),
    lambda c: c["args"].update(p0={"var": "missing"}),
    lambda c: c["tool"]["defaults"].update(p1="bad"),
    lambda c: c["tool"]["defaults"].update(p2=1),
    lambda c: c["tool"]["body"].update(op="unknown"),
    lambda c: c["tool"]["body"].update(args=[{"var": "p0"}, True]),
    lambda c: c["tool"]["params"].update(p2="int"),
    lambda c: c.update(dst=""),
])
def test_invalid_definitions_and_bindings_are_not_framework_findings(mutate):
    c = call()
    mutate(c)
    with pytest.raises(Invalid):
        infer_call(c, {"x": Type.INT, "flag": Type.BOOL})


def test_same_parameter_can_appear_twice():
    c = call()
    del c["tool"]["params"]["p1"]
    c["tool"]["defaults"].clear()
    c["tool"]["body"]["args"] = [{"var": "p0"}] * 2
    assert infer_call(c, {"x": Type.INT}).outputs == {"x": Type.INT}
    assert build_callable(c["tool"])(p0=7) == 14
    assert evaluate(c, {"x": 7}) == {"x": 14}


def test_synthesized_tools_cover_signatures_and_round_trip():
    schema = {"x": Type.INT, "flag": Type.BOOL, "text": Type.STR}
    state = {"x": -7, "flag": False, "text": "中文☃"}
    seen, arities, constants, omitted, repeated = set(), set(), set(), False, False
    for seed in range(200):
        c = generate_call(Random(seed), schema)
        saved = json.loads(json.dumps(c))
        assert c == saved
        assert infer_call(saved, schema) == infer_call(c, schema)
        body = c["tool"]["body"]
        seen.add(body["op"])
        arities.add(len(c["tool"]["params"]))
        if not c["tool"]["params"]:
            constants.add(body["op"])
            assert not c["args"] and not c["tool"]["defaults"]
            assert not infer_call(c, schema).inputs
        omitted |= bool(c["tool"]["defaults"].keys() - c["args"].keys())
        repeated |= len(body["args"]) == 2 and body["args"][0] == body["args"][1]
        fn = build_callable(c["tool"])
        assert {c["dst"]: fn(**arguments(c["args"], state))} == evaluate(c, state)
        tool = materialize_tool(c["tool"], "test_tool")
        assert tool.invoke(arguments(c["args"], state)) == evaluate(c, state)[c["dst"]]
    assert seen == set(FUNCTIONS) - FAILING  # A tool the program invokes itself never fails.
    from agentsmith.tools import ToolFailure, registrations, run
    guards = [tool["definition"] for seed in range(50) for tool in registrations(Random(seed), schema)
              if tool["definition"]["body"]["op"] == "guard"]
    assert guards  # Tools a model calls may fail, natively as in the reference.
    for definition in guards:
        for value in (-3, 0, 4):
            args = dict.fromkeys(definition["params"], value)
            try:
                expected = run(definition, args)
            except ToolFailure:
                with pytest.raises(ToolFailure):
                    build_callable(definition)(**args)
            else:
                assert build_callable(definition)(**args) == expected
    assert arities == {0, 1, 2}
    assert constants == set(FUNCTIONS) - FAILING
    assert omitted and repeated


@pytest.mark.parametrize("op,operands,expected", [
    ("add", [0, 0], 0), ("sub", [1, 2], -1), ("lt", [1, 2], True),
    ("eq", ["", ""], True), ("not", [True], False), ("concat", ["", "中文"], "中文"),
    ("render", [-7], "-7"), ("length", ["☃中"], 2),
])
def test_zero_argument_tools_bind_and_execute_without_dummy_inputs(op, operands, expected):
    c = {"tool": {"params": {}, "defaults": {}, "body": {"op": op, "args": operands}},
         "args": {}, "dst": "result"}
    contract = infer_call(c, {})
    assert contract.inputs == {} and not contract.raises
    assert contract.outputs["result"].accepts(expected)
    fn = build_callable(c["tool"])
    assert not inspect.signature(fn).parameters
    assert fn() == expected
    assert evaluate(c, {}) == {"result": expected}
    tool = materialize_tool(c["tool"], "constant_tool")
    assert tool.invoke({}) == expected


def test_synthesis_reports_an_empty_destination_domain_as_invalid():
    from agentsmith.contracts import NAMES
    available, invalid = dict.fromkeys(NAMES, Type.INT), 0
    for seed in range(100):
        try:
            generate_call(Random(seed), available)
        except Invalid:
            invalid += 1
    assert invalid


def test_structured_domains_are_generic_and_replay_checks_membership():
    spec = OpSpec("custom", {"config": SampledDomain(lambda rng, c: {"value": rng.randrange(5)},
                      lambda v, c: isinstance(v, dict) and set(v) == {"value"} and type(v["value"]) is int)},
                  lambda c, n, _: pure({}, {"y": Type.INT}))
    registry = {"custom": spec}
    case = generate(registry, 0)
    assert Case.from_dict(json.loads(json.dumps(case.to_dict()))) == case
    analyze(case, registry)
    case.program.root.params["config"]["value"] = "bad"
    with pytest.raises(Invalid):
        analyze(case, registry)


@pytest.mark.parametrize("shape", ["atom", "sequence", "parallel", "subgraph", "handler"])
@pytest.mark.parametrize("constant", [False, True])
def test_generated_tool_composes_and_uses_the_native_tool_api(monkeypatch, shape, constant):
    from langchain_core.tools import StructuredTool
    counts = Counter()
    invoke = StructuredTool.invoke

    def wrapped(self, args, *a, **kw):
        counts["invoke"] += 1
        assert "p1" not in args  # Adapter must not pre-bind a default.
        return invoke(self, args, *a, **kw)

    monkeypatch.setattr(StructuredTool, "invoke", wrapped)
    definition = call()
    if constant:
        definition = {"tool": {"params": {}, "defaults": {}, "body": {"op": "add", "args": [7, 1]}},
                      "args": {}, "dst": "x"}
    leaf = node("invoke", {"call": definition})
    tree = {"atom": leaf, "sequence": node("sequence", {}, leaf, add()),
            "parallel": node("parallel", {}, leaf, node("assign", {"dst": "y", "value": 13})),
            "subgraph": node("subgraph", {}, leaf), "handler": recover(fail(), leaf)}[shape]
    case = make_case(tree, cache=True)
    original = copy.deepcopy(case)
    result = Runner(REGISTRY, (LangGraphBackend(),), ReferenceBackend(), isolated=False).run(case).to_dict()
    assert result["verdict"] == "passed", result
    assert counts == {"invoke": 1}
    assert case == original
    uid = next(n.uid for n in case.program.root.walk() if n.op == "invoke")
    role = "handler" if shape == "handler" else "node"
    for observation in result["natives"].values():
        entries = [event for event in observation["events"]
                   if event["kind"] == "node" and event["uid"] == uid and event["phase"] == "start"]
        assert [e["role"] for e in entries] == [role]


def test_reference_detects_a_silent_default_binding_fault(monkeypatch):
    from langchain_core.tools import StructuredTool
    original = StructuredTool.invoke

    def faulty(self, args, *a, **kw):
        return original(self, {**args, "p1": 0}, *a, **kw)

    monkeypatch.setattr(StructuredTool, "invoke", faulty)
    result = Runner(REGISTRY, (LangGraphBackend(),), ReferenceBackend()).run(
        make_case(node("invoke", {"call": call(default=3)}))).to_dict()
    assert result["verdict"] == "finding"
    assert result["contract_violations"] == []
    assert "differential" not in result
    assert set(result["reference_differential"].values()) == {"output_mismatch"}


def test_native_payload_does_not_call_reference_functions(monkeypatch):
    c = call()
    fn = build_callable(c["tool"])
    monkeypatch.setitem(FUNCTIONS, "add", ((int, int), int, lambda a, b: -999))
    assert evaluate(c, {"x": 7}) == {"x": -999}
    assert fn(p0=7) == 8


def test_a_model_without_any_possible_answer_field_is_rejected_not_crashed():
    from random import Random

    from agentsmith.contracts import NAMES, Invalid
    from agentsmith.models import generate_agent
    with pytest.raises(Invalid):
        generate_agent(Random(0), dict.fromkeys(NAMES, Type.INT))


def test_only_tools_a_model_calls_may_fail_and_in_any_turns():
    from agentsmith.contracts import Invalid
    from agentsmith.models import check_script
    from agentsmith.tools import infer_call
    guard = {"params": {"p0": "int"}, "defaults": {}, "body": {"op": "guard", "args": [{"var": "p0"}]}}
    with pytest.raises(Invalid, match="cannot fail"):
        infer_call({"tool": guard, "args": {"p0": {"var": "x"}}, "dst": "x"}, {"x": Type.INT})
    agent = {"tools": [{"name": "t3", "definition": guard}], "interceptor": "none", "prompt": [], "dst": "label"}
    turns = {"turns": [[{"id": f"c{i}", "name": "t3", "args": {"p0": value}}] for i, value in enumerate((3, -1, -2, -3))],
             "answer": []}
    check_script(turns, agent)  # Failing calls in consecutive turns.


@pytest.mark.parametrize("name, op, value", [("len", "length", "abc"), ("str", "render", 7), ("failed", "guard", -1)])
def test_a_tool_may_be_registered_under_the_name_of_a_helper_its_body_calls(name, op, value):
    definition = {"params": {"p0": "str" if op == "length" else "int"}, "defaults": {},
                  "body": {"op": op, "args": [{"var": "p0"}]}}
    function = build_callable(definition, name)
    assert function.__name__ == name
    if op == "guard":  # The body calls `failed` for a negative argument.
        with pytest.raises(ToolFailure):
            function(p0=value)
    else:
        assert function(p0=value) == run(definition, {"p0": value})
