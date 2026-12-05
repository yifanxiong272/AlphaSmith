"""Exact same-case differential execution across active frameworks."""

from dataclasses import replace

import pytest
from environment import requires


requires("microsoft")

from agent_framework import FunctionTool, WorkflowBuilder
from pydantic import BaseModel
from test_contracts import add, fail, first_call, make_case, node, recover, with_calls

from agentsmith.backends.catalog import select
from agentsmith.backends.langgraph import LangGraphBackend
from agentsmith.backends.microsoft import MicrosoftBackend
from agentsmith.backends.reference import ReferenceBackend
from agentsmith.contracts import Type
from agentsmith.generation import generate
from agentsmith.ir import Node
from agentsmith.runner import Runner
from agentsmith.specs.core import REGISTRY


def configured(isolated=True):
    backends, registry = select(("langgraph", "microsoft"), REGISTRY)
    return Runner(registry, backends, ReferenceBackend(), 30, isolated=isolated)


def test_common_registry_is_the_exact_implemented_intersection():
    runner = configured()
    assert tuple(runner.registry) == (
        "add", "assign", "render", "length", "invoke", "model", "request", "store", "put", "get", "fail", "flaky",
        "sequence", "recover", "subgraph", "parallel", "choice", "repeat", "loop", "map", "retry",
    )
    assert [backend.name for backend in runner.backends] == ["langgraph", "microsoft-agent-framework"]
    result = runner.run(make_case(add(), flag=False))
    assert set(result.natives) == {"langgraph", "microsoft-agent-framework"}
    assert result.decision.framework_differential == {"langgraph~microsoft-agent-framework": "passed"}


def test_generated_workflows_match_reference_and_each_other():
    runner = configured()
    for seed in range(24):
        case = generate(runner.registry, seed, 12, 5)
        initial = first_call(case)
        result = runner.run(with_calls(case, (initial, {**initial, "flag": not initial["flag"]})))
        if result.decision.verdict == "invalid":  # Arithmetic past 64 bits: not a valid input.
            assert result.reference.status == "out_of_range"
            continue
        assert result.decision.verdict == "passed", result.to_dict()
        assert set(result.checks) == {"contract", "reference", "cross_framework"}
        assert result.decision.framework_differential
        assert set(result.decision.framework_differential.values()) == {"passed"}


def test_stateful_node_private_heap_matches_across_five_calls():
    calls = tuple({"x": value, "flag": bool(value % 2)} for value in (1, -2, 7, 0, 9))
    result = configured().run(make_case(node("store", {"src": "x", "dst": "y"}), calls=calls))
    assert result.decision.verdict == "passed", result.to_dict()
    assert set(result.decision.framework_differential.values()) == {"passed"}
    assert all(observation.heap == {("r", "value"): 9}
               for observation in (result.reference, *result.natives.values()))


def test_native_choice_routes_each_call_once():
    root = Node("choice", {"predicate": "flag"}, (
        Node("assign", {"dst": "x", "value": 13}, uid="r.0"),
        Node("assign", {"dst": "x", "value": -7}, uid="r.1"),
    ))
    case = make_case(root, calls=({"x": 0, "flag": True}, {"x": 0, "flag": False}))
    result = configured().run(case)
    assert result.decision.verdict == "passed", result.to_dict()
    assert set(result.natives) == {"langgraph", "microsoft-agent-framework"}
    assert len(result.decision.framework_differential) == 1
    assert all(observation.outputs == [
        {"x": 13, "flag": True}, {"x": -7, "flag": False},
    ] for observation in (result.reference, *result.natives.values()))


def test_native_choice_passes_on_what_only_the_other_branch_writes():
    root = Node("choice", {"predicate": "flag"}, (
        Node("assign", {"dst": "x", "value": 13}, uid="r.0"),
        Node("assign", {"dst": "y", "value": -7}, uid="r.1"),
    ))
    case = make_case(root, schema={"x": Type.INT, "y": Type.INT, "flag": Type.BOOL},
                     calls=({"x": 0, "y": 1, "flag": True}, {"x": 0, "y": 1, "flag": False}))
    result = configured().run(case)
    assert result.decision.verdict == "passed", result.to_dict()
    assert all(observation.outputs == [
        {"x": 13, "y": 1, "flag": True}, {"x": 0, "y": -7, "flag": False},
    ] for observation in (result.reference, *result.natives.values()))


@pytest.mark.parametrize("flag", (True, False))
def test_native_recovery_passes_on_what_only_one_child_writes(flag):
    body = node("sequence", {}, node("assign", {"dst": "y", "value": 13}), fail())  # Fails when flag holds.
    case = make_case(recover(body, add(5)), schema={"x": Type.INT, "y": Type.INT, "flag": Type.BOOL},
                     inputs={"x": 7, "y": 0, "flag": flag})
    result = configured().run(case)
    assert result.decision.verdict == "passed", result.to_dict()
    expected = {"x": 12, "y": 0, "flag": True} if flag else {"x": 7, "y": 13, "flag": False}
    assert all(observation.outputs == [expected] for observation in (result.reference, *result.natives.values()))


@pytest.mark.parametrize("routing", MicrosoftBackend.options["microsoft.routing"])
def test_choice_lowering_propagates_to_nested_compilers_and_rejoins_once(monkeypatch, routing):
    native_routes = []
    original_edge = WorkflowBuilder.add_edge
    original_switch = WorkflowBuilder.add_switch_case_edge_group

    def edge(self, source, target, condition=None):
        if condition is not None:
            native_routes.append("conditional")
        return original_edge(self, source, target, condition=condition)

    def switch(self, *args, **kwargs):
        native_routes.append("switch")
        return original_switch(self, *args, **kwargs)

    monkeypatch.setattr(WorkflowBuilder, "add_edge", edge)
    monkeypatch.setattr(WorkflowBuilder, "add_switch_case_edge_group", switch)
    flip = node("invoke", {"call": {
        "tool": {"params": {"p0": "bool"}, "defaults": {},
                 "body": {"op": "not", "args": [{"var": "p0"}]}},
        "args": {"p0": {"var": "flag"}}, "dst": "flag"}})
    # The selected branch changes the predicate before the common continuation.
    branch = node("choice", {"predicate": "flag"},
                  node("sequence", {}, flip, add()), node("sequence", {}, flip, add(5)))
    tree = node("repeat", {"count": 3}, node("subgraph", {},
                node("sequence", {}, branch, add())))
    calls = tuple({"x": 7, "flag": flag} for flag in (True, False, True, False, True))
    case = make_case(tree, calls=calls, config={"microsoft.routing": routing})
    runner = Runner(configured().registry, (MicrosoftBackend(),), ReferenceBackend(), 30, isolated=False)
    result = runner.run(case)
    assert result.decision.verdict == "passed", result.to_dict()
    expected = [{"x": 17 if value["flag"] else 21, "flag": not value["flag"]} for value in calls]
    assert result.natives["microsoft-agent-framework"].outputs == result.reference.outputs == expected
    assert native_routes == {"switch-case": ["switch"], "conditional-edges": ["conditional"] * 2, "targeted": []}[routing]


@pytest.mark.parametrize("flag", [False, True])
def test_choice_failure_only_escapes_when_its_branch_is_selected(flag):
    result = configured().run(make_case(node("choice", {"predicate": "flag"}, fail(), add()), flag=flag))
    assert result.decision.verdict == "passed", result.to_dict()
    for observation in (result.reference, *result.natives.values()):
        assert observation.status == ("declared_failure" if flag else "ok")
        assert observation.outputs == ([] if flag else [{"x": 8, "flag": False}])


@pytest.mark.parametrize("count", [1, 2, 3])
def test_repeat_resets_on_every_entry_and_public_call(count):
    tree = node("repeat", {"count": count},
                node("subgraph", {}, node("repeat", {"count": 2}, add())))
    calls = tuple({"x": x, "flag": False} for x in (7, -2, 7, 0, 19))
    result = configured().run(make_case(tree, calls=calls))
    assert result.decision.verdict == "passed", result.to_dict()
    expected = [{**value, "x": value["x"] + 2 * count} for value in calls]
    assert all(observation.outputs == expected
               for observation in (result.reference, *result.natives.values()))


@pytest.mark.parametrize("outer_repeat", [False, True])
def test_repeat_and_parallel_keep_independent_counters_and_rejoin(outer_repeat):
    tree = node("parallel", {}, node("repeat", {"count": 2}, add()),
                node("repeat", {"count": 3}, node("subgraph", {}, add(5, "y"))))
    if outer_repeat:
        tree = node("repeat", {"count": 3}, tree)
    inputs = {"x": 1, "y": 10}
    case = make_case(tree, schema={"x": Type.INT, "y": Type.INT}, calls=(inputs,) * 5)
    result = configured().run(case)
    assert result.decision.verdict == "passed", result.to_dict()
    count = 3 if outer_repeat else 1
    expected = [{"x": 1 + 2 * count, "y": 10 + 15 * count}] * 5
    assert all(observation.outputs == expected
               for observation in (result.reference, *result.natives.values()))


def test_repeat_choice_reads_each_iterations_updated_predicate():
    flip = node("invoke", {"call": {
        "tool": {"params": {"p0": "bool"}, "defaults": {},
                 "body": {"op": "not", "args": [{"var": "p0"}]}},
        "args": {"p0": {"var": "flag"}}, "dst": "flag"}})
    branch = node("choice", {"predicate": "flag"}, add(1), add(5))
    tree = node("repeat", {"count": 3}, node("sequence", {}, branch, flip))
    calls = tuple({"x": 7, "flag": flag} for flag in (True, False, True, False, True))
    result = configured().run(make_case(tree, calls=calls))
    assert result.decision.verdict == "passed", result.to_dict()
    expected = [{"x": 14 if value["flag"] else 18, "flag": not value["flag"]} for value in calls]
    assert all(observation.outputs == expected
               for observation in (result.reference, *result.natives.values()))


def test_nested_repeat_can_exceed_the_frameworks_default_step_limit():
    tree = add()
    for _ in range(5):
        tree = node("repeat", {"count": 3}, tree)
    calls = ({"x": 7, "flag": False}, {"x": 0, "flag": False})
    result = configured().run(make_case(tree, calls=calls))
    assert result.decision.verdict == "passed", result.to_dict()
    assert all(observation.outputs == [{**value, "x": value["x"] + 243} for value in calls]
               for observation in (result.reference, *result.natives.values()))


def test_later_loop_failure_preserves_call_prefix_and_completed_heap_writes():
    switch = node("invoke", {"call": {
        "tool": {"params": {"p0": "bool"}, "defaults": {},
                 "body": {"op": "not", "args": [{"var": "p0"}]}},
        "args": {"p0": {"var": "proceed"}}, "dst": "flag"}})
    body = node("sequence", {}, fail(), node("sequence", {},
                node("store", {"src": "x", "dst": "y"}), switch))
    inputs = {"x": 7, "flag": False, "proceed": True}
    case = make_case(node("repeat", {"count": 3}, body),
                     schema={"x": Type.INT, "flag": Type.BOOL, "proceed": Type.BOOL},
                     calls=(inputs, {**inputs, "x": 19, "proceed": False}))
    result = configured().run(case)
    assert result.decision.verdict == "passed", result.to_dict()
    for observation in (result.reference, *result.natives.values()):
        assert observation.status == "declared_failure"
        assert observation.failed_call == 1
        assert observation.effects == ["r.0.0:user"]
        assert observation.outputs == [{**inputs, "y": 7}]
        assert observation.heap == {("r", "0", "1", "0", "value"): 19}


@pytest.mark.parametrize("binding_mode", MicrosoftBackend.options["microsoft.tool_arguments"])
def test_microsoft_tool_ops_use_native_function_tools(monkeypatch, binding_mode):
    invoked = []
    original = FunctionTool.invoke

    async def observe(self, *args, **kwargs):
        invoked.append((self.name, isinstance(kwargs["arguments"], BaseModel)))
        return await original(self, *args, **kwargs)

    monkeypatch.setattr(FunctionTool, "invoke", observe)
    root = Node("sequence", children=(
        Node("invoke", {"call": {
            "tool": {"params": {"p0": "int"}, "defaults": {},
                     "body": {"op": "add", "args": [{"var": "p0"}, 2]}},
            "args": {"p0": {"var": "x"}}, "dst": "y",
        }}, uid="r.0"),
        Node("invoke", {"call": {
            "tool": {"params": {"p0": "int"}, "defaults": {},
                     "body": {"op": "add", "args": [{"var": "p0"}, 1]}},
            "args": {"p0": {"var": "y"}}, "dst": "x",
        }}, uid="r.1"),
    ))
    case = make_case(root, inputs={"x": 4, "flag": False}, config={"microsoft.tool_arguments": binding_mode})
    result = configured(isolated=False).run(case)
    assert result.decision.verdict == "passed", result.to_dict()
    model = binding_mode == "model"
    assert invoked == [("tool_r_0", model), ("tool_r_1", model)]


@pytest.mark.parametrize("dtype,op,default,binding,expected", [
    ("int", "add", 9, None, 10),
    ("int", "add", 9, 0, 1),
    ("bool", "not", True, None, False),
    ("bool", "not", True, False, True),
    ("str", "concat", "α\n", None, "α\n!"),
    ("str", "concat", "fallback", "", "!"),
    ("str", "concat", "fallback", "雪\t", "雪\t!"),
    (None, "add", None, None, 3),
])
@pytest.mark.parametrize("binding_mode", MicrosoftBackend.options["microsoft.tool_arguments"])
def test_model_arguments_preserve_native_defaults_in_nested_reused_tools(
        monkeypatch, dtype, op, default, binding, expected, binding_mode):
    supplied = {} if binding is None else {"p0": binding}
    operands = ([{"var": "p0"}] + ([] if op == "not" else [1 if dtype == "int" else "!"])
                if dtype else [1, 2])
    call = {"tool": {"params": {"p0": dtype} if dtype else {},
                     "defaults": {"p0": default} if dtype else {},
                     "body": {"op": op, "args": operands}}, "args": supplied, "dst": "result"}
    calls = tuple({"x": value, "flag": bool(value % 2)} for value in (0, -1, 7, 0, 9))
    case = make_case(node("subgraph", {}, node("repeat", {"count": 2}, node("invoke", {"call": call}))), calls=calls,
                     config={"microsoft.tool_arguments": binding_mode})
    prepared = []
    original = FunctionTool._prepare_arguments

    def prepare(self, arguments):
        model = isinstance(arguments, BaseModel)
        if model:
            assert isinstance(arguments, self.input_model)
            assert arguments.model_fields_set == set(supplied)
        value = original(self, arguments)
        # Neither representation may expand omitted defaults before Python binding.
        assert value == supplied
        prepared.append(model)
        return value

    monkeypatch.setattr(FunctionTool, "_prepare_arguments", prepare)
    result = configured(isolated=False).run(case)
    assert result.decision.verdict == "passed", result.to_dict()
    for observation in (result.reference, *result.natives.values()):
        assert observation.outputs == [{**value, "result": expected} for value in calls]
    assert prepared == [binding_mode == "model"] * 10
    assert result.decision.framework_differential == {"langgraph~microsoft-agent-framework": "passed"}


def request(dst="y"):
    return node("request", {"dst": dst})


@pytest.mark.parametrize("tree", [
    request(),
    node("repeat", {"count": 3}, node("sequence", {}, request(), add())),
    node("parallel", {}, request(), request("size")),
    node("subgraph", {}, node("sequence", {}, add(), node("subgraph", {}, request()))),
    node("repeat", {"count": 3}, node("subgraph", {}, node("parallel", {}, request(), node("assign", {"dst": "size", "value": 13})))),
    node("parallel", {}, node("subgraph", {}, request()), node("subgraph", {}, node("repeat", {"count": 2}, request("size")))),
    node("choice", {"predicate": "flag"}, request(), node("assign", {"dst": "y", "value": 13})),
    node("repeat", {"count": 3}, node("subgraph", {}, node("sequence", {},
         node("repeat", {"count": 3}, request()), node("subgraph", {}, node("repeat", {"count": 2}, add()))))),
], ids=["atom", "loop", "parallel", "nested", "loop-subgraph-parallel", "parallel-subgraphs", "choice",
        "pauses-reactivate-enclosing-workflows"])
def test_native_request_info_pauses_match_reference_and_langgraph(tree, monkeypatch):
    from agent_framework import WorkflowContext

    native, original = [], WorkflowContext.request_info

    async def recorded(self, data, response_type, **kwargs):
        native.append(data.uid)
        return await original(self, data, response_type, **kwargs)

    monkeypatch.setattr(WorkflowContext, "request_info", recorded)
    case = make_case(tree, calls=({"x": 0, "flag": True}, {"x": 5, "flag": False}, {"x": 5, "flag": True}))
    case = replace(case, inputs=replace(case.inputs, replies={
        item.uid: (1, 10, 100) for item in case.program.root.walk() if item.op == "request"}))
    result = configured(isolated=False).run(case)
    assert result.decision.verdict == "passed", result.to_dict()
    assert set(result.checks) == {"contract", "reference", "cross_framework"}
    assert native, "Microsoft pauses must go through WorkflowContext.request_info"


def test_a_recovery_whose_body_cannot_fail_never_runs_its_handler():
    result = configured().run(make_case(node("recover", {}, add(), add(5))))
    assert result.decision.verdict == "passed", result.to_dict()
    assert all(observation.outputs == [{"x": 8, "flag": True}]
               for observation in (result.reference, *result.natives.values()))


@pytest.mark.parametrize("flag", [False, True])
def test_a_recovered_parallel_body_with_one_failing_branch_matches_the_reference(flag):
    body = node("parallel", {}, fail(), node("assign", {"dst": "y", "value": 13}))
    handler = node("parallel", {}, add(5), node("assign", {"dst": "y", "value": -7}))
    result = configured().run(make_case(node("recover", {}, body, handler), flag=flag))
    assert result.decision.verdict == "passed", result.to_dict()
    expected = {"x": 12, "y": -7} if flag else {"x": 7, "y": 13}
    assert all(observation.outputs == [{"flag": flag, **expected}]
               for observation in (result.reference, *result.natives.values()))


@pytest.mark.parametrize("routing", LangGraphBackend.options["langgraph.routing"])
def test_langgraph_routes_choice_and_loops_by_edges_or_by_command(monkeypatch, routing):
    from langgraph.graph import StateGraph
    commands, original = [], StateGraph.add_conditional_edges
    monkeypatch.setattr(StateGraph, "add_conditional_edges",
                        lambda self, *args, **kwargs: commands.append("edge") or original(self, *args, **kwargs))
    tree = node("repeat", {"count": 3}, node("choice", {"predicate": "flag"}, add(1), add(5)))
    calls = tuple({"x": 7, "flag": flag} for flag in (True, False))
    result = configured(isolated=False).run(make_case(tree, calls=calls, config={"langgraph.routing": routing}))
    assert result.decision.verdict == "passed", result.to_dict()
    assert result.reference.outputs == [{"x": 10, "flag": True}, {"x": 22, "flag": False}]
    assert commands == (["edge", "edge"] if routing == "edges" else [])
