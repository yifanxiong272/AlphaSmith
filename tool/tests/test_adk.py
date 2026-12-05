"""Google ADK backend: native workflow mapping and three-way differential."""

import asyncio
import gc
from dataclasses import replace
from pathlib import Path

import pytest
from environment import requires


requires("adk", "microsoft")

from google.adk.models.llm_request import LlmRequest
from google.adk.tools import FunctionTool
from google.genai import types
from test_contracts import add, fail, identity, make_case, node, with_config
from test_options import option_cases

from agentsmith.artifacts import load
from agentsmith.backends.adk import AdkBackend
from agentsmith.backends.adk.tools import ScriptedModel
from agentsmith.backends.catalog import select
from agentsmith.backends.reference import ReferenceBackend
from agentsmith.contracts import SchemaViolation
from agentsmith.events import ProtocolEvent
from agentsmith.generation import generate
from agentsmith.models import render
from agentsmith.runner import Runner
from agentsmith.specs.core import REGISTRY


def adk(isolated=True):
    backends, registry = select(("adk",), REGISTRY)
    return Runner(registry, backends, ReferenceBackend(), 30, isolated=isolated)


def request(dst="y"):
    return node("request", {"dst": dst})


def assign(dst="y", value=13):
    return node("assign", {"dst": dst, "value": value})


INCREASE = {"params": {"p0": "int"}, "defaults": {"p0": 4}, "body": {"op": "add", "args": [{"var": "p0"}, 5]}}
NEGATIVE = {"params": {"p0": "int"}, "defaults": {}, "body": {"op": "lt", "args": [{"var": "p0"}, 0]}}


def model(mode):
    return node("model", {"agent": {
        "tools": [{"name": "t0", "definition": INCREASE}, {"name": "t1", "definition": NEGATIVE}],
        "interceptor": mode, "prompt": ["x"], "dst": "label"}})


SCRIPTS = ({"turns": [[{"id": "c0", "name": "t0", "args": {"p0": 2}},
                       {"id": "c1", "name": "t1", "args": {"p0": -3}}],
                      [{"id": "c2", "name": "t0", "args": {}}]],
            "answer": [{"call": "c0"}, {"field": "x"}, {"call": "c2"}]},
           {"turns": [], "answer": [{"field": "x"}]})


def checked(tree, calls=({"x": 0, "flag": True}, {"x": 5, "flag": False}, {"x": -3, "flag": True}), sessions="memory",
            isolated=True, config=None):
    case = make_case(tree, calls=calls, config={"adk.sessions": sessions, **(config or {})})
    replies = {item.uid: (1, 10, 100) if item.op == "request" else SCRIPTS
               for item in case.program.root.walk() if item.op in {"request", "model"}}
    result = adk(isolated).run(replace(case, inputs=replace(case.inputs, replies=replies)))
    assert result.decision.verdict == "passed", result.to_dict()
    return result


def test_adk_executes_every_core_component_except_recover():
    backends, registry = select(("adk",), REGISTRY)
    assert set(REGISTRY) - set(registry) == {"recover"}
    with pytest.raises(ValueError, match="recover"):
        AdkBackend().check_registry(REGISTRY)
    _, common = select(("langgraph", "microsoft", "adk"), REGISTRY)
    assert set(REGISTRY) - set(common) == {"recover"}


COMPOSITIONS = {
    "add": add(), "fail": fail(), "sequence": node("sequence", {}, add(5), node("render", {"src": "x", "dst": "label"})),
    "parallel": node("parallel", {}, add(), assign()),
    "choice": node("choice", {"predicate": "flag"}, add(1), add(5)),
    "repeat-choice": node("repeat", {"count": 3},
                          node("sequence", {}, add(1), node("choice", {"predicate": "flag"}, add(-1), add(-3)))),
    "nested-subgraphs": node("subgraph", {}, node("sequence", {}, add(1), node("subgraph", {}, add(5)))),
    "repeat-subgraph-fail": node("repeat", {"count": 2}, node("subgraph", {}, node("sequence", {}, add(), fail()))),
    "invoke-default": node("invoke", {"call": {"tool": INCREASE, "args": {}, "dst": "y"}}),
    "invoke-bound": node("invoke", {"call": {"tool": INCREASE, "args": {"p0": {"var": "x"}}, "dst": "y"}}),
    "store": node("store", {"src": "x", "dst": "y"}),
    "get-then-subgraph-put": node("sequence", {}, node("get", {"namespace": "shared", "key": "a", "default": -7, "dst": "y"}),
                                  node("subgraph", {}, node("put", {"namespace": "shared", "key": "a", "src": "x"}))),
    "request": request(), "repeat-request": node("repeat", {"count": 3}, node("sequence", {}, request(), add())),
    "parallel-requests": node("parallel", {}, request(), request("size")),
    "nested-request": node("subgraph", {}, node("sequence", {}, add(), node("subgraph", {}, request()))),
    "repeat-subgraph-parallel-request": node("repeat", {"count": 2},
                                             node("subgraph", {}, node("parallel", {}, request(), assign("size")))),
    **{f"model-{mode}": model(mode) for mode in ("none", "forward", "shift_int", "zero")},
    "repeat-model": node("repeat", {"count": 2}, model("shift_int")),
    "request-then-model": node("subgraph", {}, node("sequence", {}, request(), model("forward"))),
}


@pytest.mark.parametrize("tree", COMPOSITIONS.values(), ids=COMPOSITIONS.keys())
@pytest.mark.parametrize("sessions", AdkBackend.options["adk.sessions"])
@pytest.mark.parametrize("api", AdkBackend.options["adk.api"])
def test_native_compositions_match_reference_across_calls(tree, sessions, api):
    checked(tree, sessions=sessions, config={"adk.api": api})


@pytest.mark.parametrize("tree", COMPOSITIONS.values(), ids=COMPOSITIONS.keys())
@pytest.mark.parametrize("functions", AdkBackend.options["adk.functions"])
@pytest.mark.parametrize("threads", AdkBackend.options["adk.tool_threads"])
@pytest.mark.parametrize("authoring", AdkBackend.options["adk.authoring"])
def test_action_functions_of_every_style_match_reference(tree, functions, threads, authoring):
    checked(tree, config={"adk.functions": functions, "adk.tool_threads": threads, "adk.authoring": authoring})


@pytest.mark.parametrize("functions", AdkBackend.options["adk.functions"])
@pytest.mark.parametrize("threads", AdkBackend.options["adk.tool_threads"])
@pytest.mark.parametrize("request_node", AdkBackend.options["adk.request"])
def test_synchronous_action_functions_run_where_adk_documents(monkeypatch, functions, threads, request_node):
    """Coroutines run on the loop; plain functions on the tool pool if configured; generators' steps off the loop
    if it is."""
    import threading

    from agentsmith.backends.adk import lowering
    seen, settled = [], lowering.Compiler.settled

    def recorded(self, node, *args):
        seen.append((node.op, threading.current_thread() is threading.main_thread()))
        return settled(self, node, *args)

    monkeypatch.setattr(lowering.Compiler, "settled", recorded)
    tree = node("sequence", {}, node("put", {"namespace": "shared", "key": "a", "src": "x"}),
                node("sequence", {}, request(), add()))
    result = checked(tree, calls=({"x": 2, "flag": True},), isolated=False,
                     config={"adk.functions": functions, "adk.tool_threads": threads, "adk.request": request_node})
    gc.collect()
    assert result.natives["adk"].config["adk.functions"] == functions
    assert {op for op, _ in seen} == (set() if functions == "async" else {"put", "request", "add"})
    assert {on_loop for _, on_loop in seen} <= {threads is None}


MODELS = {name: tree for name, tree in COMPOSITIONS.items() if "model" in name}


@pytest.mark.parametrize("tree", MODELS.values(), ids=MODELS.keys())
@pytest.mark.parametrize("hooks", [{"adk.agent_callbacks": True}, {"adk.output_key": True},
                                   {"adk.agent_callbacks": True, "adk.output_key": True, "adk.model_stream": True}])
@pytest.mark.parametrize("sessions", AdkBackend.options["adk.sessions"])
def test_agent_callbacks_and_output_keys_match_reference(tree, hooks, sessions):
    checked(tree, sessions=sessions, config=hooks)


def test_an_output_key_saves_each_answer_in_the_session_state(monkeypatch):
    from google.adk.sessions import InMemorySessionService

    from agentsmith.backends.adk.tools import OUTPUT
    saved, append = {}, InMemorySessionService.append_event

    async def appending(self, session, event):
        saved.update({key: value for key, value in (event.actions.state_delta or {}).items() if key.startswith(OUTPUT)})
        return await append(self, session, event)
    monkeypatch.setattr(InMemorySessionService, "append_event", appending)
    result = checked(model("forward"), calls=({"x": 2, "flag": True},), isolated=False, config={"adk.output_key": True})
    assert saved == {OUTPUT + "r": result.natives["adk"].outputs[0]["label"]}


@pytest.mark.parametrize("tree", COMPOSITIONS.values(), ids=COMPOSITIONS.keys())
@pytest.mark.parametrize("emit", AdkBackend.options["adk.emit"])
@pytest.mark.parametrize("authoring", AdkBackend.options["adk.authoring"])
def test_outputs_returned_or_set_on_the_context_match_reference(tree, emit, authoring):
    checked(tree, config={"adk.emit": emit, "adk.authoring": authoring})


@pytest.mark.parametrize("request_node", AdkBackend.options["adk.request"])
@pytest.mark.parametrize("functions", AdkBackend.options["adk.functions"])
def test_context_outputs_and_routes_are_set_on_the_node_context(monkeypatch, request_node, functions):
    from google.adk.agents.context import Context
    outputs, routes = [], []
    output, route = Context.output.fset, Context.route.fset
    monkeypatch.setattr(Context, "output", Context.output.setter(lambda self, value: outputs.append(value) or output(self, value)))
    monkeypatch.setattr(Context, "route", Context.route.setter(lambda self, value: routes.append(value) or route(self, value)))
    tree = node("sequence", {}, node("repeat", {"count": 2}, node("choice", {"predicate": "flag"}, add(1), add(5))),
                request())
    checked(tree, calls=({"x": 0, "flag": True},), isolated=False,
            config={"adk.emit": "context", "adk.request": request_node, "adk.functions": functions})
    assert routes.count(True) + routes.count(False) >= 4  # Each choice and each tick of the repeat.
    assert any(isinstance(value, dict) and value.get("x") == 2 for value in outputs)  # The adds' outputs.


@pytest.mark.parametrize("tree", COMPOSITIONS.values(), ids=COMPOSITIONS.keys())
@pytest.mark.parametrize("functions", AdkBackend.options["adk.functions"])
@pytest.mark.parametrize("authoring", AdkBackend.options["adk.authoring"])
def test_actions_bound_by_their_input_fields_match_reference(tree, functions, authoring):
    checked(tree, config={"adk.binding": "fields", "adk.functions": functions, "adk.authoring": authoring})


@pytest.mark.parametrize("request_node", AdkBackend.options["adk.request"])
def test_fields_binding_resolves_each_action_input_and_each_retry(monkeypatch, request_node):
    from google.adk.workflow._function_node import FunctionNode as Native
    resolved, resolve = [], Native._resolve_parameters

    def recorded(self, node_input, **kwargs):
        resolved.append((self.name, self.parameter_binding))
        return resolve(self, node_input, **kwargs)
    monkeypatch.setattr(Native, "_resolve_parameters", recorded)
    tree = node("sequence", {}, node("retry", {"attempts": 3}, node("flaky", {"field": "x"})),
                node("sequence", {}, request(), add()))
    case = make_case(tree, calls=({"x": 0, "flag": True},),
                     config={"adk.sessions": "memory", "adk.binding": "fields", "adk.retry": "node",
                             "adk.request": request_node})
    case = replace(case, inputs=replace(case.inputs, replies={"r.0.0": (True, True, False), "r.1.0": (1,)}))
    result = adk(False).run(case)
    assert result.decision.verdict == "passed", result.to_dict()
    flaky = [binding for name, binding in resolved if name.startswith("n_r_0_0")]
    assert flaky.count("node_input") >= 3  # The retried action's input is resolved anew on every attempt.
    assert any(name.startswith("n_r_1_1") and binding == "node_input" for name, binding in resolved)


@pytest.mark.parametrize("functions", AdkBackend.options["adk.functions"])
def test_fields_binding_keeps_fields_named_as_parameters(functions):
    """Fields named like a node function's usual parameters reach the function under fields binding too."""
    from agentsmith.contracts import Type
    tree = node("sequence", {}, add(1, "ctx"), node("sequence", {}, add(1, "state"), add(1, "node_input")))
    case = make_case(tree, calls=({"ctx": 2, "state": 4, "node_input": 6, "flag": True},),
                     schema={"ctx": Type.INT, "state": Type.INT, "node_input": Type.INT, "flag": Type.BOOL},
                     config={"adk.sessions": "memory", "adk.binding": "fields", "adk.functions": functions})
    result = adk(True).run(case)
    assert result.decision.verdict == "passed", result.to_dict()
    assert result.natives["adk"].outputs == [{"ctx": 3, "state": 5, "node_input": 7, "flag": True}]


def test_replies_cycle_over_pauses_across_calls():
    result = checked(node("repeat", {"count": 2}, request()), calls=({"x": 0, "flag": True},) * 2)
    assert [state["y"] for state in result.natives["adk"].outputs] == [10, 1]


def test_failure_keeps_completed_calls_and_session_heap_writes():
    tree = node("sequence", {}, node("put", {"namespace": "shared", "key": "a", "src": "x"}), fail())
    result = checked(tree, calls=({"x": 1, "flag": False}, {"x": 9, "flag": True}, {"x": 4, "flag": False}))
    observation = result.natives["adk"]
    assert observation.status == "declared_failure" and observation.failed_call == 1
    assert observation.outputs == [{"x": 1, "flag": False}]
    assert observation.heap == {("shared", "a"): 9}


def test_tools_run_through_native_function_tools_and_callbacks(monkeypatch):
    invoked, original = [], FunctionTool.run_async

    async def recorded(self, *, args, tool_context):
        invoked.append((self.name, dict(args)))
        return await original(self, args=args, tool_context=tool_context)

    monkeypatch.setattr(FunctionTool, "run_async", recorded)
    checked(COMPOSITIONS["invoke-bound"], calls=({"x": 2, "flag": True},), isolated=False)
    assert invoked == [("tool_r", {"p0": 2})]  # invoke runs as a native tool node
    invoked.clear()
    checked(model("shift_int"), calls=({"x": 2, "flag": True},), isolated=False)
    expected = [("t0", {"p0": 3}), ("t1", {"p0": -2}), ("t0", {})]  # Shifted; default omitted.
    assert sorted(invoked, key=repr) == sorted(expected, key=repr)
    invoked.clear()
    checked(model("zero"), calls=({"x": 2, "flag": True},), isolated=False)
    assert invoked == []  # before_tool_callback short-circuits every native call


@pytest.mark.parametrize("threads", AdkBackend.options["adk.tool_threads"])
def test_tools_a_model_calls_run_on_the_tool_thread_pool_when_configured(monkeypatch, threads):
    import inspect
    import threading

    from agentsmith.backends.adk import tools
    seen, build = [], tools.build_callable

    def recording(tool, name="generated_tool"):
        function = build(tool, name)

        def call(**kwargs):
            seen.append((name, threading.current_thread() is threading.main_thread()))
            return function(**kwargs)
        call.__name__, call.__doc__, call.__signature__ = function.__name__, function.__doc__, inspect.signature(function)
        return call

    monkeypatch.setattr(tools, "build_callable", recording)
    tree = node("sequence", {}, COMPOSITIONS["invoke-bound"], model("shift_int"))
    checked(tree, calls=({"x": 2, "flag": True},), isolated=False, config={"adk.tool_threads": threads})
    gc.collect()  # ADK shuts a loop's tool pool down when the closed loop is collected; later tests fork workers.
    # Every tool, an invoke's workflow node or one the model calls, runs on the pool when one is configured.
    assert {name for name, _ in seen} >= {"tool_r_0", "t0"}
    assert {on_loop for _, on_loop in seen} == {threads is None}


def three_frameworks():
    backends, registry = select(("langgraph", "microsoft", "adk"), REGISTRY)
    return Runner(registry, backends, ReferenceBackend(), 60)


def test_generated_programs_agree_across_three_frameworks():
    runner = three_frameworks()
    for seed in range(40):
        case = generate(runner.registry, seed, 12, 4)
        first = case.inputs.calls[0]
        inputs = replace(case.inputs, calls=(first, {**first, "flag": not first["flag"]}),
                         config={"adk.sessions": AdkBackend.options["adk.sessions"][seed % 2]})
        case = replace(case, inputs=inputs)
        result = runner.run(case)
        if result.decision.verdict == "invalid":  # Arithmetic past 64 bits: not a valid input.
            assert result.reference.status == "out_of_range"
            continue
        assert set(result.checks) == {"contract", "reference", "cross_framework"}
        assert result.decision.verdict == "passed", result.to_dict()


@pytest.mark.parametrize("sessions", AdkBackend.options["adk.sessions"])
def test_dynamic_authoring_matches_the_reference(sessions):
    runner = adk()
    for case in option_cases(runner.registry):
        for api in AdkBackend.options["adk.api"]:
            result = runner.run(with_config(case, **{"adk.authoring": "dynamic", "adk.sessions": sessions, "adk.api": api}))
            assert result.decision.verdict == "passed", (api, result.to_dict())


@pytest.mark.parametrize("sessions", ["sqlite", "database"])
def test_sqlite_session_directory_is_removed_after_success_and_failure(monkeypatch, sessions):
    import tempfile

    created, original = [], tempfile.mkdtemp
    monkeypatch.setattr(tempfile, "mkdtemp", lambda *args, **kwargs: created.append(original(*args, **kwargs)) or created[-1])
    checked(add(), sessions=sessions, isolated=False)
    checked(node("sequence", {}, node("put", {"namespace": "shared", "key": "a", "src": "x"}), fail()), sessions=sessions, isolated=False)
    assert created and not any(Path(directory).exists() for directory in created)


def test_a_malformed_resume_input_is_a_contract_violation(monkeypatch):
    from google.genai import types

    original = types.FunctionResponse
    monkeypatch.setattr(types, "FunctionResponse", lambda **fields: original(**{**fields, "response": {"other": 1}}))
    case = make_case(request(), config={"adk.sessions": "memory"})
    result = adk().run(replace(case, inputs=replace(case.inputs, replies={"r": (1,)})))
    observation = result.natives["adk"]
    assert observation.status == "schema_violation" and "invalid resume input" in observation.error.message


SCENARIOS = Path(__file__).parent / "scenarios"


def replayed(name):
    result = adk().run(load(SCENARIOS / name))
    assert result.decision.verdict == "passed", result.to_dict()


def test_issue_7498_join_in_a_loop():
    """ADK #7498, fixed in 2.13.0: a JoinNode in a loop waits for its predecessors' outputs of the same iteration."""
    replayed("adk-7498.json")


def test_issue_7498_inside_a_subgraph():
    """ADK #7498 inside a nested workflow, fixed in 2.13.0: the repeated join outputs no longer collapse into one."""
    checked(node("subgraph", {}, node("repeat", {"count": 3}, node("parallel", {}, assign(), node(
        "parallel", {}, node("render", {"src": "x", "dst": "label"}), add(5))))), calls=({"x": 0, "flag": False},))


def test_issue_7502_parallel_pauses_answered_together():
    """ADK #7502, fixed in 2.13.0: parallel pauses answered in one message replay without deadlocking."""
    replayed("adk-7502.json")


def test_issue_7502_single_pause_beside_a_sub_workflow():
    """ADK #7502 with a single pause, fixed in 2.13.0: two-node sub-workflows on both branches."""
    branch = node("sequence", {}, node("subgraph", {}, node("sequence", {}, add(1), add(5))), add(-1))
    paused = node("subgraph", {}, node("sequence", {}, request(), assign("size")))
    checked(node("parallel", {}, branch, paused), calls=({"x": 0, "flag": False},))


@pytest.mark.xfail(strict=True, reason="ADK #7524: a sibling that completed while the failing branch raised is "
                                       "run again when its output event was not yet persisted (SQLite sessions)")
def test_issue_7524_a_retry_replays_a_completed_sibling_instead_of_running_it_again():
    result = adk().run(load(SCENARIOS / "adk-7524.json"))
    assert result.decision.verdict == "passed", result.to_dict()


def test_the_longest_legal_model_script_agrees_across_three_frameworks():
    from test_validation import eight_turns

    from agentsmith.backends.langgraph import LangGraphBackend
    runner = three_frameworks()
    agent, script = eight_turns()
    for loop in LangGraphBackend.options["langgraph.agent"]:
        case = make_case(node("model", {"agent": agent}), replies={"r": (script,)}, calls=({"x": 1, "flag": False},),
                         config={"langgraph.agent": loop})
        assert runner.run(case).decision.verdict == "passed"


FLAKY = node("flaky", {"field": "x"})


def retry(attempts, body):
    return node("retry", {"attempts": attempts}, body)


# A program, its flaky node's replies (True: that execution fails, cycling over all calls),
# what a successful call adds to x, and the call that fails, if any.
RETRIES = {
    "last-attempt-succeeds": (retry(3, node("sequence", {}, add(5), FLAKY)), "r.0.1", (True, True, False), 5, None),
    "attempts-exhausted": (retry(2, FLAKY), "r.0", (True, True), 0, 0),
    "single-attempt": (retry(1, FLAKY), "r.0", (True, False), 0, 0),
    "nested": (retry(2, retry(2, FLAKY)), "r.0.0", (True, True, True, False), 0, None),
    "replies-continue-across-calls": (retry(2, FLAKY), "r.0", (True, False, True, True), 0, 1),
}


@pytest.mark.parametrize("policy", AdkBackend.options["adk.retry"])
@pytest.mark.parametrize("authoring", AdkBackend.options["adk.authoring"])
@pytest.mark.parametrize("kind", ("declared", "foreign", "ordinary"))
def test_retry_does_not_hide_an_undeclared_payload_failure(monkeypatch, authoring, kind, policy):
    from agentsmith.backends.adk.lowering import ACTIONS
    from agentsmith.contracts import InjectedFailure

    attempts = []

    def altered(n, compiler):
        async def payload(state, ctx, reply):
            attempts.append(n.uid)
            if len(attempts) == 1:
                if kind == "ordinary":
                    raise ValueError("synthetic unrelated failure")
                raise InjectedFailure(f"{n.uid}:user" if kind == "declared" else "outside:user")
            return {n.params["field"]: state[n.params["field"]]}
        return payload

    monkeypatch.setitem(ACTIONS, "fail", altered)
    case = make_case(retry(2, fail()), flag=False, config={"adk.authoring": authoring, "adk.retry": policy})
    checked_runner = adk(isolated=False)  # Inspect the injected payload's attempt count in this process.
    try:
        result = checked_runner.run(case)
    finally:
        checked_runner.close()
    assert result.reference.status == "ok"
    assert len(attempts) == (2 if kind == "declared" else 1)
    expected = {"declared": ("ok", "passed"), "foreign": ("schema_violation", "finding"),
                "ordinary": ("unexpected_exception", "crash")}
    assert (result.natives["adk"].status, result.decision.verdict) == expected[kind]
    if kind == "foreign":
        assert result.decision.contract_violations == ["adk"] and not result.decision.crashes
        assert "InjectedFailure: outside:user" in result.natives["adk"].error.stack


@pytest.mark.parametrize("tree, flaky, replies, delta, failed_call", RETRIES.values(), ids=RETRIES.keys())
def test_retries_consume_replies_in_order_across_three_frameworks(tree, flaky, replies, delta, failed_call):
    calls = tuple({"x": x, "flag": False} for x in (1, 2, 3))
    result = three_frameworks().run(make_case(tree, calls=calls, replies={flaky: replies}))
    assert result.decision.verdict == "passed", result.to_dict()
    expected = [{**call, "x": call["x"] + delta} for call in calls[:failed_call]]
    for observation in (result.reference, *result.natives.values()):
        assert observation.status == ("ok" if failed_call is None else "declared_failure")
        assert (observation.outputs, observation.failed_call) == (expected, failed_call)


@pytest.mark.parametrize("flag", [False, True])
@pytest.mark.parametrize("sibling", [assign(), node("get", {"namespace": "shared", "key": "a", "default": 0, "dst": "y"})])
def test_a_failing_branch_beside_a_quiet_sibling_agrees_across_three_frameworks(flag, sibling):
    result = three_frameworks().run(make_case(node("parallel", {}, fail(), sibling), flag=flag))
    assert result.decision.verdict == "passed", result.to_dict()
    assert all(observation.status == ("declared_failure" if flag else "ok")
               for observation in (result.reference, *result.natives.values()))


def mapped(body, count="x", index="i"):
    return node("map", {"count": count, "index": index}, body)


# Instances combine in index order: strings concatenate, ints add, a failure fails the call.
MAPS = {
    "concatenates": (mapped(node("render", {"src": "i", "dst": "text"})), {"text": "012"}),
    "adds": (mapped(add(5)), {"x": 3 * 10}),
    "nested": (mapped(mapped(node("render", {"src": "j", "dst": "text"}), count="i", index="j")), {"text": "001"}),
    "parallel-body": (mapped(node("parallel", {}, node("render", {"src": "i", "dst": "text"}), add(5))),
                      {"text": "012", "x": 30}),
    "fails": (mapped(fail()), None),
}


@pytest.mark.parametrize("tree, expected", MAPS.values(), ids=MAPS.keys())
@pytest.mark.parametrize("x", [-1, 0, 5])
def test_maps_agree_across_three_frameworks(tree, expected, x):
    result = three_frameworks().run(make_case(tree, inputs={"x": x, "flag": True}))
    assert result.decision.verdict == "passed", result.to_dict()
    if x == 5 and expected is not None:
        assert {key: result.reference.outputs[0][key] for key in expected} == expected
    if x == 5 and expected is None:
        assert result.reference.status == "declared_failure"


def test_a_run_may_call_its_model_more_often_than_adks_default_limit():
    """ADK stops a run after 500 LLM calls by default; the program bounds its own, so the limit is lifted."""
    tree = model("forward")
    for _ in range(6):
        tree = node("repeat", {"count": 3}, tree)  # 729 model runs of one to three LLM calls, in one call.
    result = checked(tree, calls=({"x": 0, "flag": True},))
    assert result.natives["adk"].replies == {"r.0.0.0.0.0.0": 729}


def test_options_take_effect_only_where_the_program_has_what_they_change():
    backend, chosen = AdkBackend(), {key: values[-1] for key, values in AdkBackend.options.items()}
    assert {key for key, value in backend.effective(make_case(add(), config=chosen)).items() if value is None} == {
        "adk.resume", "adk.answers", "adk.interrupt_ids", "adk.request", "adk.concurrency", "adk.scope", "adk.retry",
        "adk.model_stream", "adk.tool_approval", "adk.retry_delay", "adk.agent_callbacks", "adk.output_key", "adk.heap"}
    # Heap actions under artifacts stay coroutines: a program of them alone writes no function another way either.
    artifacts = {"adk.heap": "artifact", "adk.scope": "session", "adk.functions": "sync", "adk.tool_threads": 4}
    stored = backend.effective(make_case(node("store", {"src": "x", "dst": "y"}), config=artifacts))
    assert stored["adk.heap"] == "artifact" and stored["adk.functions"] is stored["adk.tool_threads"] is None
    mixed = backend.effective(make_case(node("sequence", {}, node("store", {"src": "x", "dst": "y"}), add()),
                                        config=artifacts))
    assert (mixed["adk.functions"], mixed["adk.tool_threads"]) == ("sync", 4)
    # A program of coroutine-only actions writes no function another way, and runs nothing on a pool.
    only = backend.effective(make_case(model("none"), config=chosen,
                                       replies={"r": ({"turns": [], "answer": [{"field": "x"}]},)}))
    assert only["adk.functions"] is only["adk.tool_threads"] is None
    rich = node("sequence", {}, node("parallel", {}, node("repeat", {"count": 2}, request()),
                                     node("put", {"namespace": "shared", "key": "a", "src": "x"})),
                retry(2, fail()), model("forward"))
    calling = {"turns": [[{"id": "a", "name": "t0", "args": {"p0": 1}}]], "answer": [{"call": "a"}]}
    effective = backend.effective(make_case(rich, config=chosen, replies={"r.0.0": (5,), "r.2": (calling,)}))
    assert effective == {**chosen, "adk.heap": None}  # Artifacts have no app scope.
    assert backend.effective(make_case(rich, config={**chosen, "adk.scope": "user"}, replies={
        "r.0.0": (5,), "r.2": (calling,)}))["adk.heap"] == "artifact"
    answering = {"turns": [], "answer": [{"field": "x"}]}  # A model that calls no tool asks no confirmation.
    assert backend.effective(make_case(model("none"), config=chosen, replies={"r": (answering,)}))["adk.tool_approval"] is None
    assert backend.effective(make_case(retry(2, node("sequence", {}, add(), fail())), config=chosen))["adk.retry"] is None
    # One request at a time, never twice in an invocation: how pauses are answered and identified cannot show.
    alone = backend.effective(make_case(node("sequence", {}, request(), request("size")), config=chosen))
    assert alone["adk.answers"] is alone["adk.interrupt_ids"] is None and alone["adk.request"] == chosen["adk.request"]


# Pauses pending side by side, and one node pausing in every iteration of a loop.
SIDE_BY_SIDE = node("parallel", {}, node("repeat", {"count": 2}, request()),
                    node("sequence", {}, request("size"), node("render", {"src": "x", "dst": "label"})))


@pytest.mark.parametrize("request_node", AdkBackend.options["adk.request"])
@pytest.mark.parametrize("authoring", AdkBackend.options["adk.authoring"])
@pytest.mark.parametrize("answers", AdkBackend.options["adk.answers"])
def test_pending_pauses_are_answered_together_or_one_per_resumption(monkeypatch, authoring, answers, request_node):
    from google.adk.runners import Runner as AdkRunner
    sent, original = [], AdkRunner.run_async

    def recorded(self, *, new_message, **kwargs):
        sent.append(sum(1 for part in new_message.parts if part.function_response))
        return original(self, new_message=new_message, **kwargs)

    monkeypatch.setattr(AdkRunner, "run_async", recorded)
    result = checked(SIDE_BY_SIDE, calls=({"x": 0, "flag": True},), isolated=False,
                     config={"adk.authoring": authoring, "adk.answers": answers, "adk.request": request_node})
    assert result.natives["adk"].config["adk.answers"] == answers
    assert sent == ([0, 2, 1] if answers == "all" else [0, 1, 1, 1])  # Three pauses, two at once.


@pytest.mark.parametrize("tree", [COMPOSITIONS["repeat-request"], COMPOSITIONS["repeat-subgraph-parallel-request"],
                                  SIDE_BY_SIDE, node("loop", {"count": 3, "predicate": "flag"}, request("x"))])
@pytest.mark.parametrize("answers", AdkBackend.options["adk.answers"])
def test_one_interrupt_id_per_node_is_matched_by_count_in_graph_workflows(monkeypatch, tree, answers):
    from google.genai import types
    ids, original = [], types.FunctionResponse
    monkeypatch.setattr(types, "FunctionResponse", lambda **fields: ids.append(fields["id"]) or original(**fields))
    checked(tree, isolated=False, config={"adk.interrupt_ids": "reused", "adk.answers": answers})
    assert len(set(ids)) < len(ids) and set(ids) == {item.uid for item in make_case(tree).program.root.walk()
                                                     if item.op == "request"}


@pytest.mark.xfail(strict=True, reason="ADK #7609: an interrupt id reused by a node run again with ctx.run_node "
                                       "resumes the earlier, completed run with the later answer, so it runs again")
def test_a_reused_interrupt_id_resumes_only_the_dynamic_run_that_asked():
    replayed("adk-7609.json")


@pytest.mark.xfail(strict=True, reason="ADK #7618: under max_concurrency=1 a replayed node waits on the replay barrier for "
                                       "a node recorded before it while holding the only slot, so that node never starts")
def test_issue_7618_a_resumed_run_finishes_under_a_concurrency_limit_of_one():
    replayed("adk-7618.json")


@pytest.mark.xfail(strict=True, reason="ADK #7650: after a tool confirmation resumes the run, an LlmAgent node's model "
                                       "receives the workflow's user message instead of the node's input")
def test_issue_7650_a_confirmed_tool_call_keeps_the_model_nodes_input():
    replayed("adk-7650.json")


@pytest.mark.xfail(strict=True, reason="ADK #7684: answering one of two confirmations a model turn asked resumes the "
                                       "agent with the other unanswered, so the model sees it rejected and the next node runs")
def test_issue_7684_a_turn_waits_for_each_of_its_confirmations():
    replayed("adk-7684.json")


@pytest.mark.xfail(strict=True, reason="ADK #7685: a message confirming the calls of two parallel agents is filed under the "
                                       "first answer's branch, so the other agent never sees its confirmation")
def test_issue_7685_confirmations_of_parallel_agents_reach_both():
    replayed("adk-7685.json")


# Reported issues disappear on another native path, which localizes them.
FLIPS = {"adk-7498.json": {"adk.authoring": "dynamic"}, "adk-7502.json": {"adk.answers": "one"},
         "adk-7524.json": {"adk.concurrency": 1}, "adk-7609.json": {"adk.interrupt_ids": "distinct"},
         "adk-7618.json": {"adk.concurrency": None}, "adk-7650.json": {"adk.tool_approval": False},
         "adk-7684.json": {"adk.answers": "all"}, "adk-7685.json": {"adk.answers": "one"}}


@pytest.mark.parametrize("name, config", FLIPS.items(), ids=FLIPS.keys())
def test_a_reported_issue_does_not_show_on_another_native_path(name, config):
    result = adk().run(with_config(load(SCENARIOS / name), **config))
    assert result.decision.verdict == "passed", result.to_dict()


@pytest.mark.parametrize("authoring", AdkBackend.options["adk.authoring"])
@pytest.mark.parametrize("tree", [SIDE_BY_SIDE, COMPOSITIONS["parallel"], MAPS["parallel-body"][0],
                                  node("parallel", {}, node("sequence", {}, request(), assign("size")),
                                       mapped(node("render", {"src": "i", "dst": "label"})))])
def test_a_concurrency_limit_of_one_runs_branches_and_instances_one_at_a_time(monkeypatch, authoring, tree):
    from google.adk.workflow import Workflow
    from google.adk.workflow._parallel_worker import _ParallelWorker
    limits, throttled = [], []
    worker, graph = _ParallelWorker._run_impl, Workflow._at_concurrency_limit
    monkeypatch.setattr(_ParallelWorker, "_run_impl", lambda self, **kwargs: limits.append(self.max_parallel_workers)
                        or worker(self, **kwargs))
    monkeypatch.setattr(Workflow, "_at_concurrency_limit", lambda self, state: throttled.append(graph(self, state))
                        or throttled[-1])
    checked(tree, calls=({"x": 3, "flag": True}, {"x": 2, "flag": False}), isolated=False,
            config={"adk.authoring": authoring, "adk.concurrency": 1})
    assert set(limits) <= {1} and (any(throttled) if authoring == "graph" else limits)


# Heap cells across calls, read, written in a nested workflow and kept by a private store, around a pause.
HEAP = node("sequence", {}, node("get", {"namespace": "shared", "key": "a", "default": -7, "dst": "y"}),
            node("sequence", {}, node("subgraph", {}, node("put", {"namespace": "shared", "key": "a", "src": "x"})),
                 node("sequence", {}, request("size"), node("store", {"src": "x", "dst": "size"}))))


@pytest.mark.parametrize("resume", AdkBackend.options["adk.resume"])
@pytest.mark.parametrize("scope", AdkBackend.options["adk.scope"])
@pytest.mark.parametrize("sessions", AdkBackend.options["adk.sessions"])
def test_heap_cells_persist_in_every_session_service_and_state_scope(monkeypatch, sessions, scope, resume):
    from google.adk.sessions import DatabaseSessionService
    from google.adk.sessions.state import State

    from agentsmith.backends.adk.lowering import SCOPES
    written, appended = [], []
    setitem, append = State.__setitem__, DatabaseSessionService.append_event
    monkeypatch.setattr(State, "__setitem__", lambda self, key, value: written.append(key) or setitem(self, key, value))
    monkeypatch.setattr(DatabaseSessionService, "append_event",
                        lambda self, **kwargs: appended.append(1) or append(self, **kwargs))
    result = checked(HEAP, sessions=sessions, isolated=False, config={"adk.scope": scope, "adk.resume": resume})
    assert result.reference.heap and result.natives["adk"].heap == result.reference.heap
    assert {key.partition("agentsmith/")[0] for key in written
            if "agentsmith/" in key and "agentsmith/pause/" not in key} == {SCOPES[scope]}
    assert bool(appended) == (sessions == "database")


@pytest.mark.parametrize("resume", AdkBackend.options["adk.resume"])
@pytest.mark.parametrize("scope", ["session", "user"])
@pytest.mark.parametrize("sessions", AdkBackend.options["adk.sessions"])
@pytest.mark.parametrize("functions", AdkBackend.options["adk.functions"])
def test_heap_cells_persist_as_artifacts_in_every_session_service(monkeypatch, sessions, scope, resume, functions):
    from google.adk.sessions.state import State
    written, setitem = [], State.__setitem__
    monkeypatch.setattr(State, "__setitem__", lambda self, key, value: written.append(key) or setitem(self, key, value))
    config = {"adk.heap": "artifact", "adk.scope": scope, "adk.resume": resume, "adk.functions": functions}
    result = checked(HEAP, sessions=sessions, isolated=False, config=config)
    assert result.natives["adk"].config["adk.heap"] == "artifact"
    assert result.reference.heap and result.natives["adk"].heap == result.reference.heap
    # No cell in the state: only pause counters.
    assert not [key for key in written if "agentsmith/" in key and "agentsmith/pause/" not in key]


@pytest.mark.parametrize("authoring", AdkBackend.options["adk.authoring"])
@pytest.mark.parametrize("policy", AdkBackend.options["adk.retry"])
@pytest.mark.parametrize("tree, flaky, replies, delta, failed_call", RETRIES.values(), ids=RETRIES.keys())
def test_a_retry_policy_goes_on_a_nested_workflow_or_on_a_single_action(monkeypatch, authoring, policy, tree, flaky,
                                                                        replies, delta, failed_call):
    from google.adk.workflow._node_runner import NodeRunner

    from agentsmith.backends.adk.lowering import ACTIONS
    retried, original = set(), NodeRunner._attempt_retry

    async def recorded(self, error, attempt_count):
        if self._node.retry_config:
            retried.add(type(self._node).__name__)
        return await original(self, error, attempt_count)

    monkeypatch.setattr(NodeRunner, "_attempt_retry", recorded)
    case = make_case(tree, calls=tuple({"x": x, "flag": False} for x in (1, 2, 3)), replies={flaky: replies},
                     config={"adk.authoring": authoring, "adk.retry": policy})
    runner = adk(isolated=False)
    try:
        assert runner.run(case).decision.verdict == "passed"
    finally:
        runner.close()
    assert retried == {"FunctionNode" if policy == "node" and item.children[0].op in ACTIONS else "Workflow"
                       for item in case.program.root.walk() if item.op == "retry"}


CONFIRMING = {
    "retry(flaky);model": lambda m: node("sequence", {}, node("retry", {"attempts": 2}, FLAKY), m),
    "model;retry(flaky)": lambda m: node("sequence", {}, m, node("retry", {"attempts": 2}, FLAKY)),
    "repeat(retry(flaky);model)": lambda m: node("repeat", {"count": 2}, node("sequence", {}, node("retry", {"attempts": 2}, FLAKY), m)),
}
FLAKY = node("flaky", {"field": "x"})


@pytest.mark.parametrize("config", [{}, {"adk.authoring": "dynamic"}, {"adk.resume": "restore"}])
@pytest.mark.parametrize("shape", CONFIRMING)
def test_a_confirmation_resumes_without_replaying_a_handled_failure(shape, config):
    """ADK keeps a failure that a retry handled when a tool confirmation resumes, as when a request does. The
    model's prompt names every field of the call, so ADK #7650, which sends the model the call's message after
    a confirmation, does not change it."""
    scenario = load(SCENARIOS / "adk-7650.json")
    model = scenario.program.root.children[1]
    model = replace(model, params={**model.params, "agent": {**model.params["agent"], "prompt": ["flag", "x"]}})
    tree = identity(CONFIRMING[shape](model))
    uid = next(item.uid for item in tree.walk() if item.op == "model")
    flaky = next(item.uid for item in tree.walk() if item.op == "flaky")
    case = make_case(tree, replies={flaky: (True, False), uid: scenario.inputs.replies["r.1"]},
                     config={**config, "adk.tool_approval": True})
    backends, registry = select(("adk",), REGISTRY)
    result = Runner(registry, backends, ReferenceBackend(), 30, isolated=False).run(case)
    native = result.natives["adk"]
    assert any(event.name == "pause" and event.data[0] == uid for event in native.events
               if isinstance(event, ProtocolEvent))  # The model asked for a confirmation.
    assert result.decision.verdict == "passed", result.to_dict()


@pytest.mark.parametrize("stream", [False, True])
def test_the_runs_of_a_model_node_make_calls_with_distinct_ids(stream):
    """A script's call ids recur in every run of its node, and the scripted model qualifies them by the run, as a
    provider's ids are unique: ADK looks a confirmed call up by its id over the whole session. A result answers
    a call only under the full id, so a result for another run's call of the same script id is rejected."""
    agent = {"tools": [{"name": "t0", "definition": INCREASE}], "interceptor": "none", "prompt": ["x"], "dst": "label"}
    script = {"turns": [[{"id": "c0", "name": "t0", "args": {"p0": 2}}]], "answer": [{"call": "c0"}]}
    prompt = types.Content(role="user", parts=[types.Part(text=render({"x": 1}))])

    async def reply(model, contents):
        responses = model.generate_content_async(LlmRequest(contents=contents), stream=stream)
        return [response.content async for response in responses][-1]

    def answered(call_id):
        return types.Content(role="user", parts=[types.Part(function_response=types.FunctionResponse(
            id=call_id, name="t0", response={"result": 7}))])

    async def runs():
        first, second = ScriptedModel(agent=agent, script=script), ScriptedModel(agent=agent, script=script)
        turn, again = await reply(first, [prompt]), await reply(second, [prompt])
        mine, other = turn.parts[0].function_call.id, again.parts[0].function_call.id
        assert mine != other
        with pytest.raises(SchemaViolation, match="does not carry"):
            await reply(first, [prompt, turn, answered(other)])
        return "".join(part.text for part in (await reply(first, [prompt, turn, answered(mine)])).parts)

    assert asyncio.run(runs()) == render([7])
