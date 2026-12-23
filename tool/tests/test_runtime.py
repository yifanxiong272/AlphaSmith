import copy
import json

import pytest
from test_contracts import add, fail, first_call, make_case, node, recover, with_calls, with_config

from agentsmith.analysis import analyze
from agentsmith.artifacts import load, save_finding
from agentsmith.backends.catalog import PROJECTS, Project, mappings, select
from agentsmith.backends.langgraph import LangGraphBackend
from agentsmith.backends.langgraph.actions import ACTIONS
from agentsmith.backends.langgraph.lowering import _error_handler
from agentsmith.backends.reference import RULES as REFERENCE_RULES
from agentsmith.backends.reference import ReferenceBackend
from agentsmith.contracts import InjectedFailure, SchemaViolation, Type
from agentsmith.execution import BudgetExceeded, Observation, observe, settings
from agentsmith.fuzzing.campaign import Campaign, run_campaign
from agentsmith.generation import generate
from agentsmith.ir import OpSpec, under
from agentsmith.oracles import judge
from agentsmith.runner import Runner
from agentsmith.specs.core import REGISTRY, choices, pure


def runner(backend=None, registry=None, reference=None):
    return Runner(registry or REGISTRY, (backend or LangGraphBackend(),),
                  reference or ReferenceBackend(), timeout=30)


def test_project_registry_selects_only_native_bindings(monkeypatch):
    monkeypatch.setitem(PROJECTS, "restricted", Project(lambda: LangGraphBackend(
        actions={"add": ACTIONS["add"]}, composites={})))
    (backend,), registry = select(("restricted",), REGISTRY)
    assert set(registry) == {"add"}
    assert mappings(backend, registry) == {"add": "agentsmith.functions._add"}
    case = generate(registry, 7)
    assert runner(backend, registry).run(case).decision.verdict == "passed"


def entries(observation):
    return [event for event in observation["events"] if event["kind"] == "node" and event["phase"] == "start"]


@pytest.mark.parametrize("tree,extra,expected", [
    (add(5), {}, {"x": 12}),
    (node("sequence", {}, node("render", {"src": "x", "dst": "text"}), node("length", {"src": "text", "dst": "size"})), {}, {"text": "7", "size": 1}),
    (node("parallel", {}, add(), node("assign", {"dst": "y", "value": 13})), {}, {"x": 8, "y": 13}),
    (node("subgraph", {}, add()), {}, {"x": 8}),
    (node("subgraph", {}, node("sequence", {},
                               node("assign", {"dst": "y", "value": 13}), add())),
     {}, {"x": 8, "y": 13}),
    (node("subgraph", {}, node("parallel", {},
                               add(), node("assign", {"dst": "y", "value": 13}))),
     {}, {"x": 8, "y": 13}),
    (node("subgraph", {}, node("subgraph", {}, add())), {}, {"x": 8}),
    (recover(fail(), add(5)), {}, {"x": 12}),
    (node("subgraph", {}, recover(fail(), add())), {"flag": False}, {"x": 7}),
    (node("store", {"src": "x", "dst": "y"}), {}, {"y": 7}),
    (node("parallel", {}, node("store", {"src": "x", "dst": "y"}), add()), {}, {"x": 8, "y": 7}),
    (node("subgraph", {}, node("store", {"src": "x", "dst": "y"})), {}, {"y": 7}),
    (node("request", {"dst": "y"}), {"replies": {"r": (11,)}}, {"y": 11}),
])
def test_native_execution_obeys_schema_and_preserves_other_state(tmp_path, tree, extra, expected):
    case = make_case(tree, **extra)
    untouched = copy.deepcopy(case)
    checked = runner(registry=under(REGISTRY, LangGraphBackend.conditions)).run(case)
    result = checked.to_dict()
    assert result["verdict"] == "passed", result
    for variant in result["natives"].values():
        assert variant["status"] == "ok"
        assert variant["outputs"][0]["flag"] is first_call(case)["flag"]
        assert all(variant["outputs"][0][k] == v for k, v in expected.items())
    assert case == untouched
    assert save_finding(checked, tmp_path) is None
    assert not list(tmp_path.glob("*.json"))


@pytest.mark.parametrize("flag,expected", [(True, 11), (False, 15)])
def test_native_choice_and_repeated_body_match_reference(flag, expected):
    tree = node("sequence", {},
                node("choice", {"predicate": "flag"}, add(1), add(5)),
                node("repeat", {"count": 3}, add(1)))
    result = runner().run(make_case(tree, flag=flag)).to_dict()
    assert result["verdict"] == "passed", result
    assert all(value["outputs"][0]["x"] == expected for value in result["natives"].values())
    assert result["reference"]["outputs"][0]["x"] == expected


@pytest.mark.parametrize("tree,replies,expected", [
    (node("request", {"dst": "y"}), {"r": (19,)}, {"y": 19}),
    (node("sequence", {}, node("request", {"dst": "y"}),
          node("add", {"field": "y", "delta": 5})), {"r.0": (19,)}, {"y": 24}),
    (node("parallel", {}, node("request", {"dst": "y"}),
          node("request", {"dst": "size"})),
     {"r.0": (19,), "r.1": (23,)}, {"y": 19, "size": 23}),
    (node("repeat", {"count": 2}, node("request", {"dst": "y"})),
     {"r.0": (19,)}, {"y": 19}),
    (node("subgraph", {}, node("request", {"dst": "y"})),
     {"r.0": (19,)}, {"y": 19}),
])
def test_native_request_resume_matches_reference(tree, replies, expected):
    case = make_case(tree, replies=replies, cache=True, calls=[{"x": 7, "flag": True}, {"x": 11, "flag": True}])
    result = runner().run(case).to_dict()
    assert result["verdict"] == "passed", result
    for variant in result["natives"].values():
        assert len(variant["outputs"]) == 2
        assert all(all(output[k] == v for k, v in expected.items()) for output in variant["outputs"])


@pytest.mark.parametrize("repeated", [False, True])
def test_request_in_error_handler_resumes_without_losing_the_handled_failure(repeated):
    tree = recover(fail(), node("request", {"dst": "x"}))
    if repeated:
        tree = node("repeat", {"count": 3}, tree)
    initial = {"x": 7, "flag": True}
    case = make_case(tree, replies={"r.0.1" if repeated else "r.1": (27,)},
                     calls=(initial, {**initial, "flag": False}, initial))
    result = runner().run(case).to_dict()
    assert result["verdict"] == "passed", result
    assert all([output["x"] for output in variant["outputs"]] == [27, 7, 27]
               for variant in result["natives"].values())


def test_a_handler_runs_only_for_declared_failures_or_their_checkpointed_form():
    from langgraph.errors import NodeError

    handler = _error_handler(lambda state, runtime: {"handled": True}, {"r:user"})
    declared = InjectedFailure("r:user")
    assert handler({}, NodeError(node="body", error=declared), None) == {"handled": True}
    assert handler({}, NodeError(node="body", error=repr(declared)), None) == {"handled": True}  # Resumed.
    with pytest.raises(InjectedFailure):
        handler({}, NodeError(node="body", error=InjectedFailure("other:user")), None)
    with pytest.raises(SchemaViolation):
        handler({}, NodeError(node="body", error=None), None)


@pytest.mark.parametrize("cache", [False, True])
def test_nested_resume_preserves_updates_and_fresh_call_state(cache):
    body = node("sequence", {}, add(), node("subgraph", {}, node("request", {"dst": "y"})))
    calls = ({"x": 7, "flag": False}, {"x": 11, "flag": True}, {"x": 7, "flag": False})
    case = make_case(node("subgraph", {}, node("repeat", {"count": 3}, body)),
                     cache=cache, replies={"r.0.0.1.0": (19,)}, calls=calls)
    result = runner().run(case).to_dict()
    assert result["verdict"] == "passed", result
    for observation in result["natives"].values():
        assert [output["x"] for output in observation["outputs"]] == [10, 14, 10]
        assert all(output["y"] == 19 for output in observation["outputs"])
        # Each request suspends once and re-enters once, including cache-enabled calls.
        requests = [event for event in entries(observation) if event["uid"] == "r.0.0.1.0"]
        assert len(requests) == 18


def test_state_fields_cannot_take_the_names_adapters_reserve():
    key = "_agentsmith_repeat_r"  # A loop counter's channel.
    case = make_case(node("repeat", {"count": 3}, add(1, key)), schema={key: Type.INT}, inputs={key: 20})
    assert runner().run(case).decision.verdict == "invalid"


@pytest.mark.parametrize("flag,expected", [(True, 14), (False, 18)])
def test_loop_choice_reads_the_current_iteration_state(flag, expected):
    flip = node("invoke", {"call": {
        "tool": {"params": {"p0": "bool"}, "defaults": {},
                 "body": {"op": "not", "args": [{"var": "p0"}]}},
        "args": {"p0": {"var": "flag"}}, "dst": "flag"}})
    choice = node("choice", {"predicate": "flag"},
                  node("sequence", {}, add(1), flip), node("sequence", {}, add(5), flip))
    result = runner().run(make_case(node("repeat", {"count": 3}, choice), flag=flag)).to_dict()
    assert result["verdict"] == "passed", result
    assert all(obs["outputs"][0]["x"] == expected and obs["outputs"][0]["flag"] is not flag
               for obs in result["natives"].values())


@pytest.mark.parametrize("flag", [True, False])
def test_declared_failure_is_not_a_crash_and_input_controls_it(flag):
    result = runner().run(make_case(fail(), flag=flag)).to_dict()
    assert result["verdict"] == "passed", result
    expected = "declared_failure" if flag else "ok"
    assert all(value["status"] == expected for value in result["natives"].values())


def test_trace_distinguishes_configured_recovery_from_an_executed_handler():
    case = make_case(recover(fail(), add()))
    handled = runner().run(case).to_dict()
    normal = runner().run(with_calls(case, [{**first_call(case), "flag": False}])).to_dict()
    callbacks = entries(handled["natives"]["langgraph"])
    assert {(e["uid"], e["role"]) for e in callbacks} == {("r.0", "node"), ("r.1", "handler")}
    assert all(e["role"] == "node" for e in entries(normal["natives"]["langgraph"]))


def test_handler_failure_remains_allowed_and_distinct_from_caught_body():
    result = runner().run(make_case(recover(fail(), fail()))).to_dict()
    assert result["verdict"] == "passed", result
    assert result["contract"]["raises"] == ["r.1:user"]
    assert all(v["effects"] == ["r.1:user"] for v in result["natives"].values())
    handlers = [e for e in entries(result["natives"]["langgraph"]) if e["role"] == "handler"]
    assert [e["uid"] for e in handlers] == ["r.1"]


@pytest.mark.parametrize("error", [ValueError("undeclared"), InjectedFailure("outside:user")])
def test_recovery_does_not_swallow_undeclared_errors_or_enter_the_handler(error):
    def broken(node):
        def action(state, runtime):
            raise error
        return action

    backend = LangGraphBackend(actions={**ACTIONS, "fail": broken})
    result = runner(backend).run(make_case(recover(fail(), add()))).to_dict()
    # Unrecognized exceptions are crash candidates; undeclared program effects violate the contract.
    own = not isinstance(error, InjectedFailure)
    assert (result["crashes"], result["contract_violations"]) == ((["langgraph"], []) if own else ([], ["langgraph"]))
    for observation in result["natives"].values():
        assert observation["status"] == ("unexpected_exception" if own else "schema_violation")
        assert observation["error"]["exception"].endswith(type(error).__name__ if own else "SchemaViolation")
        if not own:
            assert "InjectedFailure: outside:user" in observation["error"]["stack"]
        assert not any(e["uid"] == "r.1" for e in entries(observation))


@pytest.mark.parametrize("flag,expected", [(False, 8), (True, 12)])
def test_recovery_protects_a_composed_body_as_one_failure_boundary(flag, expected):
    body = node("sequence", {}, add(), fail())
    result = runner().run(make_case(recover(body, add(5)), flag=flag)).to_dict()
    assert result["verdict"] == "passed", result
    assert result["reference"]["outputs"][0]["x"] == expected
    assert all(v["outputs"][0]["x"] == expected for v in result["natives"].values())


@pytest.mark.parametrize("routing", ["edges", "command"])
@pytest.mark.parametrize("flag,expected", [(False, 8), (True, 14)])
def test_graph_authoring_routes_a_caught_failure_to_a_composed_handler(routing, flag, expected):
    tree = node("subgraph", {}, node("sequence", {}, recover(fail(), node("sequence", {}, add(), add(5))), add()))
    case = make_case(tree, flag=flag, config={"langgraph.authoring": "graph", "langgraph.routing": routing})
    result = runner().run(case).to_dict()
    assert result["verdict"] == "passed", result
    observation = result["natives"]["langgraph"]
    assert observation["config"]["langgraph.authoring"] == "graph"
    assert observation["outputs"][0]["x"] == expected
    handler = {item.uid for item in case.program.root.walk() if item.op == "recover"}
    ran = {event["uid"] for event in entries(observation)}
    assert bool({f"{uid}.1.0" for uid in handler} & ran) is flag  # The handler's nodes run only after a failure.


def test_parallel_executes_composed_noninterfering_branches():
    left = node("sequence", {}, node("render", {"src": "x", "dst": "text"}),
                node("length", {"src": "text", "dst": "size"}))
    tree = node("parallel", {}, left, node("assign", {"dst": "y", "value": 13}))
    result = runner().run(make_case(tree)).to_dict()
    assert result["verdict"] == "passed", result
    expected = {"text": "7", "size": 1, "y": 13}
    assert all(all(v["outputs"][0][k] == value for k, value in expected.items())
               for v in result["natives"].values())


def test_generic_direct_return_lowering_still_finds_langgraph_10(tmp_path):
    case = make_case(node("subgraph", {}, recover(fail(), add())))
    structured = runner().run(case).to_dict()
    assert structured["verdict"] == "passed", structured
    assert structured["contract"]["raises"] == []
    assert structured["reference"]["status"] == "ok"
    assert structured["reference"]["outputs"][0]["x"] == 8
    assert structured["natives"]["langgraph"]["status"] == "ok"
    direct = with_config(case, **{"langgraph.lowering": "direct-return"})
    control = runner().run(with_calls(direct, [{**first_call(case), "flag": False}])).to_dict()
    assert control["verdict"] == "passed", control
    assert control["natives"]["langgraph"]["outputs"][0]["x"] == 7
    checked = runner().run(direct)
    result = checked.to_dict()
    # Framework versions may fix the issue. The test must not require the bug to persist.
    assert result["verdict"] in {"passed", "crash"}
    if result["verdict"] == "crash":
        assert result["crashes"] == ["langgraph"]
        assert result["reference_differential"] == {"langgraph": "termination_mismatch"}
        assert result["natives"]["langgraph"]["error"]["exception"] == "langgraph.errors.ParentCommand"
        _, path = save_finding(checked, tmp_path)
        assert runner().run(load(path)).decision.verdict == "crash"
    else:
        assert result["natives"]["langgraph"]["outputs"][0]["x"] == 8


class AlteredBackend(LangGraphBackend):
    def __init__(self, alteration):
        super().__init__()
        self.alteration = alteration

    def execute(self, case, analysis, context):
        outputs = super().execute(case, analysis, context)
        lowering = settings(case, self.options)["langgraph.lowering"]
        return [self.alteration(lowering, output) for output in outputs]


@pytest.mark.parametrize("lowering", LangGraphBackend.options["langgraph.lowering"])
def test_wrong_output_type_detected_under_every_lowering(lowering):
    def wrong(lowering, output):
        return {**output, "x": "wrong"}
    case = make_case(node("subgraph", {}, add()), config={"langgraph.lowering": lowering})
    result = runner(AlteredBackend(wrong)).run(case).to_dict()
    assert result["verdict"] == "finding"
    assert result["contract_violations"] == ["langgraph"]


def test_boundary_schema_checker_is_generic():
    actions = {**ACTIONS, "add": lambda node: lambda state, runtime: {"x": "wrong"}}
    result = runner(LangGraphBackend(actions=actions)).run(make_case(add())).to_dict()
    assert result["verdict"] == "finding"
    assert result["natives"]["langgraph"]["error"]["exception"].endswith("SchemaViolation")


def test_reference_detects_a_lowering_specific_wrong_value(tmp_path):
    def wrong(lowering, output):
        return {**output, "x": output["x"] + (lowering == "direct-return")}
    r = runner(AlteredBackend(wrong))
    case = make_case(node("subgraph", {}, add()))
    assert r.run(case).decision.verdict == "passed"
    checked = r.run(with_config(case, **{"langgraph.lowering": "direct-return"}))
    assert checked.decision.reference_differential == {"langgraph": "output_mismatch"}
    assert checked.decision.contract_violations == []
    _, path = save_finding(checked, tmp_path)
    assert r.run(load(path)).decision == checked.decision


def test_reference_detects_a_shared_silent_error():
    def wrong(lowering, output):
        return {**output, "x": output["x"] + 1}
    result = runner(AlteredBackend(wrong)).run(make_case(node("subgraph", {}, add()))).to_dict()
    assert result["contract_violations"] == []
    assert set(result["reference_differential"].values()) == {"output_mismatch"}
    assert result["verdict"] == "finding"


def test_invalid_reference_is_not_reported_as_a_framework_finding(tmp_path):
    rules = {**REFERENCE_RULES, "add": lambda vm, node, state: {"x": "wrong"}}
    checked = runner(reference=ReferenceBackend(rules=rules)).run(make_case(add()))
    result = checked.to_dict()
    assert result["verdict"] == "invalid"
    assert result["reference"]["status"] == "schema_violation"
    assert save_finding(checked, tmp_path) is None
    assert not list(tmp_path.glob("finding-*/*.json"))


def test_illegal_exception_cannot_hide_behind_an_unrelated_allowed_source():
    def wrong(lowering, output):
        raise InjectedFailure("different_scope:user")
    result = runner(AlteredBackend(wrong)).run(make_case(fail(), flag=False)).to_dict()
    assert result["contract"]["raises"] == ["r:user"]
    assert result["verdict"] == "finding"


def test_budget_exhaustion_is_inconclusive():
    def wrong(lowering, output):
        raise BudgetExceeded()
    result = runner(AlteredBackend(wrong)).run(make_case(add())).to_dict()
    assert result["verdict"] == "inconclusive"
    assert set(result["reference_differential"].values()) == {"inconclusive"}


def test_new_op_requires_only_three_registrations():
    spec = OpSpec("new_constant", {"v": choices(-2, 5)},
                  lambda c, n, children: pure({}, {"new_field": Type.INT}))
    registry = {spec.name: spec}
    backend = LangGraphBackend(actions={spec.name: lambda n: lambda state, runtime: {"new_field": n.params["v"]}})
    reference = ReferenceBackend(rules={spec.name: lambda vm, n, state: {"new_field": n.params["v"]}})
    backend.check_registry(registry)
    reference.check_registry(registry)
    case = generate(registry, 12)
    result = runner(backend, registry, reference).run(case).to_dict()
    assert result["verdict"] == "passed", result
    assert "new_field" in result["natives"]["langgraph"]["outputs"][0]


def test_campaign_accounts_for_every_execution_and_does_not_save_successes(tmp_path):
    config = Campaign(max_nodes=11, min_nodes=7, max_cases=30, start_seed=1000)
    summary = run_campaign(runner(), config, tmp_path)
    cases = summary["cases"]
    assert summary["generation"]["attempted"] == 30 and cases == 30 - summary["generation"]["rejected"] > 20
    ran = cases - summary["outcomes"]["verdict"].get("invalid", 0)  # An invalid case runs on no framework.
    assert summary["executions"] == {"judged": ran, "performed": ran} == {
        "judged": sum(summary["outcomes"]["native"].values()), "performed": ran}
    assert summary["worker_incidents"] == []
    assert sum(summary["outcomes"]["reference"].values()) == cases
    diagnostics = summary["diagnostics"]
    assert sum(row["count"] for row in diagnostics["program_shapes"]) == cases
    assert min(row["nodes"] for row in diagnostics["program_shapes"]) >= 7
    assert summary["timeout_s"] == 30 and summary["final"]
    assert summary["budget"]["max_cases"] == 30 and summary["calls_per_case"] == {1: cases}
    callbacks = diagnostics["callback_invocations"]
    assert {row["op"] for row in callbacks} <= {name for name, spec in REGISTRY.items() if spec.arity == 0}
    assert {row["framework"] for row in callbacks} == {"langgraph"}
    assert all(set(row) == {"framework", "op", "role", "count"} for row in callbacks)
    assert set(summary["versions"]) == {"langgraph"}
    assert summary["environment"]["distributions"]["langgraph"] == summary["versions"]["langgraph"]
    assert summary["progress"][-1]["cases"] == cases
    assert json.loads((tmp_path / "summary.json").read_text())["cases"] == cases
    saved = list(tmp_path.glob("finding-*/*.json"))  # Each case that did not pass, and no other.
    assert len(saved) == sum(summary["findings"][digest]["cases"] for digest in summary["findings"]) == sum(
        summary["outcomes"]["verdict"].get(verdict, 0) for verdict in ("finding", "hang", "crash"))
    assert all(json.loads(path.read_text())["verdict"] in {"finding", "hang", "crash"} for path in saved)


def test_cache_and_state_are_fresh_between_replays_and_execution_orders():
    case = make_case(node("subgraph", {}, add(5)), cache=True)
    backend, info = LangGraphBackend(), analyze(case, REGISTRY)
    cases = [with_config(case, **{"langgraph.lowering": lowering})
             for lowering in LangGraphBackend.options["langgraph.lowering"]]
    first = [observe(backend, item, info, 30) for item in cases]
    second = [observe(backend, item, info, 30) for item in reversed(cases)]
    assert first == list(reversed(second))
    assert first[0].outputs[0]["x"] == 12


def test_invocation_trace_reuses_one_compiled_graph_and_warms_its_cache():
    case = make_case(add(), cache=True, calls=[{"x": 7, "flag": True}] * 5)
    result = runner().run(case).to_dict()
    assert result["verdict"] == "passed", result
    assert len(result["reference"]["outputs"]) == 5
    for variant in result["natives"].values():
        assert [value["x"] for value in variant["outputs"]] == [8] * 5
        operations = [e["operation"] for e in variant["events"] if e["kind"] == "cache"]
        assert operations.count("miss") == 1
        assert operations.count("set") == 1
        assert operations.count("hit") == 4
        callbacks = entries(variant)
        assert len(callbacks) == 1
        assert callbacks[0]["call"] == 0


def test_invocation_trace_accepts_distinct_schema_valid_inputs():
    case = make_case(recover(fail(), add()), calls=({"x": 7, "flag": False}, {"x": 7, "flag": True}))
    result = runner().run(case).to_dict()
    assert result["verdict"] == "passed", result
    assert [value["x"] for value in result["reference"]["outputs"]] == [7, 8]
    assert all([value["x"] for value in variant["outputs"]] == [7, 8]
               for variant in result["natives"].values())


@pytest.mark.parametrize("failed_call", range(5))
def test_failure_preserves_every_completed_call(failed_call):
    calls = tuple({"x": index, "flag": index == failed_call} for index in range(5))
    result = runner().run(make_case(node("subgraph", {}, fail()), calls=calls))
    assert result.decision.verdict == "passed"
    for observation in (result.reference, *result.natives.values()):
        assert observation.status == "declared_failure"
        assert observation.outputs == list(calls[:failed_call])
        assert observation.failed_call == failed_call
        assert observation.effects == ["r.0:user"]


@pytest.mark.parametrize("fault", ["early", "late", "wrong_prefix"])
def test_oracles_detect_wrong_failure_position_and_wrong_successful_prefix(fault, tmp_path):
    def faulty(node):
        count = 0
        def action(state, runtime):
            nonlocal count
            index, count = count, count + 1
            if (fault == "early" or index == (2 if fault == "late" else 1)):
                raise InjectedFailure(f"{node.uid}:user")
            return {node.params["field"]: state[node.params["field"]] + (fault == "wrong_prefix")}
        return action
    backend = LangGraphBackend(actions={**ACTIONS, "fail": faulty})
    calls = ({"x": 7, "flag": False}, {"x": 9, "flag": True}, {"x": 11, "flag": True})
    r = runner(backend)
    result = r.run(make_case(fail(), calls=calls))
    expected = "output_mismatch" if fault == "wrong_prefix" else "failure_position_mismatch"
    assert result.decision.verdict == "finding"
    assert not result.decision.contract_violations
    assert result.decision.reference_differential == {"langgraph": expected}
    assert result.reference.outputs == [calls[0]]
    assert result.reference.failed_call == 1
    _, path = save_finding(result, tmp_path)
    assert r.run(load(path)).decision == result.decision


def test_completed_prefix_is_type_checked_even_if_a_later_call_fails():
    class InvalidPrefix(LangGraphBackend):
        def execute(self, case, analysis, context):
            with context.call(0):
                context.record({"x": "wrong", "flag": False})
            with context.call(1):
                raise InjectedFailure("r:user")
    result = runner(InvalidPrefix()).run(make_case(fail(), calls=({"x": 7, "flag": False}, {"x": 9, "flag": True})))
    assert result.decision.contract_violations == ["langgraph"]
    assert all(value.outputs[0]["x"] == "wrong" for value in result.natives.values())


@pytest.mark.parametrize("error,status", [(ValueError("unexpected"), "unexpected_exception"),
                                         (BudgetExceeded(), "timeout")])
def test_other_exceptional_returns_preserve_the_completed_prefix(error, status):
    class FailingExecutor:
        def execute(self, case, analysis, context):
            with context.call(0):
                context.record({"x": 8, "flag": True})
            with context.call(1):
                raise error
    case = make_case(add(), calls=[{"x": 7, "flag": True}] * 2)
    observed = observe(FailingExecutor(), case, analyze(case, REGISTRY), 30)
    assert observed.status == status
    assert observed.outputs == [{"x": 8, "flag": True}]
    assert observed.failed_call == 1


def test_invocation_trace_is_schema_checked_and_bounded():
    case = make_case(add())
    assert runner().run(with_calls(case, ())).decision.verdict == "invalid"
    assert runner().run(with_calls(case, [first_call(case)] * 6)).decision.verdict == "invalid"
    assert runner().run(with_calls(case, ({"x": 7, "flag": "wrong"},))).decision.verdict == "invalid"


@pytest.mark.parametrize("response", [None, {}, (), [], [{"x": 8}], [{"x": 8, "flag": True}] * 2])
def test_executor_protocol_rejects_malformed_output_sequences(response):
    class MalformedBackend(LangGraphBackend):
        def execute(self, case, analysis, context):
            return response
    result = runner(MalformedBackend()).run(make_case(add()))
    assert result.decision.verdict == "finding"
    assert result.decision.contract_violations == ["langgraph"]
    assert all(value.status == "schema_violation" for value in result.natives.values())
    assert all(isinstance(value.outputs, list) for value in result.natives.values())


def test_successive_pauses_of_one_node_receive_successive_replies_across_calls():
    accumulate = node("invoke", {"call": {
        "tool": {"params": {"p0": "int", "p1": "int"}, "defaults": {},
                 "body": {"op": "add", "args": [{"var": "p0"}, {"var": "p1"}]}},
        "args": {"p0": {"var": "x"}, "p1": {"var": "y"}}, "dst": "x"}})
    tree = node("repeat", {"count": 2}, node("sequence", {}, node("request", {"dst": "y"}), accumulate))
    calls = ({"x": 0, "flag": False}, {"x": 0, "flag": False})
    # Four pauses of r.0.0 consume the three replies in order, then cycle.
    case = make_case(tree, replies={"r.0.0": (1, 10, 100)}, calls=calls)
    result = runner().run(case)
    assert result.decision.verdict == "passed", result.to_dict()
    expected = [{"x": 11, "y": 10, "flag": False}, {"x": 101, "y": 1, "flag": False}]
    for observation in (result.reference, *result.natives.values()):
        assert observation.outputs == expected


def test_state_uses_native_last_value_channels_that_reject_parallel_collisions():
    from langgraph.channels import LastValue
    from langgraph.errors import InvalidUpdateError
    from langgraph.graph import START, StateGraph

    from agentsmith.backends.langgraph.lowering import COMPOSITES, Compiler, _schema
    from agentsmith.events import Trace

    case = make_case(node("parallel", {}, add(), node("render", {"src": "x", "dst": "label"})))
    analysis = analyze(case, under(REGISTRY, LangGraphBackend.conditions))
    graph = Compiler(case.program, analysis, ACTIONS, COMPOSITES, Trace()).compile(case.program.root)
    assert all(type(graph.channels[key]) is LastValue for key in ("x", "flag", "label"))
    # The guard the adapter relies on: two writes to one field in a superstep are rejected natively.
    builder = StateGraph(_schema("S", {"x": Type.INT}))
    builder.add_node("a", lambda state: {"x": 1})
    builder.add_node("b", lambda state: {"x": 2})
    builder.add_edge(START, "a")
    builder.add_edge(START, "b")
    with pytest.raises(InvalidUpdateError):
        builder.compile().invoke({"x": 0})


def test_an_environment_interaction_the_reference_does_not_make_is_a_mismatch():
    outputs = [{"x": 7, "flag": False}]
    reference = Observation("ok", outputs=outputs, replies={"r.0": 1})
    asked_again = Observation("ok", outputs=outputs, replies={"r.0": 2})  # Same outputs: one answer cycled.
    decision = judge({"langgraph": asked_again}, reference)
    assert decision.verdict == "finding" and decision.reference_differential == {"langgraph": "interaction_mismatch"}


def test_specifications_do_not_import_target_frameworks():
    import subprocess
    import sys
    subprocess.run([sys.executable, "-B", "-c",
        "import sys; import agentsmith.specs.core; "
        "assert not any(n.split('.')[0] in {'langgraph', 'langchain_core', 'agent_framework', 'google'} "
        "for n in sys.modules)"], check=True)


def test_missing_reference_rules_are_refused():
    with pytest.raises(ValueError, match="missing reference semantics: .*'add'"):
        runner(reference=ReferenceBackend(rules={}))


def test_the_reference_detects_a_silently_swallowed_declared_failure():
    backend = LangGraphBackend(actions={**ACTIONS, "fail": lambda n: lambda state, runtime: {
        n.params["field"]: state[n.params["field"]]}})
    result = runner(backend).run(make_case(fail()))
    assert result.decision.verdict == "finding" and not result.decision.contract_violations
    assert result.decision.reference_differential == {"langgraph": "termination_mismatch"}
