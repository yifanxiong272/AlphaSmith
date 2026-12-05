import shutil
from dataclasses import replace
from random import Random

import pytest
from environment import installed, requires

from agentsmith.analysis import analyze
from agentsmith.backends.catalog import select
from agentsmith.backends.langgraphjs.bridge import HERE as JS
from agentsmith.backends.reference import ReferenceBackend
from agentsmith.contracts import INT64, Contract, InjectedFailure, Invalid, Type, failure_effects, matches, use_ints
from agentsmith.execution import check_config
from agentsmith.generation import generate, generate_program
from agentsmith.ir import Case, Inputs, Node, OpSpec, Program, under
from agentsmith.runner import Runner
from agentsmith.specs.core import REGISTRY, choices, pure


def node(op, params=None, *children):
    return Node(op, params or {}, children)


def identity(tree, uid="r"):
    return replace(tree, uid=uid, children=tuple(identity(c, f"{uid}.{i}") for i, c in enumerate(tree.children)))


def make_case(tree, *, flag=True, cache=False, inputs=None, schema=None, replies=None, calls=None, config=None):
    tree = identity(tree)
    schema = schema if schema is not None else {"x": Type.INT, "flag": Type.BOOL}
    inputs = inputs if inputs is not None else {"x": 7, "flag": flag}
    calls = tuple(calls) if calls is not None else (inputs,)
    config = {**({"langgraph.cache": True} if cache else {}), **(config or {})}
    return Case(Program(schema, tree), Inputs(calls, replies or {}, config))


def with_config(case, **config):
    return replace(case, inputs=replace(case.inputs, config={**case.inputs.config, **config}))


def with_calls(case, calls):
    return replace(case, inputs=replace(case.inputs, calls=tuple(calls)))


def first_call(case):
    return case.inputs.calls[0]


def add(delta=1, key="x"):
    return node("add", {"field": key, "delta": delta})


def fail(key="x", predicate="flag"):
    return node("fail", {"field": key, "predicate": predicate})


def recover(body, handler):
    return node("recover", {}, body, handler)


def test_contract_has_only_three_required_parts():
    assert list(Contract.__dataclass_fields__) == ["inputs", "outputs", "raises", "memory"]
    assert not Contract({}, {}, frozenset()).memory.schema
    with pytest.raises(TypeError):
        Contract({}, {})
    assert not matches({"x": Type.INT}, {"x": True})
    assert matches({"x": Type.INT}, {"x": 1, "other": 2})
    assert not matches({"x": Type.INT}, {"x": 1, "other": 2}, exact=True)


def test_sequence_propagates_types_without_requiring_initial_intermediate_field():
    tree = node("sequence", {}, node("render", {"src": "x", "dst": "label"}),
                node("length", {"src": "label", "dst": "size"}))
    case = make_case(tree)
    info = analyze(case, REGISTRY)
    assert info.contract.inputs == {"x": Type.INT}
    assert info.contract.outputs == {"label": Type.STR, "size": Type.INT}
    assert info.final_schema == {"x": Type.INT, "flag": Type.BOOL, "label": Type.STR, "size": Type.INT}
    with pytest.raises(Invalid):
        analyze(make_case(node("length", {"src": "label", "dst": "size"})), REGISTRY)


def test_scope_consumes_only_body_effects_and_keeps_handler_and_sibling_failures():
    info = analyze(make_case(node("sequence", {}, recover(fail(), add()), fail())), REGISTRY)
    assert info.contract.raises == {"r.1:user"}
    info = analyze(make_case(recover(fail(), fail())), REGISTRY)
    assert info.contract.raises == {"r.1:user"}
    assert not analyze(make_case(recover(fail(), add())), REGISTRY).contract.raises


def test_choice_and_repeat_compose_existing_contracts():
    tree = node("sequence", {},
                node("choice", {"predicate": "flag"}, add(1), add(5)),
                node("repeat", {"count": 3}, add(1)))
    info = analyze(make_case(tree), REGISTRY)
    assert info.contract.inputs == {"flag": Type.BOOL, "x": Type.INT}
    assert info.contract.outputs == {"x": Type.INT}
    assert not info.contract.raises
    with pytest.raises(Invalid):
        analyze(make_case(node("choice", {"predicate": "flag"}, add(),
                               node("assign", {"dst": "y", "value": 0}))), REGISTRY)


def test_choice_passes_on_a_field_only_the_other_branch_writes():
    tree = node("choice", {"predicate": "flag"}, add(), node("assign", {"dst": "y", "value": 0}))
    info = analyze(make_case(tree, schema={"x": Type.INT, "y": Type.INT, "flag": Type.BOOL},
                             inputs={"x": 7, "y": 0, "flag": True}), REGISTRY)
    assert info.contract.inputs == {"flag": Type.BOOL, "x": Type.INT, "y": Type.INT}
    assert info.contract.outputs == {"x": Type.INT, "y": Type.INT}


def test_recovery_passes_on_a_field_only_one_child_writes():
    tree = recover(node("sequence", {}, node("assign", {"dst": "y", "value": 13}), fail()), add())
    case = make_case(tree, schema={"x": Type.INT, "y": Type.INT, "flag": Type.BOOL}, inputs={"x": 7, "y": 0, "flag": True})
    info = analyze(case, REGISTRY)
    assert info.contract.inputs["y"] == Type.INT and info.contract.outputs == {"x": Type.INT, "y": Type.INT}
    with pytest.raises(Invalid):  # A field only one child writes exists before the recovery.
        analyze(make_case(tree), REGISTRY)


def test_recovery_accepts_composed_bodies_and_handlers():
    body = node("sequence", {}, add(), fail())
    info = analyze(make_case(recover(body, add(5))), REGISTRY)
    assert info.contract.outputs == {"x": Type.INT}
    assert not info.contract.raises
    analyze(make_case(recover(fail(), node("sequence", {}, add(), add()))), REGISTRY)


@pytest.mark.requires("microsoft")
def test_a_composed_handler_runs_where_a_native_path_expresses_it():
    from agentsmith.backends.catalog import select
    from agentsmith.backends.reference import ReferenceBackend
    from agentsmith.runner import Runner
    handled = recover(node("sequence", {}, add(), fail()), node("sequence", {}, add(5), add(-1)))
    backends, registry = select(("langgraph", "microsoft"), REGISTRY)
    config = {"langgraph.authoring": "graph", "microsoft.authoring": "graph"}
    result = Runner(registry, backends, ReferenceBackend(), 30).run(make_case(handled, config=config))
    assert result.decision.verdict == "passed"
    assert result.natives["langgraph"].config["langgraph.authoring"] == "graph"  # Routed to by the error handler.
    assert result.natives["microsoft-agent-framework"].config["microsoft.authoring"] == "functional"  # Graphs have no recovery hook.


def test_parallel_accepts_composed_noninterfering_branches_only():
    left = node("sequence", {}, node("render", {"src": "x", "dst": "text"}),
                node("length", {"src": "text", "dst": "size"}))
    analyze(make_case(node("parallel", {}, left, node("assign", {"dst": "y", "value": 13}))), REGISTRY)
    interfering = node("sequence", {}, node("render", {"src": "x", "dst": "text"}),
                       node("length", {"src": "text", "dst": "size"}))
    with pytest.raises(Invalid):
        analyze(make_case(node("parallel", {}, add(), interfering)), REGISTRY)


FLAKY = node("flaky", {"field": "x"})
CALLING = node("model", {"agent": {"tools": [{"name": "t0", "definition": {
    "params": {"p0": "int"}, "defaults": {"p0": 4}, "body": {"op": "add", "args": [{"var": "p0"}, 5]}}}],
    "interceptor": "none", "prompt": ["x"], "dst": "label"}})
SCRIPT = {"turns": [[{"id": "c0", "name": "t0", "args": {"p0": 2}}]], "answer": [{"call": "c0"}]}
# Compositions that only some frameworks' documented behavior rules out, each with replies that make the
# difference show.
NAMED = {
    "composite-reads": (node("parallel", {}, add(), node("sequence", {}, node("assign", {"dst": "y", "value": 0}),
                                                           node("render", {"src": "x", "dst": "text"}))), {}),
    "shared-reads": (node("parallel", {}, add(), node("render", {"src": "x", "dst": "text"})), {}),
    "retry-restartable": (node("retry", {"attempts": 2}, node("sequence", {}, FLAKY, FLAKY)),
                          {"r.0.0": (False,), "r.0.1": (True, False)}),
    "recovered-flaky-without-pause": (node("sequence", {}, recover(FLAKY, add(-1)), node("request", {"dst": "y"})),
                                      {"r.0.0": (True, False), "r.1": (7,)}),
    "retried-flaky-without-pause": (node("sequence", {}, node("retry", {"attempts": 2}, FLAKY),
                                         node("request", {"dst": "y"})), {"r.0.0": (True, False), "r.1": (7,)}),
    "retried-steps": (node("retry", {"attempts": 2}, node("sequence", {}, node("request", {"dst": "y"}), fail())),
                      {"r.0.0": (7,)}),
}
# The configurations on which the frameworks that declare each condition differ from the reference.
DIFFERING = {("composite-reads", "langgraph"): {}, ("composite-reads", "langgraphjs"): {}, ("shared-reads", "crewai"): {},
             ("retry-restartable", "adk"): {},
             ("recovered-flaky-without-pause", "microsoft"): {"microsoft.authoring": "functional"},
             ("recovered-flaky-without-pause", "langgraph"): {"langgraph.authoring": "functional"},
             ("retried-flaky-without-pause", "microsoft"): {"microsoft.authoring": "functional"},
             ("retried-steps", "llamaindex"): {}}
# Compositions just beyond a condition, which the frameworks declaring it run like the reference: a branch that
# runs as one node of the fork's step or reads only what it wrote itself, an unreliable service no retry or
# recovery handles, or one in a handler.
BEYOND = {
    "composite-reads": [node("parallel", {}, add(), node(op, params, node("render", {"src": "x", "dst": "text"})))
                        for op, params in (("subgraph", {}), ("retry", {"attempts": 2}))] + [
        node("parallel", {}, add(), node("map", {"count": "y", "index": "i"}, node("render", {"src": "x", "dst": "text"})))],
    "shared-reads": [node("parallel", {}, add(), node("render", {"src": "y", "dst": "text"})),
                     node("parallel", {}, add(), node("sequence", {}, node("assign", {"dst": "y", "value": 0}),
                                                      node("render", {"src": "y", "dst": "text"})))],
    "recovered-flaky-without-pause": [node("sequence", {}, FLAKY, node("request", {"dst": "y"})),
                                      node("sequence", {}, recover(fail(), FLAKY), node("request", {"dst": "y"})),
                                      node("sequence", {}, node("request", {"dst": "y"}), recover(FLAKY, add(-1)))],
    "retried-flaky-without-pause": [node("sequence", {}, node("request", {"dst": "y"}), node("retry", {"attempts": 2}, FLAKY)),
                                    node("sequence", {}, node("retry", {"attempts": 1}, FLAKY), node("request", {"dst": "y"}))],
    "retry-restartable": [node("retry", {"attempts": 2}, node("sequence", {}, fail(), FLAKY))],
    "retried-steps": [node("retry", {"attempts": 2}, node("request", {"dst": "y"})),
                      node("retry", {"attempts": 2}, node("sequence", {}, add(), FLAKY)),
                      node("retry", {"attempts": 2}, node("sequence", {}, node("request", {"dst": "y"}), add()))],
}
FRAMEWORKS = ("langgraph", "microsoft", "adk", "llamaindex", "langgraphjs", "crewai")


def forked(check):
    """Run `check()` in a forked child, so that the threads a framework leaves running (CrewAI's event bus)
    stay out of this process, which later tests fork workers from."""
    import multiprocessing
    context = multiprocessing.get_context("fork")
    receiver, sender = context.Pipe(duplex=False)

    def run():
        try:
            check()
            sender.send(None)
        except BaseException as exc:
            sender.send(repr(exc))
    child = context.Process(target=run)
    child.start()
    sender.close()
    try:
        failure = receiver.recv()
    except EOFError:
        failure = "the child exited without a result"
    child.join()
    assert failure is None, (failure, child.exitcode)


def apart(project, check):
    """`check()`, forked for CrewAI, whose event bus keeps threads running."""
    if project == "crewai":
        forked(check)
    else:
        check()


@pytest.mark.parametrize("project", FRAMEWORKS)
@pytest.mark.parametrize("name", NAMED)
def test_a_framework_declares_a_condition_exactly_where_its_behavior_differs(name, project):
    """A framework that declares a condition differs from the reference once it is dropped, and one that does not
    agrees with the reference on a composition only the condition rules out (under its default configuration)."""
    if project == "langgraphjs" and not (shutil.which("node") and (JS / "node_modules").exists()):
        pytest.skip("Node or the LangGraph.js packages are not installed")
    tree, replies = NAMED[name]
    backends, registry = select((project,), REGISTRY)
    if any(item.op not in registry for item in tree.walk()):
        pytest.skip(f"{project} expresses no {name}")
    declared = name in {item.name for spec in registry.values() for item in spec.conditions}
    assert declared == ((name, project) in DIFFERING)
    case = make_case(identity(tree), replies=replies)
    analyze(case, under(REGISTRY, frozenset()))
    if not declared:
        try:
            analyze(case, registry)
        except Invalid:
            pytest.skip(f"{project} rules the composition out by a broader condition")

    def check():
        try:
            if declared:
                with pytest.raises(Invalid):
                    analyze(case, registry)
                with pytest.raises(Invalid):  # Several frameworks keep the conditions of each.
                    others = (other for other in FRAMEWORKS[:2] if installed(other))
                    analyze(case, select(tuple(dict.fromkeys((project, *others))), REGISTRY)[1])
                relaxed = Runner(under(registry, frozenset()), backends, ReferenceBackend(), 60, isolated=False)
                result = relaxed.run(with_config(case, **DIFFERING[name, project]))
                # LlamaIndex stalls waiting in a nested workflow: no confirming run of the hang oracle here.
                expected = "inconclusive" if (name, project) == ("retried-steps", "llamaindex") else "finding"
                assert result.decision.verdict == expected, result.to_dict()
                return
            result = Runner(registry, backends, ReferenceBackend(), 60, isolated=False).run(case)
            assert result.natives and result.decision.verdict == "passed", result.to_dict()
        finally:
            use_ints(INT64)
    apart(project, check)


@pytest.mark.parametrize("handled", [False, True])
def test_a_retried_model_asks_approval_unless_its_body_handles_an_unreliable_failure(handled):
    """Every attempt of a retried model asks approval anew, except where its body handles an unreliable failure:
    a special case on LangGraph, whose resumed retried subgraph continues the failed attempt (README)."""
    body = node("sequence", {}, CALLING, FLAKY if handled else fail())
    replies = {"r.0.0": (SCRIPT,), **({"r.0.1": (True, False)} if handled else {})}
    case = make_case(identity(node("retry", {"attempts": 2}, body)), replies=replies,
                     config={"langgraph.agent": "create_agent", "langgraph.tool_approval": "batched"})
    backends, registry = select(("langgraph",), REGISTRY)
    result = Runner(registry, backends, ReferenceBackend(), 60, isolated=False).run(case)
    assert result.decision.verdict == "passed", result.to_dict()
    native = result.natives["langgraph"]
    assert native.config["langgraph.tool_approval"] == (None if handled else "batched")
    assert len([event for event in native.events if getattr(event, "name", None) == "pause"]) == (0 if handled else 2)


@pytest.mark.parametrize("body", [(FLAKY, "request"), ("request", FLAKY), (FLAKY,)])
def test_a_langgraph_retry_that_pauses_after_a_handled_failure_runs_as_a_graph(body):
    """A functional retry replays a failure it handled once a pause in its body is answered, so only a retry
    whose body may pause after an unreliable failure leaves the Functional API."""
    tree = node("retry", {"attempts": 2}, node("sequence", {}, *(
        node("request", {"dst": "y"}) if item == "request" else item for item in body)) if len(body) > 1 else body[0])
    case = make_case(identity(node("sequence", {}, tree, node("request", {"dst": "y"}))),
                     config={"langgraph.authoring": "functional"})
    backend = select(("langgraph",), REGISTRY)[0][0]
    assert backend.effective(case)["langgraph.authoring"] == ("functional" if len(body) == 1 else "graph")


@pytest.mark.parametrize("inside", [True, False])
def test_crewai_answers_a_request_in_a_retried_body_while_the_flow_waits(inside):
    """A retry's body runs as a nested flow, whose pause is not its parent's; elsewhere a request pauses the flow."""
    requires("crewai")
    request = node("request", {"dst": "y"})
    tree = (node("retry", {"attempts": 2}, node("sequence", {}, request, FLAKY)) if inside
            else node("sequence", {}, node("retry", {"attempts": 2}, FLAKY), request))
    replies = {item.uid: (True, False) if item.op == "flaky" else (7,) for item in identity(tree).walk()
               if item.op in {"flaky", "request"}}
    case = make_case(tree, replies=replies, schema={"x": Type.INT, "y": Type.INT, "flag": Type.BOOL},
                     inputs={"x": 1, "y": 0, "flag": True}, config={"crewai.feedback": "pause"})
    backends, registry = select(("crewai",), REGISTRY)
    assert backends[0].effective(case)["crewai.feedback"] == ("provider" if inside else "pause")

    def check():  # The retried attempt asks again, as the reference does.
        try:
            result = Runner(registry, backends, ReferenceBackend(), 60, isolated=False).run(case)
        finally:
            use_ints(INT64)
        assert result.decision.verdict == "passed", result.to_dict()
    forked(check)


@pytest.mark.requires("llamaindex")
def test_llamaindex_runs_a_retried_request_in_a_loop_like_the_reference():
    tree = node("loop", {"count": 2, "predicate": "flag"}, node("retry", {"attempts": 2}, node("request", {"dst": "y"})))
    case = make_case(tree, schema={"x": Type.INT, "y": Type.INT, "flag": Type.BOOL},
                     inputs={"x": 1, "y": 0, "flag": True}, replies={"r.0.0": (5, 7)})
    backends, registry = select(("llamaindex",), REGISTRY)
    try:
        result = Runner(registry, backends, ReferenceBackend(), 60, isolated=False).run(case)
    finally:
        use_ints(INT64)
    assert result.decision.verdict == "passed" and result.reference.replies == {"r.0.0": 2}, result.to_dict()


@pytest.mark.parametrize("name", BEYOND)
def test_a_framework_runs_compositions_beyond_a_condition_it_declares_like_the_reference(name):
    for project, config in ((project, config) for (condition, project), config in DIFFERING.items()
                            if condition == name):
        if project == "langgraphjs" and not (shutil.which("node") and (JS / "node_modules").exists()):
            continue
        if not installed(project):
            continue

        def check():
            backends, registry = select((project,), REGISTRY)
            runner = Runner(registry, backends, ReferenceBackend(), 60, isolated=False)
            for tree in BEYOND[name]:
                case = make_case(identity(tree), schema={"x": Type.INT, "y": Type.INT, "text": Type.STR, "flag": Type.BOOL},
                                 inputs={"x": 1, "y": 0, "text": "ab", "flag": True}, config=config)
                case = replace(case, inputs=replace(case.inputs, replies={
                    item.uid: (True, False) if item.op == "flaky" else (7,)
                    for item in case.program.root.walk() if item.op in {"flaky", "request"}}))
                try:
                    result = runner.run(case)
                finally:
                    use_ints(INT64)
                assert result.decision.verdict == "passed", (project, result.to_dict())
        apart(project, check)


def test_mixed_exception_group_or_wrapping_cannot_mask_a_framework_error():
    injected = InjectedFailure("r:user")
    assert failure_effects(injected) == {"r:user"}
    assert failure_effects(ExceptionGroup("group", [injected])) == {"r:user"}
    assert failure_effects(ExceptionGroup("group", [injected, ValueError()])) is None
    wrapper = RuntimeError("extra error")
    wrapper.__cause__ = injected
    assert failure_effects(wrapper) is None


@pytest.mark.parametrize("tree", [
    recover(fail(), node("assign", {"dst": "y", "value": 0})),
    node("recover", {"route": "parent"}, fail(), add()),
    node("parallel", {}, add(), add()),
    # A failing branch only beside a sibling without observable effects, and never two.
    node("parallel", {}, fail(), node("put", {"namespace": "shared", "key": "a", "src": "flag"})),
    node("parallel", {}, fail(), node("sequence", {}, node("assign", {"dst": "y", "value": 0}), fail("y"))),
])
def test_illegal_combinations_rejected_by_spec(tree):
    with pytest.raises(Invalid):
        analyze(make_case(tree), REGISTRY)


def test_recovery_semantics_do_not_contain_a_backend_exit_strategy():
    tree = node("subgraph", {}, recover(fail(), add()))
    assert tree.children[0].params == {}
    analyze(make_case(tree), REGISTRY)


def request(dst="y"):
    return node("request", {"dst": dst})


def test_exact_replay_and_inputs_are_validated():
    case = make_case(node("sequence", {}, add(), request()), replies={"r.1": (8, -3)}, cache=True)
    assert Case.from_dict(case.to_dict()) == case
    assert set(case.to_dict()) == {"program", "inputs"}
    analyze(case, REGISTRY)
    with pytest.raises(Invalid):
        analyze(with_calls(case, [{"x": True, "flag": False}]), REGISTRY)
    with pytest.raises(Invalid):
        analyze(with_calls(case, []), REGISTRY)
    with pytest.raises(Invalid):
        analyze(with_calls(case, [first_call(case)] * 6), REGISTRY)
    options = {"langgraph.cache": (False, True)}
    check_config(case.inputs.config, options)
    for config in ({"langgraph.cache": 1}, {"langgraph.cache": None}, {"unknown.option": True}):
        with pytest.raises(Invalid):
            check_config(config, options)


@pytest.mark.parametrize("replies", [
    {},  # missing
    {"r.1": ()},  # empty
    {"r.1": (True,)},  # ill-typed: a Boolean is not an integer
    {"r.1": ("7",)},
    {"r.1": [7]},  # replies are tuples
    {"r.1": (7,), "r.0": (1,)},  # extra: add does not pause
])
def test_replies_must_exactly_cover_pausing_nodes_with_typed_nonempty_sequences(replies):
    case = make_case(node("sequence", {}, add(), request()), replies=replies)
    with pytest.raises(Invalid):
        analyze(case, REGISTRY)


def test_new_registered_op_needs_no_generator_or_inference_changes():
    fresh = OpSpec("new_constant", {"v": choices(-2, 5)},
                   lambda ctx, n, children: pure({}, {"new_field": Type.INT}))
    registry = {fresh.name: fresh}
    for seed in range(8):
        case = generate(registry, seed)
        assert case.program.root.op == fresh.name
        assert analyze(case, registry).contract.outputs == {"new_field": Type.INT}


@pytest.mark.parametrize("composition", ["map", "retry", "parallel"])
@pytest.mark.parametrize("replying", [False, True])
@pytest.mark.parametrize("name", ["new_leaf", "assign"])
def test_composition_queries_the_active_registry(composition, replying, name):
    leaf = OpSpec(name, {}, lambda c, n, _: pure({}, {"y": Type.INT}),
                  reply=REGISTRY["request"].reply if replying else None)
    tree = {"map": node("map", {"count": "x", "index": "i"}, node(name)),
            "retry": node("retry", {"attempts": 2}, node("sequence", {}, node(name), fail())),
            "parallel": node("parallel", {}, fail(), node(name))}[composition]
    registry = {**REGISTRY, name: leaf}
    replies = {{"parallel": "r.1", "retry": "r.0.0", "map": "r.0"}[composition]: (7,)} if replying else {}
    case = make_case(tree, replies=replies)
    # Ill-formed in a map or beside a failing branch; a framework-specific condition fails where a retry resumes its
    # body (ADK).
    if replying:
        with pytest.raises(Invalid, match={"map": "a map body writes the heap or consumes replies",
                                           "parallel": "a parallel branch may fail beside a sibling",
                                           "retry": r"condition: retry \(retry-restartable\)"}[composition]):
            analyze(case, registry)
    else:
        assert "y" in analyze(case, registry).contract.outputs


def test_generation_is_valid_bounded_and_separates_structure_from_inputs():
    seen = set()
    for seed in range(300):
        first = generate(REGISTRY, seed, 13)
        assert first.program == generate_program(REGISTRY, Random(seed), 13)
        assert first == generate(REGISTRY, seed, 13)
        assert len(list(first.program.root.walk())) <= 13
        analyze(first, REGISTRY)
        seen.update(n.op for n in first.program.root.walk())
    assert seen == set(REGISTRY)


def test_duplicate_node_identity_is_invalid():
    tree = node("sequence", {}, add(), add())
    case = make_case(tree)
    root = case.program.root
    duplicate = replace(root, children=(root.children[0], root.children[0]))
    with pytest.raises(Invalid):
        analyze(replace(case, program=replace(case.program, root=duplicate)), REGISTRY)


@pytest.mark.requires("microsoft")
def test_arithmetic_leaving_the_64_bit_integer_domain_makes_the_case_invalid():
    from agentsmith.backends.catalog import select
    from agentsmith.backends.reference import ReferenceBackend
    from agentsmith.runner import Runner
    from agentsmith.specs.core import REGISTRY
    double = {"params": {"p0": "int"}, "defaults": {}, "body": {"op": "add", "args": [{"var": "p0"}, {"var": "p0"}]}}
    tree = node("invoke", {"call": {"tool": double, "args": {"p0": {"var": "x"}}, "dst": "x"}})
    for _ in range(3):
        tree = node("repeat", {"count": 3}, tree)
    backends, registry = select(("langgraph", "microsoft"), REGISTRY)
    runner = Runner(registry, backends, ReferenceBackend(), 30)
    assert runner.run(make_case(tree, inputs={"x": 1, "flag": False})).decision.verdict == "passed"
    huge = {"x": 2**53 + 1, "flag": False}  # 2**27 times larger after the loops.
    result = runner.run(make_case(tree, inputs=huge))
    assert result.decision.verdict == "invalid" and result.reference.status == "out_of_range" and not result.natives
    # A tool result inside a model run is checked the same way on both sides.
    agent = {"tools": [{"name": "t0", "definition": double}], "interceptor": "none", "prompt": [], "dst": "answer"}
    script = {"turns": [[{"id": "c", "name": "t0", "args": {"p0": 2**62}}]], "answer": [{"call": "c"}]}
    result = runner.run(make_case(node("model", {"agent": agent}), replies={"r": (script,)}, inputs={"x": 0, "flag": False}))
    assert result.decision.verdict == "invalid" and result.reference.status == "out_of_range"


def test_a_framework_state_missing_a_declared_field_is_a_schema_violation():
    # A framework that drops a write (LangGraph #7589 replays a failure as an empty success) must
    # be judged by the contract, not crash the adapter.
    from agentsmith.backends.native import joined
    from agentsmith.contracts import SchemaViolation
    from agentsmith.functions import combined
    with pytest.raises(SchemaViolation, match="r: map instance update: missing"):
        combined("r", {"size": Type.INT}, [{"size": 1}, {"x": 1}])
    with pytest.raises(SchemaViolation, match="r: branch state: missing"):
        joined("r", [{"x": 1, "y": 2}, {"x": 1}], [{"y": Type.INT}, {"size": Type.INT}])


def test_our_own_checks_are_recognized_whatever_a_framework_wraps_them_in():
    from agentsmith.contracts import OutOfRange, SchemaViolation
    from agentsmith.execution import classified
    def raised_from(inner):
        try:
            raise RuntimeError("framework") from inner
        except RuntimeError as exc:
            return exc
    for check, status in ((SchemaViolation("s"), "schema_violation"), (OutOfRange("o"), "out_of_range")):
        assert classified(check, frozenset())[0] == status
        assert classified(ExceptionGroup("g", [InjectedFailure("r:user"), check]), frozenset())[0] == status
        assert classified(raised_from(check), frozenset())[0] == status
    assert classified(RuntimeError("framework"), frozenset()) == ("unexpected_exception", None)


@pytest.mark.parametrize("grouped", (False, True))
def test_payload_boundary_rejects_undeclared_effects_before_native_recovery(grouped):
    from agentsmith.backends.native import checked_span
    from agentsmith.contracts import SchemaViolation
    from agentsmith.events import Trace

    error = InjectedFailure("other:user")
    if grouped:
        error = ExceptionGroup("failures", [InjectedFailure("r:user"), error])
    trace = Trace()
    contract = Contract({}, {}, frozenset({"r:user"}))
    with pytest.raises(SchemaViolation, match="other:user") as caught:
        with checked_span("r", contract, trace, {}):
            raise error
    assert caught.value.__cause__ is error
    assert [event.phase for event in trace.events] == ["start", "raise"]


def test_payload_boundary_preserves_declared_failures_and_non_program_exceptions():
    from asyncio import CancelledError

    from agentsmith.backends.native import checked_span
    from agentsmith.events import Trace
    from agentsmith.execution import BudgetExceeded

    contract = Contract({}, {}, frozenset({"r:user"}))
    wrapped = RuntimeError("native wrapper")
    wrapped.__cause__ = InjectedFailure("other:user")
    errors = [InjectedFailure("r:user"), ExceptionGroup("declared", [InjectedFailure("r:user")]),
              ValueError("ordinary"), wrapped, BudgetExceeded(), KeyboardInterrupt(), CancelledError(),
              ExceptionGroup("mixed", [InjectedFailure("other:user"), ValueError("ordinary")])]
    for error in errors:
        with pytest.raises(type(error)) as caught:
            with checked_span("r", contract, Trace(), {}):
                raise error
        assert caught.value is error


def test_routing_and_map_counts_read_framework_state_through_its_schema():
    from agentsmith.contracts import SchemaViolation
    from agentsmith.functions import chosen, instances
    choice, mapped = node("choice", {"predicate": "flag2"}), node("map", {"count": "x2", "index": "i"})
    assert chosen(choice, {"flag2": True}) and instances(mapped, {"x2": 2}) == [{"x2": 2, "i": 0}, {"x2": 2, "i": 1}]
    for state in ({}, {"flag2": 1, "x2": "2"}, None):
        with pytest.raises(SchemaViolation):
            chosen(choice, state)
        with pytest.raises(SchemaViolation):
            instances(mapped, state)


def test_a_loop_runs_while_its_predicate_holds_within_its_bound():
    from agentsmith.backends.reference import ReferenceBackend
    from agentsmith.execution import observe
    tool = {"params": {"p0": "bool"}, "defaults": {}, "body": {"op": "not", "args": [{"var": "p0"}]}}
    negate = node("invoke", {"call": {"tool": tool, "args": {"p0": {"var": "flag"}}, "dst": "flag"}})
    def final(tree, flag):
        case = make_case(tree, flag=flag)
        return observe(ReferenceBackend(), case, analyze(case, REGISTRY), 5).outputs[0]
    bounded = node("loop", {"count": 3, "predicate": "flag"}, add(1))
    assert final(bounded, True)["x"] == 7 + 3 and final(bounded, False)["x"] == 7
    once = node("loop", {"count": 3, "predicate": "flag"}, node("sequence", {}, add(1), negate))
    assert final(once, True) == {"x": 8, "flag": False}
    with pytest.raises(Invalid, match="missing or incompatible inputs for loop"):  # A new field would exist only sometimes.
        analyze(make_case(node("loop", {"count": 2, "predicate": "flag"}, node("assign", {"dst": "y", "value": 13}))),
                REGISTRY)


def test_a_loop_takes_as_input_the_fields_it_may_leave_as_they_were():
    from agentsmith.backends.reference import RULES, Interpreter
    from agentsmith.execution import Replies
    case = make_case(node("loop", {"count": 2, "predicate": "flag"}, node("assign", {"dst": "x", "value": 13})))
    analysis = analyze(case, REGISTRY)
    inputs = analysis.node_contracts["r"].inputs
    assert inputs == {"flag": Type.BOOL, "x": Type.INT}
    vm = Interpreter(analysis, RULES, {}, Replies({}))  # The declared inputs alone are enough.
    assert vm.eval(case.program.root, {"flag": False, "x": 5}) == {"x": 5}
