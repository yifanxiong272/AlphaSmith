"""Model runs through each framework's native agent loop, against the reference."""


import pytest
from test_contracts import add, fail, identity, make_case, node, recover

from agentsmith.analysis import analyze
from agentsmith.backends.catalog import select
from agentsmith.backends.native import model_reply
from agentsmith.backends.reference import ReferenceBackend
from agentsmith.contracts import Invalid, OutOfRange, SchemaViolation, Type
from agentsmith.models import render
from agentsmith.runner import Runner
from agentsmith.specs.core import REGISTRY


PROJECTS = ("langgraph", "microsoft", "adk", "llamaindex")
INCREMENT = {"params": {"p0": Type.INT}, "defaults": {"p0": 9}, "body": {"op": "add", "args": [{"var": "p0"}, 1]}}
NEGATE = {"params": {"p0": Type.BOOL}, "defaults": {}, "body": {"op": "not", "args": [{"var": "p0"}]}}


def agent(mode="none", prompt=("x",), dst="label"):
    return {"tools": [{"name": "t0", "definition": INCREMENT}, {"name": "t1", "definition": NEGATE}],
            "interceptor": mode, "prompt": list(prompt), "dst": dst}


# Two tool-call turns (one omits a defaulted argument), then an answer citing results and a prompt field.
SCRIPT = {"turns": [[{"id": "a", "name": "t0", "args": {"p0": 4}}, {"id": "b", "name": "t1", "args": {"p0": True}}],
                    [{"id": "c", "name": "t0", "args": {}}]],
          "answer": [{"call": "a"}, {"field": "x"}, {"call": "c"}]}
ANSWERS = {"none": [5, 7, 10], "forward": [5, 7, 10], "shift_int": [6, 7, 10], "zero": [0, 7, 0]}


def runner(project, timeout=60):
    backends, registry = select((project,), REGISTRY)
    return Runner(registry, backends, ReferenceBackend(), timeout)


def model(mode="none", **kwargs):
    return node("model", {"agent": agent(mode, **kwargs)})


def checked(project, tree, replies, calls=None, config=None):
    case = make_case(tree, replies=replies, calls=calls, config=config)
    result = runner(project).run(case)
    assert result.decision.verdict == "passed", result.to_dict()
    return result


@pytest.mark.parametrize("project", PROJECTS)
@pytest.mark.parametrize("mode", ["none", "forward", "shift_int", "zero"])
def test_multi_turn_runs_answer_with_tool_results_and_prompt_fields(project, mode):
    result = checked(project, model(mode), {"r": (SCRIPT,)})
    native = result.natives[next(iter(result.natives))]
    assert native.outputs == [{"x": 7, "flag": True, "label": render(ANSWERS[mode])}]


@pytest.mark.parametrize("project", PROJECTS)
def test_runs_consume_scripts_in_occurrence_order_across_loops_and_calls(project):
    scripts = ({"turns": [], "answer": [{"field": "x"}]},
               {"turns": [[{"id": "a", "name": "t0", "args": {"p0": 1}}]], "answer": [{"call": "a"}]},
               SCRIPT)
    tree = node("repeat", {"count": 2}, node("sequence", {}, add(), model()))
    result = checked(project, tree, {"r.0.1": scripts}, calls=({"x": 0, "flag": False}, {"x": 5, "flag": True}))
    # Call 0 runs scripts 0 (x=1) and 1; call 1 runs script 2 (x=6) and script 0 again (x=7).
    assert [output["label"] for output in result.reference.outputs] == [render([2]), render([7])]
    assert all(native.outputs == result.reference.outputs for native in result.natives.values())


@pytest.mark.parametrize("project", PROJECTS)
@pytest.mark.parametrize("shape", ["parallel", "subgraph", "choice"])
def test_model_composes_with_native_orchestration(project, shape):
    trees = {
        "parallel": node("parallel", {}, model(prompt=("x",)), node("assign", {"dst": "size", "value": 13})),
        "subgraph": node("subgraph", {}, node("sequence", {}, add(), model(prompt=("x", "flag")))),
        "choice": node("choice", {"predicate": "flag"}, model(dst="text"), node("render", {"src": "x", "dst": "text"})),
    }
    uid = next(item.uid for item in identity(trees[shape]).walk() if item.op == "model")
    checked(project, trees[shape], {uid: (SCRIPT, {"turns": [], "answer": []})},
            calls=({"x": 3, "flag": True}, {"x": -4, "flag": False}, {"x": 3, "flag": True}))


@pytest.mark.parametrize("project", PROJECTS)
def test_pauses_beside_and_before_model_runs_never_consume_extra_scripts(project):
    tree = node("subgraph", {}, node("sequence", {}, node("request", {"dst": "y"}), model(prompt=("x", "y"))))
    checked(project, tree, {"r.0.0": (4, 5), "r.0.1": (SCRIPT, {"turns": [], "answer": [{"field": "y"}]})},
            calls=({"x": 1, "flag": False}, {"x": 2, "flag": False}, {"x": 3, "flag": False}))


@pytest.mark.parametrize("resume", ["live", "restore", "journal"])
@pytest.mark.requires("llamaindex")
def test_a_model_beside_a_pause_runs_once_however_llamaindex_resumes(resume):
    # Restored from a context saved once the run is idle: a model still running would be redone.
    tree = node("parallel", {}, node("request", {"dst": "y"}), model())
    checked("llamaindex", tree, {"r.0": (4,), "r.1": (SCRIPT,)}, config={"llamaindex.resume": resume})


def test_model_runs_before_a_recovered_failure_on_langgraph():
    tree = node("sequence", {}, model(dst="text"), recover(fail(), add(5)))
    checked("langgraph", tree, {"r.0": (SCRIPT, {"turns": [], "answer": [{"field": "x"}]})},
            calls=({"x": 1, "flag": False}, {"x": 2, "flag": True}, {"x": 3, "flag": True}))


@pytest.mark.parametrize("api", ["invoke", "ainvoke"])
def test_a_model_handles_a_recovered_failure_on_langgraph_under_either_api(api):
    # The handler runs in the body's error handler, which awaits the model's asynchronous form under ainvoke.
    case = make_case(recover(fail(), model()), schema={"x": Type.INT, "flag": Type.BOOL, "label": Type.STR},
                     inputs={"x": 7, "flag": True, "label": ""}, replies={"r.1": (SCRIPT,)}, config={"langgraph.api": api})
    result = runner("langgraph").run(case)
    assert result.decision.verdict == "passed", result.to_dict()


@pytest.mark.parametrize("loop", ["graph", "create_agent"])
def test_langgraph_agent_loops_agree(loop):
    checked("langgraph", model("shift_int"), {"r": (SCRIPT,)}, config={"langgraph.agent": loop})


def test_a_framework_consulting_the_model_after_its_answer_violates_the_contract(monkeypatch):
    from agentsmith.backends.langgraph import tools as native

    def extra_turn(llm, tools, wrapper, approval=None):
        loop = native.agent_graph(llm, tools, wrapper)

        class Again:
            def invoke(self, state):
                messages = loop.invoke(state)["messages"]
                return {"messages": [*messages, llm.invoke(messages)]}  # One model call too many.
        return Again()

    monkeypatch.setitem(native.AGENTS, "graph", extra_turn)
    result = runner("langgraph").run(make_case(model(), replies={"r": (SCRIPT,)}))
    observation = result.natives["langgraph"]
    assert observation.status == "schema_violation" and "after its final answer" in observation.error.message


def test_scripted_replies_check_the_conversation_they_receive():
    spec, prompt = agent(), render({"x": 7})
    first = SCRIPT["turns"][0]
    assert model_reply(spec, SCRIPT, prompt, [], {}, False) == first
    history = [[(call["id"], call["name"], call["args"]) for call in first]]
    with pytest.raises(SchemaViolation, match="earlier tool calls"):
        model_reply(spec, SCRIPT, prompt, [[("a", "t0", {"p0": 5}), history[0][1]]], {}, False)
    with pytest.raises(SchemaViolation, match="earlier tool calls"):
        model_reply(spec, SCRIPT, prompt, history * 3, {}, False)  # More turns than scripted.
    two = history + [[("c", "t0", {})]]
    results = {"a": ("t0", 5), "b": ("t1", False), "c": ("t0", 10)}
    assert model_reply(spec, SCRIPT, prompt, two, results, False) == render([5, 7, 10])
    with pytest.raises(SchemaViolation, match="exactly the model's calls"):
        model_reply(spec, SCRIPT, prompt, two, {"a": ("t0", 5)}, False)
    with pytest.raises(SchemaViolation, match="tool result for b"):
        model_reply(spec, SCRIPT, prompt, two, {**results, "b": ("t1", 0)}, False)  # Wrong type.
    with pytest.raises(SchemaViolation, match="tool identity"):
        model_reply(spec, SCRIPT, prompt, two, {**results, "b": ("t0", False)}, False)
    with pytest.raises(OutOfRange):
        model_reply(spec, SCRIPT, prompt, two, {**results, "a": ("t0", 2**63)}, False)  # Typed, but beyond 64 bits.
    with pytest.raises(SchemaViolation, match="different prompt"):
        model_reply(spec, SCRIPT, render({"y": 7}), two, results, False)
    with pytest.raises(SchemaViolation, match="after its final answer"):
        model_reply(spec, SCRIPT, prompt, two, results, True)


@pytest.mark.requires(*PROJECTS)
def test_three_frameworks_agree_on_model_runs():
    backends, registry = select(PROJECTS, REGISTRY)
    tree = node("sequence", {}, model("forward"), node("repeat", {"count": 2}, model("zero", dst="text")))
    case = make_case(tree, replies={"r.0": (SCRIPT,), "r.1.0": (SCRIPT, {"turns": [], "answer": [{"field": "x"}]})},
                     calls=({"x": 2, "flag": False}, {"x": 4, "flag": True}))
    result = Runner(registry, backends, ReferenceBackend(), 60).run(case)
    assert result.decision.verdict == "passed", result.to_dict()
    assert set(result.decision.framework_differential.values()) == {"passed"}


@pytest.mark.parametrize("name", ["class", "Registered", "handoff", "adk_request_confirmation", "len", "t", "t-1", "tx"])
def test_a_tool_is_named_t_followed_by_digits(name):
    """Names a framework keeps for its own tools (LlamaIndex's `handoff`, ADK's confirmation call) never occur."""
    def case(name):
        tools = [{"name": name, "definition": INCREMENT}, {"name": "t1", "definition": NEGATE}]
        script = {"turns": [[{"id": "a", "name": name, "args": {"p0": 7}}]], "answer": [{"call": "a"}]}
        tree = node("model", {"agent": {"tools": tools, "interceptor": "none", "prompt": [], "dst": "label"}})
        return make_case(tree, replies={"r": (script,)})
    analyze(case("t0"), REGISTRY)
    with pytest.raises(Invalid, match="model.agent"):
        analyze(case(name), REGISTRY)


@pytest.mark.parametrize("api", ["invoke", "ainvoke", "stream", "astream"])
@pytest.mark.parametrize("loop", ["graph", "create_agent"])
@pytest.mark.parametrize("mode", ["forward", "shift_int", "zero"])
def test_langgraph_agent_loops_intercept_under_every_api(api, loop, mode):
    config = {"langgraph.api": api, "langgraph.agent": loop}
    result = checked("langgraph", model(mode), {"r": (SCRIPT,)}, config=config)
    assert result.natives["langgraph"].outputs == [{"x": 7, "flag": True, "label": render(ANSWERS[mode])}]


CONCAT = {"params": {"p0": Type.STR, "p1": Type.STR}, "defaults": {"p1": "é"}, "body": {
    "op": "concat", "args": [{"var": "p0"}, {"var": "p1"}]}}
STREAMED = {"langgraph": "langgraph.model_stream", "microsoft": "microsoft.model_stream", "adk": "adk.model_stream",
            "llamaindex": "llamaindex.streaming"}
STYLES = {"langgraph": [{"langgraph.agent": loop, "langgraph.api": api} for loop in ("graph", "create_agent")
                        for api in ("invoke", "astream", "stream_events")],
          "microsoft": [{"microsoft.authoring": "graph"}, {"microsoft.authoring": "functional"},
                        {"microsoft.tool_approval": "auto"}, {"microsoft.middleware": True},
                        {"microsoft.middleware": True, "microsoft.authoring": "functional",
                         "microsoft.tool_approval": "auto"},
                        *({"microsoft.session": session, "microsoft.tool_approval": approval}
                          for session in ("fresh", "per-call") for approval in ("none", "auto")),
                        *({"microsoft.provider": True, "microsoft.session": session} for session in ("none", "per-call"))],
          "adk": [{"adk.authoring": "graph"}, {"adk.authoring": "dynamic"}],
          "llamaindex": [{"llamaindex.agent": "function"}, {"llamaindex.agent": "workflow"}]}


@pytest.mark.parametrize("project", PROJECTS)
def test_streamed_replies_answer_as_whole_ones(project, monkeypatch):
    """Arguments with quotes, escapes, non-ASCII text and integers beyond 2**53, and an answer, streamed."""
    import importlib
    streamed = []
    module = importlib.import_module(f"agentsmith.backends.{project}.tools")
    monkeypatch.setattr(module, "pieces", lambda text: streamed.append(text) or list(text) or [""])
    tools = [{"name": "t0", "definition": INCREMENT}, {"name": "t2", "definition": CONCAT}]
    script = {"turns": [[{"id": "a", "name": "t0", "args": {"p0": 2 ** 62}},
                         {"id": "b", "name": "t2", "args": {"p0": 'a"b\\c', "p1": "ü\n"}}],
                        [{"id": "c", "name": "t2", "args": {"p0": ""}}]],
              "answer": [{"call": "a"}, {"call": "b"}, {"call": "c"}, {"field": "x"}]}
    tree = node("model", {"agent": {**agent(), "tools": tools}})
    expected = render([2 ** 62 + 1, 'a"b\\cü\n', "é", 7])
    backends, registry = select((project,), REGISTRY)
    run = Runner(registry, backends, ReferenceBackend(), 60, isolated=False).run
    for style in STYLES[project]:
        for stream in (True, False):
            streamed.clear()
            result = run(make_case(tree, replies={"r": (script,)}, config={**style, STREAMED[project]: stream}))
            assert result.decision.verdict == "passed", (style, stream, result.to_dict())
            assert result.natives[next(iter(result.natives))].outputs[0]["label"] == expected
            assert streamed == ([expected] if stream else []), (style, stream)


@pytest.mark.parametrize("mode", ["none", "forward", "shift_int", "zero"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.requires("microsoft")
def test_microsoft_pass_through_middleware_wraps_the_run_and_every_call(mode, stream, monkeypatch):
    from agentsmith.backends.microsoft import tools
    calls, recording = [], []
    for kind, passing in zip(("agent", "chat", "function"), tools.PASSING):
        async def recorded(context, call_next, passing=passing, kind=kind):
            calls.append(kind)
            await passing(context, call_next)
        recorded._middleware_type = passing._middleware_type  # As the decorator marks it.
        recording.append(recorded)
    monkeypatch.setattr(tools, "PASSING", recording)
    backends, registry = select(("microsoft",), REGISTRY)
    case = make_case(model(mode), replies={"r": (SCRIPT,)},
                     config={"microsoft.middleware": True, "microsoft.model_stream": stream})
    result = Runner(registry, backends, ReferenceBackend(), 60, isolated=False).run(case)  # Records in process.
    assert result.decision.verdict == "passed", result.to_dict()
    native = result.natives["microsoft-agent-framework"]
    assert native.config["microsoft.middleware"] is True
    assert native.outputs == [{"x": 7, "flag": True, "label": render(ANSWERS[mode])}]
    # One agent run, a chat call per model call, and a function call per tool call, outside the interceptor.
    assert calls.count("agent") == 1 and calls.count("chat") == len(SCRIPT["turns"]) + 1
    assert calls.count("function") == sum(map(len, SCRIPT["turns"]))


@pytest.mark.parametrize("session", ["none", "fresh", "per-call"])
@pytest.mark.parametrize("approval", ["none", "auto"])
@pytest.mark.requires("microsoft")
def test_microsoft_sessions_keep_the_conversation_as_it_is(session, approval, monkeypatch):
    """A fresh AgentSession per conversation, or one whose history is saved around every model call."""
    from agent_framework import Agent
    from agent_framework._sessions import PerServiceCallHistoryPersistingMiddleware
    sessions, persisted, run, process = [], [], Agent.run, PerServiceCallHistoryPersistingMiddleware.process

    def running(self, *args, session=None, **kwargs):
        sessions.append(session)
        return run(self, *args, session=session, **kwargs)

    async def persisting(self, context, call_next):
        persisted.append(1)
        return await process(self, context, call_next)
    monkeypatch.setattr(Agent, "run", running)
    monkeypatch.setattr(PerServiceCallHistoryPersistingMiddleware, "process", persisting)
    backends, registry = select(("microsoft",), REGISTRY)
    case = make_case(model("forward"), replies={"r": (SCRIPT,)},
                     config={"microsoft.session": session, "microsoft.tool_approval": approval})
    result = Runner(registry, backends, ReferenceBackend(), 60, isolated=False).run(case)  # Records in process.
    assert result.decision.verdict == "passed", result.to_dict()
    assert result.natives["microsoft-agent-framework"].outputs == [
        {"x": 7, "flag": True, "label": render(ANSWERS["forward"])}]
    assert len(sessions) == 1 and (sessions[0] is None) == (session == "none" and approval == "none")
    assert len(persisted) == (len(SCRIPT["turns"]) + 1 if session == "per-call" else 0)


# One call per turn, as ReAct writes calls: arguments with quotes, escapes, non-ASCII text and an integer beyond 2**53.
SINGLE = {"turns": [[{"id": "a", "name": "t0", "args": {"p0": 2 ** 62}}], [{"id": "b", "name": "t1", "args": {"p0": True}}],
                    [{"id": "c", "name": "t0", "args": {}}]],
          "answer": [{"call": "a"}, {"call": "b"}, {"field": "x"}, {"call": "c"}]}


@pytest.mark.parametrize("mode", ["none", "forward", "shift_int", "zero"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.requires("llamaindex")
def test_llamaindex_react_agents_write_one_call_per_turn_as_text(mode, stream, monkeypatch):
    from llama_index.core.agent.workflow import ReActAgent
    runs, run = [], ReActAgent.run
    monkeypatch.setattr(ReActAgent, "run", lambda self, *args, **kwargs: runs.append(1) or run(self, *args, **kwargs))
    backends, registry = select(("llamaindex",), REGISTRY)
    runner = Runner(registry, backends, ReferenceBackend(), 60, isolated=False)
    config = {"llamaindex.agent": "react", "llamaindex.streaming": stream}
    result = runner.run(make_case(model(mode), replies={"r": (SINGLE,)}, config=config))
    assert result.decision.verdict == "passed", result.to_dict()
    assert result.natives["llamaindex"].config["llamaindex.agent"] == "react" and runs
    runs.clear()  # Two calls in one turn: the model runs as a FunctionAgent.
    result = runner.run(make_case(model(mode), replies={"r": (SCRIPT,)}, config=config))
    assert result.decision.verdict == "passed", result.to_dict()
    assert result.natives["llamaindex"].config["llamaindex.agent"] == "function" and not runs


@pytest.mark.parametrize("session", ["none", "fresh"])
@pytest.mark.requires("microsoft")
def test_microsoft_pass_through_context_provider_runs_around_every_run(session, monkeypatch):
    from agent_framework import ContextProvider
    hooks, before, after = [], ContextProvider.before_run, ContextProvider.after_run

    async def recorded(name, original, self, **kwargs):
        hooks.append((type(self).__name__, name, kwargs["session"] is not None))
        return await original(self, **kwargs)
    monkeypatch.setattr(ContextProvider, "before_run", lambda self, **kwargs: recorded("before", before, self, **kwargs))
    monkeypatch.setattr(ContextProvider, "after_run", lambda self, **kwargs: recorded("after", after, self, **kwargs))
    backends, registry = select(("microsoft",), REGISTRY)
    case = make_case(model("forward"), replies={"r": (SCRIPT,)},
                     config={"microsoft.provider": True, "microsoft.session": session})
    result = Runner(registry, backends, ReferenceBackend(), 60, isolated=False).run(case)  # Records in process.
    assert result.decision.verdict == "passed", result.to_dict()
    assert result.natives["microsoft-agent-framework"].config["microsoft.provider"] is True
    assert hooks == [("ContextProvider", "before", True), ("ContextProvider", "after", True)]  # In a session always.


def approved(project, config, monkeypatch):
    """A case whose model asks to approve its tool calls, and the identities its pauses carried."""
    from agentsmith.protocol import Monitor
    identities, pause = set(), Monitor.pause
    monkeypatch.setattr(Monitor, "pause", lambda self, data: identities.add(data) or pause(self, data))
    backends, registry = select((project,), REGISTRY)
    case = make_case(model(), replies={"r": (SCRIPT,)}, config=config)
    return Runner(registry, backends, ReferenceBackend(), 60, isolated=False).run(case), identities


@pytest.mark.parametrize("mode, pauses", [("batched", 2), ("per_call", 3)])
@pytest.mark.parametrize("config", [{}, {"langgraph.resume": "restore"}, {"langgraph.answers": "one"},
                                    {"langgraph.authoring": "functional", "langgraph.api": "astream"},
                                    {"langgraph.model_stream": True, "langgraph.api": "stream_events"}])
def test_langgraph_asks_to_approve_every_tool_call_once_per_turn_or_call(mode, pauses, config, monkeypatch):
    result, identities = approved("langgraph", {"langgraph.agent": "create_agent", "langgraph.tool_approval": mode,
                                                **config}, monkeypatch)
    assert result.decision.verdict == "passed", result.to_dict()
    assert {uid for uid, _ in identities} == {"r"} and len(identities) == pauses


def test_langgraph_approval_takes_effect_only_where_a_model_calls_a_tool():
    from agentsmith.backends.langgraph import LangGraphBackend
    config = {"langgraph.agent": "create_agent", "langgraph.tool_approval": "per_call"}
    answering = {"turns": [], "answer": [{"field": "x"}]}
    assert LangGraphBackend().effective(make_case(model(), replies={"r": (SCRIPT,)}, config=config))[
        "langgraph.tool_approval"] == "per_call"
    assert LangGraphBackend().effective(make_case(model(), replies={"r": (answering,)}, config=config))[
        "langgraph.tool_approval"] is None
    # Like a request, an approval pause never comes beside a flaky atom: a resume may redo its failure.
    beside = node("sequence", {}, recover(node("flaky", {"field": "x"}), add()), model())
    assert LangGraphBackend().effective(make_case(beside, replies={"r.0.0": (True,), "r.1": (SCRIPT,)}, config=config))[
        "langgraph.tool_approval"] is None


@pytest.mark.xfail(strict=True, reason="ADK candidate: once a tool confirmation resumes the run, an LlmAgent node's "
                                       "model receives the workflow's user message in place of the node input")
@pytest.mark.parametrize("authoring", ["graph", "dynamic"])
def test_adk_asks_to_confirm_every_tool_call(authoring, monkeypatch):
    result, identities = approved("adk", {"adk.tool_approval": True, "adk.authoring": authoring}, monkeypatch)
    assert result.decision.verdict == "passed", result.to_dict()
    assert {uid for uid, _ in identities} == {"r"} and len(identities) == 3


GUARD = {"params": {"p0": Type.INT}, "defaults": {}, "body": {"op": "guard", "args": [{"var": "p0"}]}}
# A turn whose first two calls fail (the second no longer under shift_int) beside a call that succeeds.
FAILING = {"turns": [[{"id": "a", "name": "t3", "args": {"p0": -5}}, {"id": "b", "name": "t3", "args": {"p0": -1}},
                      {"id": "c", "name": "t0", "args": {"p0": 4}}], [{"id": "d", "name": "t3", "args": {"p0": 7}}]],
           "answer": [{"call": "a"}, {"call": "b"}, {"call": "c"}, {"call": "d"}]}
FAILED = {"none": [None, None, 5, 7], "forward": [None, None, 5, 7], "shift_int": [None, 0, 6, 8], "zero": [0, 0, 0, 0]}


@pytest.mark.parametrize("project", PROJECTS)
@pytest.mark.parametrize("mode", ["none", "forward", "shift_int", "zero"])
def test_a_failing_tool_answers_the_model_with_an_error_and_the_run_goes_on(project, mode):
    failing = {**agent(mode), "tools": [{"name": "t3", "definition": GUARD}, {"name": "t0", "definition": INCREMENT}]}
    for config in ({}, {"langgraph.agent": "create_agent"}) if project == "langgraph" else ({},):
        result = checked(project, node("model", {"agent": failing}), {"r": (FAILING,)}, config=config)
        assert result.reference.outputs[0]["label"] == render(FAILED[mode])


# Four turns in a row, each with a call that fails: every framework answers each with an error and goes on.
FAILING_TURNS = {"turns": [[{"id": f"t{k}", "name": "t3", "args": {"p0": -1 - k}}] for k in range(4)],
                 "answer": [{"call": f"t{k}"} for k in range(4)]}


@pytest.mark.parametrize("project", PROJECTS)
def test_consecutive_turns_with_a_failing_call_go_on(project):
    failing = {**agent(), "tools": [{"name": "t3", "definition": GUARD}, {"name": "t0", "definition": INCREMENT}]}
    for config in ({}, {"llamaindex.agent": "react"}) if project == "llamaindex" else ({},):  # One call per turn.
        result = checked(project, node("model", {"agent": failing}), {"r": (FAILING_TURNS,)}, config=config)
        assert result.reference.outputs[0]["label"] == render([None] * 4)
        if config:
            assert result.natives["llamaindex"].config["llamaindex.agent"] == "react"


@pytest.mark.parametrize("authoring", ["graph", "functional"])
@pytest.mark.parametrize("mode", ["none", "forward", "shift_int", "zero"])
@pytest.mark.requires("microsoft")
def test_microsoft_tools_approved_by_a_rule_answer_the_model_as_unapproved_ones(monkeypatch, authoring, mode):
    """Every call asks for approval and a rule grants it, unless the agent's middleware changes arguments
    (the changed call would need approval again): the option is then inert."""
    from agent_framework import ToolApprovalMiddleware
    requested = []
    outbound = ToolApprovalMiddleware._process_outbound_messages

    async def counted(self, messages, state, **kwargs):
        requested.extend(c for m in messages for c in m.contents if c.type == "function_approval_request")
        return await outbound(self, messages, state, **kwargs)
    monkeypatch.setattr(ToolApprovalMiddleware, "_process_outbound_messages", counted)
    failing = {**agent(mode), "tools": [{"name": "t3", "definition": GUARD}, {"name": "t0", "definition": INCREMENT}]}
    config = {"microsoft.tool_approval": "auto", "microsoft.authoring": authoring}
    for tree, script, answer in ((model(mode), SCRIPT, ANSWERS[mode]), (node("model", {"agent": failing}), FAILING, FAILED[mode])):
        requested.clear()
        backends, registry = select(("microsoft",), REGISTRY)  # In process, where the spy is.
        result = Runner(registry, backends, ReferenceBackend(), 60, isolated=False).run(
            make_case(tree, replies={"r": (script,)}, config=config))
        assert result.decision.verdict == "passed", result.to_dict()
        native = result.natives["microsoft-agent-framework"]
        assert native.outputs[0]["label"] == render(answer)
        approving = mode != "shift_int"
        assert native.config["microsoft.tool_approval"] == ("auto" if approving else None)
        assert len(requested) == (sum(len(turn) for turn in script["turns"]) if approving else 0)


@pytest.mark.parametrize("mode", ["none", "forward", "shift_int"])
@pytest.mark.requires("microsoft")
def test_microsoft_does_not_normalize_an_unrelated_tool_exception(monkeypatch, mode):
    from functools import wraps

    from agentsmith.backends.microsoft import tools as native

    build = native.build_callable

    def broken(definition):
        @wraps(build(definition))
        def call(**kwargs):
            raise ValueError("tool:failed")  # Same text as ToolFailure, different provenance.
        return call

    monkeypatch.setattr(native, "build_callable", broken)
    spec = {**agent(mode), "tools": [{"name": "t3", "definition": GUARD}]}
    script = {"turns": [[{"id": "a", "name": "t3", "args": {"p0": -5}}]], "answer": [{"call": "a"}]}
    checked_runner = runner("microsoft")
    try:
        result = checked_runner.run(make_case(node("model", {"agent": spec}), replies={"r": (script,)}))
    finally:
        checked_runner.close()
    observation = next(iter(result.natives.values()))
    assert result.reference.status == "ok" and result.reference.outputs[0]["label"] == render([None])
    assert observation.status == "unexpected_exception"
    assert observation.error.exception == "builtins.ValueError"
    assert result.decision.verdict == "crash"


@pytest.mark.parametrize("source,message", [(None, "no observed invocation failure"), ("t0", "tool identity")])
@pytest.mark.requires("microsoft")
def test_microsoft_error_results_require_the_actual_failed_tool(source, message):
    import asyncio

    from agent_framework import Content, Message

    from agentsmith.backends.microsoft.tools import scripted_client
    from agentsmith.tools import ToolFailure

    spec = {**agent(prompt=()), "tools": [{"name": "t3", "definition": GUARD},
                                        {"name": "t0", "definition": INCREMENT}]}
    script = {"turns": [[{"id": "a", "name": "t3", "args": {"p0": -5}}]], "answer": [{"call": "a"}]}
    messages = [Message("user", [Content.from_text("{}")]),
                Message("assistant", [Content.from_function_call(call_id="a", name="t3", arguments={"p0": -5})]),
                Message("tool", [Content.from_function_result(call_id="a", result="error", exception="tool:failed")])]
    failures = {} if source is None else {"a": (source, ToolFailure())}
    client = scripted_client(spec, script, failures)
    with pytest.raises(SchemaViolation, match=message):
        asyncio.run(client._inner_get_response(messages=messages, stream=False, options={}))


@pytest.mark.requires("microsoft")
def test_microsoft_failure_records_are_local_to_each_model_run(monkeypatch):
    import asyncio

    from agentsmith.backends.microsoft import tools as native

    clients, create = [], native.Agent

    def recorded(client, **kwargs):
        clients.append(client)
        return create(client, **kwargs)

    monkeypatch.setattr(native, "Agent", recorded)
    spec = {**agent(prompt=()), "tools": [{"name": "t3", "definition": GUARD}]}
    run = native.model_run(spec)
    for value, expected in [(-5, [None]), (7, [7])]:
        script = {"turns": [[{"id": "a", "name": "t3", "args": {"p0": value}}]], "answer": [{"call": "a"}]}
        assert asyncio.run(run(script, "{}")) == render(expected)
    assert set(clients[0].failures) == {"a"} and clients[1].failures == {}
    assert clients[0].failures is not clients[1].failures


@pytest.mark.requires("llamaindex")
def test_llamaindex_builds_one_workflow_for_all_calls_of_a_case(monkeypatch):
    from agentsmith.backends.llamaindex import lowering
    built, compile = [], lowering.Compiler.compile
    monkeypatch.setattr(lowering.Compiler, "compile", lambda self, root: built.append(self.prefix) or compile(self, root))
    backends, registry = select(("llamaindex",), REGISTRY)
    result = Runner(registry, backends, ReferenceBackend(), 30, isolated=False).run(
        make_case(add(), calls=[{"x": 1, "flag": True}, {"x": 2, "flag": False}]))
    assert result.decision.verdict == "passed" and built == ["r"]


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.requires("llamaindex")
def test_llamaindex_reports_subgraph_options_only_when_lowering_can_use_them(nested):
    from agentsmith.backends.llamaindex import LlamaIndexBackend
    tree = node("subgraph", {}, node("request", {"dst": "y"}))
    if nested:
        tree = node("sequence", {}, tree, node("subgraph", {}, add()))
    backend = LlamaIndexBackend()
    for option in ("inline", "nested"):
        case = make_case(tree, config={"llamaindex.subgraph": option})
        assert backend.effective(case)["llamaindex.subgraph"] == (option if nested else None)
