# A test case of α-Smith on microsoft-agent-framework 1.23.0: crash.
# Observed: asyncio.exceptions.CancelledError: 
# Expected: the workflow fails by design, as the last lines state.

import asyncio
import functools
import inspect
import json
import time
from dataclasses import dataclass
from functools import reduce
from types import SimpleNamespace
from typing import Any

from agent_framework import Agent, AgentResponse, BaseChatClient, ChatMiddlewareLayer, ChatResponse, ChatResponseUpdate, Content, ContextProvider, FunctionalWorkflowAgent, FunctionInvocationLayer, FunctionTool, InMemoryCheckpointStorage, Message, ResponseStream, RunContext, ToolApprovalMiddleware, WorkflowAgent, WorkflowEvent, WorkflowRunState, agent_middleware, chat_middleware, function_middleware, step, workflow


REPLIES = {'r.0.0.0': [{'answer': [{'call': 'c1'}, {'field': 'flag'}, {'call': 'c0'}, {'call': 'c2'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't0'}, {'args': {}, 'id': 'c1', 'name': 't0'}, {'args': {'p0': 26}, 'id': 'c2', 'name': 't1'}]]}, {'answer': [{'call': 'c0'}, {'field': 'text'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't1'}]]}], 'r.0.0.1': [-98, 63], 'r.0.1.1.0': [{'answer': [{'call': 'c1'}, {'call': 'c2'}, {'field': 'x3'}, {'call': 'c0'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't0'}], [{'args': {'p0': -51}, 'id': 'c1', 'name': 't1'}, {'args': {}, 'id': 'c2', 'name': 't0'}]]}, {'answer': [{'field': 'x'}, {'call': 'c0'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't0'}]]}, {'answer': [{'call': 'c0'}, {'call': 'c2'}, {'call': 'c1'}], 'turns': [[{'args': {'p0': 0}, 'id': 'c0', 'name': 't1'}, {'args': {}, 'id': 'c1', 'name': 't0'}, {'args': {}, 'id': 'c2', 'name': 't0'}]]}], 'r.0.1.1.1': [-1], 'r.1.0.0': [{'answer': [{'call': 'c4'}, {'call': 'c3'}, {'call': 'c1'}, {'call': 'c2'}, {'field': 'x2'}, {'call': 'c0'}], 'turns': [[{'args': {'p0': 4611686018427387904}, 'id': 'c0', 'name': 't0'}, {'args': {'p0': -9007199254740993}, 'id': 'c1', 'name': 't0'}, {'args': {'p0': 26, 'p1': 56}, 'id': 'c2', 'name': 't1'}], [{'args': {'p0': 3, 'p1': -2}, 'id': 'c3', 'name': 't1'}, {'args': {'p0': 2, 'p1': -37}, 'id': 'c4', 'name': 't1'}]]}, {'answer': [{'field': 'x2'}, {'field': 'x2'}], 'turns': []}], 'r.1.1.0.0': [True, True, False]}  # What the environment answers each node, in order, cycling.


seen: dict = {}  # The replies each node consumed.


class Failure(Exception):
    """A failure that the workflow raises by design, named after the node that raises it."""


def reply(uid):
    """A node's next reply: its k-th interaction with the environment gets its k-th reply."""
    seen[uid] = seen.get(uid, 0) + 1
    return REPLIES[uid][(seen[uid] - 1) % len(REPLIES[uid])]


class ToolFailure(Exception):
    """A tool that fails on its arguments; the agent loop answers it to the model as an error result."""


def failed():
    raise ToolFailure()


def slowed(cls, *writes):
    """A storage class on slow storage: each of its writes first waits, asleep on its thread or, for a coroutine,
    on its event loop."""
    def slow(write):
        if inspect.iscoroutinefunction(write):
            async def waited(self, *args, **kwargs):
                await asyncio.sleep(0.002)
                return await write(self, *args, **kwargs)
        else:
            def waited(self, *args, **kwargs):
                time.sleep(0.002)
                return write(self, *args, **kwargs)
        return functools.wraps(write)(waited)
    return type(f"Slow{cls.__name__}", (cls,), {name: slow(getattr(cls, name)) for name in writes})


@dataclass
class Packet:
    """What travels through the workflow: the state, and the node it comes from."""
    data: dict[str, Any]
    origin: str = ""


@dataclass
class Pause:
    """The payload of a request: the node that pauses, and the packet to continue with."""
    uid: str
    packet: Packet


def at(uid, path):
    """A node's identity at a path: the iterations, attempts and map instances that this run of it is in."""
    return ".".join((uid, *map(str, path)))


def encode(name, value):
    """A tool's result with the tool's name, which the result format has no field for."""
    return json.dumps({"name": name, "value": value}, ensure_ascii=False)


class Scripted(BaseChatClient):
    """A chat client that replies as scripted: its tool calls turn by turn, then an answer that cites the calls'
    results and fields of the prompt. Streaming, it streams the answer per character, and each call as its name and
    identity, then its JSON arguments per character with no identity, as providers stream continuations."""

    def __init__(self, turns, answer, **kwargs):
        super().__init__(**kwargs)
        self.turns, self.answer = turns, answer

    def _inner_get_response(self, *, messages, stream, options, **kwargs):
        if not stream:
            return self.respond(messages)
        return ResponseStream(self.updates(messages), finalizer=ChatResponse.from_updates)

    def reply(self, messages):
        """The next turn's calls, or the answer's text."""
        asked, results, prompt = 0, {}, None
        for message in messages:
            if message.role == "user":
                prompt = next(content.text for content in message.contents if content.type == "text")
            elif message.role == "assistant" and any(content.type == "function_call" for content in message.contents):
                asked += 1
            for content in message.contents:
                if content.type == "function_result":
                    failed = content.exception is not None
                    results[content.call_id] = None if failed else json.loads(content.result)["value"]
        if asked < len(self.turns):
            return self.turns[asked]
        values = json.loads(prompt)
        cited = [results[ref["call"]] if "call" in ref else values[ref["field"]] for ref in self.answer]
        return json.dumps(cited, ensure_ascii=False, sort_keys=True)

    async def respond(self, messages):
        reply = self.reply(messages)
        contents = ([Content.from_text(reply)] if isinstance(reply, str) else
                    [Content.from_function_call(call_id=call["id"], name=call["name"], arguments=call["args"])
                     for call in reply])
        return ChatResponse(messages=[Message("assistant", contents)])

    async def updates(self, messages):
        reply = self.reply(messages)
        if isinstance(reply, str):
            for piece in list(reply) or [""]:
                yield ChatResponseUpdate(role="assistant", contents=[Content.from_text(piece)])
            return
        for call in reply:
            yield ChatResponseUpdate(role="assistant", contents=[
                Content.from_function_call(call_id=call["id"], name=call["name"], arguments="")])
            for piece in json.dumps(call["args"], ensure_ascii=False):
                yield ChatResponseUpdate(role="assistant", contents=[
                    Content.from_function_call(call_id="", name="", arguments=piece)])


class ScriptedClient(FunctionInvocationLayer, Scripted):
    """The scripted model under the function invocation layer, which runs the agent's tool loop."""


class LayeredClient(FunctionInvocationLayer, ChatMiddlewareLayer, Scripted):
    """The scripted client with the chat middleware layer inside the tool loop, the order the framework's chat
    clients compose their layers in, so that chat middleware runs around every model call."""


@agent_middleware
async def agent_passes(context, call_next):
    await call_next()


@chat_middleware
async def chat_passes(context, call_next):
    await call_next()


@function_middleware
async def function_passes(context, call_next):
    await call_next()


async def agent_run(script, prompt, tools, mode, approval=False, stream=False, passing=False, session="none",
                    provider=False):
    """One run of the framework's agent loop on a script, with `tools` (each function by its name) as FunctionTools
    and the interceptor `mode` as function middleware. With `approval`, every tool requires approval and a rule
    approves every call, in an AgentSession; with `passing`, middleware of each kind that only calls the next wraps
    the run, each model call and each tool call; `session` and `provider` give the run an AgentSession and a
    context provider that adds nothing."""
    approval = approval and mode != "shift_int"  # Approval binds the arguments, which that interceptor changes.

    @function_middleware
    async def intercept(context, call_next):
        if mode == "zero":
            zero = tools[context.function.name].__annotations__["return"]()
            context.result = encode(context.function.name, zero)
            return
        if mode == "shift_int":
            context.arguments = {key: value + 1 if type(value) is int else value
                                 for key, value in context.arguments.items()}
        await call_next()
    native = [FunctionTool(name=name, description="Generated deterministic tool.", func=function,
                           result_parser=lambda value, name=name: encode(name, value),
                           approval_mode="always_require" if approval else None) for name, function in tools.items()]
    middleware = ([agent_passes, chat_passes, function_passes] if passing else []) + (
        [intercept] if mode != "none" else []) + (
        [ToolApprovalMiddleware(auto_approval_rules=[lambda call: True])] if approval else [])
    # Per-call history persistence is chat middleware too, which only a client with the layer runs.
    client = (LayeredClient if passing or session == "per-call" else ScriptedClient)(
        turns=script["turns"], answer=script["answer"])
    # A turn may call a failing tool; by default the loop ends a run after three turns in a row with an error.
    client.function_invocation_configuration["max_consecutive_errors_per_request"] = 8
    agent = Agent(client, tools=native, middleware=middleware or None,
                  context_providers=[ContextProvider("agentsmith")] if provider else None,
                  require_per_service_call_history_persistence=session == "per-call")
    conversation = agent.create_session() if approval or session != "none" else None
    if stream:
        return (await agent.run(prompt, stream=True, session=conversation).get_final_response()).text
    return (await agent.run(prompt, session=conversation)).text


def paused(event):
    """The pause that a request carries: an intercepted sub-workflow request carries the sub-workflow's event."""
    data = event.data
    while isinstance(data, WorkflowEvent):
        data = data.data
    return data


@dataclass
class Surfaced:
    """A run of a workflow as an agent, read as the workflow's own run: its outputs are the JSON texts the agent
    answers with, its pending requests the ones the agent surfaced, its state the workflow's."""
    response: AgentResponse
    requests: list
    state: WorkflowRunState

    def get_outputs(self):
        return [Packet(json.loads(content.text), "output") for message in self.response.messages
                for content in message.contents if content.type == "text"]

    def get_request_info_events(self):
        return self.requests

    def get_final_state(self):
        return self.state


async def surfaced(application, stream, given, storage, message=None, responses=None, checkpoint_id=None):
    """Run a workflow as an agent (`as_agent`). A functional workflow's agent hands the input and the replies to the
    workflow as they are, and keeps the requests it surfaced; a graph workflow's agent takes the call's input as a
    user message and each reply as the function result of its request's call, both JSON text, and asks each request
    as a `request_info` call."""
    agent = application.as_agent(name="agentsmith")
    functional = isinstance(agent, FunctionalWorkflowAgent)
    saved = dict(checkpoint_id=checkpoint_id, checkpoint_storage=storage) if checkpoint_id else dict(
        checkpoint_storage=given)
    if functional:
        inputs, saved = message, {**saved, "responses": responses}
    elif message is not None:
        inputs = json.dumps(message.data)
    else:
        inputs = [Message("tool", [Content.from_function_result(call_id=request_id, result=json.dumps(reply))
                                   for request_id, reply in responses.items()])]
    running = agent.run(inputs, stream=stream, **saved)
    response = await (running.get_final_response() if stream else running)
    if functional:
        requests = list(agent.pending_requests.values())
        return Surfaced(response, requests,
                        WorkflowRunState.IDLE_WITH_PENDING_REQUESTS if requests else WorkflowRunState.IDLE)
    requests = [SimpleNamespace(request_id=content.call_id, data=content.arguments["request_event"]["data"])
                for message in response.messages for content in message.contents
                if content.type == "function_call" and content.name == WorkflowAgent.REQUEST_INFO_FUNCTION_NAME]
    return Surfaced(response, requests, application.status)


storage = slowed(InMemoryCheckpointStorage, "save")()


def r_0_0_0_t0() -> int:
    """Generated deterministic tool."""
    return -9007199254740993 - -16


def r_0_0_0_t1(*, p0: int=-9007199254740993) -> bool:
    """Generated deterministic tool."""
    return p0 < -18


def r_0_1_1_0_t0() -> bool:
    """Generated deterministic tool."""
    return not False


def r_0_1_1_0_t1(*, p0: int=4611686018427387904, p1: int=-2147483648) -> int:
    """Generated deterministic tool."""
    return p0 + p1


def r_1_0_0_t0(*, p0: int) -> int:
    """Generated deterministic tool."""
    return -3 + p0


def r_1_0_0_t1(*, p0: int, p1: int) -> bool:
    """Generated deterministic tool."""
    return p0 < p1


@step(replay_key=lambda state, path: at("r.0.0.0", path))
async def r_0_0_0(state, path):
    script = REPLIES["r.0.0.0"][seen.get("r.0.0.0", 0) % len(REPLIES["r.0.0.0"])]
    prompt = json.dumps({"flag": state["flag"], "text": state["text"]}, ensure_ascii=False, sort_keys=True)
    text = await agent_run(script, prompt, {"t0": r_0_0_0_t0, "t1": r_0_0_0_t1}, "zero", stream=True, provider=True)
    seen["r.0.0.0"] = seen.get("r.0.0.0", 0) + 1
    return {"text": text}


@step(replay_key=lambda state, path: at("r.0.0.1", path))
async def r_0_0_1(state, path, ctx: RunContext):
    answer = await ctx.request_info(Pause("r.0.0.1", Packet(state)), int, request_id=at("r.0.0.1", path))
    return {"flag3": answer}


async def r_0_0(state, path):
    u_r_0_0_0 = await r_0_0_0(state, path)
    u_r_0_0_1 = await r_0_0_1({**state, **u_r_0_0_0}, path)
    u_r_0_0 = {**u_r_0_0_0, **u_r_0_0_1}
    return u_r_0_0


@step(replay_key=lambda state, path: at("r.0.1.0.0.0", path))
async def r_0_1_0_0_0(state, path):
    return {"x": 0}


@step(replay_key=lambda state, path: at("r.0.1.0.1.0.0", path))
async def r_0_1_0_1_0_0(state, path):
    return {"x": 13}


@step(replay_key=lambda state, path: at("r.0.1.0.1.1.0", path))
async def r_0_1_0_1_1_0(state, path):
    return {"label": 13}


async def r_0_1_0(state, path):
    updates = await asyncio.gather(*(r_0_1_0_0_0({**state, "k": i_r_0_1_0_0}, (*path, i_r_0_1_0_0)) for i_r_0_1_0_0 in range(max(0, min(state["x2"], 3)))))
    u_r_0_1_0_0 = {"x": reduce(lambda a, b: a + b, (update["x"] for update in updates), 0)}
    updates = await asyncio.gather(*(r_0_1_0_1_0_0({**{**state, **u_r_0_1_0_0}, "j": i_r_0_1_0_1_0}, (*path, i_r_0_1_0_1_0)) for i_r_0_1_0_1_0 in range(max(0, min({**state, **u_r_0_1_0_0}["x3"], 3)))))
    u_r_0_1_0_1_0 = {"x": reduce(lambda a, b: a + b, (update["x"] for update in updates), 0)}
    for i_r_0_1_0_1_1 in range(1):
        try:
            u_r_0_1_0_1_1_0 = await r_0_1_0_1_1_0({**{**state, **u_r_0_1_0_0}, **u_r_0_1_0_1_0}, (*path, i_r_0_1_0_1_1))
            u_r_0_1_0_1_1 = u_r_0_1_0_1_1_0
            break
        except Failure:
            if i_r_0_1_0_1_1 == 0:
                raise
    u_r_0_1_0_1 = {**u_r_0_1_0_1_0, **u_r_0_1_0_1_1}
    u_r_0_1_0 = {**u_r_0_1_0_0, **u_r_0_1_0_1}
    return u_r_0_1_0


@step(replay_key=lambda state, path: at("r.0.1.1.0", path))
async def r_0_1_1_0(state, path):
    script = REPLIES["r.0.1.1.0"][seen.get("r.0.1.1.0", 0) % len(REPLIES["r.0.1.1.0"])]
    prompt = json.dumps({"x": state["x"], "x3": state["x3"]}, ensure_ascii=False, sort_keys=True)
    text = await agent_run(script, prompt, {"t0": r_0_1_1_0_t0, "t1": r_0_1_1_0_t1}, "forward", stream=True, provider=True)
    seen["r.0.1.1.0"] = seen.get("r.0.1.1.0", 0) + 1
    return {"text2": text}


@step(replay_key=lambda state, path: at("r.0.1.1.1", path))
async def r_0_1_1_1(state, path, ctx: RunContext):
    answer = await ctx.request_info(Pause("r.0.1.1.1", Packet(state)), int, request_id=at("r.0.1.1.1", path))
    return {"size": answer}


async def r_0_1_1(state, path):
    updates = await asyncio.gather(r_0_1_1_0(state, path), r_0_1_1_1(state, path))  # Both start from the same state.
    u_r_0_1_1 = {key: value for update in updates for key, value in update.items()}
    return u_r_0_1_1


async def r_0_1(state, path):
    updates = await asyncio.gather(r_0_1_0(state, path), r_0_1_1(state, path))  # Both start from the same state.
    u_r_0_1 = {key: value for update in updates for key, value in update.items()}
    return u_r_0_1


@step(replay_key=lambda state, path: at("r.1.0.0", path))
async def r_1_0_0(state, path):
    script = REPLIES["r.1.0.0"][seen.get("r.1.0.0", 0) % len(REPLIES["r.1.0.0"])]
    prompt = json.dumps({"label": state["label"], "x2": state["x2"]}, ensure_ascii=False, sort_keys=True)
    text = await agent_run(script, prompt, {"t0": r_1_0_0_t0, "t1": r_1_0_0_t1}, "zero", stream=True, provider=True)
    seen["r.1.0.0"] = seen.get("r.1.0.0", 0) + 1
    return {"y": text}


@step(replay_key=lambda state, path: at("r.1.0.1.0", path))
async def r_1_0_1_0(state, path):
    return {"x2": 13}


async def r_1_0_1(state, path):
    updates = await asyncio.gather(*(r_1_0_1_0({**state, "i": i_r_1_0_1}, (*path, i_r_1_0_1)) for i_r_1_0_1 in range(max(0, min(state["flag3"], 3)))))
    u_r_1_0_1 = {"x2": reduce(lambda a, b: a + b, (update["x2"] for update in updates), 0)}
    return u_r_1_0_1


@step(replay_key=lambda state, path: at("r.1.1.0.0", path))
async def r_1_1_0_0(state, path):
    if reply("r.1.1.0.0"):
        raise Failure("r.1.1.0.0")
    return {"label": state["label"]}


@workflow
async def agentsmith(packet: Packet):
    state = packet.data
    updates = await asyncio.gather(r_0_0(state, ()), r_0_1(state, ()))  # Both start from the same state.
    u_r_0 = {key: value for update in updates for key, value in update.items()}
    updates = await asyncio.gather(r_1_0_0({**state, **u_r_0}, ()), r_1_0_1({**state, **u_r_0}, ()))  # Both start from the same state.
    u_r_1_0 = {key: value for update in updates for key, value in update.items()}
    for i_r_1_1 in range(1):
        try:
            for i_r_1_1_0 in range(2):
                try:
                    u_r_1_1_0_0 = await r_1_1_0_0({**{**state, **u_r_0}, **u_r_1_0}, (i_r_1_1, i_r_1_1_0))
                    u_r_1_1_0 = u_r_1_1_0_0
                    break
                except Failure:
                    if i_r_1_1_0 == 1:
                        raise
            u_r_1_1 = u_r_1_1_0
            break
        except Failure:
            if i_r_1_1 == 0:
                raise
    u_r_1 = {**u_r_1_0, **u_r_1_1}
    u_r = {**u_r_0, **u_r_1}
    return json.dumps({**state, **u_r})


def build():
    """The application, as it is built at the start and again after a restart."""
    application = agentsmith.build()
    return application


async def run(**given):
    """One run: with an input, with answers to its requests, or from a checkpoint."""
    return await surfaced(application, True, storage, storage, **given)


CALLS = [{'flag': True, 'flag2': True, 'text': '</s>', 'text2': 'é', 'x': 0, 'x2': -26, 'x3': 9223372036854775807}, {'flag': False, 'flag2': True, 'text': '{"a": 1}', 'text2': '', 'x': -37, 'x2': -10, 'x3': 3}, {'flag': True, 'flag2': True, 'text': '</s>', 'text2': 'é', 'x': 0, 'x2': -26, 'x3': 9223372036854775807}, {'flag': False, 'flag2': True, 'text': '{"a": 1}', 'text2': '', 'x': -37, 'x2': -10, 'x3': 3}, {'flag': False, 'flag2': True, 'text': '{"a": 1}', 'text2': '', 'x': -37, 'x2': -10, 'x3': 3}]
observed = {"outputs": [], "failure": None}


async def main():
    """The calls in order, then the heap."""
    global application
    application = build()
    for index, value in enumerate(CALLS):
        try:
            result = await run(message=Packet(dict(value), "input"))
            produced = list(result.get_outputs())
            while pending := result.get_request_info_events():
                checkpoint = (await storage.get_latest(workflow_name=application.name)).checkpoint_id
                result = await run(checkpoint_id=checkpoint, responses={event.request_id: reply(paused(event).uid) for event in pending})
                produced += result.get_outputs()
        except Failure as failure:  # The workflow fails by design; no later call is made.
            observed["failure"] = [index, [str(failure)]]
            break
        observed["outputs"].append(produced[0].data)
    observed["heap"] = []


asyncio.run(main())
observed["replies"] = dict(sorted(seen.items()))
EXPECTED = {'outputs': [], 'failure': [0, ['r.1.1.0.0']], 'replies': {'r.0.0.0': 1, 'r.0.0.1': 1, 'r.0.1.1.0': 1, 'r.0.1.1.1': 1, 'r.1.0.0': 1, 'r.1.1.0.0': 2}, 'heap': []}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
