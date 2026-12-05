# A test case of α-Smith on microsoft-agent-framework 1.23.0: finding.
# Observed: agentsmith.contracts.InjectedFailure: r.0.0.0.0.0:user

import asyncio
import json
from dataclasses import dataclass
from functools import reduce
from types import SimpleNamespace
from typing import Any

from agent_framework import Agent, AgentResponse, BaseChatClient, ChatMiddlewareLayer, ChatResponse, ChatResponseUpdate, Content, ContextProvider, FunctionalWorkflowAgent, FunctionInvocationLayer, FunctionTool, InMemoryCheckpointStorage, Message, ResponseStream, RunContext, ToolApprovalMiddleware, WorkflowAgent, WorkflowEvent, WorkflowRunState, agent_middleware, chat_middleware, function_middleware, step, workflow


REPLIES = {'r.0.0.1': [2, 46, -60], 'r.0.1.0.0': [4611686018427387904, -44], 'r.1': [{'answer': [{'field': 'x'}], 'turns': []}, {'answer': [{'call': 'c1'}, {'call': 'c0'}, {'call': 'c2'}], 'turns': [[{'args': {'p0': 'é'}, 'id': 'c0', 'name': 't0'}, {'args': {}, 'id': 'c1', 'name': 't0'}], [{'args': {'p0': ''}, 'id': 'c2', 'name': 't1'}]]}, {'answer': [{'field': 'flag'}, {'field': 'x'}], 'turns': []}]}  # What the environment answers each node, in order, cycling.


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


LEAVES: dict = {}  # The steps' functions by node, for `leaf`.


@step
async def leaf(uid: str, state: dict, path: tuple, ctx: RunContext) -> dict:
    """Every leaf, where the framework derives a step's identity: a durable step, identified by its node, its state
    and its path; the path keeps iterations and map instances of one node apart."""
    return await LEAVES[uid](state, path, ctx)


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


storage = InMemoryCheckpointStorage()


def r_1_t0(*, p0: str='\r\n') -> bool:
    """Generated deterministic tool."""
    return p0 == 'a\n\tb'


def r_1_t1(*, p0: str='a\n\tb') -> int:
    """Generated deterministic tool."""
    return len(p0)


async def r_0_0_0_0_0(state, path, ctx: RunContext):
    if state["flag"]:
        raise Failure("r.0.0.0.0.0")
    return {"x": state["x"]}


LEAVES["r.0.0.0.0.0"] = r_0_0_0_0_0


async def r_0_0_0(state, path, ctx: RunContext):
    updates = await asyncio.gather(*(leaf("r.0.0.0.0.0", {**state, "j": i_r_0_0_0_0}, (*path, i_r_0_0_0_0)) for i_r_0_0_0_0 in range(max(0, min(state["x"], 3)))))
    u_r_0_0_0_0 = {"x": reduce(lambda a, b: a + b, (update["x"] for update in updates), 0)}
    return u_r_0_0_0_0


LEAVES["r.0.0.0"] = r_0_0_0


async def r_0_0_1(state, path, ctx: RunContext):
    answer = await ctx.request_info(Pause("r.0.0.1", Packet(state)), int)
    return {"x": answer}


LEAVES["r.0.0.1"] = r_0_0_1


async def r_0_0(state, path):
    try:
        u_r_0_0_0 = await leaf("r.0.0.0", state, path)
        u_r_0_0 = u_r_0_0_0
    except Failure:
        u_r_0_0 = None
    if u_r_0_0 is None:  # The handler runs after the failure.
        u_r_0_0_1 = await leaf("r.0.0.1", state, path)
        u_r_0_0 = u_r_0_0_1
    u_r_0_0 = {key: {**state, **u_r_0_0}[key] for key in ("x", )}
    return u_r_0_0


async def r_0_1_0_0(state, path, ctx: RunContext):
    answer = await ctx.request_info(Pause("r.0.1.0.0", Packet(state)), int)
    return {"slot": answer}


LEAVES["r.0.1.0.0"] = r_0_1_0_0


async def r_0_1_0(state, path, ctx: RunContext):
    u_r_0_1_0_0 = await leaf("r.0.1.0.0", state, path)
    return u_r_0_1_0_0


LEAVES["r.0.1.0"] = r_0_1_0


async def r_0_1(state, path, ctx: RunContext):
    u_r_0_1_0 = await leaf("r.0.1.0", state, path)
    return u_r_0_1_0


LEAVES["r.0.1"] = r_0_1


async def r_1(state, path, ctx: RunContext):
    script = REPLIES["r.1"][seen.get("r.1", 0) % len(REPLIES["r.1"])]
    prompt = json.dumps({"flag": state["flag"], "x": state["x"]}, ensure_ascii=False, sort_keys=True)
    text = await agent_run(script, prompt, {"t0": r_1_t0, "t1": r_1_t1}, "forward", approval=True, session="fresh")
    seen["r.1"] = seen.get("r.1", 0) + 1
    return {"text": text}


LEAVES["r.1"] = r_1


@workflow
async def agentsmith(packet: Packet):
    state = packet.data
    updates = await asyncio.gather(r_0_0(state, ()), leaf("r.0.1", state, ()))  # Both start from the same state.
    u_r_0 = {key: value for update in updates for key, value in update.items()}
    u_r_1 = await leaf("r.1", {**state, **u_r_0}, ())
    u_r = {**u_r_0, **u_r_1}
    return json.dumps({**state, **u_r})


def build():
    """The application, as it is built at the start and again after a restart."""
    application = agentsmith.build(checkpoint_storage=storage)
    return application


async def run(**given):
    """One run: with an input, with answers to its requests, or from a checkpoint."""
    return await surfaced(application, False, None, storage, **given)


CALLS = [{'flag': True, 'text': '{x}', 'x': 54}, {'flag': True, 'text': '{x}', 'x': 54}, {'flag': True, 'text': '{x}', 'x': 54}, {'flag': True, 'text': '{x}', 'x': 54}]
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
EXPECTED = {'outputs': [{'flag': True, 'text': '[2]', 'x': 2, 'slot': 4611686018427387904}, {'flag': True, 'text': '[false, false, 0]', 'x': 46, 'slot': -44}, {'flag': True, 'text': '[true, -60]', 'x': -60, 'slot': 4611686018427387904}, {'flag': True, 'text': '[2]', 'x': 2, 'slot': -44}], 'failure': None, 'replies': {'r.0.0.1': 4, 'r.0.1.0.0': 4, 'r.1': 4}, 'heap': []}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
