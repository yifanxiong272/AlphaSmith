# A test case of α-Smith on microsoft-agent-framework 1.23.0: finding.
# Observed: agentsmith.contracts.SchemaViolation: r.1.1 paused anew 2 times in a call that runs it 1

import asyncio
import json
from dataclasses import dataclass
from typing import Any

from agent_framework import Agent, BaseChatClient, ChatMiddlewareLayer, ChatResponse, ChatResponseUpdate, Content, ContextProvider, FunctionInvocationLayer, FunctionTool, Message, ResponseStream, RunContext, ToolApprovalMiddleware, WorkflowEvent, agent_middleware, chat_middleware, function_middleware, step, workflow


REPLIES = {'r.0.1': [9007199254740993, -1, 1], 'r.1.0': [{'answer': [{'field': 'x'}, {'field': 'x'}], 'turns': []}], 'r.1.1': [0, 4611686018427387904, 0]}  # What the environment answers each node, in order, cycling.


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


def tool_r_0_0(*, p0: int=9223372036854775807) -> int:
    """Generated deterministic tool."""
    return p0 + -87


def r_1_0_t0(*, p0: str='{x}') -> int:
    """Generated deterministic tool."""
    return len(p0)


def r_1_0_t1(*, p0: int) -> bool:
    """Generated deterministic tool."""
    return -81 < p0


@step(replay_key=lambda state, path: at("r.0.0", path))
async def r_0_0(state, path):
    tool = FunctionTool(name="tool_r_0_0", description="Generated deterministic tool.", func=tool_r_0_0)
    return {"x3": await tool.invoke(arguments={}, skip_parsing=True)}


@step(replay_key=lambda state, path: at("r.0.1", path))
async def r_0_1(state, path, ctx: RunContext):
    answer = await ctx.request_info(Pause("r.0.1", Packet(state)), int, request_id=at("r.0.1", path))
    return {"y": answer}


async def r_0(state, path):
    u_r_0_0 = await r_0_0(state, path)
    u_r_0_1 = await r_0_1({**state, **u_r_0_0}, path)
    u_r_0 = {**u_r_0_0, **u_r_0_1}
    return u_r_0


@step(replay_key=lambda state, path: at("r.1.0", path))
async def r_1_0(state, path):
    script = REPLIES["r.1.0"][seen.get("r.1.0", 0) % len(REPLIES["r.1.0"])]
    prompt = json.dumps({"x": state["x"]}, ensure_ascii=False, sort_keys=True)
    text = await agent_run(script, prompt, {"t0": r_1_0_t0, "t1": r_1_0_t1}, "none")
    seen["r.1.0"] = seen.get("r.1.0", 0) + 1
    return {"text": text}


@step(replay_key=lambda state, path: at("r.1.1", path))
async def r_1_1(state, path, ctx: RunContext):
    answer = await ctx.request_info(Pause("r.1.1", Packet(state)), int, request_id=at("r.1.1", path))
    return {"x": answer}


async def r_1(state, path):
    u_r_1_0 = await r_1_0(state, path)
    u_r_1_1 = await r_1_1({**state, **u_r_1_0}, path)
    u_r_1 = {**u_r_1_0, **u_r_1_1}
    return u_r_1


@workflow
async def agentsmith(packet: Packet):
    state = packet.data
    updates = await asyncio.gather(r_0(state, ()), r_1(state, ()))  # Both start from the same state.
    u_r = {key: value for update in updates for key, value in update.items()}
    return Packet({**state, **u_r}, "output")


def build():
    """The application, as it is built at the start and again after a restart."""
    application = agentsmith.build()
    return application


async def run(**given):
    """One run: with an input, with answers to its requests, or from a checkpoint."""
    stream = application.run(stream=True, **given)
    async for _ in stream:
        pass
    return await stream.get_final_response()


CALLS = [{'flag': False, 'flag2': False, 'text': '☃', 'text2': '\x00', 'x': -20, 'x2': 46, 'x3': -9007199254740993}, {'flag': False, 'flag2': False, 'text': '☃', 'text2': '\x00', 'x': -20, 'x2': 46, 'x3': -9007199254740993}]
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
                result = await run(responses={event.request_id: reply(paused(event).uid) for event in pending})
                produced += result.get_outputs()
        except Failure as failure:  # The workflow fails by design; no later call is made.
            observed["failure"] = [index, [str(failure)]]
            break
        observed["outputs"].append(produced[0].data)
    observed["heap"] = []


asyncio.run(main())
observed["replies"] = dict(sorted(seen.items()))
EXPECTED = {'outputs': [{'flag': False, 'flag2': False, 'text': '[-20, -20]', 'text2': '\x00', 'x': 0, 'x2': 46, 'x3': 9223372036854775720, 'y': 9007199254740993}, {'flag': False, 'flag2': False, 'text': '[-20, -20]', 'text2': '\x00', 'x': 4611686018427387904, 'x2': 46, 'x3': 9223372036854775720, 'y': -1}], 'failure': None, 'replies': {'r.0.1': 2, 'r.1.0': 2, 'r.1.1': 2}, 'heap': []}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
