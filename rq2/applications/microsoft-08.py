# A test case of α-Smith on microsoft-agent-framework 1.23.0: finding.
# Observed: agentsmith.contracts.InjectedFailure: r.0.0.0.0:user

import asyncio
import hashlib
import json
from dataclasses import dataclass
from functools import reduce
from typing import Any

from agent_framework import Agent, BaseChatClient, ChatMiddlewareLayer, ChatResponse, ChatResponseUpdate, Content, ContextProvider, FunctionInvocationLayer, FunctionTool, InMemoryCheckpointStorage, Message, ResponseStream, RunContext, ToolApprovalMiddleware, WorkflowEvent, agent_middleware, chat_middleware, function_middleware, step, workflow


REPLIES = {'r.0.1.0': [-2147483648], 'r.1.0.0.1.0': [{'answer': [], 'turns': []}, {'answer': [{'field': 'x2'}, {'field': 'x2'}], 'turns': []}]}  # What the environment answers each node, in order, cycling.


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


SEED = 'abd2b5cbd909a81e'  # Fixes the waits of this application's schedule.


RUNS: dict = {}  # How often a node ran on a state.


def wait(uid, state):
    """A short wait before a node runs, so that tasks interleave differently: fixed by the node, its state and how
    often it ran on that state."""
    key = f"{SEED}:{uid}:{json.dumps(state, sort_keys=True)}"
    RUNS[key] = RUNS.get(key, 0) + 1
    return (0.0, 0.0, 0.001, 0.003, 0.01)[hashlib.sha256(f"{key}:{RUNS[key]}".encode()).digest()[0] % 5]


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


storage = InMemoryCheckpointStorage()


def r_1_0_0_1_0_t0(*, p0: int=2147483647) -> str:
    """Generated deterministic tool."""
    return str(p0)


def r_1_0_0_1_0_t1(*, p0: int) -> int:
    """Generated deterministic tool."""
    return p0 + p0


@step(replay_key=lambda state, path: at("r.0.0.0.0", path))
async def r_0_0_0_0(state, path):
    await asyncio.sleep(wait("r.0.0.0.0", state))
    if state["flag"]:
        raise Failure("r.0.0.0.0")
    return {"x2": state["x2"]}


async def r_0_0_0(state, path):
    for i_r_0_0_0 in range(3):
        try:
            u_r_0_0_0_0 = await r_0_0_0_0(state, (*path, i_r_0_0_0))
            u_r_0_0_0 = u_r_0_0_0_0
            break
        except Failure:
            if i_r_0_0_0 == 2:
                raise
    return u_r_0_0_0


@step(replay_key=lambda state, path: at("r.0.1.0", path))
async def r_0_1_0(state, path, ctx: RunContext):
    answer = await ctx.request_info(Pause("r.0.1.0", Packet(state)), int, request_id=at("r.0.1.0", path))
    await asyncio.sleep(wait("r.0.1.0", state))
    return {"x2": answer}


@step(replay_key=lambda state, path: at("r.1.0.0.0.0", path))
async def r_1_0_0_0_0(state, path):
    await asyncio.sleep(wait("r.1.0.0.0.0", state))
    return {"x2": state["x2"] + -1}


@step(replay_key=lambda state, path: at("r.1.0.0.1.0", path))
async def r_1_0_0_1_0(state, path):
    await asyncio.sleep(wait("r.1.0.0.1.0", state))
    script = REPLIES["r.1.0.0.1.0"][seen.get("r.1.0.0.1.0", 0) % len(REPLIES["r.1.0.0.1.0"])]
    prompt = json.dumps({"x2": state["x2"]}, ensure_ascii=False, sort_keys=True)
    text = await agent_run(script, prompt, {"t0": r_1_0_0_1_0_t0, "t1": r_1_0_0_1_0_t1}, "zero", stream=True, passing=True, provider=True, session="per-call")
    seen["r.1.0.0.1.0"] = seen.get("r.1.0.0.1.0", 0) + 1
    return {"text": text}


@step(replay_key=lambda state, path: at("r.1.0.1.0", path))
async def r_1_0_1_0(state, path):
    await asyncio.sleep(wait("r.1.0.1.0", state))
    if state["flag"]:
        raise Failure("r.1.0.1.0")
    return {"x": state["x"]}


@step(replay_key=lambda state, path: at("r.1.1.0.0", path))
async def r_1_1_0_0(state, path):
    await asyncio.sleep(wait("r.1.1.0.0", state))
    return {"x": state["x"] + -3}


async def r_1_1_0(state, path):
    s_r_1_1_0 = dict(state)
    for i_r_1_1_0 in range(3):
        if not s_r_1_1_0["flag"]:
            break
        u_r_1_1_0_0 = await r_1_1_0_0(s_r_1_1_0, (*path, i_r_1_1_0))
        s_r_1_1_0.update(u_r_1_1_0_0)
    u_r_1_1_0 = s_r_1_1_0
    u_r_1_1_0 = {key: {**state, **u_r_1_1_0}[key] for key in ("x", )}
    return u_r_1_1_0


@workflow
async def agentsmith(packet: Packet):
    state = packet.data
    if state["flag"]:
        try:
            updates = await asyncio.gather(*(r_0_0_0({**state, "i": i_r_0_0}, (i_r_0_0,)) for i_r_0_0 in range(max(0, min(state["x"], 3)))))
            u_r_0_0 = {"x2": reduce(lambda a, b: a + b, (update["x2"] for update in updates), 0)}
            u_r_0 = u_r_0_0
        except Failure:
            u_r_0 = None
        if u_r_0 is None:  # The handler runs after the failure.
            s_r_0_1 = dict(state)
            for i_r_0_1 in range(3):
                if not s_r_0_1["flag"]:
                    break
                u_r_0_1_0 = await r_0_1_0(s_r_0_1, (i_r_0_1,))
                s_r_0_1.update(u_r_0_1_0)
            u_r_0_1 = s_r_0_1
            u_r_0_1 = {key: {**state, **u_r_0_1}[key] for key in ("x2", )}
            u_r_0 = u_r_0_1
        u_r_0 = {key: {**state, **u_r_0}[key] for key in ("x2", )}
        u_r = u_r_0
    else:
        if state["flag"]:
            if state["flag"]:
                try:
                    updates = await asyncio.gather(*(r_1_0_0_0_0({**state, "j": i_r_1_0_0_0}, (i_r_1_0_0_0,)) for i_r_1_0_0_0 in range(max(0, min(state["x2"], 3)))))
                    u_r_1_0_0_0 = {"x2": reduce(lambda a, b: a + b, (update["x2"] for update in updates), 0)}
                    u_r_1_0_0 = u_r_1_0_0_0
                except Failure:
                    u_r_1_0_0 = None
                if u_r_1_0_0 is None:  # The handler runs after the failure.
                    s_r_1_0_0_1 = dict(state)
                    for i_r_1_0_0_1 in range(3):
                        if not s_r_1_0_0_1["flag"]:
                            break
                        u_r_1_0_0_1_0 = await r_1_0_0_1_0(s_r_1_0_0_1, (i_r_1_0_0_1,))
                        s_r_1_0_0_1.update(u_r_1_0_0_1_0)
                    u_r_1_0_0_1 = s_r_1_0_0_1
                    u_r_1_0_0_1 = {key: {**state, **u_r_1_0_0_1}[key] for key in ("text", )}
                    u_r_1_0_0 = u_r_1_0_0_1
                u_r_1_0_0 = {key: {**state, **u_r_1_0_0}[key] for key in ("x2", "text", )}
                u_r_1_0 = u_r_1_0_0
            else:
                for i_r_1_0_1 in range(2):
                    try:
                        u_r_1_0_1_0 = await r_1_0_1_0(state, (i_r_1_0_1,))
                        u_r_1_0_1 = u_r_1_0_1_0
                        break
                    except Failure:
                        if i_r_1_0_1 == 1:
                            raise
                u_r_1_0 = u_r_1_0_1
            u_r_1_0 = {key: {**state, **u_r_1_0}[key] for key in ("x2", "text", "x", )}
            u_r_1 = u_r_1_0
        else:
            updates = await asyncio.gather(*(r_1_1_0({**state, "k": i_r_1_1}, (i_r_1_1,)) for i_r_1_1 in range(max(0, min(state["x"], 3)))))
            u_r_1_1 = {"x": reduce(lambda a, b: a + b, (update["x"] for update in updates), 0)}
            u_r_1 = u_r_1_1
        u_r_1 = {key: {**state, **u_r_1}[key] for key in ("x2", "text", "x", )}
        u_r = u_r_1
    u_r = {key: {**state, **u_r}[key] for key in ("x2", "text", "x", )}
    return Packet({**state, **u_r}, "output")


def build():
    """The application, as it is built at the start and again after a restart."""
    application = agentsmith.build()
    return application


async def run(**given):
    """One run: with an input, with answers to its requests, or from a checkpoint."""
    stream = application.run(stream=True, checkpoint_storage=storage, **given)
    async for _ in stream:
        pass
    return await stream.get_final_response()


CALLS = [{'flag': True, 'text': '☃', 'text2': '{"a": 1}', 'x': -2147483648, 'x2': 3}, {'flag': True, 'text': 'hello', 'text2': 'a b', 'x': 4611686018427387904, 'x2': -1}, {'flag': True, 'text': 'hello', 'text2': 'a b', 'x': 4611686018427387904, 'x2': -1}]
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
                application = build()  # As after a restart.
                result = await run(checkpoint_id=checkpoint, responses={event.request_id: reply(paused(event).uid) for event in pending})
                produced += result.get_outputs()
        except Failure as failure:  # The workflow fails by design; no later call is made.
            observed["failure"] = [index, [str(failure)]]
            break
        observed["outputs"].append(produced[0].data)
    observed["heap"] = []


asyncio.run(main())
observed["replies"] = dict(sorted(seen.items()))
EXPECTED = {'outputs': [{'flag': True, 'text': '☃', 'text2': '{"a": 1}', 'x': -2147483648, 'x2': 0}, {'flag': True, 'text': 'hello', 'text2': 'a b', 'x': 4611686018427387904, 'x2': -2147483648}, {'flag': True, 'text': 'hello', 'text2': 'a b', 'x': 4611686018427387904, 'x2': -2147483648}], 'failure': None, 'replies': {'r.0.1.0': 6}, 'heap': []}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
