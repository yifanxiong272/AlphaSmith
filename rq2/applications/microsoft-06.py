# A test case of α-Smith on microsoft-agent-framework 1.23.0: finding.
# Observed: agentsmith.contracts.SchemaViolation: r.1.1.0 paused anew 2 times in a call that runs it 1

import asyncio
import functools
import inspect
import json
import time
import shutil
import tempfile
from dataclasses import dataclass
from typing import Any

from agent_framework import Agent, BaseChatClient, ChatMiddlewareLayer, ChatResponse, ChatResponseUpdate, Content, ContextProvider, FileCheckpointStorage, FunctionInvocationLayer, FunctionTool, InMemoryCollection, Message, ResponseStream, RunContext, ToolApprovalMiddleware, VectorStoreCollectionDefinition, VectorStoreField, WorkflowEvent, agent_middleware, chat_middleware, function_middleware, register_checkpoint_type, step, workflow


REPLIES = {'r.0': [{'answer': [{'call': 'c0'}, {'call': 'c1'}, {'call': 'c2'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't0'}, {'args': {}, 'id': 'c1', 'name': 't0'}], [{'args': {}, 'id': 'c2', 'name': 't0'}]]}], 'r.1.1.0': [-93]}  # What the environment answers each node, in order, cycling.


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


class SharedStore:
    """A collection outside the workflow that holds the shared heap."""

    def __init__(self):
        definition = VectorStoreCollectionDefinition([
            VectorStoreField("key", name="address", type_="str"),
            VectorStoreField("data", name="value"),
        ], collection_name="agentsmith")
        self.collection = InMemoryCollection(dict, definition=definition)

    @staticmethod
    def key(address):
        return json.dumps(address, ensure_ascii=False, separators=(",", ":"))

    async def open(self):
        await self.collection.ensure_collection_exists()

    async def put(self, address, value):
        await self.collection.upsert([{"address": self.key(address), "value": value}], generate_vectors=False)

    async def get(self, address, default):
        rows = await self.collection.get([self.key(address)])
        return rows[0]["value"] if rows else default

    async def snapshot(self, addresses):
        by_key = {self.key(address): address for address in addresses}
        rows = await self.collection.get(list(by_key)) if by_key else []
        return {by_key[row["address"]]: row["value"] for row in rows}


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


register_checkpoint_type(Packet)
register_checkpoint_type(Pause)
DIRECTORY = tempfile.mkdtemp()
storage = slowed(FileCheckpointStorage, "save")(DIRECTORY)
store = SharedStore()


def r_0_t0() -> int:
    """Generated deterministic tool."""
    return len('a b')


def r_0_t1() -> int:
    """Generated deterministic tool."""
    return failed() if 4611686018427387904 < 0 else 4611686018427387904


async def r_0(state, path, ctx: RunContext):
    script = REPLIES["r.0"][seen.get("r.0", 0) % len(REPLIES["r.0"])]
    prompt = json.dumps({"flag": state["flag"], "text2": state["text2"]}, ensure_ascii=False, sort_keys=True)
    text = await agent_run(script, prompt, {"t0": r_0_t0, "t1": r_0_t1}, "forward", session="per-call")
    seen["r.0"] = seen.get("r.0", 0) + 1
    return {"text2": text}


LEAVES["r.0"] = r_0


async def r_1_0_0(state, path, ctx: RunContext):
    return {"flag2": await store.get(('shared', 'b'), True)}


LEAVES["r.1.0.0"] = r_1_0_0


async def r_1_0(state, path, ctx: RunContext):
    u_r_1_0_0 = await leaf("r.1.0.0", state, path)
    return u_r_1_0_0


LEAVES["r.1.0"] = r_1_0


async def r_1_1_0(state, path, ctx: RunContext):
    answer = await ctx.request_info(Pause("r.1.1.0", Packet(state)), int)
    return {"slot": answer}


LEAVES["r.1.1.0"] = r_1_1_0


async def r_1_1(state, path, ctx: RunContext):
    u_r_1_1_0 = await leaf("r.1.1.0", state, path)
    return u_r_1_1_0


LEAVES["r.1.1"] = r_1_1


@workflow
async def agentsmith(packet: Packet):
    state = packet.data
    u_r_0 = await leaf("r.0", state, ())
    updates = await asyncio.gather(leaf("r.1.0", {**state, **u_r_0}, ()), leaf("r.1.1", {**state, **u_r_0}, ()))  # Both start from the same state.
    u_r_1 = {key: value for update in updates for key, value in update.items()}
    u_r = {**u_r_0, **u_r_1}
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


CALLS = [{'flag': False, 'flag2': False, 'text': 'a b', 'text2': 'a\n\tb', 'x': 9007199254740993, 'x2': -1, 'x3': 3}, {'flag': False, 'flag2': True, 'text': ' ', 'text2': '"', 'x': -9007199254740993, 'x2': 0, 'x3': -3}]
ADDRESSES = [('shared', 'b')]
observed = {"outputs": [], "failure": None}


async def main():
    """The calls in order, then the heap."""
    global application
    await store.open()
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
    heap = await store.snapshot(ADDRESSES)
    observed["heap"] = [[list(address), value] for address, value in sorted(heap.items())]


try:
    asyncio.run(main())
finally:
    shutil.rmtree(DIRECTORY, ignore_errors=True)
observed["replies"] = dict(sorted(seen.items()))
EXPECTED = {'outputs': [{'flag': False, 'flag2': True, 'text': 'a b', 'text2': '[3, 3, 3]', 'x': 9007199254740993, 'x2': -1, 'x3': 3, 'slot': -93}, {'flag': False, 'flag2': True, 'text': ' ', 'text2': '[3, 3, 3]', 'x': -9007199254740993, 'x2': 0, 'x3': -3, 'slot': -93}], 'failure': None, 'replies': {'r.0': 2, 'r.1.1.0': 2}, 'heap': []}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
