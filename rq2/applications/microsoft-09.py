# A test case of α-Smith on microsoft-agent-framework 1.23.0: finding.
# Observed: agentsmith.contracts.SchemaViolation: step runs of ['r.1.0.0.0.0'] reported complete more than once
# Expected: the workflow fails by design, as the last lines state.

import asyncio
import functools
import inspect
import json
import time
import shutil
import tempfile
from dataclasses import dataclass
from functools import reduce
from typing import Any

from agent_framework import Agent, BaseChatClient, ChatMiddlewareLayer, ChatResponse, ChatResponseUpdate, Content, ContextProvider, FileCheckpointStorage, FunctionInvocationLayer, FunctionTool, InMemoryCollection, Message, ResponseStream, ToolApprovalMiddleware, VectorStoreCollectionDefinition, VectorStoreField, agent_middleware, chat_middleware, function_middleware, register_checkpoint_type, step, workflow


REPLIES = {'r.0.0.1.0.0': [{'answer': [{'call': 'c3'}, {'call': 'c1'}, {'call': 'c4'}, {'field': 'x'}, {'field': 'x'}, {'call': 'c5'}, {'call': 'c2'}, {'call': 'c0'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't0'}, {'args': {}, 'id': 'c1', 'name': 't0'}, {'args': {'p0': 3}, 'id': 'c2', 'name': 't1'}], [{'args': {'p0': '\x00'}, 'id': 'c3', 'name': 't0'}, {'args': {'p0': 3}, 'id': 'c4', 'name': 't1'}, {'args': {'p0': 10}, 'id': 'c5', 'name': 't1'}]]}, {'answer': [{'call': 'c0'}, {'field': 'x'}, {'field': 'flag'}], 'turns': [[{'args': {'p0': -31}, 'id': 'c0', 'name': 't1'}]]}]}  # What the environment answers each node, in order, cycling.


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


register_checkpoint_type(Packet)
register_checkpoint_type(Pause)
DIRECTORY = tempfile.mkdtemp()
storage = slowed(FileCheckpointStorage, "save")(DIRECTORY)
store = SharedStore()


def r_0_0_1_0_0_t0(*, p0: str='a\n\tb') -> int:
    """Generated deterministic tool."""
    return len(p0)


def r_0_0_1_0_0_t1(*, p0: int) -> str:
    """Generated deterministic tool."""
    return str(p0)


@step(replay_key=lambda state, path: at("r.0.0.0", path))
async def r_0_0_0(state, path):
    return {"x": len(state["text"])}


@step(replay_key=lambda state, path: at("r.0.0.1.0.0", path))
async def r_0_0_1_0_0(state, path):
    script = REPLIES["r.0.0.1.0.0"][seen.get("r.0.0.1.0.0", 0) % len(REPLIES["r.0.0.1.0.0"])]
    prompt = json.dumps({"flag": state["flag"], "x": state["x"]}, ensure_ascii=False, sort_keys=True)
    text = await agent_run(script, prompt, {"t0": r_0_0_1_0_0_t0, "t1": r_0_0_1_0_0_t1}, "forward", session="fresh")
    seen["r.0.0.1.0.0"] = seen.get("r.0.0.1.0.0", 0) + 1
    return {"text": text}


@step(replay_key=lambda state, path: at("r.1.0.0.0.0", path))
async def r_1_0_0_0_0(state, path):
    return {"j": len(state["text"])}


@step(replay_key=lambda state, path: at("r.1.0.0.0.1", path))
async def r_1_0_0_0_1(state, path):
    return {"k": await store.get(('other', 'a'), 13)}


async def r_1_0_0_0(state, path):
    u_r_1_0_0_0_0 = await r_1_0_0_0_0(state, path)
    u_r_1_0_0_0_1 = await r_1_0_0_0_1({**state, **u_r_1_0_0_0_0}, path)
    u_r_1_0_0_0 = {**u_r_1_0_0_0_0, **u_r_1_0_0_0_1}
    return u_r_1_0_0_0


@step(replay_key=lambda state, path: at("r.1.0.1", path))
async def r_1_0_1(state, path):
    if state["flag"]:
        raise Failure("r.1.0.1")
    return {"j": state["j"]}


async def r_1_0(state, path):
    updates = await asyncio.gather(*(r_1_0_0_0({**state, "j": i_r_1_0_0}, (*path, i_r_1_0_0)) for i_r_1_0_0 in range(max(0, min(state["k"], 3)))))
    u_r_1_0_0 = {"j": reduce(lambda a, b: a + b, (update["j"] for update in updates), 0), "k": reduce(lambda a, b: a + b, (update["k"] for update in updates), 0)}
    u_r_1_0_1 = await r_1_0_1({**state, **u_r_1_0_0}, path)
    u_r_1_0 = {**u_r_1_0_0, **u_r_1_0_1}
    return u_r_1_0


@workflow
async def agentsmith(packet: Packet):
    state = packet.data
    s_r_0 = dict(state)
    for i_r_0 in range(2):
        if not s_r_0["flag"]:
            break
        u_r_0_0_0 = await r_0_0_0(s_r_0, (i_r_0,))
        s_r_0_0_1 = dict({**s_r_0, **u_r_0_0_0})
        for i_r_0_0_1 in range(1):
            if not s_r_0_0_1["flag"]:
                break
            s_r_0_0_1_0 = dict(s_r_0_0_1)
            for i_r_0_0_1_0 in range(1):
                if not s_r_0_0_1_0["flag"]:
                    break
                u_r_0_0_1_0_0 = await r_0_0_1_0_0(s_r_0_0_1_0, (i_r_0, i_r_0_0_1, i_r_0_0_1_0))
                s_r_0_0_1_0.update(u_r_0_0_1_0_0)
            u_r_0_0_1_0 = s_r_0_0_1_0
            u_r_0_0_1_0 = {key: {**s_r_0_0_1, **u_r_0_0_1_0}[key] for key in ("text", )}
            s_r_0_0_1.update(u_r_0_0_1_0)
        u_r_0_0_1 = s_r_0_0_1
        u_r_0_0_1 = {key: {**{**s_r_0, **u_r_0_0_0}, **u_r_0_0_1}[key] for key in ("text", )}
        u_r_0_0 = {**u_r_0_0_0, **u_r_0_0_1}
        s_r_0.update(u_r_0_0)
    u_r_0 = s_r_0
    u_r_0 = {key: {**state, **u_r_0}[key] for key in ("x", "text", )}
    updates = await asyncio.gather(*(r_1_0({**{**state, **u_r_0}, "k": i_r_1}, (i_r_1,)) for i_r_1 in range(max(0, min({**state, **u_r_0}["x"], 3)))))
    u_r_1 = {"j": reduce(lambda a, b: a + b, (update["j"] for update in updates), 0), "k": reduce(lambda a, b: a + b, (update["k"] for update in updates), 0)}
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


RESUMES = 2  # How often a failed call is resumed.
RESUMABLE = ['r.1.0.1']  # The failures that a call is resumed from.


async def attempt(**given):
    """Run, and resume the call after a failure that the input resumes."""
    global application, resumed
    while True:
        try:
            return await run(**given)
        except Failure as failure:
            if resumed == RESUMES or str(failure) not in RESUMABLE:
                raise
        resumed += 1
        latest = await storage.get_latest(workflow_name=application.name)
        application = build()
        if latest is not None and latest.checkpoint_id not in earlier:
            given = {"checkpoint_id": latest.checkpoint_id}


CALLS = [{'flag': True, 'text': '☃', 'text2': '☃\r\n</s>\\{"a": 1} a ba ba\n\tb😀\u200b</s>😀énull\r\n☃é\x1b[0m{"a": 1}é中文\r\n{x}\x00é\x1b[0mhello"\x1b[0m{"a": 1}</s></s>{x}a b" a bnull 😀\\</s>"\u200ba ba bé😀{x}hello\r\na\n\tb{"a": 1}\x1b[0m{"a": 1}hello😀</s>\x1b[0mnullnullnull{"a": 1}\x1b[0ma b\x1b[0ma\n\tb😀{"a": 1}\x1b[0m</s>\\\r\n{"a": 1}hello😀😀éa b中文\u200b\x1b[0m\u200b\\中文\x00中文hello\\ééa\n\tb</s>中文☃\x1b[0m\x1b[0m\u200b\\中文☃\x1b[0m\r\na b"hello\u200ba ba\n\tb\\\\a b\x00\\</s>a\n\tb\\a\n\tb中文é\x1b[0m\u200b\\中文null\x00\x1b[0m中文\x00</s>a\n\tb\x1b[0m☃\x1b[0m"null中文\u200bhello{"a": 1}a b\\中文a\n\tbhello\\😀\\a b"a ba\n\tb☃{"a": 1}{"a": 1}\r\n\\</s>\u200b\x1b[0m{x}hello😀a b\u200b☃a\n\tba\n\tb😀a\n\tb中文 </s>中文hello\\\x00a\n\tb\x1b[0m\x1b[0m\r\n\x1b[0mé\u200b中文é\x00\r\na b  \r\n\\null hello\r\n\u200b\r\n☃\r\n{"a": 1}</s>☃\\\u200bé☃\r\nhello \\ "{x}a\n\tb\\☃\u200b{x} \\\u200b\u200b😀中文"😀</s> nulla bnull</s>☃中文éhello😀hello\r\n\x1b[0m\x00\x1b[0m\x1b[0ma b"{x}{"a": 1}\r\n\u200b\x1b[0m😀nullé☃\x1b[0m\u200b\r\n"😀\x1b[0mé中文\x1b[0m\\hello😀a\n\tb\r\nhello</s>"{x}\\é\x00\u200b\r\n</s>{x}a b{"a": 1} a b\\\x1b[0mnull☃\r\n{"a": 1}"a b\r\n\r\n</s>\\{x}\u200bhello\u200b</s>é\x00é"</s>😀\r\n😀😀"a b""\x1b[0m\x00☃{"a": 1}null\x1b[0m😀😀\r\n\x00\\\x1b[0m\x1b[0m{x} \r\n""a b{x}\u200b"a b{x}☃a bnull\x1b[0ma b\x1b[0m☃中文😀</s>a b "\x00 \r\nhello{"a": 1}中文a b\x1b[0m\x00hello\x00a b\r\n{"a": 1}null中文中文\r\nhellonull\x00{"a": 1}\x1b[0m"☃ a b</s> helloa\n\tb\r\n</s>   😀</s> \x1b[0mnull "😀null  hello中文中文', 'x': 62}, {'flag': True, 'text': '☃', 'text2': '☃\r\n</s>\\{"a": 1} a ba ba\n\tb😀\u200b</s>😀énull\r\n☃é\x1b[0m{"a": 1}é中文\r\n{x}\x00é\x1b[0mhello"\x1b[0m{"a": 1}</s></s>{x}a b" a bnull 😀\\</s>"\u200ba ba bé😀{x}hello\r\na\n\tb{"a": 1}\x1b[0m{"a": 1}hello😀</s>\x1b[0mnullnullnull{"a": 1}\x1b[0ma b\x1b[0ma\n\tb😀{"a": 1}\x1b[0m</s>\\\r\n{"a": 1}hello😀😀éa b中文\u200b\x1b[0m\u200b\\中文\x00中文hello\\ééa\n\tb</s>中文☃\x1b[0m\x1b[0m\u200b\\中文☃\x1b[0m\r\na b"hello\u200ba ba\n\tb\\\\a b\x00\\</s>a\n\tb\\a\n\tb中文é\x1b[0m\u200b\\中文null\x00\x1b[0m中文\x00</s>a\n\tb\x1b[0m☃\x1b[0m"null中文\u200bhello{"a": 1}a b\\中文a\n\tbhello\\😀\\a b"a ba\n\tb☃{"a": 1}{"a": 1}\r\n\\</s>\u200b\x1b[0m{x}hello😀a b\u200b☃a\n\tba\n\tb😀a\n\tb中文 </s>中文hello\\\x00a\n\tb\x1b[0m\x1b[0m\r\n\x1b[0mé\u200b中文é\x00\r\na b  \r\n\\null hello\r\n\u200b\r\n☃\r\n{"a": 1}</s>☃\\\u200bé☃\r\nhello \\ "{x}a\n\tb\\☃\u200b{x} \\\u200b\u200b😀中文"😀</s> nulla bnull</s>☃中文éhello😀hello\r\n\x1b[0m\x00\x1b[0m\x1b[0ma b"{x}{"a": 1}\r\n\u200b\x1b[0m😀nullé☃\x1b[0m\u200b\r\n"😀\x1b[0mé中文\x1b[0m\\hello😀a\n\tb\r\nhello</s>"{x}\\é\x00\u200b\r\n</s>{x}a b{"a": 1} a b\\\x1b[0mnull☃\r\n{"a": 1}"a b\r\n\r\n</s>\\{x}\u200bhello\u200b</s>é\x00é"</s>😀\r\n😀😀"a b""\x1b[0m\x00☃{"a": 1}null\x1b[0m😀😀\r\n\x00\\\x1b[0m\x1b[0m{x} \r\n""a b{x}\u200b"a b{x}☃a bnull\x1b[0ma b\x1b[0m☃中文😀</s>a b "\x00 \r\nhello{"a": 1}中文a b\x1b[0m\x00hello\x00a b\r\n{"a": 1}null中文中文\r\nhellonull\x00{"a": 1}\x1b[0m"☃ a b</s> helloa\n\tb\r\n</s>   😀</s> \x1b[0mnull "😀null  hello中文中文', 'x': 62}, {'flag': True, 'text': '☃', 'text2': '☃\r\n</s>\\{"a": 1} a ba ba\n\tb😀\u200b</s>😀énull\r\n☃é\x1b[0m{"a": 1}é中文\r\n{x}\x00é\x1b[0mhello"\x1b[0m{"a": 1}</s></s>{x}a b" a bnull 😀\\</s>"\u200ba ba bé😀{x}hello\r\na\n\tb{"a": 1}\x1b[0m{"a": 1}hello😀</s>\x1b[0mnullnullnull{"a": 1}\x1b[0ma b\x1b[0ma\n\tb😀{"a": 1}\x1b[0m</s>\\\r\n{"a": 1}hello😀😀éa b中文\u200b\x1b[0m\u200b\\中文\x00中文hello\\ééa\n\tb</s>中文☃\x1b[0m\x1b[0m\u200b\\中文☃\x1b[0m\r\na b"hello\u200ba ba\n\tb\\\\a b\x00\\</s>a\n\tb\\a\n\tb中文é\x1b[0m\u200b\\中文null\x00\x1b[0m中文\x00</s>a\n\tb\x1b[0m☃\x1b[0m"null中文\u200bhello{"a": 1}a b\\中文a\n\tbhello\\😀\\a b"a ba\n\tb☃{"a": 1}{"a": 1}\r\n\\</s>\u200b\x1b[0m{x}hello😀a b\u200b☃a\n\tba\n\tb😀a\n\tb中文 </s>中文hello\\\x00a\n\tb\x1b[0m\x1b[0m\r\n\x1b[0mé\u200b中文é\x00\r\na b  \r\n\\null hello\r\n\u200b\r\n☃\r\n{"a": 1}</s>☃\\\u200bé☃\r\nhello \\ "{x}a\n\tb\\☃\u200b{x} \\\u200b\u200b😀中文"😀</s> nulla bnull</s>☃中文éhello😀hello\r\n\x1b[0m\x00\x1b[0m\x1b[0ma b"{x}{"a": 1}\r\n\u200b\x1b[0m😀nullé☃\x1b[0m\u200b\r\n"😀\x1b[0mé中文\x1b[0m\\hello😀a\n\tb\r\nhello</s>"{x}\\é\x00\u200b\r\n</s>{x}a b{"a": 1} a b\\\x1b[0mnull☃\r\n{"a": 1}"a b\r\n\r\n</s>\\{x}\u200bhello\u200b</s>é\x00é"</s>😀\r\n😀😀"a b""\x1b[0m\x00☃{"a": 1}null\x1b[0m😀😀\r\n\x00\\\x1b[0m\x1b[0m{x} \r\n""a b{x}\u200b"a b{x}☃a bnull\x1b[0ma b\x1b[0m☃中文😀</s>a b "\x00 \r\nhello{"a": 1}中文a b\x1b[0m\x00hello\x00a b\r\n{"a": 1}null中文中文\r\nhellonull\x00{"a": 1}\x1b[0m"☃ a b</s> helloa\n\tb\r\n</s>   😀</s> \x1b[0mnull "😀null  hello中文中文', 'x': 62}, {'flag': True, 'text': '☃', 'text2': '☃\r\n</s>\\{"a": 1} a ba ba\n\tb😀\u200b</s>😀énull\r\n☃é\x1b[0m{"a": 1}é中文\r\n{x}\x00é\x1b[0mhello"\x1b[0m{"a": 1}</s></s>{x}a b" a bnull 😀\\</s>"\u200ba ba bé😀{x}hello\r\na\n\tb{"a": 1}\x1b[0m{"a": 1}hello😀</s>\x1b[0mnullnullnull{"a": 1}\x1b[0ma b\x1b[0ma\n\tb😀{"a": 1}\x1b[0m</s>\\\r\n{"a": 1}hello😀😀éa b中文\u200b\x1b[0m\u200b\\中文\x00中文hello\\ééa\n\tb</s>中文☃\x1b[0m\x1b[0m\u200b\\中文☃\x1b[0m\r\na b"hello\u200ba ba\n\tb\\\\a b\x00\\</s>a\n\tb\\a\n\tb中文é\x1b[0m\u200b\\中文null\x00\x1b[0m中文\x00</s>a\n\tb\x1b[0m☃\x1b[0m"null中文\u200bhello{"a": 1}a b\\中文a\n\tbhello\\😀\\a b"a ba\n\tb☃{"a": 1}{"a": 1}\r\n\\</s>\u200b\x1b[0m{x}hello😀a b\u200b☃a\n\tba\n\tb😀a\n\tb中文 </s>中文hello\\\x00a\n\tb\x1b[0m\x1b[0m\r\n\x1b[0mé\u200b中文é\x00\r\na b  \r\n\\null hello\r\n\u200b\r\n☃\r\n{"a": 1}</s>☃\\\u200bé☃\r\nhello \\ "{x}a\n\tb\\☃\u200b{x} \\\u200b\u200b😀中文"😀</s> nulla bnull</s>☃中文éhello😀hello\r\n\x1b[0m\x00\x1b[0m\x1b[0ma b"{x}{"a": 1}\r\n\u200b\x1b[0m😀nullé☃\x1b[0m\u200b\r\n"😀\x1b[0mé中文\x1b[0m\\hello😀a\n\tb\r\nhello</s>"{x}\\é\x00\u200b\r\n</s>{x}a b{"a": 1} a b\\\x1b[0mnull☃\r\n{"a": 1}"a b\r\n\r\n</s>\\{x}\u200bhello\u200b</s>é\x00é"</s>😀\r\n😀😀"a b""\x1b[0m\x00☃{"a": 1}null\x1b[0m😀😀\r\n\x00\\\x1b[0m\x1b[0m{x} \r\n""a b{x}\u200b"a b{x}☃a bnull\x1b[0ma b\x1b[0m☃中文😀</s>a b "\x00 \r\nhello{"a": 1}中文a b\x1b[0m\x00hello\x00a b\r\n{"a": 1}null中文中文\r\nhellonull\x00{"a": 1}\x1b[0m"☃ a b</s> helloa\n\tb\r\n</s>   😀</s> \x1b[0mnull "😀null  hello中文中文', 'x': 62}, {'flag': True, 'text': '☃', 'text2': '☃\r\n</s>\\{"a": 1} a ba ba\n\tb😀\u200b</s>😀énull\r\n☃é\x1b[0m{"a": 1}é中文\r\n{x}\x00é\x1b[0mhello"\x1b[0m{"a": 1}</s></s>{x}a b" a bnull 😀\\</s>"\u200ba ba bé😀{x}hello\r\na\n\tb{"a": 1}\x1b[0m{"a": 1}hello😀</s>\x1b[0mnullnullnull{"a": 1}\x1b[0ma b\x1b[0ma\n\tb😀{"a": 1}\x1b[0m</s>\\\r\n{"a": 1}hello😀😀éa b中文\u200b\x1b[0m\u200b\\中文\x00中文hello\\ééa\n\tb</s>中文☃\x1b[0m\x1b[0m\u200b\\中文☃\x1b[0m\r\na b"hello\u200ba ba\n\tb\\\\a b\x00\\</s>a\n\tb\\a\n\tb中文é\x1b[0m\u200b\\中文null\x00\x1b[0m中文\x00</s>a\n\tb\x1b[0m☃\x1b[0m"null中文\u200bhello{"a": 1}a b\\中文a\n\tbhello\\😀\\a b"a ba\n\tb☃{"a": 1}{"a": 1}\r\n\\</s>\u200b\x1b[0m{x}hello😀a b\u200b☃a\n\tba\n\tb😀a\n\tb中文 </s>中文hello\\\x00a\n\tb\x1b[0m\x1b[0m\r\n\x1b[0mé\u200b中文é\x00\r\na b  \r\n\\null hello\r\n\u200b\r\n☃\r\n{"a": 1}</s>☃\\\u200bé☃\r\nhello \\ "{x}a\n\tb\\☃\u200b{x} \\\u200b\u200b😀中文"😀</s> nulla bnull</s>☃中文éhello😀hello\r\n\x1b[0m\x00\x1b[0m\x1b[0ma b"{x}{"a": 1}\r\n\u200b\x1b[0m😀nullé☃\x1b[0m\u200b\r\n"😀\x1b[0mé中文\x1b[0m\\hello😀a\n\tb\r\nhello</s>"{x}\\é\x00\u200b\r\n</s>{x}a b{"a": 1} a b\\\x1b[0mnull☃\r\n{"a": 1}"a b\r\n\r\n</s>\\{x}\u200bhello\u200b</s>é\x00é"</s>😀\r\n😀😀"a b""\x1b[0m\x00☃{"a": 1}null\x1b[0m😀😀\r\n\x00\\\x1b[0m\x1b[0m{x} \r\n""a b{x}\u200b"a b{x}☃a bnull\x1b[0ma b\x1b[0m☃中文😀</s>a b "\x00 \r\nhello{"a": 1}中文a b\x1b[0m\x00hello\x00a b\r\n{"a": 1}null中文中文\r\nhellonull\x00{"a": 1}\x1b[0m"☃ a b</s> helloa\n\tb\r\n</s>   😀</s> \x1b[0mnull "😀null  hello中文中文', 'x': 62}]
ADDRESSES = [('other', 'a')]
observed = {"outputs": [], "failure": None}


async def main():
    """The calls in order, then the heap."""
    global application, resumed, earlier
    await store.open()
    application = build()
    for index, value in enumerate(CALLS):
        resumed = 0
        earlier = {item.checkpoint_id for item in await storage.list_checkpoints(workflow_name=application.name)}
        try:
            result = await attempt(message=Packet(dict(value), "input"))
            produced = list(result.get_outputs())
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
EXPECTED = {'outputs': [], 'failure': [0, ['r.1.0.1']], 'replies': {'r.0.0.1.0.0': 2}, 'heap': []}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
