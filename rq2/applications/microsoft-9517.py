# A test case of α-Smith on microsoft-agent-framework 1.23.0: finding.
# Observed: agentsmith.contracts.SchemaViolation: r.0.0.0.0.0.0.1 paused anew 3 times in a call that runs it 2
# Expected: the workflow fails by design, as the last lines state.

import asyncio
import json
import shutil
import tempfile
from dataclasses import dataclass
from typing import Any

from agent_framework import Agent, BaseChatClient, ChatMiddlewareLayer, ChatResponse, ChatResponseUpdate, Content, ContextProvider, FileCheckpointStorage, FunctionInvocationLayer, FunctionTool, Message, ResponseStream, RunContext, ToolApprovalMiddleware, WorkflowEvent, agent_middleware, chat_middleware, function_middleware, register_checkpoint_type, step, workflow


REPLIES = {'r.0.0.0.0.0.0.0.0': [{'answer': [{'call': 'c4'}, {'call': 'c1'}, {'call': 'c0'}, {'call': 'c2'}, {'call': 'c3'}], 'turns': [[{'args': {'p0': '\u200b'}, 'id': 'c0', 'name': 't0'}, {'args': {'p0': -9007199254740993}, 'id': 'c1', 'name': 't1'}], [{'args': {'p0': '\x1b[0m'}, 'id': 'c2', 'name': 't0'}, {'args': {'p0': 4611686018427387904}, 'id': 'c3', 'name': 't1'}, {'args': {'p0': '\x00'}, 'id': 'c4', 'name': 't0'}]]}], 'r.0.0.0.0.0.0.1': [-23, -9223372036854775808, 17], 'r.0.0.0.0.1.0': [{'answer': [{'call': 'c3'}, {'call': 'c0'}, {'field': 'x'}, {'call': 'c1'}, {'call': 'c2'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't0'}], [{'args': {}, 'id': 'c1', 'name': 't0'}, {'args': {}, 'id': 'c2', 'name': 't0'}, {'args': {}, 'id': 'c3', 'name': 't0'}]]}], 'r.0.0.0.0.1.1.0': [True, False, False], 'r.1.0.0': [86, 79]}  # What the environment answers each node, in order, cycling.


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


register_checkpoint_type(Packet)
register_checkpoint_type(Pause)
DIRECTORY = tempfile.mkdtemp()
storage = FileCheckpointStorage(DIRECTORY)


def r_0_0_0_0_0_0_0_0_t0(*, p0: str) -> str:
    """Generated deterministic tool."""
    return p0 + '\x1b[0m'


def r_0_0_0_0_0_0_0_0_t1(*, p0: int=86) -> str:
    """Generated deterministic tool."""
    return str(p0)


def r_0_0_0_0_1_0_t0() -> bool:
    """Generated deterministic tool."""
    return not False


def r_0_0_0_0_1_0_t1() -> bool:
    """Generated deterministic tool."""
    return False == True


async def r_0_0_0_0_0_0_0_0(state, path, ctx: RunContext):
    script = REPLIES["r.0.0.0.0.0.0.0.0"][seen.get("r.0.0.0.0.0.0.0.0", 0) % len(REPLIES["r.0.0.0.0.0.0.0.0"])]
    prompt = json.dumps({"flag": state["flag"], "text": state["text"]}, ensure_ascii=False, sort_keys=True)
    text = await agent_run(script, prompt, {"t0": r_0_0_0_0_0_0_0_0_t0, "t1": r_0_0_0_0_0_0_0_0_t1}, "zero", stream=True, passing=True, provider=True)
    seen["r.0.0.0.0.0.0.0.0"] = seen.get("r.0.0.0.0.0.0.0.0", 0) + 1
    return {"text": text}


LEAVES["r.0.0.0.0.0.0.0.0"] = r_0_0_0_0_0_0_0_0


async def r_0_0_0_0_0_0_0(state, path):
    s_r_0_0_0_0_0_0_0 = dict(state)
    for i_r_0_0_0_0_0_0_0 in range(2):
        if not s_r_0_0_0_0_0_0_0["flag"]:
            break
        u_r_0_0_0_0_0_0_0_0 = await leaf("r.0.0.0.0.0.0.0.0", s_r_0_0_0_0_0_0_0, (*path, i_r_0_0_0_0_0_0_0))
        s_r_0_0_0_0_0_0_0.update(u_r_0_0_0_0_0_0_0_0)
    u_r_0_0_0_0_0_0_0 = s_r_0_0_0_0_0_0_0
    u_r_0_0_0_0_0_0_0 = {key: {**state, **u_r_0_0_0_0_0_0_0}[key] for key in ("text", )}
    return u_r_0_0_0_0_0_0_0


async def r_0_0_0_0_0_0_1(state, path, ctx: RunContext):
    answer = await ctx.request_info(Pause("r.0.0.0.0.0.0.1", Packet(state)), int)
    return {"x": answer}


LEAVES["r.0.0.0.0.0.0.1"] = r_0_0_0_0_0_0_1


async def r_0_0_0_0_0(state, path, ctx: RunContext):
    updates = await asyncio.gather(r_0_0_0_0_0_0_0(state, path), leaf("r.0.0.0.0.0.0.1", state, path))  # Both start from the same state.
    u_r_0_0_0_0_0_0 = {key: value for update in updates for key, value in update.items()}
    return u_r_0_0_0_0_0_0


LEAVES["r.0.0.0.0.0"] = r_0_0_0_0_0


async def r_0_0_0_0_1_0(state, path, ctx: RunContext):
    script = REPLIES["r.0.0.0.0.1.0"][seen.get("r.0.0.0.0.1.0", 0) % len(REPLIES["r.0.0.0.0.1.0"])]
    prompt = json.dumps({"x": state["x"]}, ensure_ascii=False, sort_keys=True)
    text = await agent_run(script, prompt, {"t0": r_0_0_0_0_1_0_t0, "t1": r_0_0_0_0_1_0_t1}, "shift_int", stream=True, passing=True, provider=True)
    seen["r.0.0.0.0.1.0"] = seen.get("r.0.0.0.0.1.0", 0) + 1
    return {"text": text}


LEAVES["r.0.0.0.0.1.0"] = r_0_0_0_0_1_0


async def r_0_0_0_0_1_1_0(state, path, ctx: RunContext):
    if reply("r.0.0.0.0.1.1.0"):
        raise Failure("r.0.0.0.0.1.1.0")
    return {"x": state["x"]}


LEAVES["r.0.0.0.0.1.1.0"] = r_0_0_0_0_1_1_0


async def r_0_0_0_0_1_1(state, path, ctx: RunContext):
    u_r_0_0_0_0_1_1_0 = await leaf("r.0.0.0.0.1.1.0", state, path)
    return u_r_0_0_0_0_1_1_0


LEAVES["r.0.0.0.0.1.1"] = r_0_0_0_0_1_1


async def r_0_0_0(state, path, ctx: RunContext):
    if state["flag"]:
        u_r_0_0_0_0_0 = await leaf("r.0.0.0.0.0", state, path)
        u_r_0_0_0_0 = u_r_0_0_0_0_0
    else:
        u_r_0_0_0_0_1_0 = await leaf("r.0.0.0.0.1.0", state, path)
        u_r_0_0_0_0_1_1 = await leaf("r.0.0.0.0.1.1", {**state, **u_r_0_0_0_0_1_0}, path)
        u_r_0_0_0_0_1 = {**u_r_0_0_0_0_1_0, **u_r_0_0_0_0_1_1}
        u_r_0_0_0_0 = u_r_0_0_0_0_1
    u_r_0_0_0_0 = {key: {**state, **u_r_0_0_0_0}[key] for key in ("text", "x", )}
    return u_r_0_0_0_0


LEAVES["r.0.0.0"] = r_0_0_0


async def r_1_0_0(state, path, ctx: RunContext):
    answer = await ctx.request_info(Pause("r.1.0.0", Packet(state)), int)
    return {"x": answer}


LEAVES["r.1.0.0"] = r_1_0_0


async def r_1_1(state, path, ctx: RunContext):
    if state["flag"]:
        raise Failure("r.1.1")
    return {"x": state["x"]}


LEAVES["r.1.1"] = r_1_1


@workflow
async def agentsmith(packet: Packet):
    state = packet.data
    s_r_0 = dict(state)
    for i_r_0 in range(2):
        if not s_r_0["flag"]:
            break
        s_r_0_0 = dict(s_r_0)
        for i_r_0_0 in range(1):
            if not s_r_0_0["flag"]:
                break
            u_r_0_0_0 = await leaf("r.0.0.0", s_r_0_0, (i_r_0, i_r_0_0))
            s_r_0_0.update(u_r_0_0_0)
        u_r_0_0 = s_r_0_0
        u_r_0_0 = {key: {**s_r_0, **u_r_0_0}[key] for key in ("text", "x", )}
        s_r_0.update(u_r_0_0)
    u_r_0 = s_r_0
    u_r_0 = {key: {**state, **u_r_0}[key] for key in ("text", "x", )}
    for i_r_1_0 in range(1):
        try:
            u_r_1_0_0 = await leaf("r.1.0.0", {**state, **u_r_0}, (i_r_1_0,))
            u_r_1_0 = u_r_1_0_0
            break
        except Failure:
            if i_r_1_0 == 0:
                raise
    u_r_1_1 = await leaf("r.1.1", {**{**state, **u_r_0}, **u_r_1_0}, ())
    u_r_1 = {**u_r_1_0, **u_r_1_1}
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


CALLS = [{'flag': True, 'text': '\x1b[0m{"a": 1}hello\\\\helloa\n\tbhelloa\n\tbé"</s>a ba b helloé☃☃\\ null\u200b \x00\x1b[0m\u200bnull\x00a\n\tb\x1b[0m☃\u200ba bhello hello</s>\x1b[0ma b\x1b[0ma\n\tb\x1b[0m{"a": 1}a\n\tbnullnullnull\r\nhello中文\x1b[0m a b</s>éa\n\tb\u200b☃中文{x}a\n\tbhello☃null\u200bhello\\a\n\tb\x1b[0m\x1b[0m\x00{x}{x}\x00\x1b[0m\r\n\x00\x00"{x}中文{x}a bnulla\n\tb\\hello中文</s>😀"☃é\x1b[0m"\x1b[0m\r\n</s>\x00\x1b[0m\x1b[0m{x}a\n\tba\n\tbé</s>\x00a b☃中文a b\x1b[0m{x}"\x00中文 中文\x00""helloa\n\tb\x00hello中文 {x}</s>\x00"中文 a b😀\r\nnull中文\x1b[0mé\u200b \\a\n\tb中文😀\x1b[0mnull{"a": 1}\x00中文nullhello\x00\x00☃</s>null{"a": 1}\x1b[0m\x1b[0m\r\n\x00a\n\tb null中文\x1b[0m\r\na\n\tb \x1b[0m\u200bnull☃{x}éa\n\tba b</s>中文 null\x1b[0m😀☃{x}☃\x00a\n\tb\x1b[0m{x}\u200b"hello\x00hello中文\x00中文\u200b"中文a ba\n\tb\r\n☃"ééa\n\tb{"a": 1}a ba bnull☃ 中文a ba b ☃中文\u200b</s>null \x00\u200bénullnull☃中文\u200b{x}é\x1b[0mé{x}</s>\r\n{"a": 1}\x00\r\n\\nullnull{"a": 1}</s>a b\x1b[0m\u200b a ba b\x1b[0m ☃</s>a b"a b😀\x1b[0m</s>a\n\tbnull 😀a\n\tb{x}中文\\☃☃{"a": 1}{x}中文null\u200bnullhelloénull 中文\\é\r\n\r\n{x}😀a\n\tb \u200bé\\é\u200b中文helloa b\x1b[0m\\""😀nullnullhello</s>\r\n☃☃a\n\tb  \x00\r\n\x00a ba bé\x1b[0m\x00中文\u200b\u200bnull\u200b😀 中文hello a b\\{"a": 1}\r\n😀a b☃ "hellonull\u200b\x1b[0m\\null\x1b[0m{"a": 1}\r\n😀a\n\tbé\x00\u200b中文\x1b[0m☃hello\x00</s> \x00\r\n😀hello\\</s>"☃\u200b</s>\x00</s>{x}\r\n 😀\u200ba\n\tb\x1b[0m{"a": 1}\x00\r\n\\\u200b\x1b[0m☃é\x00hello中文\\"\x00a\n\tb\x00a ba\n\tb"helloé"{x}\r\n</s>中文é{"a": 1}a\n\tb</s>\u200b\x00a b中文hello{"a": 1} {"a": 1}\x00 \x00', 'text2': '\r\n😀\r\n\x1b[0mnull\x1b[0m \x00 é {"a": 1}☃{x}😀\x00a b\\\x00☃\x00a béé</s>a b 😀{"a": 1}\u200ba b</s></s>\\\r\nhello\u200b \\null\\{"a": 1}\r\n\x1b[0m</s>中文"😀\x00中文☃hello null\x1b[0m\x1b[0m\x1b[0m \x1b[0mnull中文😀 \\\u200b 中文☃a bhelloéa b"\x1b[0mnulla b{"a": 1}中文éhellonull a\n\tb{x}\r\n\r\na\n\tb中文😀中文hello""{"a": 1} {"a": 1}é\r\n中文</s>a\n\tb\r\né\\中文"\x00null{"a": 1}é</s>\r\n{x}hello\\\x1b[0ma b\x1b[0mhello</s>a\n\tb"é"\x1b[0m\u200b\u200ba\n\tb\u200b hello éhello中文</s>a\n\tb{x}hellohelloa\n\tb☃</s>{x}☃☃☃a b \\\\😀{"a": 1}a\n\tba bnull\x1b[0m{"a": 1}hello{x}null\r\n\r\n\x1b[0ma\n\tbhello</s>{"a": 1}☃☃a\n\tb😀{x} "\x00\r\na b😀\x00😀hello  é{x} \u200bnull{x}éa\n\tb{"a": 1} a ba b\x1b[0ma\n\tb\x00\\中文☃\\null{"a": 1}""\x1b[0m\u200b \x1b[0m</s>é\r\n😀a\n\tb{x}null☃{"a": 1}{"a": 1}a\n\tbénulla\n\tbnulla b \x00a b☃é\r\n☃ a bhello\x1b[0ma ba ba b😀\x00{"a": 1}\r\n\r\na\n\tba\n\tb\x1b[0m{"a": 1}☃\u200b\u200b☃\x00😀☃\x00{x}\x1b[0m \r\na\n\tba b\u200b', 'x': 1}, {'flag': False, 'text': 'é', 'text2': '', 'x': 38}]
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


try:
    asyncio.run(main())
finally:
    shutil.rmtree(DIRECTORY, ignore_errors=True)
observed["replies"] = dict(sorted(seen.items()))
EXPECTED = {'outputs': [], 'failure': [0, ['r.1.1']], 'replies': {'r.0.0.0.0.0.0.0.0': 4, 'r.0.0.0.0.0.0.1': 2, 'r.1.0.0': 1}, 'heap': []}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
