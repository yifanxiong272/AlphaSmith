# A test case of α-Smith on microsoft-agent-framework 1.23.0: crash.
# Observed: asyncio.exceptions.CancelledError: 

import asyncio
import hashlib
import json
from dataclasses import dataclass
from typing import Any

from agent_framework import Agent, BaseChatClient, ChatMiddlewareLayer, ChatResponse, ChatResponseUpdate, Content, ContextProvider, FunctionInvocationLayer, FunctionTool, InMemoryCheckpointStorage, Message, ResponseStream, RunContext, ToolApprovalMiddleware, WorkflowEvent, agent_middleware, chat_middleware, function_middleware, step, workflow


REPLIES = {'r.0.0.0.0.0': [{'answer': [{'call': 'c0'}, {'call': 'c3'}, {'call': 'c1'}, {'call': 'c2'}, {'field': 'flag'}], 'turns': [[{'args': {'p0': -2}, 'id': 'c0', 'name': 't0'}, {'args': {}, 'id': 'c1', 'name': 't0'}, {'args': {'p0': False}, 'id': 'c2', 'name': 't1'}], [{'args': {}, 'id': 'c3', 'name': 't0'}]]}], 'r.0.0.0.1': [{'answer': [{'call': 'c1'}, {'call': 'c0'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't0'}, {'args': {}, 'id': 'c1', 'name': 't0'}]]}, {'answer': [{'call': 'c4'}, {'call': 'c0'}, {'call': 'c1'}, {'call': 'c2'}, {'call': 'c3'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't0'}, {'args': {}, 'id': 'c1', 'name': 't0'}], [{'args': {}, 'id': 'c2', 'name': 't0'}, {'args': {}, 'id': 'c3', 'name': 't1'}, {'args': {}, 'id': 'c4', 'name': 't1'}]]}], 'r.1.0': [9007199254740993, -1], 'r.1.1': [{'answer': [{'call': 'c0'}], 'turns': [[{'args': {'p0': 1, 'p1': -2}, 'id': 'c0', 'name': 't1'}]]}, {'answer': [{'call': 'c1'}, {'call': 'c0'}, {'field': 'flag'}], 'turns': [[{'args': {'p0': 4611686018427387904, 'p1': -2147483648}, 'id': 'c0', 'name': 't1'}], [{'args': {'p0': 3}, 'id': 'c1', 'name': 't1'}]]}, {'answer': [{'call': 'c1'}, {'call': 'c0'}], 'turns': [[{'args': {'p0': -1, 'p1': -1}, 'id': 'c0', 'name': 't1'}], [{'args': {}, 'id': 'c1', 'name': 't0'}]]}]}  # What the environment answers each node, in order, cycling.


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


SEED = 'ef8fa1dcb0f9b3f1'  # Fixes the waits of this application's schedule.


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


storage = InMemoryCheckpointStorage()


def r_0_0_0_0_0_t0(*, p0: int=9007199254740993) -> int:
    """Generated deterministic tool."""
    return -9007199254740993 - p0


def r_0_0_0_0_0_t1(*, p0: bool) -> bool:
    """Generated deterministic tool."""
    return not p0


def r_0_0_0_1_t0() -> str:
    """Generated deterministic tool."""
    return str(3)


def r_0_0_0_1_t1() -> str:
    """Generated deterministic tool."""
    return 'hello' + ' \x1b[0m\x00\x00hello\u200b\\a bnull中文\x1b[0m☃\\é</s>\r\n{x}hello\x00😀"\x00a\n\tb\\null\x00null\x1b[0m</s>{x}a\n\tb☃\x1b[0m{"a": 1}null{x}\x1b[0m😀 "\\hellohelloéa\n\tba b\r\n\x1b[0m中文a\n\tba b😀\u200bé\u200bnull\x1b[0m</s></s>\x1b[0mnull中文\x00é😀hello\x00éa\n\tb😀\x00☃</s>\x00 \x1b[0m{x}😀{"a": 1}😀{"a": 1}{x}\x1b[0m{"a": 1}a bé\x1b[0m{x}</s>é</s>\r\n"{x}a b中文 \x00\x1b[0m\u200b\r\na b\r\n中文\x1b[0m</s>\\😀☃😀\x00é \x1b[0mé"a\n\tb\r\n☃</s>é"a\n\tb\x1b[0m😀 hellohello{"a": 1}{"a": 1}{x}\x00{"a": 1}nullnull中文hello\\ 😀☃\x1b[0m{x}中文 \\a ba\n\tb中文 a\n\tb\\a b\x1b[0m中文{"a": 1}\r\n😀a b\u200b\\</s>\x00hello\r\n\x1b[0m é☃{x}\\\\a\n\tba b\u200b\x1b[0m中文\x00😀☃a\n\tb中文 中文\x00\x00\x00中文☃😀\x00\x1b[0m\\\x00\u200b😀\x1b[0m中文\x1b[0mnull\\ a b\\{x}\x00\x1b[0m\\\r\n{"a": 1}{x}""{x}\u200ba\n\tb\\"😀nulla b\x00\\中文\x1b[0m"\x1b[0m\x1b[0m \r\n😀a b\r\n</s></s>é \r\n'


def r_1_1_t0() -> str:
    """Generated deterministic tool."""
    return '\\' + '\x00a\n\tb中文\x00null😀hello{x}{x}\x1b[0méhello"\r\nnull nulla b</s>{"a": 1}a b\x1b[0m{"a": 1}a b</s>  中文\x00\\a\n\tb😀中文{"a": 1}中文\r\n\u200b\u200b{"a": 1}"énull\r\n\r\né"énull{x}é{x}éhellonull\x1b[0m</s>\\\\☃"\r\n" \r\n\\a\n\tb😀中文\\éa b😀hello\x00 中文{"a": 1}a b{"a": 1}中文\\\u200b中文</s>" \u200b\x00\u200b中文éa\n\tba\n\tb"\x1b[0mhello\u200b{x}\x1b[0mé\x1b[0m\x1b[0m{x}\\</s>😀{"a": 1}中文中文hello{"a": 1}\r\néa b😀a\n\tba\n\tb{"a": 1}\u200b</s>😀☃☃</s>hellohello\\\\😀 null{x}hello\u200b中文中文 null {x}null😀\x1b[0m a\n\tb\\ hello☃\\ \x00hello</s>{"a": 1}\u200b \x00 \x1b[0m"😀\x00</s></s>😀a b{"a": 1}énull{x}é\r\néhello\x00中文a\n\tb中文\u200b\u200bnull {"a": 1}a b😀{x}a\n\tb</s>\r\n{x}😀☃é\u200b</s>null\x1b[0m'


def r_1_1_t1(*, p0: int, p1: int=0) -> int:
    """Generated deterministic tool."""
    return p0 - p1


async def r_0_0_0_0_0(state, path, ctx: RunContext):
    await asyncio.sleep(wait("r.0.0.0.0.0", state))
    script = REPLIES["r.0.0.0.0.0"][seen.get("r.0.0.0.0.0", 0) % len(REPLIES["r.0.0.0.0.0"])]
    prompt = json.dumps({"flag": state["flag"], "flag2": state["flag2"]}, ensure_ascii=False, sort_keys=True)
    text = await agent_run(script, prompt, {"t0": r_0_0_0_0_0_t0, "t1": r_0_0_0_0_0_t1}, "zero", approval=True, passing=True, session="fresh")
    seen["r.0.0.0.0.0"] = seen.get("r.0.0.0.0.0", 0) + 1
    return {"slot": text}


LEAVES["r.0.0.0.0.0"] = r_0_0_0_0_0


async def r_0_0_0_0(state, path):
    u_r_0_0_0_0 = {}
    for i_r_0_0_0_0 in range(3):
        u_r_0_0_0_0_0 = await leaf("r.0.0.0.0.0", {**state, **u_r_0_0_0_0}, (*path, i_r_0_0_0_0))
        u_r_0_0_0_0.update(u_r_0_0_0_0_0)
    return u_r_0_0_0_0


async def r_0_0_0_1(state, path, ctx: RunContext):
    await asyncio.sleep(wait("r.0.0.0.1", state))
    script = REPLIES["r.0.0.0.1"][seen.get("r.0.0.0.1", 0) % len(REPLIES["r.0.0.0.1"])]
    prompt = json.dumps({}, ensure_ascii=False, sort_keys=True)
    text = await agent_run(script, prompt, {"t0": r_0_0_0_1_t0, "t1": r_0_0_0_1_t1}, "forward", approval=True, passing=True, session="fresh")
    seen["r.0.0.0.1"] = seen.get("r.0.0.0.1", 0) + 1
    return {"y": text}


LEAVES["r.0.0.0.1"] = r_0_0_0_1


async def r_0(state, path):
    u_r_0 = {}
    for i_r_0 in range(1):
        u_r_0_0 = {}
        for i_r_0_0 in range(3):
            updates = await asyncio.gather(r_0_0_0_0({**{**state, **u_r_0}, **u_r_0_0}, (*path, i_r_0, i_r_0_0)), leaf("r.0.0.0.1", {**{**state, **u_r_0}, **u_r_0_0}, (*path, i_r_0, i_r_0_0)))  # Both start from the same state.
            u_r_0_0_0 = {key: value for update in updates for key, value in update.items()}
            u_r_0_0.update(u_r_0_0_0)
        u_r_0.update(u_r_0_0)
    return u_r_0


async def r_1_0(state, path, ctx: RunContext):
    answer = await ctx.request_info(Pause("r.1.0", Packet(state)), int)
    await asyncio.sleep(wait("r.1.0", state))
    return {"x": answer}


LEAVES["r.1.0"] = r_1_0


async def r_1_1(state, path, ctx: RunContext):
    await asyncio.sleep(wait("r.1.1", state))
    script = REPLIES["r.1.1"][seen.get("r.1.1", 0) % len(REPLIES["r.1.1"])]
    prompt = json.dumps({"flag": state["flag"], "flag2": state["flag2"]}, ensure_ascii=False, sort_keys=True)
    text = await agent_run(script, prompt, {"t0": r_1_1_t0, "t1": r_1_1_t1}, "forward", approval=True, passing=True, session="fresh")
    seen["r.1.1"] = seen.get("r.1.1", 0) + 1
    return {"size": text}


LEAVES["r.1.1"] = r_1_1


async def r_1(state, path):
    updates = await asyncio.gather(leaf("r.1.0", state, path), leaf("r.1.1", state, path))  # Both start from the same state.
    u_r_1 = {key: value for update in updates for key, value in update.items()}
    return u_r_1


@workflow
async def agentsmith(packet: Packet):
    state = packet.data
    updates = await asyncio.gather(r_0(state, ()), r_1(state, ()))  # Both start from the same state.
    u_r = {key: value for update in updates for key, value in update.items()}
    return Packet({**state, **u_r}, "output")


def build():
    """The application, as it is built at the start and again after a restart."""
    application = agentsmith.build(checkpoint_storage=storage)
    return application


async def run(**given):
    """One run: with an input, with answers to its requests, or from a checkpoint."""
    return await application.run(**given)


CALLS = [{'flag': False, 'flag2': True, 'x': 56}, {'flag': False, 'flag2': True, 'x': 56}]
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
                result = await run(checkpoint_id=checkpoint)  # Emits the pending requests again.
                produced += result.get_outputs()
                if pending := result.get_request_info_events():
                    result = await run(responses={event.request_id: reply(paused(event).uid) for event in pending})
                    produced += result.get_outputs()
        except Failure as failure:  # The workflow fails by design; no later call is made.
            observed["failure"] = [index, [str(failure)]]
            break
        observed["outputs"].append(produced[0].data)
    observed["heap"] = []


asyncio.run(main())
observed["replies"] = dict(sorted(seen.items()))
EXPECTED = {'outputs': [{'flag': False, 'flag2': True, 'x': 9007199254740993, 'slot': '[0, 0, 0, false, false]', 'y': '["3", "3"]', 'size': '[3]'}, {'flag': False, 'flag2': True, 'x': -1, 'slot': '[0, 0, 0, false, false]', 'y': '["hello \\u001b[0m\\u0000\\u0000hello\u200b\\\\a bnull中文\\u001b[0m☃\\\\é</s>\\r\\n{x}hello\\u0000😀\\"\\u0000a\\n\\tb\\\\null\\u0000null\\u001b[0m</s>{x}a\\n\\tb☃\\u001b[0m{\\"a\\": 1}null{x}\\u001b[0m😀 \\"\\\\hellohelloéa\\n\\tba b\\r\\n\\u001b[0m中文a\\n\\tba b😀\u200bé\u200bnull\\u001b[0m</s></s>\\u001b[0mnull中文\\u0000é😀hello\\u0000éa\\n\\tb😀\\u0000☃</s>\\u0000 \\u001b[0m{x}😀{\\"a\\": 1}😀{\\"a\\": 1}{x}\\u001b[0m{\\"a\\": 1}a bé\\u001b[0m{x}</s>é</s>\\r\\n\\"{x}a b中文 \\u0000\\u001b[0m\u200b\\r\\na b\\r\\n中文\\u001b[0m</s>\\\\😀☃😀\\u0000é \\u001b[0mé\\"a\\n\\tb\\r\\n☃</s>é\\"a\\n\\tb\\u001b[0m😀 hellohello{\\"a\\": 1}{\\"a\\": 1}{x}\\u0000{\\"a\\": 1}nullnull中文hello\\\\ 😀☃\\u001b[0m{x}中文 \\\\a ba\\n\\tb中文 a\\n\\tb\\\\a b\\u001b[0m中文{\\"a\\": 1}\\r\\n😀a b\u200b\\\\</s>\\u0000hello\\r\\n\\u001b[0m é☃{x}\\\\\\\\a\\n\\tba b\u200b\\u001b[0m中文\\u0000😀☃a\\n\\tb中文 中文\\u0000\\u0000\\u0000中文☃😀\\u0000\\u001b[0m\\\\\\u0000\u200b😀\\u001b[0m中文\\u001b[0mnull\\\\ a b\\\\{x}\\u0000\\u001b[0m\\\\\\r\\n{\\"a\\": 1}{x}\\"\\"{x}\u200ba\\n\\tb\\\\\\"😀nulla b\\u0000\\\\中文\\u001b[0m\\"\\u001b[0m\\u001b[0m \\r\\n😀a b\\r\\n</s></s>é \\r\\n", "3", "3", "3", "hello \\u001b[0m\\u0000\\u0000hello\u200b\\\\a bnull中文\\u001b[0m☃\\\\é</s>\\r\\n{x}hello\\u0000😀\\"\\u0000a\\n\\tb\\\\null\\u0000null\\u001b[0m</s>{x}a\\n\\tb☃\\u001b[0m{\\"a\\": 1}null{x}\\u001b[0m😀 \\"\\\\hellohelloéa\\n\\tba b\\r\\n\\u001b[0m中文a\\n\\tba b😀\u200bé\u200bnull\\u001b[0m</s></s>\\u001b[0mnull中文\\u0000é😀hello\\u0000éa\\n\\tb😀\\u0000☃</s>\\u0000 \\u001b[0m{x}😀{\\"a\\": 1}😀{\\"a\\": 1}{x}\\u001b[0m{\\"a\\": 1}a bé\\u001b[0m{x}</s>é</s>\\r\\n\\"{x}a b中文 \\u0000\\u001b[0m\u200b\\r\\na b\\r\\n中文\\u001b[0m</s>\\\\😀☃😀\\u0000é \\u001b[0mé\\"a\\n\\tb\\r\\n☃</s>é\\"a\\n\\tb\\u001b[0m😀 hellohello{\\"a\\": 1}{\\"a\\": 1}{x}\\u0000{\\"a\\": 1}nullnull中文hello\\\\ 😀☃\\u001b[0m{x}中文 \\\\a ba\\n\\tb中文 a\\n\\tb\\\\a b\\u001b[0m中文{\\"a\\": 1}\\r\\n😀a b\u200b\\\\</s>\\u0000hello\\r\\n\\u001b[0m é☃{x}\\\\\\\\a\\n\\tba b\u200b\\u001b[0m中文\\u0000😀☃a\\n\\tb中文 中文\\u0000\\u0000\\u0000中文☃😀\\u0000\\u001b[0m\\\\\\u0000\u200b😀\\u001b[0m中文\\u001b[0mnull\\\\ a b\\\\{x}\\u0000\\u001b[0m\\\\\\r\\n{\\"a\\": 1}{x}\\"\\"{x}\u200ba\\n\\tb\\\\\\"😀nulla b\\u0000\\\\中文\\u001b[0m\\"\\u001b[0m\\u001b[0m \\r\\n😀a b\\r\\n</s></s>é \\r\\n"]', 'size': '[3, 4611686020574871552, false]'}], 'failure': None, 'replies': {'r.0.0.0.0.0': 18, 'r.0.0.0.1': 6, 'r.1.0': 2, 'r.1.1': 2}, 'heap': []}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
