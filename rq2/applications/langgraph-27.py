# A test case of α-Smith on langgraph 1.2.18: passed.

import json
import os
import sqlite3
import tempfile
from typing import TypedDict

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, HumanInTheLoopMiddleware, ToolErrorMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langchain_core.messages.tool import tool_call_chunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.serde.encrypted import EncryptedSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command


REPLIES = {'r.0.0.0.0.0': [{'answer': [{'call': 'c1'}, {'call': 'c2'}, {'call': 'c3'}, {'call': 'c0'}, {'call': 'c4'}, {'call': 'c5'}, {'field': 'flag2'}], 'turns': [[{'args': {}, 'id': 'c0', 'name': 't1'}, {'args': {}, 'id': 'c1', 'name': 't1'}, {'args': {}, 'id': 'c2', 'name': 't0'}], [{'args': {}, 'id': 'c3', 'name': 't1'}, {'args': {}, 'id': 'c4', 'name': 't1'}, {'args': {}, 'id': 'c5', 'name': 't1'}]]}]}  # What the environment answers each node, in order, cycling.


seen: dict = {}  # The replies each node consumed.


class Failure(Exception):
    """A failure that the workflow raises by design, named after the node that raises it."""


def reply(uid):
    """A node's next reply: its k-th interaction with the environment gets its k-th reply."""
    seen[uid] = seen.get(uid, 0) + 1
    return REPLIES[uid][(seen[uid] - 1) % len(REPLIES[uid])]


class ToolFailure(Exception):
    """A tool that fails on its arguments; the agent loop answers it to the model as an error result."""


class Masked:
    """The application's cipher for EncryptedSerializer: bytes masked with a fixed key."""

    def encrypt(self, plaintext):
        return "masked", bytes(byte ^ 0x5A for byte in plaintext)

    def decrypt(self, ciphername, ciphertext):
        return bytes(byte ^ 0x5A for byte in ciphertext)


TYPED = {"int": int, "bool": "true".__eq__, "str": str}  # A tool's result as its message carries it, typed again.


class Scripted(BaseChatModel):
    """A chat model that replies as scripted: its tool calls turn by turn, then an answer that cites the calls'
    results and fields of the prompt."""

    turns: list
    answer: list
    returns: dict  # The type of each tool's result.

    @property
    def _llm_type(self):
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def reply(self, messages):
        """The next turn's calls, or the answer's text."""
        asked = sum(1 for message in messages if isinstance(message, AIMessage) and message.tool_calls)
        if asked < len(self.turns):
            return self.turns[asked]
        prompt = json.loads(next(message.content for message in messages if isinstance(message, HumanMessage)))
        results = {message.tool_call_id: None if message.status == "error" else
                   TYPED[self.returns[message.name]](message.content)
                   for message in messages if isinstance(message, ToolMessage)}
        cited = [results[ref["call"]] if "call" in ref else prompt[ref["field"]] for ref in self.answer]
        return json.dumps(cited, ensure_ascii=False, sort_keys=True)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        reply = self.reply(messages)
        message = (AIMessage(content=reply) if isinstance(reply, str) else
                   AIMessage(content="", tool_calls=[{"type": "tool_call", **call} for call in reply]))
        return ChatResult(generations=[ChatGeneration(message=message)])


class Streaming(Scripted):
    """The scripted model as a streaming provider: the answer streams per character, and each call as its name and
    identity, then its JSON arguments per character."""

    streaming: bool = True  # LangChain streams invocations of a model that sets it.

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        reply = self.reply(messages)
        if isinstance(reply, str):
            for piece in list(reply) or [""]:
                yield ChatGenerationChunk(message=AIMessageChunk(content=piece))
            return
        for index, call in enumerate(reply):
            head = tool_call_chunk(name=call["name"], args="", id=call["id"], index=index)
            yield ChatGenerationChunk(message=AIMessageChunk(content="", tool_call_chunks=[head]))
            for piece in json.dumps(call["args"], ensure_ascii=False):
                part = tool_call_chunk(name=None, args=piece, id=None, index=index)
                yield ChatGenerationChunk(message=AIMessageChunk(content="", tool_call_chunks=[part]))


def interceptor(mode, returns):
    """A tool-call interceptor as the wrappers that a ToolNode and agent middleware take, synchronous and
    asynchronous (the agent runs one or the other as it is invoked): it passes a call on, adds one to every
    integer argument first, or answers the call itself with the zero of the tool's type."""
    def answered(request):
        content = {"int": "0", "bool": "false", "str": ""}[returns[request.tool_call["name"]]]
        return ToolMessage(content=content, name=request.tool_call["name"], tool_call_id=request.tool_call["id"])

    def rewritten(request):
        if mode != "shift_int":
            return request
        args = {key: value + 1 if type(value) is int else value for key, value in request.tool_call["args"].items()}
        return request.override(tool_call={**request.tool_call, "args": args})

    def intercepted(request, execute):
        return answered(request) if mode == "zero" else execute(rewritten(request))

    async def aintercepted(request, execute):
        return answered(request) if mode == "zero" else await execute(rewritten(request))
    return intercepted, aintercepted


def surfaced(exc, request):
    """A failing tool's error result for the model; any other exception propagates."""
    return "error" if isinstance(exc, ToolFailure) else None


async def asurfaced(exc, request):
    return surfaced(exc, request)


def created_agent(model, tools, wrapper=None, approval=None):
    """LangChain's agent factory, with the interceptor and the handling of tool errors as middleware. With
    `approval = (mode, uid)`, HumanInTheLoopMiddleware first asks to approve every tool call, describing it by the
    model node's identity."""
    class Intercept(AgentMiddleware):
        def wrap_tool_call(self, request, handler):
            return wrapper[0](request, handler)

        async def awrap_tool_call(self, request, handler):
            return await wrapper[1](request, handler)
    errors = ToolErrorMiddleware(on_error=surfaced, aon_error=asurfaced)
    middleware = [Intercept(), errors] if wrapper else [errors]
    if approval:
        mode, uid = approval
        middleware.insert(0, HumanInTheLoopMiddleware(
            {tool.name: {"allowed_decisions": ["approve"], "description": uid} for tool in tools}, interrupt_mode=mode))
    return create_agent(model, tools, middleware=middleware)


def approved(value):
    """The model node that a pause asks to approve tool calls for, and the answer approving them; None for any
    other pause."""
    if value.get("type") == "tool_approval":  # One call.
        return value.get("description"), {"type": "approve"}
    if isinstance(calls := value.get("action_requests"), list) and calls:  # The calls of one model turn.
        return calls[0].get("description"), {"decisions": [{"type": "approve"} for _ in calls]}
    return None


def paused(value, interrupts):
    """A state with the pauses pending after it."""
    if not interrupts or not (value is None or isinstance(value, dict)):
        return value
    return {**(value or {}), "__interrupt__": list(interrupts)}


PATH = os.path.join(tempfile.mkdtemp(), "checkpoints.sqlite")
connections = []


def r_0_0_0_0_0_t0() -> bool:
    """Generated deterministic tool."""
    return not False


def r_0_0_0_0_0_t1() -> int:
    """Generated deterministic tool."""
    return len('</s>')


State = TypedDict("State", {"flag": bool, "flag2": bool, "text": str, "text2": str, "x": int, "x2": int, "flag3": str, "_agentsmith_repeat_r": int, "_agentsmith_repeat_r_0": int, "_agentsmith_repeat_r_0_0": int, "_agentsmith_repeat_r_0_0_0": int, "_agentsmith_repeat_r_0_0_0_0": int})
Output_r = TypedDict("Output_r", {"flag": bool, "flag2": bool, "text": str, "text2": str, "x": int, "x2": int, "flag3": str})


def r_0_0_0_0_0_node(state: dict, runtime: Runtime):
    script = REPLIES["r.0.0.0.0.0"][seen.get("r.0.0.0.0.0", 0) % len(REPLIES["r.0.0.0.0.0"])]
    model = Streaming(turns=script["turns"], answer=script["answer"], returns={'t0': 'bool', 't1': 'int'})
    agent = created_agent(model, [StructuredTool.from_function(r_0_0_0_0_0_t0, name="t0"), StructuredTool.from_function(r_0_0_0_0_0_t1, name="t1")], interceptor("zero", {'t0': 'bool', 't1': 'int'}), ("per_call", "r.0.0.0.0.0"))
    prompt = HumanMessage(json.dumps({"flag2": state["flag2"], "text2": state["text2"]}, ensure_ascii=False, sort_keys=True))
    result = agent.invoke({"messages": [prompt]})
    seen["r.0.0.0.0.0"] = seen.get("r.0.0.0.0.0", 0) + 1
    answer = result["messages"][-1].content  # Text, or the text blocks of a streamed answer.
    return {"flag3": answer if isinstance(answer, str) else "".join(block["text"] for block in answer)}


def r_0_0_0_0_start(state: dict):
    return {"_agentsmith_repeat_r_0_0_0_0": 0}


def r_0_0_0_0_done(state: dict):
    return {}


def r_0_0_0_0_tick(state: dict):
    written = {"_agentsmith_repeat_r_0_0_0_0": state["_agentsmith_repeat_r_0_0_0_0"] + 1}
    state = {**state, **written}
    return Command(update=written, goto="r_0_0_0_0_0_node" if state["_agentsmith_repeat_r_0_0_0_0"] < 1 else "r_0_0_0_0_done")


def r_0_0_0_start(state: dict):
    return {"_agentsmith_repeat_r_0_0_0": 0}


def r_0_0_0_done(state: dict):
    return {}


def r_0_0_0_tick(state: dict):
    written = {"_agentsmith_repeat_r_0_0_0": state["_agentsmith_repeat_r_0_0_0"] + 1}
    state = {**state, **written}
    return Command(update=written, goto="r_0_0_0_0_start" if state["_agentsmith_repeat_r_0_0_0"] < 3 else "r_0_0_0_done")


def r_0_0_start(state: dict):
    return {"_agentsmith_repeat_r_0_0": 0}


def r_0_0_done(state: dict):
    return {}


def r_0_0_tick(state: dict):
    written = {"_agentsmith_repeat_r_0_0": state["_agentsmith_repeat_r_0_0"] + 1}
    state = {**state, **written}
    return Command(update=written, goto="r_0_0_0_start" if state["_agentsmith_repeat_r_0_0"] < 2 else "r_0_0_done")


def r_0_start(state: dict):
    return {"_agentsmith_repeat_r_0": 0}


def r_0_done(state: dict):
    return {}


def r_0_tick(state: dict):
    written = {"_agentsmith_repeat_r_0": state["_agentsmith_repeat_r_0"] + 1}
    state = {**state, **written}
    return Command(update=written, goto="r_0_0_start" if state["_agentsmith_repeat_r_0"] < 1 else "r_0_done")


def r_start(state: dict):
    return {"_agentsmith_repeat_r": 0}


def r_done(state: dict):
    return {}


def r_tick(state: dict):
    written = {"_agentsmith_repeat_r": state["_agentsmith_repeat_r"] + 1}
    state = {**state, **written}
    return Command(update=written, goto="r_0_start" if state["_agentsmith_repeat_r"] < 3 else "r_done")


def compile_r(checkpointer=None):
    builder = StateGraph(State, output_schema=Output_r)
    builder.add_node("r_0_0_0_0_0_node", r_0_0_0_0_0_node)
    builder.add_node("r_0_0_0_0_start", r_0_0_0_0_start)
    builder.add_node("r_0_0_0_0_done", r_0_0_0_0_done, defer=True)
    builder.add_edge("r_0_0_0_0_start", "r_0_0_0_0_0_node")
    builder.add_edge("r_0_0_0_0_0_node", "r_0_0_0_0_tick")
    builder.add_node("r_0_0_0_0_tick", r_0_0_0_0_tick, destinations=('r_0_0_0_0_0_node', 'r_0_0_0_0_done'))
    builder.add_node("r_0_0_0_start", r_0_0_0_start)
    builder.add_node("r_0_0_0_done", r_0_0_0_done, defer=True)
    builder.add_edge("r_0_0_0_start", "r_0_0_0_0_start")
    builder.add_edge("r_0_0_0_0_done", "r_0_0_0_tick")
    builder.add_node("r_0_0_0_tick", r_0_0_0_tick, destinations=('r_0_0_0_0_start', 'r_0_0_0_done'))
    builder.add_node("r_0_0_start", r_0_0_start)
    builder.add_node("r_0_0_done", r_0_0_done, defer=True)
    builder.add_edge("r_0_0_start", "r_0_0_0_start")
    builder.add_edge("r_0_0_0_done", "r_0_0_tick")
    builder.add_node("r_0_0_tick", r_0_0_tick, destinations=('r_0_0_0_start', 'r_0_0_done'))
    builder.add_node("r_0_start", r_0_start)
    builder.add_node("r_0_done", r_0_done, defer=True)
    builder.add_edge("r_0_start", "r_0_0_start")
    builder.add_edge("r_0_0_done", "r_0_tick")
    builder.add_node("r_0_tick", r_0_tick, destinations=('r_0_0_start', 'r_0_done'))
    builder.add_node("r_start", r_start)
    builder.add_node("r_done", r_done, defer=True)
    builder.add_edge("r_start", "r_0_start")
    builder.add_edge("r_0_done", "r_tick")
    builder.add_node("r_tick", r_tick, destinations=('r_0_start', 'r_done'))
    builder.add_edge(START, "r_start")
    builder.add_edge("r_done", END)
    graph = builder.compile(checkpointer=checkpointer)
    return graph


def build():
    """The application, as it is built at the start and again after a restart."""
    while connections:
        connections.pop().close()
    connections.append(sqlite3.connect(PATH, check_same_thread=False))
    saver = SqliteSaver(connections[-1], serde=EncryptedSerializer(Masked()))
    application = compile_r(checkpointer=saver)
    return application


def config(index, checkpoint=None):
    thread = {"thread_id": str(index), **({"checkpoint_id": checkpoint} if checkpoint else {})}
    return {"recursion_limit": 800, "max_concurrency": 4, "configurable": thread}


def snapshot(index):
    """The call's state as the checkpointer holds it, read the way the application is run."""
    return application.get_state(config(index))


def run(payload, index):
    """One invocation: a state, with the pauses it stopped at."""
    checkpoint = None
    events = application.stream_events(payload, config(index, checkpoint), durability="exit", interrupt_after="*", output_keys=application.output_channels, version="v3")
    return paused(events.output, events.interrupts)


def attempt(payload, index):
    """Run, and resume the call after a failure that the input resumes."""
    global application, resumed
    while True:
        try:
            return run(payload, index)
        except Failure as failure:
            if resumed == RESUMES or str(failure) not in RESUMABLE:
                raise
        resumed, payload = resumed + 1, None
        application = build()


CALLS = [{'flag': True, 'flag2': True, 'text': '\x00', 'text2': '\u200b{x}a\n\tbhello\u200b\r\n\x1b[0m\x00nulla\n\tb ☃</s>\u200ba\n\tb😀\x00\x00hello\u200b{x}a\n\tba b{"a": 1}a\n\tb\u200b\\a\n\tbé</s>nullnull☃null \u200ba b\x00 a\n\tbhello中文null {x}" a b\x00a bhello{x}\x00☃{"a": 1}\x00a\n\tba\n\tb☃\r\n\r\n\x1b[0ma\n\tb\r\n中文\x00\r\na\n\tb☃null中文\\énull☃\u200bénullhello\u200b\r\nhello</s></s>é中文{"a": 1}éa\n\tb☃\u200b  a\n\tb\r\na\n\tb{"a": 1}\r\n"nullnull\\a\n\tb</s>nulléhello😀"😀é</s>hello</s>é☃\x1b[0m😀"é\x1b[0ma\n\tb\x1b[0ma\n\tbnull\r\n\x1b[0mnullhelloa bé\\a b\x1b[0m\x00é\u200b☃é 中文\x1b[0m{"a": 1}a b\x00{x}中文a bhellonulla\n\tbé{x}"\u200bnulla b\x1b[0ma b"é {x}</s>{"a": 1}😀 "☃☃é\\</s>\u200b{"a": 1}\x00hello☃{"a": 1}中文😀中文😀😀hello a\n\tb{"a": 1}helloa b\u200b a\n\tb☃"😀hello"\r\n\x00☃a b😀é中文☃{"a": 1}\x00{"a": 1}é" a b😀 "\u200b中文\x00\\"\u200bé"\x1b[0m\u200b" ☃  ☃ </s></s></s>\u200b\u200b☃helloa\n\tba bnull"😀☃😀\u200bnull</s>\\a\n\tb\x00{x}\u200b\x00null"😀"中文a\n\tb{x}null{x}☃{"a": 1}\r\nhello中文\x00{x}😀\r\nhello \u200b\u200b😀\x00a b中文hello</s></s>\\hello"\r\n</s>é😀a\n\tb', 'x': 1, 'x2': 0}, {'flag': True, 'flag2': False, 'text': '\x1b[0m a b\r\nnulla\n\tbhellonullhello☃\r\n</s>☃null\x00\r\nhello\x1b[0m\x1b[0m\r\na ba\n\tba b</s>{x}{x}a\n\tb\x1b[0mhellohellohello☃é\r\n\r\n\x00\x1b[0mé\x1b[0m{x}\r\nnull\r\nnull中文énull\r\n{"a": 1}"{"a": 1}\\\r\n</s>"</s>中文☃ helloa bnull\x00☃\r\nnull </s>a ba\n\tbé\u200b☃é中文helloa b\x00☃" \r\na\n\tb\x00\x00 ☃\\null\u200b\u200b éhello\u200b{x}a ba\n\tbé中文\r\n中文\x1b[0m\r\na b中文a\n\tb😀 nullhello☃é </s>\r\n\x00null</s>hello中文\\\u200b中文\\"\u200béé☃{"a": 1}中文\u200ba\n\tb\\☃中文\x00😀null\\é\r\n{"a": 1}éé\u200b hello\x1b[0ma\n\tb\u200b\x1b[0m\x1b[0m\x00 \\\x00a\n\tb中文{x}\r\n\r\n{x}\u200ba ba ba\n\tba\n\tb\r\n\x00{x}helloa b😀null😀{x}\x00"中文\x1b[0m\r\n</s>é中文\x00中文\x00helloé\r\n\r\n😀a\n\tb😀中文é☃helloé\x1b[0m☃é é\u200b hello\x1b[0ma\n\tb😀{x}"☃{x}中文null\x00hello\u200b\u200b ☃\x00é\r\n{x} {x}a b</s>\u200b中文</s>a b\x00\r\n\u200bhellonulla\n\tb"\\\\a\n\tba\n\tb中文 {x} {x}</s>a\n\tb\x1b[0ma\n\tb{"a": 1}😀😀\r\n\x00a\n\tb  null中文\u200b \x00\x00\r\n{x} "nullé', 'text2': '', 'x': -55, 'x2': -90}, {'flag': True, 'flag2': True, 'text': '☃', 'text2': '中文', 'x': -99, 'x2': -3}]
RESUMES = 0  # How often a failed call is resumed.
RESUMABLE = []  # The failures that a call is resumed from.

observed = {"outputs": [], "failure": None}
try:
    application = build()
    for index, call in enumerate(CALLS):
        resumed = 0
        try:
            result = attempt(call, index)
            while True:
                interrupts = snapshot(index).interrupts
                if interrupts:
                    answers = {}
                    for item in interrupts:
                        if not answers:
                            asking = approved(item.value)
                            answers[item.id] = asking[1] if asking else reply(item.value["request"])
                    resume = Command(resume=answers)
                elif snapshot(index).next:
                    resume = None  # Go on past a breakpoint.
                else:
                    break
                application = build()
                result = attempt(resume, index)
        except Failure as failure:  # The workflow fails by design; no later call is made.
            observed["failure"] = [index, [str(failure)]]
            break
        observed["outputs"].append(result)
finally:
    while connections:
        connections.pop().close()
observed["replies"] = dict(sorted(seen.items()))
observed["heap"] = []
EXPECTED = {'outputs': [{'flag': True, 'flag2': True, 'text': '\x00', 'text2': '\u200b{x}a\n\tbhello\u200b\r\n\x1b[0m\x00nulla\n\tb ☃</s>\u200ba\n\tb😀\x00\x00hello\u200b{x}a\n\tba b{"a": 1}a\n\tb\u200b\\a\n\tbé</s>nullnull☃null \u200ba b\x00 a\n\tbhello中文null {x}" a b\x00a bhello{x}\x00☃{"a": 1}\x00a\n\tba\n\tb☃\r\n\r\n\x1b[0ma\n\tb\r\n中文\x00\r\na\n\tb☃null中文\\énull☃\u200bénullhello\u200b\r\nhello</s></s>é中文{"a": 1}éa\n\tb☃\u200b  a\n\tb\r\na\n\tb{"a": 1}\r\n"nullnull\\a\n\tb</s>nulléhello😀"😀é</s>hello</s>é☃\x1b[0m😀"é\x1b[0ma\n\tb\x1b[0ma\n\tbnull\r\n\x1b[0mnullhelloa bé\\a b\x1b[0m\x00é\u200b☃é 中文\x1b[0m{"a": 1}a b\x00{x}中文a bhellonulla\n\tbé{x}"\u200bnulla b\x1b[0ma b"é {x}</s>{"a": 1}😀 "☃☃é\\</s>\u200b{"a": 1}\x00hello☃{"a": 1}中文😀中文😀😀hello a\n\tb{"a": 1}helloa b\u200b a\n\tb☃"😀hello"\r\n\x00☃a b😀é中文☃{"a": 1}\x00{"a": 1}é" a b😀 "\u200b中文\x00\\"\u200bé"\x1b[0m\u200b" ☃  ☃ </s></s></s>\u200b\u200b☃helloa\n\tba bnull"😀☃😀\u200bnull</s>\\a\n\tb\x00{x}\u200b\x00null"😀"中文a\n\tb{x}null{x}☃{"a": 1}\r\nhello中文\x00{x}😀\r\nhello \u200b\u200b😀\x00a b中文hello</s></s>\\hello"\r\n</s>é😀a\n\tb', 'x': 1, 'x2': 0, 'flag3': '[0, false, 0, 0, 0, 0, true]'}, {'flag': True, 'flag2': False, 'text': '\x1b[0m a b\r\nnulla\n\tbhellonullhello☃\r\n</s>☃null\x00\r\nhello\x1b[0m\x1b[0m\r\na ba\n\tba b</s>{x}{x}a\n\tb\x1b[0mhellohellohello☃é\r\n\r\n\x00\x1b[0mé\x1b[0m{x}\r\nnull\r\nnull中文énull\r\n{"a": 1}"{"a": 1}\\\r\n</s>"</s>中文☃ helloa bnull\x00☃\r\nnull </s>a ba\n\tbé\u200b☃é中文helloa b\x00☃" \r\na\n\tb\x00\x00 ☃\\null\u200b\u200b éhello\u200b{x}a ba\n\tbé中文\r\n中文\x1b[0m\r\na b中文a\n\tb😀 nullhello☃é </s>\r\n\x00null</s>hello中文\\\u200b中文\\"\u200béé☃{"a": 1}中文\u200ba\n\tb\\☃中文\x00😀null\\é\r\n{"a": 1}éé\u200b hello\x1b[0ma\n\tb\u200b\x1b[0m\x1b[0m\x00 \\\x00a\n\tb中文{x}\r\n\r\n{x}\u200ba ba ba\n\tba\n\tb\r\n\x00{x}helloa b😀null😀{x}\x00"中文\x1b[0m\r\n</s>é中文\x00中文\x00helloé\r\n\r\n😀a\n\tb😀中文é☃helloé\x1b[0m☃é é\u200b hello\x1b[0ma\n\tb😀{x}"☃{x}中文null\x00hello\u200b\u200b ☃\x00é\r\n{x} {x}a b</s>\u200b中文</s>a b\x00\r\n\u200bhellonulla\n\tb"\\\\a\n\tba\n\tb中文 {x} {x}</s>a\n\tb\x1b[0ma\n\tb{"a": 1}😀😀\r\n\x00a\n\tb  null中文\u200b \x00\x00\r\n{x} "nullé', 'text2': '', 'x': -55, 'x2': -90, 'flag3': '[0, false, 0, 0, 0, 0, false]'}, {'flag': True, 'flag2': True, 'text': '☃', 'text2': '中文', 'x': -99, 'x2': -3, 'flag3': '[0, false, 0, 0, 0, 0, true]'}], 'failure': None, 'replies': {'r.0.0.0.0.0': 54}, 'heap': []}
print("observed:", json.dumps(observed, default=repr))
print("expected:", json.dumps(EXPECTED))
assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "the run differs from the expected one"
