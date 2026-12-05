"""Model nodes: the agent that a node defines, and the scripted replies of its model.

An agent registers tools and names an interceptor of tool calls, the state fields that form its prompt and the
field that receives its answer. A script is the model's replies in one run of the node: turns of tool calls, then
an answer that cites the calls' results and prompt fields. Since the answer cites every result, a result that a
framework loses or alters shows in the node's output. Both are plain JSON data, checked here, with no framework.

In order: the agent, the script, and the answer that a run must give.
"""

import json

from .contracts import Contract, Invalid, Type, plain_name, require, writable
from .tools import (INTERCEPTORS, ToolFailure, check_registrations, definition_type, intercepted, registrations,
                    shift_int)


# A model run makes at most this many tool-call turns: two agent-loop steps per turn stay below
# every framework's default step limit (LangGraph's recursion limit of 25 is the lowest).
MAX_TURNS = 8


# --- The agent: what a model node defines -----------------------------------------------------------------------------

def infer_agent(agent, available):
    """A model node's program: registered tools, an interceptor, prompt fields and the answer field."""
    require(isinstance(agent, dict) and set(agent) == {"tools", "interceptor", "prompt", "dst"}, "invalid agent")
    check_registrations(agent["tools"])
    require(agent["interceptor"] in INTERCEPTORS, "unknown tool-call interceptor")
    prompt = agent["prompt"]
    require(isinstance(prompt, list) and all(isinstance(field, str) for field in prompt)
            and len(set(prompt)) == len(prompt) and set(prompt) <= available.keys(),
            "prompt fields must be distinct state fields")
    require(plain_name(agent["dst"]), "invalid answer field")
    return Contract({field: available[field] for field in prompt}, {agent["dst"]: Type.STR}, frozenset())


def valid_agent(agent, available):
    try:
        infer_agent(agent, available)
        return True
    except Invalid:
        return False


def generate_agent(rng, available, targets=()):
    fields = [field for field in sorted(available) if rng.getrandbits(1)][:2]
    destinations = writable(Type.STR, available, targets)
    require(bool(destinations), "no answer field for a model")
    agent = {"tools": registrations(rng, available), "interceptor": rng.choice(INTERCEPTORS),
             "prompt": fields, "dst": rng.choice(destinations)}
    infer_agent(agent, available)
    return agent


# --- The script: the model's replies in one run of the node -----------------------------------------------------------

def check_script(script, agent):
    """A model's replies for one run: turns of tool calls, then an answer citing results or prompt fields."""
    require(isinstance(script, dict) and set(script) == {"turns", "answer"}, "invalid model script")
    definitions, turns, ids = check_registrations(agent["tools"]), script["turns"], []
    require(isinstance(turns, list) and len(turns) <= MAX_TURNS, "too many tool-call turns")
    for turn in turns:
        require(isinstance(turn, list) and bool(turn), "a turn makes at least one call")
        for call in turn:
            require(isinstance(call, dict) and set(call) == {"id", "name", "args"}, "invalid scripted call")
            require(plain_name(call["id"]) and call["id"] not in ids, "duplicate or invalid call id")
            require(isinstance(call["name"], str) and call["name"] in definitions,
                    "a scripted call names an unregistered tool")
            params, _ = definition_type(definitions[call["name"]])
            args = call["args"]
            require(isinstance(args, dict) and args.keys() <= params.keys()
                    and params.keys() <= args.keys() | definitions[call["name"]]["defaults"].keys(),
                    "scripted arguments must bind every parameter without a default")
            require(all(params[key].accepts(value) for key, value in args.items()), "ill-typed scripted argument")
            ids.append(call["id"])
    answer = script["answer"]
    require(isinstance(answer, list) and all(
        isinstance(ref, dict) and (ref.keys() == {"call"} and ref["call"] in ids
                                   or ref.keys() == {"field"} and ref["field"] in agent["prompt"])
        for ref in answer), "an answer cites earlier calls or prompt fields")


def valid_script(script, agent):
    try:
        check_script(script, agent)
        return True
    except Invalid:
        return False


def generate_script(rng, agent):
    """Up to two turns of one to three calls (generation budgets), and an answer citing every call,
    so that each result the framework delivers is observed, plus up to two prompt fields, in any order."""
    definitions, turns, ids = {tool["name"]: tool["definition"] for tool in agent["tools"]}, [], []
    for _ in range(rng.randint(0, 2)):
        turn = []
        for _ in range(rng.randint(1, 3)):
            name = rng.choice(sorted(definitions))
            params, _ = definition_type(definitions[name])
            args = {key: dtype.sample(rng) for key, dtype in params.items()
                    if key not in definitions[name]["defaults"] or rng.getrandbits(1)}
            ids.append(f"c{len(ids)}")
            turn.append({"id": ids[-1], "name": name, "args": args})
        turns.append(turn)
    refs = [{"call": i} for i in ids]
    refs += [{"field": rng.choice(agent["prompt"])} for _ in range(rng.randint(0, 2) if agent["prompt"] else 0)]
    answer = [refs.pop(rng.randint(0, len(refs) - 1)) for _ in range(len(refs))]
    script = {"turns": turns, "answer": answer}
    check_script(script, agent)
    return script


# --- The answer that a run must give ----------------------------------------------------------------------------------

def render(values) -> str:
    """The canonical text of prompts and scripted answers."""
    return json.dumps(values, ensure_ascii=False, sort_keys=True)


ERROR = None  # What a model receives, and cites, for a call whose tool failed.


def result(definition, args, mode):
    """A scripted call's result under the interceptor, or ERROR if the tool fails."""
    try:
        return intercepted(definition, args, mode)
    except ToolFailure:
        return ERROR


def answer(agent, script, prompt):
    """What a model run must answer: the cited tool results and prompt fields, rendered."""
    definitions = {tool["name"]: tool["definition"] for tool in agent["tools"]}
    if agent["interceptor"] == "shift_int":  # A rewritten argument is a value the program computed.
        for turn in script["turns"]:
            for call in turn:
                params = definition_type(definitions[call["name"]])[0]
                for key, value in shift_int(call["args"]).items():
                    params[key].check(value, f"tool argument {key} of {call['id']}")
    results = {call["id"]: result(definitions[call["name"]], call["args"], agent["interceptor"])
               for turn in script["turns"] for call in turn}
    for turn in script["turns"]:
        for call in turn:
            if results[call["id"]] is not ERROR:
                definition_type(definitions[call["name"]])[1].check(results[call["id"]], f"tool result for {call['id']}")
    return render([results[ref["call"]] if "call" in ref else prompt[ref["field"]] for ref in script["answer"]])
