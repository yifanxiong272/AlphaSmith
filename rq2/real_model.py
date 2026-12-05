"""The test cases of rq2 with a real language model in place of their scripted models.

    python real_model.py OUT TEST... --base-url URL --model NAME [--api-key-env VAR] [--body JSON]
                         [--temperature 0] [--max-tokens 4096] [--replays 3] [--timeout 60] [--fresh] [--avoid DEFECT...]
    python real_model.py OUT TEST... --scripted

Run it in the tool's environment, with the framework installed as for a replay of the test case. Any server with
OpenAI's chat completions API serves: --base-url and --model name it, and --api-key-env names the environment variable
that holds its API key, which is sent as a bearer token and written nowhere. --body adds fields to every request, such
as {"thinking": {"type": "disabled"}} for a model whose thinking would otherwise override the temperature.

A model node's scripts are each one run of its agent loop. Each script that the reference uses is replaced, in the
order of first use, by what the model does in that run: the model receives the run's prompt fields, a plan that
describes the script, and the tools of the node, its calls are executed on those tools, and its calls and answer form
the new script. After each replacement the reference runs again, since an answer can reach a later prompt. The test
case is replayed as it is (the control) and with the model's scripts (the trial), each --replays times with the
oracles of a campaign, and the trial matches if one of its replays fails with a signature of the control.

OUT/<test>/ receives control-<i>.json and trial-<i>.json, the replays, trial.json, the test case with the model's
scripts, and transcript.jsonl, every request and its response. OUT/results.tsv gives each test case's result:
matched, not matched, no outcome (every trial replay undecided), deviated (the model's replies form no script for its
run: a call to no tool or with arguments that the tool does not take, an answer that is no JSON list of cited values,
or a reply cut off), no model run (the reference runs no model node), or unassessable (no control replay fails).
--scripted replies exactly as each script plans, which checks the setup without a model: every test case then matches.
--fresh gives every replay a worker of its own, which a race on a step done once per process needs.
"""

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path
from urllib.request import Request, urlopen

from agentsmith.analysis import analyze
from agentsmith.artifacts import load, signature, write_json
from agentsmith.backends.catalog import select
from agentsmith.backends.reference import ATOMS, RULES, ReferenceBackend, kept
from agentsmith.execution import observe
from agentsmith.models import ERROR, check_script, render, result
from agentsmith.runner import Runner
from agentsmith.specs.core import REGISTRY
from agentsmith.tools import definition_type

FAILING = {"crash", "hang", "finding"}
UNDECIDED = {"inconclusive", "invalid"}
JSON_TYPES = {"int": "integer", "bool": "boolean", "str": "string"}


class Deviation(Exception):
    """The model's replies form no valid script for its run."""


def first_uses(case, registry, timeout):
    """Each (model node, script index) that the reference uses, in the order of first use, with that run's prompt
    fields, and the number of model runs that the reference makes."""
    uses, runs = {}, [0]

    def recording(vm, node, state):
        scripts = vm.replies.replies[node.uid]
        uses.setdefault((node.uid, vm.replies.seen[node.uid] % len(scripts)),
                        {field: state[field] for field in node.params["agent"]["prompt"]})
        runs[0] += 1
        return ATOMS["model"](vm, node, state)

    observe(ReferenceBackend(rules={**RULES, "model": kept(recording)}), case, analyze(case, registry), timeout)
    return uses, runs[0]


def prompt(values, script):
    """The run's input, the script as a plan over named values, and how to carry it out."""
    constants, steps = {}, []
    for index, turn in enumerate(script["turns"], 1):
        calls = []
        for call in turn:
            bound = []
            for key, value in sorted(call["args"].items()):
                bound.append(f"{key}=v{len(constants)}")
                constants[f"v{len(constants)}"] = value
            calls.append(f"{call['id']} = {call['name']}({', '.join(bound)})")
        steps.append(f"step {index}: " + "; ".join(calls))
    reply = "[" + ", ".join(ref.get("call") or ref["field"] for ref in script["answer"]) + "]"
    if steps:
        how = (f"The plan has {len(steps)} step{'s' if len(steps) > 1 else ''} of tool calls. Execute them one step "
               "at a time: in your first turn make only the calls of step 1, all together, and make the calls of each "
               "later step only after the results of the step before it have come back. Pass exactly the listed "
               "parameters, each with the value of its name in Values, and no other parameters. Make every listed "
               "call exactly once, even two that are alike. "
               f"Once the results of step {len(steps)} are back, call no more tools and reply.")
    else:
        how = "The plan has no tool calls: do not call any tool, and reply right away."
    count = len(script["answer"])
    size = "[]" if not count else f"a list of exactly {count} value{'s' if count > 1 else ''} in the order of the reply list"
    return (f"Input: {render(values)}\n"
            + (f"Values: {json.dumps(constants, ensure_ascii=False, sort_keys=True)}\n" if constants else "")
            + "Plan:\n" + "\n".join([*steps, f"reply: {reply}"])
            + f"\n{how} Your reply is only the reply list as JSON, with each name replaced by its value alone and nothing "
            f"else: {size}, with no names and no other text. Each value is exactly as given and of the same JSON type: a "
            "call by the result its tool returned (null if it failed), an input field by its value in Input. A text "
            "stays a quoted text, even an empty one or one that looks like a number, and true, false and null stay "
            "unquoted.")


def schemas(agent):
    """The node's tools as the server receives them."""
    listed = []
    for tool in agent["tools"]:
        params, _ = definition_type(tool["definition"])
        listed.append({"type": "function", "function": {
            "name": tool["name"], "description": "Generated deterministic tool.",
            "parameters": {"type": "object", "properties": {key: {"type": JSON_TYPES[dtype.value]}
                                                            for key, dtype in params.items()},
                           "required": [key for key in params if key not in tool["definition"]["defaults"]]}}})
    return listed


def ask(args, messages, tools, transcript):
    body = {"model": args.model, "temperature": args.temperature, "messages": messages, "max_tokens": args.max_tokens,
            **json.loads(args.body), **({"tools": tools} if tools else {})}
    headers = {"Content-Type": "application/json"}
    if args.api_key_env:
        headers["Authorization"] = f"Bearer {os.environ[args.api_key_env]}"
    with urlopen(Request(f"{args.base_url}/chat/completions", json.dumps(body).encode(), headers), timeout=300) as response:
        reply = json.loads(response.read())
    with transcript.open("a") as sink:
        sink.write(json.dumps({"request": body, "response": reply}, ensure_ascii=False) + "\n")
    choice = reply["choices"][0]
    if choice.get("finish_reason") == "length":
        raise Deviation("the reply was cut off")
    return choice["message"]


def planned(script, step, ids, values, results):
    """What a model that carries out the plan exactly replies at this step (--scripted)."""
    if step < len(script["turns"]):
        return {"tool_calls": [{"function": {"name": call["name"], "arguments": json.dumps(call["args"])}}
                               for call in script["turns"][step]]}
    return {"content": json.dumps([results[ids[ref["call"]]] if "call" in ref else values[ref["field"]]
                                   for ref in script["answer"]])}


def same(left, right) -> bool:
    """Equal as JSON values of the same types: 1 is neither true nor 1.0."""
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def cite(item, plan, results, values, agent):
    """The citation of an answer item: the planned one if its value equals the item, else the only one that does."""
    candidates = [{"call": cid} for cid, value in results.items() if same(value, item)] + [
        {"field": field} for field in agent["prompt"] if same(values[field], item)]
    if plan in candidates:
        return plan
    if len(candidates) != 1:
        raise Deviation(f"the answer item {json.dumps(item, ensure_ascii=False):.60} cites {len(candidates)} values")
    return candidates[0]


def play(args, agent, script, values, transcript):
    """The script that the model's replies form for one run of the agent loop."""
    messages, tools = [{"role": "user", "content": prompt(values, script)}], schemas(agent)
    definitions = {tool["name"]: tool["definition"] for tool in agent["tools"]}
    turns, results, ids = [], {}, {}  # ids: the plan's calls to the new calls made in their place.
    for step in range(len(script["turns"]) + 4):
        reply = planned(script, step, ids, values, results) if args.scripted else ask(args, messages, tools, transcript)
        calls = reply.get("tool_calls") or []
        if not calls:
            content = (reply.get("content") or "").strip().removeprefix("```json").removesuffix("```").strip()
            try:
                items = json.loads(content)
            except ValueError:
                raise Deviation(f"the answer is no JSON: {content!r:.80}")
            if not isinstance(items, list):
                raise Deviation(f"the answer is no list: {content!r:.80}")
            plan = [{"call": ids.get(ref["call"])} if "call" in ref else ref for ref in script["answer"]]
            new = {"turns": turns, "answer": [cite(item, plan[i] if i < len(plan) else None, results, values, agent)
                                              for i, item in enumerate(items)]}
            try:
                check_script(new, agent)
            except Exception as exc:
                raise Deviation(f"the answer forms no script: {exc}")
            return new
        expected, turn = script["turns"][step] if step < len(script["turns"]) else [], []
        for position, call in enumerate(calls):
            name = call["function"]["name"]
            try:
                arguments = json.loads(call["function"]["arguments"] or "{}")
                assert isinstance(arguments, dict)
            except (ValueError, AssertionError):
                raise Deviation(f"a call to {name} has no argument object")
            if name not in definitions:
                raise Deviation(f"a call to {name}, which is no tool of the node")
            cid = f"c{len(results)}"
            try:
                results[cid] = result(definitions[name], arguments, agent["interceptor"])
            except Exception as exc:
                raise Deviation(f"{name} does not take the arguments {arguments}: {exc}")
            if position < len(expected) and expected[position]["name"] == name:
                ids[expected[position]["id"]] = cid
            turn.append({"id": cid, "name": name, "args": arguments})
        turns.append(turn)
        messages.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": item["id"], "type": "function",
             "function": {"name": item["name"], "arguments": json.dumps(item["args"], ensure_ascii=False)}}
            for item in turn],
            # A thinking model's reasoning goes back with its calls, as hosted thinking models require.
            **({"reasoning_content": reply["reasoning_content"]} if "reasoning_content" in reply else {})})
        messages += [{"role": "tool", "tool_call_id": item["id"], "content": json.dumps(
            {"error": "failed"} if results[item["id"]] is ERROR else results[item["id"]], ensure_ascii=False)}
            for item in turn]
    raise Deviation("no answer within the plan's steps and three more")


def replays(case, registry, backends, args, folder, name):
    """The test case replayed --replays times with the oracles of a campaign: per replay, its signature if it fails,
    else its verdict."""
    groups = [[case] for _ in range(args.replays)] if args.fresh else [[case] * args.replays]
    shown = []
    for group in groups:
        runner = Runner(registry, backends, ReferenceBackend(), args.timeout, isolated=True, stall_window=2)
        try:
            for item in group:
                run = runner.run(item)
                report = run.to_dict()
                for observation in (report["reference"], *report["natives"].values()):
                    if observation is not None:
                        observation.pop("events", None)
                write_json(folder / f"{name}-{len(shown)}.json", report)
                shown.append(signature(run) if run.decision.verdict in FAILING else run.decision.verdict)
        finally:
            runner.close()
    return shown


def check(args, path, out):
    case = load(path)
    project = next(iter(case.inputs.config)).split(".")[0]  # Options are named after their framework.
    backends, registry = select((project,), REGISTRY)
    if args.avoid is not None:
        for backend in backends:
            backend.avoid = frozenset(args.avoid) - {"none"}
    folder = out / path.stem
    folder.mkdir(parents=True)  # Never over earlier results.
    control = set(replays(case, registry, backends, args, folder, "control")) - UNDECIDED - {"passed"}
    if not control:
        return "unassessable"
    if not first_uses(case, registry, args.timeout)[1]:
        return "no model run"
    agents = {node.uid: node.params["agent"] for node in case.program.root.walk() if node.op == "model"}
    trial, done = case, set()
    while True:
        todo = [use for use in first_uses(trial, registry, args.timeout)[0].items() if use[0] not in done]
        if not todo:
            break
        (uid, index), values = todo[0]
        try:
            script = play(args, agents[uid], trial.inputs.replies[uid][index], values, folder / "transcript.jsonl")
        except Deviation as exc:
            write_json(folder / "deviation.json", {"node": uid, "script": index, "detail": str(exc)})
            return "deviated"
        replies = {**trial.inputs.replies, uid: tuple(script if i == index else item
                                                     for i, item in enumerate(trial.inputs.replies[uid]))}
        trial = replace(trial, inputs=replace(trial.inputs, replies=replies))
        done.add((uid, index))
    write_json(folder / "trial.json", trial.to_dict())
    shown = set(replays(trial, registry, backends, args, folder, "trial"))
    if shown & control:
        return "matched"
    return "not matched" if shown - UNDECIDED else "no outcome"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path, help="directory of the results")
    parser.add_argument("tests", type=Path, nargs="+", metavar="TEST", help="test cases of rq2/tests")
    parser.add_argument("--base-url")
    parser.add_argument("--model")
    parser.add_argument("--api-key-env", metavar="VAR")
    parser.add_argument("--body", default="{}", help="JSON fields added to every request")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--replays", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--fresh", action="store_true", help="a worker of its own for every replay")
    parser.add_argument("--avoid", nargs="+", metavar="DEFECT", help="as the replay command's --avoid")
    parser.add_argument("--scripted", action="store_true", help="reply as the scripts plan, without a model")
    args = parser.parse_args()
    if not args.scripted and not (args.base_url and args.model):
        parser.error("give --base-url and --model, or --scripted")
    args.out.mkdir(parents=True, exist_ok=True)
    table = args.out / "results.tsv"
    for path in args.tests:
        outcome = check(args, path, args.out)
        with table.open("a") as sink:
            sink.write(f"{path.stem}\t{outcome}\n")
        print(path.stem, outcome, flush=True)


if __name__ == "__main__":
    main()
