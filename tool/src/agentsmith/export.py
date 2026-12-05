"""A test case as a standalone application of a framework: one source file that uses the framework's own APIs.

A campaign builds each test case's application in memory and keeps a reported test case as JSON. `export` writes
that test case out as the application a developer would write, so that a failure can be read, run and reported
without α-Smith. The application ends by observing what the oracles compare (the calls' outputs, the call that
failed and the node whose failure ended it, the replies each node consumed, the final heap) and asserting that it
equals what the reference semantics gives. A crash needs no assertion: the framework raises. A failure that only
the checks inside a run reveal has no assertion either; the file's first lines state what was observed.

An exporter (`backends/<framework>/export.py`) prints the code that is specific to a test case. What applications
have in common is real code in a parts file (`export_parts.py` here and beside each exporter), from which
`assembled` copies the definitions and the imports that an application's code uses.

`written` runs a test case on its framework, for the options in effect and what was observed, and gives the
application's source.
"""

import ast
import json
import re
import sys
from importlib import import_module
from pathlib import Path

from .analysis import Analysis, analyze, resumable
from .contracts import Type, require
from .execution import Observation, avoided
from .ir import Case, Registry
from .runner import Runner

# Each exporter has `export(case, analysis, option, expected, avoided) -> str`: the application of a test case
# that ran under the options in effect, avoiding the known defects whose issues are given.
EXPORTERS = {"langgraph": "agentsmith.backends.langgraph.export",
             "microsoft-agent-framework": "agentsmith.backends.microsoft.export",
             "adk": "agentsmith.backends.adk.export", "llamaindex": "agentsmith.backends.llamaindex.export",
             "crewai": "agentsmith.backends.crewai.export", "langgraphjs": "agentsmith.backends.langgraphjs.export",
             "mastra": "agentsmith.backends.mastra.export"}
COMMON = Path(__file__).with_name("export_parts.py")  # The parts of every Python application.
COMMON_JS = Path(__file__).with_name("export_parts.mjs")  # The parts of every JavaScript application.
DIFFERS = "the run differs from the expected one"  # What an application's last assertion says.


# --- What an application observes, and what it must observe ----------------------------------------------------------

def observed(observation: Observation) -> dict:
    """What an observation holds that an exported application observes too, as JSON holds it. A call ends with a
    failure by design where the workflow declares it, and also where it does not (an unexpected exception that
    stands for such failures): the application observes both alike."""
    failure = None
    if observation.effects and observation.status in {"declared_failure", "unexpected_exception"}:
        failure = [observation.failed_call, sorted(effect.removesuffix(":user") for effect in observation.effects)]
    return json.loads(json.dumps({
        "outputs": observation.outputs, "failure": failure, "replies": dict(sorted(observation.replies.items())),
        "heap": [[list(address), value] for address, value in sorted(observation.heap.items())]}))


def record(framework: str, version: str, reference: Observation, native: Observation, verdict: str) -> list[str]:
    """The file's first lines, to be written as comments: what the tool observed of this test case on the
    framework."""
    lines = [f"A test case of α-Smith on {framework} {version}: {verdict}."]
    if verdict != "passed" and native.error is not None:
        lines.append(f"Observed: {native.error.exception}: {' '.join(native.error.message.split())[:300]}")
    elif verdict != "passed":
        lines.append(f"Observed: the run ends as {native.status}, and differs from the expected one below.")
    if reference.status == "declared_failure":
        lines.append("Expected: the workflow fails by design, as the last lines state.")
    return lines


def ending(expected: dict, heap: list[str]) -> list[str]:
    """A Python application's last lines: the rest of what it observed, printed, and compared with the expected. A
    value that JSON cannot hold, which no expected observation has, is written as Python shows it."""
    return ['observed["replies"] = dict(sorted(seen.items()))', *heap, f"EXPECTED = {expected!r}",
            'print("observed:", json.dumps(observed, default=repr))', 'print("expected:", json.dumps(EXPECTED))',
            "assert json.dumps(observed, sort_keys=True, default=repr) == json.dumps(EXPECTED, sort_keys=True), "
            f'"{DIFFERS}"']


def indent(lines: list[str]) -> list[str]:
    return ["    " + line if line else line for line in lines]


def name(node) -> str:
    """A node's name in a Python application: its identity, as an identifier."""
    return node.uid.replace(".", "_")


def computed(node) -> tuple[list[str], str] | None:
    """The statements and the update of an atom that only computes on its state, as every Python application
    writes it (`functions.py` is to the backends what this is to the exporters); None for any other atom."""
    p = node.params
    if node.op == "add":
        return [], f'{{"{p["field"]}": state["{p["field"]}"] + {p["delta"]!r}}}'
    if node.op == "assign":
        return [], f'{{"{p["dst"]}": {p["value"]!r}}}'
    if node.op == "render":
        return [], f'{{"{p["dst"]}": str(state["{p["src"]}"])}}'
    if node.op == "length":
        return [], f'{{"{p["dst"]}": len(state["{p["src"]}"])}}'
    if node.op in {"fail", "flaky"}:  # A flaky atom fails as its next reply says.
        failing = f'state["{p["predicate"]}"]' if node.op == "fail" else f'reply("{node.uid}")'
        return [f"if {failing}:", f'    raise Failure("{node.uid}")'], f'{{"{p["field"]}": state["{p["field"]}"]}}'
    return None


def merged(update: str) -> str:
    """The expression of the state with an atom's update, which is a dict display."""
    return f"{{**state, {update[1:-1]}}}" if update != "{}" else "dict(state)"


def resumed(case, analysis) -> list[str]:
    """The failures by design that a call of the test case is resumed from, by the nodes that raise them."""
    return sorted(uid for uid in (effect.removesuffix(":user") for effect in resumable(case.program.root))
                  if f"{uid}:user" in analysis.contract.raises)


def resuming(case, analysis) -> list[str]:
    """The constants of a Python application that resumes failed calls: how often, and after which failures."""
    return [f"RESUMES = {case.inputs.resumes}  # How often a failed call is resumed.",
            f"RESUMABLE = {resumed(case, analysis)!r}  # The failures that a call is resumed from."]


ZERO = {Type.INT: "0", Type.STR: '""', Type.BOOL: "False"}
JOIN = {Type.INT: "+", Type.STR: "+", Type.BOOL: "or"}


def combined(outputs: dict) -> list[str]:
    """The items of a map's update: each output field of its body, combined over `updates`, the updates of the
    map's instances in index order."""
    return [f'"{key}": reduce(lambda a, b: a {JOIN[dtype]} b, (update["{key}"] for update in updates), {ZERO[dtype]})'
            for key, dtype in outputs.items()]


# --- Parts: what applications have in common, copied where used -------------------------------------------------------

class Parts:
    """The definitions and the imports of parts files, each with its source."""

    def __init__(self, *paths: Path):
        self.definitions: dict[str, str] = {}  # A name -> the source that defines it, in the files' order.
        self.imports: list[ast.stmt] = []  # Their import statements.
        for path in paths:
            lines = (source := path.read_text()).splitlines()
            for statement in ast.parse(source).body:
                if isinstance(statement, (ast.Import, ast.ImportFrom)):
                    self.imports.append(statement)
                    continue
                target = getattr(statement, "targets", [None])[0] or getattr(statement, "target", None)
                name = getattr(statement, "name", None) or getattr(target, "id", None)
                if name is not None:
                    start = min([statement.lineno, *(d.lineno for d in getattr(statement, "decorator_list", []))]) - 1
                    self.definitions[name] = "\n".join(lines[start:statement.end_lineno])


def names(source: str) -> set[str]:
    """The names a piece of Python source refers to."""
    return {node.id for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Name)}


def assembled(parts: Parts, body: list[str], values: dict, setup: tuple[str, ...] = ()) -> str:
    """An application: the imports its code uses, the parts its code uses (and those they use), then `body`. A part
    named in `values` is defined with that value in place of the placeholder of its file. What an application must
    do before it imports its framework (`setup`) follows the standard library's imports."""
    text, chosen = "\n".join([*setup, *body]), {}
    while fresh := [name for name in parts.definitions
                    if name not in chosen and name in names("\n".join([text, *chosen.values()]))]:
        for name in fresh:
            source = parts.definitions[name]
            chosen[name] = f"{name} = {values[name]!r}{source[source.index('  #'):]}" if name in values else source
    used = names("\n".join([text, *chosen.values()]))
    standard, other = [], []  # The standard library's imports first, as an application orders them.
    for statement in parts.imports:
        kept = [alias for alias in statement.names if (alias.asname or alias.name).split(".")[0] in used]
        line = ast.unparse(type(statement)(**{**vars(statement), "names": kept})) if kept else None
        module = (getattr(statement, "module", None) or statement.names[0].name).split(".")[0]
        group = standard if module in sys.stdlib_module_names else other
        if line is not None and line not in group:  # Parts files may import the same module.
            group.append(line)
    imports = [*standard, *(["", *setup] if setup else []), *([""] if standard and other else []), *other]
    definitions = [part for name in parts.definitions if name in chosen for part in (chosen[name], "", "")]
    return "\n".join([*imports, "", "", *definitions, *body]) + "\n"


# --- The same for a JavaScript application, whose exporter names the Node modules it runs with (`MODULES`) -----------

class JsParts:
    """The definitions and the imports of JavaScript parts files. A blank line ends a definition there, which
    starts, after its comment, with `function`, `class` or `const` and its name; an import is one line, of names,
    of a default export or of a whole module (`* as name`)."""

    DEFINED = re.compile(r"^(?:async )?(?:function\*? |class |const )([\w$]+)", re.MULTILINE)
    IMPORTED = re.compile(r'^import (?:(\* as [\w$]+|[\w$]+)|\{ (.+) \}) from "(.+)";$', re.MULTILINE)

    def __init__(self, *paths: Path):
        self.definitions: dict[str, str] = {}  # A name -> the source that defines it, in the files' order.
        self.imports: list[tuple[str, str, bool]] = []  # A name, its module, and whether it stands alone.
        for path in paths:
            source = path.read_text()
            for default, named, module in self.IMPORTED.findall(source):
                self.imports += [(item, module, bool(default)) for item in (default or named).split(", ")]
            for block in source.split("\n\n"):
                if (defined := self.DEFINED.search(block)) is not None:
                    self.definitions[defined.group(1)] = block.strip("\n")


def js_names(source: str) -> set[str]:
    """The names a piece of JavaScript source may refer to: every word in it."""
    return set(re.findall(r"[A-Za-z_$][\w$]*", source))


def js_assembled(parts: JsParts, body: list[str], values: dict) -> str:
    """A JavaScript application, as `assembled` makes a Python one; a value replaces a placeholder as JSON."""
    text, chosen = "\n".join(body), {}
    while fresh := [name for name in parts.definitions
                    if name not in chosen and name in js_names("\n".join([text, *chosen.values()]))]:
        for name in fresh:
            source = parts.definitions[name]
            given = f"const {name} = {json.dumps(values[name], ensure_ascii=False)};" if name in values else None
            chosen[name] = source if given is None else (
                source[:source.index("const ")] + given + source[source.index("  //"):])
    used, modules = js_names("\n".join([text, *chosen.values()])), {}
    for name, module, default in parts.imports:
        if name.split(" as ")[-1] in used and (name, default) not in modules.setdefault(module, []):
            modules[module].append((name, default))
    imports = [f'import {name} from "{module}";' for module, items in modules.items() for name,
               default in items if default]
    imports += [f'import {{ {", ".join(name for name, default in items if not default)} }} from "{module}";'
                for module, items in modules.items() if any(not default for _, default in items)]
    definitions = [part for name in parts.definitions if name in chosen for part in (chosen[name], "")]
    return "\n".join([*sorted(imports, key=lambda line: line.rsplit(" from ", 1)[1]), "", *definitions, *body]) + "\n"


def js_nest(lines: list[str]) -> list[str]:
    return ["  " + line if line else line for line in lines]


def js_literal(value) -> str:
    """A value of the test case as a JavaScript literal."""
    return json.dumps(value, ensure_ascii=False)


def js_computed(node) -> tuple[list[str], str] | None:
    """The statements and the update of an atom that only computes on `state`, as every JavaScript application
    writes it; None for any other atom. A text has its length in characters, and a value its text, as in Python."""
    p = node.params
    if node.op == "add":
        return [], f'{{ {p["field"]}: state.{p["field"]} + {js_literal(p["delta"])} }}'
    if node.op == "assign":
        return [], f'{{ {p["dst"]}: {js_literal(p["value"])} }}'
    if node.op == "render":
        return [], f'{{ {p["dst"]}: pystr(state.{p["src"]}) }}'
    if node.op == "length":
        return [], f'{{ {p["dst"]}: [...state.{p["src"]}].length }}'
    if node.op in {"fail", "flaky"}:  # A flaky atom fails as its next reply says.
        failing = f'state.{p["predicate"]}' if node.op == "fail" else f'reply("{node.uid}")'
        return [f'if ({failing}) throw new Failure("{node.uid}");'], f'{{ {p["field"]}: state.{p["field"]} }}'
    return None


# A tool's expression over its arguments, as `tools.FUNCTIONS` evaluates it: integers, and text counted in characters.
JS_OPERATORS = {"add": "{} + {}", "sub": "{} - {}", "lt": "{} < {}", "eq": "{} === {}", "not": "!{}",
                "concat": "{} + {}", "render": "String({})", "length": "[...{}].length",
                "guard": "{0} < 0 ? failed() : {0}"}


def js_operation(definition) -> str:
    """The JavaScript expression of a tool's body over its parameters."""
    body = definition["body"]
    return JS_OPERATORS[body["op"]].format(*(item["var"] if isinstance(item, dict) else js_literal(item)
                                             for item in body["args"]))


def js_ending(expected: dict) -> list[str]:
    """A JavaScript application's last lines: the rest of what it observed, printed, and compared with the expected."""
    return ["observed.replies = Object.fromEntries(Object.entries(seen).sort());",
            f"const EXPECTED = {json.dumps(expected, ensure_ascii=False)};",
            'console.log("observed:", JSON.stringify(observed));',
            'console.log("expected:", JSON.stringify(EXPECTED));',
            f'assert.equal(pyjson(observed), pyjson(EXPECTED), "{DIFFERS}");']


# --- Export ---------------------------------------------------------------------------------------------------------

def export(framework: str, case: Case, analysis: Analysis, option: dict, lines: list[str],
           reference: Observation, avoided: list[str]) -> str:
    """The application's source: the record of what was observed, then the exporter's application."""
    require(framework in EXPORTERS, f"no exporter for {framework} yet")
    require(reference.status in {"ok", "declared_failure"}, "the test case is not a valid input")
    exporter = import_module(EXPORTERS[framework])
    comment = "// " if hasattr(exporter, "MODULES") else "# "
    return "\n".join([*(comment + line for line in lines), "",
                      exporter.export(case, analysis, option, observed(reference), avoided)])


def written(runner: Runner, case: Case, registry: Registry) -> dict:
    """Run a test case on the runner's one framework and write it as an application: the verdict, how the native run
    ended, and the application's source."""
    (backend,) = runner.backends
    result = runner.run(case)
    require(result.reference is not None and backend.name in result.natives,
            result.reason or "the test case did not run")
    native, reference = result.natives[backend.name], result.reference
    lines = record(backend.name, backend.version, reference, native, result.decision.verdict)
    source = export(backend.name, case, analyze(case, registry), native.config, lines, reference, avoided(backend))
    return {"verdict": result.decision.verdict, "native": native.status, "application": source}
