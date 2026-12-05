"""JSON boundaries: replay scenarios and deduplicated finding evidence."""

import csv
import hashlib
import json
import platform
import re
import subprocess
import sys
from importlib.metadata import distributions
from pathlib import Path
from random import Random

from .execution import SUSPECT
from .ir import Case
from .runner import RunResult


# --- Files: test cases read, reports written --------------------------------------------------------------------------

def load(path: Path) -> Case:
    """Accept a bare case or a saved report containing one."""
    payload = json.loads(path.read_text())
    return Case.from_dict(payload.get("case", payload))


def jsonable(value):
    """A value JSON cannot hold, such as bytes a framework returned where an int was due: kept readable."""
    return {"unserializable": f"{type(value).__module__}.{type(value).__qualname__}", "repr": repr(value)}


def keyed(value, active=None):
    """`value` with every mapping key a string, as JSON holds them: a key JSON can hold is written as
    JSON would write it, any other as its repr. Cyclic malformed payloads retain an explicit marker."""
    if not isinstance(value, (dict, list, tuple)):
        return value
    active = set() if active is None else active
    identity = id(value)
    if identity in active:
        return {"unserializable": f"{type(value).__module__}.{type(value).__qualname__}", "repr": "<cycle>"}
    active.add(identity)
    try:
        if isinstance(value, dict):
            return {key if isinstance(key, str) else json.dumps(key) if isinstance(key, (int, float, bool)) or key is None
                    else repr(key): keyed(item, active) for key, item in value.items()}
        return [keyed(item, active) for item in value]
    finally:
        active.remove(identity)


def dumps(value) -> str:
    """The JSON text of a report or saved file, whatever values and keys a framework returned."""
    return json.dumps(keyed(value), indent=2, sort_keys=True, default=jsonable)


def write_json(path: Path, value):
    """Write whole or not at all: a reader never sees a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(dumps(value) + "\n")
    partial.replace(path)


# --- The environment a run records ------------------------------------------------------------------------------------

def revision() -> str | None:
    """The code's git commit: from git, or from a REVISION file beside the source where the code was copied
    without its repository. The commit is marked dirty when the source tree differs from it."""
    root = Path(__file__).resolve().parents[2]
    if (root / "REVISION").exists():
        return (root / "REVISION").read_text().strip()
    try:
        commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True)
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--", "src"],
                               capture_output=True, text=True)
    except OSError:
        return None
    return commit.stdout.strip() + ("+dirty" if dirty.stdout.strip() else "") if commit.returncode == 0 else None


def environment():
    """Code revision, interpreter, platform and every installed distribution: enough to rebuild the run."""
    return {"revision": revision(), "python": sys.version, "platform": platform.platform(),
            "distributions": dict(sorted((d.metadata["Name"], d.version) for d in distributions()))}


# --- Signatures: reported test cases grouped for triage ---------------------------------------------------------------

UID = re.compile(r"\br(?:\.\d+)*\b")


def shaped(message: str, ops: dict[str, str]) -> str:
    """A message's form: each node named by its component, and each quoted value or list reduced to
    the components it names (run identities and payloads differ by framework and by case)."""
    def components(text):
        return ":".join(ops.get(uid, "node") for uid in UID.findall(text)) or "_"
    reduced = re.sub(r"'[^']*'|\"[^\"]*\"", lambda match: components(match.group()), message)
    reduced = re.sub(r"\[([^\]]*)\]", lambda match: "[" + ", ".join(sorted(set(match.group(1).split(", ")))) + "]", reduced)
    return re.sub(r"\d+", "N", UID.sub(lambda match: ops.get(match.group(), "node"), reduced))


def locus(kind: str, native, reference, ops: dict[str, str]):
    """Where an observation departs from the reference's, by component and kind of value, not by value."""
    if reference is None:
        return None
    if kind == "termination_mismatch":
        return reference.status
    if kind == "failure_position_mismatch":
        return "earlier" if (native.failed_call or 0) < (reference.failed_call or 0) else "later"
    if kind == "interaction_mismatch":
        return sorted({ops.get(uid, "node") for uid in native.replies.keys() | reference.replies.keys()
                       if native.replies.get(uid) != reference.replies.get(uid)})
    if kind == "output_mismatch":
        pairs = list(zip(native.outputs, reference.outputs))
        return (len(native.outputs) - len(reference.outputs),
                sorted({type(theirs.get(key, mine.get(key))).__name__ for mine, theirs in pairs
                        for key in mine.keys() | theirs.keys() if mine.get(key) != theirs.get(key)}))
    if kind == "failure_source_mismatch":
        return sorted(shaped(effect, ops) for effect in set(native.effects) ^ set(reference.effects))
    if kind == "heap_mismatch":
        return sorted({"missing" if address not in native.heap else "extra" if address not in reference.heap
                       else "value" for address in native.heap.keys() | reference.heap.keys()
                       if native.heap.get(address) != reference.heap.get(address)})
    return None


def signature(result: RunResult) -> str:
    """A class for triage: the verdict, each framework at fault with every fact the oracles found
    about it (violation, hang, crash, mismatch), how it failed and where it was raising (where every
    thread and task waited, if it stalled), and the framework pairs that differ where the reference
    explains neither (it timed out or stalled).
    A violation is told apart by the form of its message, and a mismatch by where it departs from
    the reference: the components whose interactions differ, the kinds of the output values that
    differ, the failure sources, or the heap cells; values and node positions are left out.

    Facts are kept together, so a crash never hides a mismatch, and one signature is one verdict.
    It is not a root cause: different failures can still share it, and one defect can show in
    several, so every distinct scenario of a class is kept for attribution.
    """
    decision, faults = result.decision, []
    ops = {node.uid: node.op for node in result.case.program.root.walk()}
    for name, observation in sorted(result.natives.items()):
        reference = decision.reference_differential.get(name, "passed")
        facts = [kind for kind, found in ((observation.status, name in decision.contract_violations),
                                          ("hang", name in decision.hangs), ("crash", name in decision.crashes),
                                          (reference, reference.endswith("mismatch"))) if found]
        if facts:
            error = observation.error
            # A worker that died has no Python frames to point at, and where a stall or an expiry
            # interrupted the execution says nothing about its cause; where a stall waited does.
            frame = ([list(where) for where in observation.waits] if observation.waits else
                     error and observation.status not in SUSPECT and error.frames and error.frames[-1][:2])
            violation = error and name in decision.contract_violations and shaped(error.message, ops)
            where = reference.endswith("mismatch") and locus(reference, observation, result.reference, ops)
            faults.append((name, facts, error and error.exception, frame, violation, where))
    explained = {name for name, kind in decision.reference_differential.items() if kind.endswith("mismatch")}
    pairs = sorted((pair, kind) for pair, kind in decision.framework_differential.items()
                   if kind.endswith("mismatch") and not explained & set(pair.split("~")))
    return hashlib.sha256(json.dumps([decision.verdict, faults, pairs]).encode()).hexdigest()[:16]


def save_finding(result: RunResult, directory: Path) -> tuple[str, Path | None] | None:
    """Keep every distinct finding, hang or crash scenario under its signature, so that a defect sharing the
    signature with another is never lost; a scenario met again is counted, not stored again. Returns the
    signature and the scenario's file; replay regenerates traces."""
    if result.decision.verdict not in {"finding", "hang", "crash"}:
        return None
    digest = signature(result)
    folder = directory / f"finding-{digest}"
    path = folder / f"{result.case.digest()}.json"
    tally = folder / "seen"  # How many scenarios the signature met, a recurring one each time, and its first one's file.
    seen, first = tally.read_text().split() if tally.exists() else (0, path.name)
    seen = int(seen) + 1
    if path.exists():
        tally.write_text(f"{seen} {first}")
        return digest, path
    report = result.to_dict()
    for observation in (report["reference"], *report["natives"].values()):
        if observation is not None:
            observation.pop("events")
    write_json(path, report)
    tally.write_text(f"{seen} {first}")
    return digest, path


def condense(corpus: Path, seed: int, keep: int = 3) -> list[dict]:
    """A campaign's reports condensed for triage: of the test cases stored under each signature, the first one met
    and keep - 1 others drawn at random by the seed, the campaign folder's name and the signature. Writes them to
    condensed.tsv in the folder, where every report stays."""
    rows = []
    for folder in sorted(corpus.glob("finding-*")):
        first = (folder / "seen").read_text().split()[1]
        others = sorted(path.name for path in folder.glob("*.json") if path.name != first)
        Random(f"{seed}:{corpus.name}:{folder.name.removeprefix('finding-')}").shuffle(others)
        for pick, name in zip(("earliest", *["random"] * (keep - 1)), (first, *others)):
            rows.append({"signature": folder.name.removeprefix("finding-"), "pick": pick,
                         "verdict": json.loads((folder / name).read_text())["verdict"], "test": f"{folder.name}/{name}"})
    with open(corpus / "condensed.tsv", "w", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=("signature", "pick", "verdict", "test"), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    return rows
