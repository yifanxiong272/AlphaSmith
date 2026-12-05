"""Statement and branch coverage of a framework's JavaScript code, in fixed scopes, by Istanbul, in a fresh Node
process for each native execution.

The instrumented packages and their manifest (`instrument.mjs`) live in a copy of the tool, never in the
node_modules that an unmeasured campaign runs on.
Module loading precedes the execution's budget and counters are cleared before it runs. Like Python coverage,
the execution ends before the final heap read. A lost Node or worker is unmeasured, distinct from a measured
execution with no hits; retries retain any measurement that arrives. A snapshot reports both kinds of loss.
"""

import hashlib
import json
import os
import signal
import subprocess
from contextlib import contextmanager

from ..execution import SHIELDED
from . import MEASURED


PRELOAD_FAILURES = "(preload failures)"


class JsCoverage:
    def __init__(self, framework, bridge, scopes):
        self.bridge = bridge
        self.manifest = bridge.here / "node_modules/.coverage-manifest.json"
        if not self.manifest.exists():
            raise ValueError(f"no {self.manifest}: instrument {framework}'s packages first (coverage/instrument.mjs)")
        self.recorded = json.loads(self.manifest.read_text())
        if self.recorded.get("framework") != framework or self.recorded.get("scopes") != {
                name: list(paths) for name, paths in scopes.items()}:
            raise ValueError("the instrumentation manifest measures another framework or scope")
        self.possible = {name: (set(entry["statements"]), {(branch, outcome) for branch, count in entry["branches"]
                                                           for outcome in range(count)})
                         for name, entry in sorted(self.recorded["files"].items())}
        self.statements = {name: statements for name, (statements, _) in self.possible.items()}
        self.scopes = {"all": tuple(self.possible), **{scope: tuple(name for name in self.possible if name.startswith(paths))
                                                     for scope, paths in scopes.items()}}
        if any(not files for files in self.scopes.values()):
            raise ValueError("JavaScript coverage needs nonempty scopes")
        self.merged, self.checkpointed = {}, {}
        self.unmeasured = 0
        self.preload_failures = set()
        self.last = None
        SHIELDED.append(__file__)

    def preload(self):
        """Validate the complete instrumentation before a worker starts; native loading belongs to its worker."""
        digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
        lock = self.bridge.here / "package-lock.json"
        if digest(lock) != self.recorded["lockfile_sha256"]:
            raise ValueError("the instrumentation came from another package lock")
        node = subprocess.run(["node", "--version"], capture_output=True, text=True, check=True).stdout.strip()
        if node != self.recorded["node"]:
            raise ValueError(f"instrumented under {self.recorded['node']}, running under {node}")
        files = hashlib.sha256()
        for name in sorted(self.possible):
            files.update(name.encode() + b"\0" + (self.manifest.parent / name).read_bytes() + b"\0")
        if files.hexdigest() != self.recorded["instrumented_sha256"]:
            raise ValueError("the instrumented files differ from their manifest")

    def live(self, process=None):
        return (self.bridge.process is not None and self.bridge.owner == os.getpid() and self.bridge.process.poll() is None
                and (process is None or self.bridge.process is process))

    def prepare(self):
        """The worker imports all measured ES modules before the execution's budget or measurement starts."""
        self.preload_failures = set(self.bridge.call("coverage_prepare", lambda _: None))

    def drained(self):
        # Interrupting the protocol would kill Node and lose the counters. The parent's whole-answer deadline
        # still bounds a stuck drain; its ordinary execution budget resumes immediately afterwards.
        previous = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGALRM})
        try:
            return self.bridge.call("coverage", lambda _: None)
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, previous)

    @contextmanager
    def execution(self):
        process, self.last = self.bridge.process, None
        self.drained()
        try:
            yield
        finally:
            if self.live(process):
                try:
                    self.last = self.drained()
                except Exception:
                    pass  # The process ended before answering: no measurement.

    def executed(self):
        if self.last is None:
            return {}
        arcs = {MEASURED: {True}, PRELOAD_FAILURES: self.preload_failures}
        for name, hits in self.last.items():
            if (name not in self.possible or not set(hits["statements"]) <= self.possible[name][0]
                    or not {tuple(arc) for arc in hits["branches"]} <= self.possible[name][1]):
                raise ValueError(f"Node covered statements or branches outside the manifest: {name}")
            arcs[name] = {("s", ident) for ident in hits["statements"]} | {
                ("b", ident, outcome) for ident, outcome in hits["branches"]}
        return arcs

    def merge(self, arcs):
        arcs = dict(arcs)
        self.unmeasured += not bool(arcs.pop(MEASURED, None))
        self.preload_failures.update(arcs.pop(PRELOAD_FAILURES, ()))
        for name, values in arcs.items():
            self.merged.setdefault(name, set()).update(values)

    def checkpoint(self):
        delta = {}
        for name, values in self.merged.items():
            new = values - self.checkpointed.setdefault(name, set())
            if new:
                delta[name] = {"lines": sorted(item[1] for item in new if item[0] == "s"),
                               "branches": sorted([item[1], item[2]] for item in new if item[0] == "b")}
                self.checkpointed[name] = set(values)
        return delta

    def snapshot(self, *, detail=False):
        files = {}
        for name, (statements, branches) in self.possible.items():
            covered = self.merged.get(name, ())
            files[name] = {"statements": len(statements), "covered_statements": sum(item[0] == "s" for item in covered),
                           "covered_arcs": len(covered)}
            if detail:
                files[name].update(branches=len(branches), covered_branches=sum(item[0] == "b" for item in covered))
        scopes = {scope: {metric: sum(files[name][metric] for name in names) for metric in next(iter(files.values()))}
                  for scope, names in self.scopes.items()}
        losses = {"unmeasured": self.unmeasured, "preload_failures": sorted(self.preload_failures)}
        return {"scopes": scopes, "files": files, **losses} if detail else {**scopes, **losses}
