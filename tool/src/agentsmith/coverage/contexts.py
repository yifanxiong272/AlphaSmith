"""Context-sensitive edge coverage of a framework's Python code, after Angora's context-sensitive branches.

An edge is a pair of lines of the framework executed one after the other in one function (the arcs by which
coverage.py measures branches, Python having no basic blocks at its source level); entering and leaving the
function are edges too. The context of an edge is the stack of call sites in the framework's code that led to its
function: each caller with the line it called from. Frames of the test, of α-Smith and of the standard library
are skipped. Two counts result: the distinct edges, and the distinct edges in their contexts, where an edge
covered under two different stacks counts twice (Angora hashes its call sites into one number, which merges
recursive contexts; the whole ordered stack keeps them apart).

Only code in the framework's scopes counts. Every module in scope is imported before measuring, and code that
runs at a module's import is left out, so that no test is credited with loading the framework.
"""

import dis
import hashlib
import importlib
import os
import site
import sys
import threading
from contextlib import contextmanager
from functools import cache

RESUMABLE = 0x20 | 0x80 | 0x200  # Generators, coroutines and async generators resume where they stopped.
ROOTS = tuple(sorted({os.path.join(root, "") for root in (*site.getsitepackages(), site.getusersitepackages())},
                     key=len, reverse=True))


@cache
def yields(code):
    """The offsets at which a frame of this code stands while a yield or an await suspends it: the YIELD_VALUE and
    the instruction after it (Python versions report one or the other)."""
    instructions = list(dis.get_instructions(code))
    return frozenset(offset for before, after in zip(instructions, instructions[1:])
                     if before.opname == "YIELD_VALUE" for offset in (before.offset, after.offset))


def at_yield(frame):
    """Whether the frame stands at a yield or an await: a return event there suspends it, and a call event there
    resumes it, neither entering nor leaving its function."""
    return bool(frame.f_code.co_flags & RESUMABLE) and frame.f_lasti in yields(frame.f_code)


def relative(path):
    """A file's path below the interpreter's site-packages, as the scopes name files; None outside them."""
    return next((path[len(root):] for root in ROOTS if path.startswith(root)), None)


def digest(*key):
    return int.from_bytes(hashlib.blake2b(repr(key).encode(), digest_size=8).digest(), "big")


class Contexts:
    def __init__(self, scopes: dict[str, tuple[str, ...]]):
        self.prefixes = tuple(prefix for group in scopes.values() for prefix in group)
        self.files: dict[str, bool] = {}  # Whether a source file is in scope.
        self.seen: set = set()  # The edges of the execution being measured: (context, line before, line after).
        self.edges, self.contexts = set(), set()  # Digests of what the merged executions covered.
        self.growth: list[tuple[int, int]] = []  # Both counts after each merged execution, in order.

    def preload(self):
        """Import every module in scope before any worker forks, so that no execution measures import-time code."""
        for root in ROOTS:
            for prefix in self.prefixes:
                base = os.path.join(root, prefix.rstrip("/"))
                paths = [base] if base.endswith(".py") else [
                    os.path.join(folder, name) for folder, _, names in os.walk(base) for name in names
                    if name.endswith(".py")]
                for path in filter(os.path.exists, paths):
                    module = os.path.relpath(path, root).removesuffix(".py").replace(os.sep, ".")
                    try:
                        importlib.import_module(module.removesuffix(".__init__"))
                    except BaseException:  # Optional integrations whose own dependencies are absent.
                        pass

    def mine(self, code) -> bool:
        path = code.co_filename
        if path not in self.files:
            name = relative(path)
            self.files[path] = name is not None and name.startswith(self.prefixes)
        return self.files[path]

    def chain(self, frame):
        """The function, then each call site of the framework above it (the caller and the line it called from)."""
        sites, entered = [], frame
        while frame is not None:  # The whole stack: Python's recursion limit bounds it.
            code = frame.f_code
            if self.mine(code):
                if code.co_name == "<module>":
                    return None  # Import-time code, which preloading did not reach (a module imported lazily).
                name = f"{frame.f_globals.get('__name__')}:{getattr(code, 'co_qualname', code.co_name)}"
                sites.append(name if frame is entered else f"{name}@{frame.f_lineno}")
            frame = frame.f_back
        return tuple(sites)

    def trace(self, frame, event, arg):
        code = frame.f_code
        if event != "call" or not self.mine(code):
            return None
        chain = self.chain(frame)
        if chain is None:
            return None
        seen, entry = self.seen, -code.co_firstlineno
        last = [frame.f_lineno if at_yield(frame) else entry]  # A resumed frame continues from its yield's line.
        interrupted = False

        def local(frame, event, arg):
            nonlocal interrupted
            if event == "line":
                interrupted = False
                seen.add((chain, last[0], frame.f_lineno))
                last[0] = frame.f_lineno
            elif event == "exception":
                # close()/throw() can end a suspended generator at YIELD_VALUE itself. That return is an exit,
                # unlike yielding (including yielding None). An exception handled before another line is not.
                interrupted = at_yield(frame)
            elif event == "return" and (interrupted or not at_yield(frame)):
                seen.add((chain, last[0], entry))
            return local
        return local

    @contextmanager
    def execution(self):
        """Measure one execution in its worker, on every thread."""
        self.seen = set()
        every = getattr(threading, "settrace_all_threads", None) or sys.settrace
        threading.settrace(self.trace)
        every(self.trace)
        try:
            yield
        finally:
            every(None)
            threading.settrace(None)

    def executed(self) -> dict[str, set]:
        """The edges of the last measured execution, each with its context."""
        for _ in range(100):  # Threads still running may add while the set is copied.
            try:
                return {"edges": set(self.seen)}
            except RuntimeError:
                pass
        raise RuntimeError("the measured threads never paused long enough to copy their coverage")

    def merge(self, arcs: dict[str, set]):
        """Add one execution's edges. A measurement always carries "edges", empty or not; without it the worker
        returned none, and the execution is not counted."""
        if "edges" not in arcs:
            return
        for chain, before, after in arcs["edges"]:
            self.edges.add(digest(chain[0], before, after))
            self.contexts.add(digest(chain, before, after))
        self.growth.append((len(self.edges), len(self.contexts)))

    def checkpoint(self) -> dict:
        """Contexts are counted, not listed: `snapshot` holds what a checkpoint would."""
        return {}

    def snapshot(self, *, detail=False):
        """The edges and the edges in their contexts covered so far, over the measured executions; `detail` adds
        both counts after each of them."""
        counts = {"executions": len(self.growth), "edges": len(self.edges), "contexts": len(self.contexts)}
        return {**counts, "growth": self.growth} if detail else counts
