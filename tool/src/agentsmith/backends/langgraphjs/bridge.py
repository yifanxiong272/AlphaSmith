"""A long-lived Node process running a JavaScript framework's side (LangGraph.js, Mastra), spoken to in JSON lines.

Python sends one operation at a time and, until its reply arrives, serves the callbacks the operation
makes: every payload, routing decision and map combination runs here, so the checks, the trace and
the scheduled waits are the ones every other backend uses. An error comes back as the exception that
raised it in a callback, or rebuilt from the JavaScript error tree: its name and message, its cause,
and the errors of an AggregateError as an exception group.
"""

from __future__ import annotations

import ctypes
import itertools
import json
import os
import signal
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ...contracts import failure_effects
from ...execution import CHILD_CPU
from ...processes import owned


HERE = Path(__file__).parent / "js"


class JsError(Exception):
    """An error raised in JavaScript, by LangGraph.js or by Node; `raised` gives it a class per JavaScript name,
    so that failures name it."""

    @classmethod
    def raised(cls, name: str, message: str) -> JsError:
        name = str(name)
        if name not in KINDS:
            KINDS[name] = type(name, (cls,), {"__qualname__": f"JsError.{name}", "__module__": __name__})
        return KINDS[name](f"{name}: {message}")


KINDS: dict[str, type[JsError]] = {}


class Bridge:
    def __init__(self, here: Path = HERE):
        self.here = here  # The directory of the server script and its node_modules.
        self.process: subprocess.Popen | None = None
        self.owner = None  # The process that started the child; a forked worker starts its own.
        self.ids = itertools.count()
        self.failures: dict[str, Exception] = {}  # Exceptions raised in callbacks, by token.
        self.built = 0  # Workflows built in the child; a callback of an earlier one is refused.
        CHILD_CPU.append(self.cpu)

    def start(self):
        self.built = 0
        self.process = subprocess.Popen(owned(["node", str(self.here / "server.mjs")]), cwd=self.here, stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1,
                                        start_new_session=True)
        self.owner = os.getpid()

    def stop(self):
        """Kill the child, whose state is unknown once an operation was interrupted."""
        if self.process is not None and self.owner == os.getpid():
            if self.process.poll() is None:
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):  # Exited meanwhile (macOS: not yet reaped).
                    pass
            self.process.wait()
        self.process = None

    def cpu(self) -> float:
        """CPU seconds the child used, which an execution's stall detection counts as its progress."""
        alive = self.process is not None and self.owner == os.getpid()
        return cpu_seconds(self.process.pid) if alive else 0.0

    def call(self, op: str, handle: Callable[[dict], Any], **args) -> Any:
        """Run an operation, serving its callbacks with `handle`; its result, or the error it raised."""
        if self.process is not None and self.owner == os.getpid() and self.process.poll() is not None:
            status, self.process = self.process.wait(), None
            if op != "build":  # Died within an execution, which a fresh process would mask.
                raise JsError.raised("Exit", f"Node exited with status {status} between operations")
        if self.process is None or self.owner != os.getpid():
            self.start()
        ident, replied = next(self.ids), False
        if op == "build":
            self.built += 1
        try:
            self.write({"id": ident, "op": op, **args})
            while True:
                line = self.process.stdout.readline()
                if not line:
                    raise JsError.raised("Exit", f"Node exited with status {self.process.wait()}")
                message = json.loads(line)
                if "callback" in message:
                    self.answer(message, handle)
                elif message.get("id") == ident:
                    replied = True
                    if "error" in message:
                        raise self.rebuilt(message["error"])
                    return message["result"]
        except BaseException:
            if not replied:  # Interrupted by an expiry, or the child broke: its state is unknown.
                self.stop()
            raise

    def answer(self, message: dict, handle):
        if message.get("epoch") != self.built:  # A task of an earlier workflow, which outlived its run.
            self.write({"reply": message["callback"], "failure": {
                "token": None, "name": "Abandoned", "message": "a task of an earlier workflow", "effects": None}})
            return
        try:
            reply = {"reply": message["callback"], "result": handle(message)}
        except Exception as exc:
            token = str(len(self.failures))
            self.failures[token] = exc
            effects = failure_effects(exc)
            reply = {"reply": message["callback"], "failure": {
                "token": token, "name": type(exc).__name__, "message": str(exc),
                "effects": sorted(effects) if effects is not None else None}}
        self.write(reply)

    def write(self, message: dict):
        self.process.stdin.write(json.dumps(message) + "\n")
        self.process.stdin.flush()

    def rebuilt(self, error: dict) -> BaseException:
        if error.get("token") in self.failures:
            return self.failures[error["token"]]
        if "errors" in error:
            return ExceptionGroup(f"{error['name']}: {error['message']}", [self.rebuilt(item) for item in error["errors"]])
        exc = JsError.raised(error["name"], error["message"])
        if "cause" in error:
            exc.__cause__ = self.rebuilt(error["cause"])
        return exc


def cpu_seconds(pid: int) -> float:
    """The user and system CPU seconds of a process (Linux and macOS)."""
    if sys.platform.startswith("linux"):
        try:
            fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        except OSError:
            return 0.0
        return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
    usage = _RusageInfo()
    if _libproc().proc_pid_rusage(pid, 0, ctypes.byref(usage)) != 0:
        return 0.0
    numer, denom = _TIMEBASE
    return (usage.user_time + usage.system_time) * numer / denom / 1e9


class _RusageInfo(ctypes.Structure):  # struct rusage_info_v0 of <libproc.h>, in Mach absolute time units.
    _fields_ = [("uuid", ctypes.c_uint8 * 16), ("user_time", ctypes.c_uint64), ("system_time", ctypes.c_uint64),
                ("rest", ctypes.c_uint64 * 8)]


_LIBPROC = None
_TIMEBASE = (1, 1)


def _libproc():
    global _LIBPROC, _TIMEBASE
    if _LIBPROC is None:
        _LIBPROC = ctypes.CDLL("/usr/lib/libproc.dylib")

        class Timebase(ctypes.Structure):
            _fields_ = [("numer", ctypes.c_uint32), ("denom", ctypes.c_uint32)]
        timebase = Timebase()
        ctypes.CDLL("/usr/lib/libSystem.dylib").mach_timebase_info(ctypes.byref(timebase))
        _TIMEBASE = (timebase.numer, timebase.denom)
    return _LIBPROC


BRIDGE = Bridge()
