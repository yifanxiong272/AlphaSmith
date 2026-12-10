"""Native executions in a disposable worker process, and the confirmation of suspect ones.

The checking process never runs framework code. A forked worker does, one execution per
request, and answers with its observation and the coverage arcs it added. Measured
executions each use a fresh worker, so background work cannot supply another case's
feedback; unmeasured successful executions reuse their worker. An execution
that ends in a timeout or a stall may leave framework threads running or blocked, so its
worker is discarded before anything else runs. Such an execution is only suspect: it runs
once more in a fresh worker with a long budget, and that run's observation is the one
judged. A stall there, no CPU progress for half the long budget in a clean process, makes
a repeatable suspected hang; it still does not prove that the execution never ends. The
judged observation keeps the outcomes of every attempt before it, so a later attempt adds
evidence but never erases it.
"""

import multiprocessing
import os
import pickle
import resource
import shutil
import signal
import socket
import sys
import tempfile
import threading
import traceback
from collections import Counter
from contextlib import nullcontext
from dataclasses import replace
from time import monotonic
from weakref import WeakSet, finalize

from .execution import SUSPECT, Failure, Observation, observe
from .processes import die_with_parent


# --- Budgets and limits -----------------------------------------------------------------------------------------------

CONFIRMATION = 60.0  # Budget of a confirming run, in seconds; half of it without CPU progress is a stall.
RECURRING = 3  # Hangs confirmed per framework and place of waiting, after which a stall waiting there is not repeated.
MEMORY = 8 << 30  # Bytes of data a worker may hold; an execution that needs more fails with MemoryError.
MARGIN = 30.0  # Seconds past an execution's budgets (its run and its heap read) for the worker's whole answer.
PREPARATION = 300.0  # Seconds a worker may take to load a meter's modules, before the execution's budgets start.
READY = "ready"  # What a measuring worker sends once it has loaded them.
QUIESCENCE = 5.0  # Seconds other threads get to end before a fork.
EXIT_GRACE = 5.0  # Seconds a worker gets to exit after its channel closed, or after a kill.
PARENT_CHANNELS = WeakSet()  # All live owner endpoints: none may remain open in a forked worker.


# --- The channel between the checking process and a worker ------------------------------------------------------------

def remaining(deadline):
    """Seconds left before a deadline (None: no deadline); none left is a TimeoutError."""
    if deadline is None:
        return None
    left = deadline - monotonic()
    if left <= 0:
        raise TimeoutError("the deadline passed")
    return left


def send(channel, message, deadline=None):
    """Send one length-prefixed message; with a deadline, a slow reader raises TimeoutError."""
    data = pickle.dumps(message)
    channel.settimeout(remaining(deadline))  # Bounds the whole sendall.
    channel.sendall(len(data).to_bytes(8, "big") + data)


def receive(channel, deadline=None):
    """Receive one whole message; with a deadline, a partial one does not extend the wait."""
    def exactly(size):
        data = bytearray()
        while len(data) < size:
            channel.settimeout(remaining(deadline))
            chunk = channel.recv(size - len(data))
            if not chunk:
                raise EOFError("the channel closed")
            data += chunk
        return bytes(data)
    return pickle.loads(exactly(int.from_bytes(exactly(8), "big")))


# --- The worker: one execution per request ----------------------------------------------------------------------------

class HarnessFault(Exception):
    """A defect of α-Smith itself met in a worker, raised again in the checking process: a
    harness error of the campaign, never a verdict about a framework."""


def serve(channel, parents, backends, meter, scratch, owner):
    """The worker: observe each requested execution, and report it with the coverage it added.

    Close every inherited owner endpoint, including those of other Workers instances, so
    no worker keeps a sibling's connection alive after its owner is gone. Temporary files go to
    the worker's own directory, which its owner deletes once the worker is gone, so files an
    abandoned execution leaves behind never accumulate.
    """
    die_with_parent(owner)
    for parent in parents:
        parent.close()
    if sys.platform == "linux":  # macOS neither enforces nor accepts a limit on a process's data.
        resource.setrlimit(resource.RLIMIT_DATA, (MEMORY, MEMORY))
    os.environ["TMPDIR"] = tempfile.tempdir = scratch  # Also for the processes a framework starts.
    # The checking process stops a campaign and its workers; a worker takes no stop signal of its own
    # (it inherited the campaign's handlers): SIGTERM ends it at once, SIGINT to the group passes it by.
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    scope = meter.execution if meter else nullcontext
    for backend in backends.values():  # What a framework sets up on its first run, outside every budget.
        getattr(backend, "warm", lambda: None)()
    while True:
        try:
            name, case, analysis, timeout, stall = receive(channel)
        except (EOFError, OSError):
            return
        try:
            if meter is not None:  # Native module loading, outside the execution's budget and its deadline.
                getattr(meter, "prepare", lambda: None)()
                send(channel, READY)
            observation = observe(backends[name], case, analysis, timeout, scope=scope, stall=stall)
            # Each execution's own arcs, so that judging one case never hides arcs another case reaches.
            arcs = meter.executed() if meter else {}
            # Work the execution left running, which only a fresh worker is rid of.
            retire = getattr(backends[name], "abandoned", lambda: False)()
        except Exception:  # Framework code runs inside `observe`, which catches what it raises.
            send(channel, (HarnessFault(traceback.format_exc()), {}))
            continue
        try:
            send(channel, (observation, arcs, retire))
        except Exception as exc:  # A value the framework produced that cannot leave the process.
            send(channel, (Observation("schema_violation", error=Failure(
                "Worker", f"the observation cannot leave the worker: {exc!r}", "", []),
                failed_call=observation.failed_call, config=observation.config), arcs, retire))


# --- The checking process: workers started, asked and replaced; suspects confirmed ------------------------------------

def framework(waits) -> tuple:
    """Where a stall waits in framework code: α-Smith's own frames, such as a bridge reading the process
    that runs a framework, cannot tell one hang from another."""
    return tuple(where for where in waits if not where[0].startswith("agentsmith/"))


class Workers:
    def __init__(self, backends, meter=None, confirm=True, confirmation_share=1.0):
        self.backends, self.meter, self.confirm = {b.name: b for b in backends}, meter, confirm
        # A confirmation starts only while confirmations so far took at most this share of the time
        # since the workers started; a suspect met beyond it stays inconclusive, so a recurring hang
        # cannot consume a whole campaign. The bound is checked before each confirmation, so their
        # time stays within the share plus the one confirmation that may cross it.
        self.confirmation_share, self.started, self.confirming = confirmation_share, monotonic(), 0.0
        self.unconfirmed = 0  # Suspects left inconclusive by that bound.
        # A stall waiting where RECURRING hangs of the framework already waited is not repeated either: it
        # stays inconclusive, so a recurring deadlock costs its short first attempts only.
        self.hangs: Counter = Counter()  # Confirmed hangs, by framework and where both attempts waited in it.
        self.recurring = 0  # Stalls not repeated for that reason.
        self.process = self.channel = self.scratch = None
        self.executions = 0  # Executions performed, repetitions included.
        self.incidents: list[dict] = []  # Lost workers, with the requests involved, each replayable.
        self.previous = None  # The last request the live worker answered: (backend, case).

    def observe(self, name, case, analysis, timeout, stall=None) -> tuple[Observation, dict]:
        """The judged observation of one execution, and the coverage arcs its attempts reached."""
        first, arcs = self.attempt(name, case, analysis, timeout, stall)
        if first.status not in SUSPECT or not self.confirm:  # Unconfirmed, a suspect stays inconclusive.
            return first, arcs
        place = (name, framework(first.waits))
        if place[1] and self.hangs[place] >= RECURRING:
            self.recurring += 1
            return first, arcs
        if self.confirming > self.confirmation_share * (monotonic() - self.started):
            self.unconfirmed += 1
            return first, arcs
        budget, began = max(CONFIRMATION, timeout), monotonic()
        try:
            confirming, more = self.attempt(name, case, analysis, budget, stall=budget / 2)
        finally:
            self.confirming += monotonic() - began
        if place[1] and confirming.status == "stalled" and framework(confirming.waits) == place[1]:
            self.hangs[place] += 1
        earlier = (*first.earlier, first.status, *confirming.earlier)
        return replace(confirming, earlier=earlier), merged(arcs, more)

    def attempt(self, name, case, analysis, timeout, stall=None) -> tuple[Observation, dict]:
        """One execution in a live worker.

        Sending, waiting and receiving the whole answer share one deadline, which starts once a measuring
        worker has loaded its meter's modules, and every lost
        worker is an incident kept with the request it had answered and the one it was serving,
        both replayable. A worker found dead before a request died after answering the previous
        one. A worker lost while serving is replaced and the request repeated once: a loss that
        repeats is this execution's crash; one that does not stays in the repetition's record
        of earlier attempts ("lost").
        """
        earlier, retire = (), ()
        for repeated in (False, True):
            if self.process is not None and not self.process.is_alive():
                self.lost(None)
            if self.process is None:
                self.start()
            self.executions += 1
            try:
                send(self.channel, (name, case, analysis, timeout, stall), monotonic() + MARGIN)
                answer = receive(self.channel, monotonic() + PREPARATION) if self.meter is not None else READY
                if answer == READY:  # Otherwise the worker failed while it loaded, and this is its answer.
                    answer = receive(self.channel, monotonic() + 2 * timeout + MARGIN)
                observation, arcs, *retire = answer
                self.previous = (name, case)  # Only a request the worker answered.
            except TimeoutError:  # Before OSError, of which it is a kind.
                observation, arcs = Observation("timeout", error=Failure(
                    "Worker", "the worker's answer did not arrive in time", "", [])), {}
            except (EOFError, OSError):
                code = self.lost((name, case))
                if not repeated:
                    earlier = ("lost",)
                    continue
                observation, arcs = Observation("unexpected_exception", error=Failure(
                    "Worker", f"the worker exited with code {code}", "", [])), {}
            except Exception as exc:  # A whole answer that cannot be rebuilt here; the channel stays in step.
                observation, arcs = Observation("schema_violation", error=Failure(
                    "Worker", f"the worker's answer cannot be read: {exc!r}", "", [])), {}
            if isinstance(observation, HarnessFault):
                self.stop()
                raise observation
            if observation.status in SUSPECT or self.meter is not None or any(retire):
                # Suspects may leave blocked threads, as may a run the framework could not close. Measured
                # runs are fresh too: background work from an earlier successful run must never supply
                # another case's coverage feedback.
                self.stop()
            return replace(observation, earlier=(*earlier, *observation.earlier)), arcs

    def lost(self, during) -> int | None:
        """Discard a lost worker, recorded with the request it had answered and the one it was serving."""
        after, code = self.previous, self.discard()
        self.incidents.append({"after": described(after), "during": described(during), "exit_code": code})
        return code

    def discard(self) -> int | None:
        """Remove a lost worker: a bounded wait for its own exit and exit code, then a kill."""
        self.process.join(EXIT_GRACE)
        code = self.process.exitcode
        self.stop()
        return code

    def start(self):
        # A fork copies only the calling thread, so a lock another thread holds stays held in the
        # worker forever. The checking process runs no framework code; threads left by earlier
        # in-process executions (closing thread pools) get a moment to end before forking.
        deadline = monotonic() + QUIESCENCE
        for thread in threading.enumerate():
            if thread is not threading.current_thread():
                thread.join(max(0.0, deadline - monotonic()))
        if threading.active_count() > 1:
            raise RuntimeError(f"cannot fork a worker beside {threading.active_count() - 1} live threads")
        self.channel, child = socket.socketpair()
        self.scratch = tempfile.mkdtemp(prefix="agentsmith-worker-")
        # Removed with the worker, and at the latest when its owner is gone or the process ends.
        self.sweep = finalize(self, shutil.rmtree, self.scratch, ignore_errors=True)
        try:
            PARENT_CHANNELS.add(self.channel)
            self.process = multiprocessing.get_context("fork").Process(
                target=serve, args=(child, tuple(PARENT_CHANNELS), self.backends, self.meter, self.scratch, os.getpid()),
                daemon=True)
            self.process.start()
        except BaseException:
            self.stop()  # Roll back partial startup, including interruption after the worker starts.
            raise
        finally:
            child.close()

    def stop(self):
        try:
            if self.process is not None and self.process.pid is not None:
                self.process.kill()
                self.process.join(EXIT_GRACE)
        finally:
            if self.channel is not None:
                self.channel.close()
            if self.scratch is not None:
                self.sweep()
            self.process = self.channel = self.previous = self.scratch = None  # A new worker has answered nothing yet.


def described(request):
    return request and {"backend": request[0], "case": request[1].to_dict()}


def merged(arcs: dict, more: dict) -> dict:
    return {path: arcs.get(path, set()) | more.get(path, set()) for path in arcs.keys() | more.keys()}
