"""Definitions that an exported Python application may hold, whatever its framework.

This file is not run by the tool. `export.py` copies from it the definitions that an application uses, and gives
`REPLIES` the replies of the test case and `SEED` the test case's own value.
"""
# ruff: noqa: F401

import asyncio
import functools
import hashlib
import inspect
import json
import time

REPLIES: dict = {}  # What the environment answers each node, in order, cycling.
seen: dict = {}  # The replies each node consumed.


class Failure(Exception):
    """A failure that the workflow raises by design, named after the node that raises it."""


def reply(uid):
    """A node's next reply: its k-th interaction with the environment gets its k-th reply."""
    seen[uid] = seen.get(uid, 0) + 1
    return REPLIES[uid][(seen[uid] - 1) % len(REPLIES[uid])]


def joined(branches, written):
    """A parallel's state from its branches' states: of each branch the fields that it writes (`written`, in the
    branches' order); no branch changes the other fields."""
    state = dict(branches[0])
    for branch, fields in zip(branches, written):
        state.update({field: branch[field] for field in fields})
    return state


class ToolFailure(Exception):
    """A tool that fails on its arguments; the agent loop answers it to the model as an error result."""


def failed():
    raise ToolFailure()


SEED = ""  # Fixes the waits of this application's schedule.
RUNS: dict = {}  # How often a node ran on a state.


def wait(uid, state):
    """A short wait before a node runs, so that tasks interleave differently: fixed by the node, its state and how
    often it ran on that state."""
    key = f"{SEED}:{uid}:{json.dumps(state, sort_keys=True)}"
    RUNS[key] = RUNS.get(key, 0) + 1
    return (0.0, 0.0, 0.001, 0.003, 0.01)[hashlib.sha256(f"{key}:{RUNS[key]}".encode()).digest()[0] % 5]


def slowed(cls, *writes):
    """A storage class on slow storage: each of its writes first waits, asleep on its thread or, for a coroutine,
    on its event loop."""
    def slow(write):
        if inspect.iscoroutinefunction(write):
            async def waited(self, *args, **kwargs):
                await asyncio.sleep(0.002)
                return await write(self, *args, **kwargs)
        else:
            def waited(self, *args, **kwargs):
                time.sleep(0.002)
                return write(self, *args, **kwargs)
        return functools.wraps(write)(waited)
    return type(f"Slow{cls.__name__}", (cls,), {name: slow(getattr(cls, name)) for name in writes})
