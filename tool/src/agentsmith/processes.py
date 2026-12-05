"""On Linux, a worker or native child must die with its owner, even when stuck in native code.

The exec helper runs in a fresh interpreter: a Python preexec_fn could deadlock on a lock held by
another thread at fork. The kernel's parent-death signal survives exec and needs no event loop.
"""

import ctypes
import os
import signal
import sys
from pathlib import Path


def die_with_parent(parent: int):
    if sys.platform == "linux":
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))
        # The owner may have died before prctl was installed; there is then no future signal.
        if os.getppid() != parent:
            os.kill(os.getpid(), signal.SIGKILL)


def owned(command: list[str]) -> list[str]:
    """Exec a native child tied to this process's lifetime; elsewhere, retain explicit cleanup."""
    if sys.platform == "linux":
        return [sys.executable, "-S", str(Path(__file__).resolve()), str(os.getpid()), *command]
    return command


if __name__ == "__main__":
    die_with_parent(int(sys.argv[1]))
    os.execvp(sys.argv[2], sys.argv[2:])
