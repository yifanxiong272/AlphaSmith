"""Linux lifetime guarantees, including a Node loop that cannot react to stdin closing."""

import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from agentsmith import processes


pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux parent-death signals")


def running(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


def until(predicate):
    deadline = time.monotonic() + 10
    while not predicate() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert predicate()


def test_owned_exec_preserves_arguments_and_exit_code():
    result = subprocess.run(processes.owned([sys.executable, "-c",
        "import sys; print(sys.argv[1]); sys.exit(3)", "argument with spaces"]), capture_output=True, text=True)
    assert (result.returncode, result.stdout) == (3, "argument with spaces\n")


def test_a_child_whose_owner_already_died_never_starts_its_command(tmp_path):
    command = processes.owned([sys.executable, "-c", "from pathlib import Path; Path('started').touch()"])
    command[3] = str(os.getpid() + 1_000_000_000)  # A parent different from this still-live process.
    assert subprocess.run(command, cwd=tmp_path).returncode == -signal.SIGKILL
    assert not (tmp_path / "started").exists()


@pytest.mark.skipif(not shutil.which("node"), reason="Node is not installed")
@pytest.mark.parametrize("victim", ["owner", "worker"])
def test_a_spinning_node_dies_with_its_worker_or_campaign(tmp_path, victim):
    (tmp_path / "server.mjs").write_text("""
import fs from 'node:fs';
import readline from 'node:readline';
readline.createInterface({ input: process.stdin }).on('line', () => {
  fs.writeFileSync('node.pid', String(process.pid));
  while (true) {}
});
process.stdin.on('end', () => process.exit(0));
""")
    owner = subprocess.Popen([sys.executable, "-c", """
from pathlib import Path
import time
from agentsmith.isolation import Workers
from agentsmith.backends.langgraphjs.bridge import Bridge
class Backend:
    name = 'spinning'
    def warm(self):
        Bridge(Path.cwd()).call('spin', lambda _: None)
workers = Workers([Backend()])
workers.start()
Path('worker.pid').write_text(str(workers.process.pid))
while True:
    time.sleep(1)
"""], cwd=tmp_path, start_new_session=True, env={**os.environ, "TMPDIR": str(tmp_path)})  # Killed, it sweeps nothing.
    try:
        until(lambda: all((path := tmp_path / f"{name}.pid").exists() and path.read_text().isdigit()
                          for name in ("node", "worker")))
        worker, node = (int((tmp_path / f"{name}.pid").read_text()) for name in ("worker", "node"))
        assert running(worker) and running(node)
        os.kill(owner.pid if victim == "owner" else worker, signal.SIGKILL)
        until(lambda: not running(worker) and not running(node))
    finally:
        owner.kill()
        owner.wait(timeout=10)
        for name in ("worker", "node"):
            if (path := tmp_path / f"{name}.pid").exists():
                pid = int(path.read_text())
                if running(pid):
                    os.kill(pid, signal.SIGKILL)
