"""JS coverage preserves fixed denominators, per-execution deltas and the difference between zero and missing."""

import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentsmith.coverage.javascript import JsCoverage


@pytest.fixture
def meter(tmp_path):
    modules = tmp_path / "node_modules"
    modules.mkdir()
    (modules / ".coverage-manifest.json").write_text(json.dumps({
        "framework": "fixture", "scopes": {"fixture": ["package/"]},
        "files": {"package/one.js": {"statements": [0, 1, 2], "branches": [[0, 2]]},
                  "package/unloaded.js": {"statements": [0], "branches": []}}}))
    return JsCoverage("fixture", SimpleNamespace(here=tmp_path), {"fixture": ("package/",)})


def test_js_zero_coverage_is_measured_but_a_lost_answer_is_not(meter):
    meter.last = {}
    meter.merge(meter.executed())
    assert meter.unmeasured == 0 and meter.snapshot()["all"]["covered_arcs"] == 0
    meter.last = None
    meter.merge(meter.executed())
    assert meter.unmeasured == 1


def test_js_deltas_unite_without_changing_unloaded_denominators(meter):
    meter.last = {"package/one.js": {"statements": [0, 1], "branches": [[0, 0]]}}
    meter.merge(meter.executed())
    assert meter.checkpoint() == {"package/one.js": {"lines": [0, 1], "branches": [[0, 0]]}}
    meter.last = {"package/one.js": {"statements": [1, 2], "branches": [[0, 0], [0, 1]]}}
    meter.merge(meter.executed())
    assert meter.checkpoint() == {"package/one.js": {"lines": [2], "branches": [[0, 1]]}}
    assert meter.checkpoint() == {}
    assert meter.snapshot(detail=True)["scopes"]["all"] == {
        "statements": 4, "covered_statements": 3, "covered_arcs": 5, "branches": 2, "covered_branches": 2}


@pytest.mark.parametrize("hits", [
    {"other.js": {"statements": [], "branches": []}},
    {"package/one.js": {"statements": [10], "branches": []}},
    {"package/one.js": {"statements": [], "branches": [[0, 2]]}},
])
def test_js_refuses_hits_outside_its_manifest(meter, hits):
    meter.last = hits
    with pytest.raises(ValueError, match="outside the manifest"):
        meter.executed()


def test_js_records_preload_failures_separately_from_execution_coverage(meter):
    meter.last = {}
    meter.preload_failures = {"package/unloaded.js"}
    meter.merge(meter.executed())
    assert meter.snapshot()["preload_failures"] == ["package/unloaded.js"]
    assert meter.snapshot()["all"]["covered_arcs"] == 0 and meter.unmeasured == 0


def test_real_instrumentation_excludes_loading_resets_counts_and_preserves_linked_source(tmp_path):
    """Use Istanbul and Node on tiny packages: no framework's optional imports or timing obscure the boundary."""
    from agentsmith.backends.langgraphjs.bridge import Bridge, JsError

    src = Path(__file__).parents[1] / "src"
    instrument = src / "agentsmith/coverage/instrument.mjs"
    if not shutil.which("node") or not (instrument.parent / "node_modules/istanbul-lib-instrument").exists():
        pytest.skip("Node and the measurement tool's npm ci are needed")
    profile = json.loads((src / "agentsmith/backends/javascript_coverage.json").read_text())["langgraphjs"]
    original, linked, deployment = (tmp_path / name for name in ("original", "linked", "deployment"))
    for path in (original, linked, deployment):
        path.mkdir()
    code = 'globalThis.loaded = true; export function probe(value) { if (value) return 1; throw Error("expected"); }'
    packages = {}
    for name in profile["packages"]:
        package = original / name
        package.mkdir(parents=True)
        (package / "package.json").write_text(json.dumps({"name": name, "version": "1.0.0", "type": "module"}))
        (package / "index.js").write_text(code)
        packages["node_modules/" + name] = {"version": "1.0.0"}
    lock = json.dumps({"packages": packages})
    (linked / "node_modules").symlink_to(original, target_is_directory=True)
    (linked / "package-lock.json").write_text(lock)
    (deployment / "package-lock.json").write_text(lock)
    subprocess.run(["node", str(instrument), str(linked / "node_modules"), str(deployment / "node_modules")], check=True)
    assert all((original / name / "index.js").read_text() == code for name in profile["packages"])
    assert not (deployment / "node_modules").is_symlink()
    collector = (src / "agentsmith/backends/coverage.mjs").as_uri()
    (deployment / "server.mjs").write_text(f'''
import readline from "node:readline";
import {{ prepareCoverage, takeCoverage }} from {json.dumps(collector)};
const ops = {{ coverage_prepare: prepareCoverage, coverage: takeCoverage,
  probe: async (args) => (await import("./node_modules/@langchain/langgraph/index.js")).probe(args.value) }};
readline.createInterface({{ input: process.stdin }}).on("line", async (line) => {{
  const args = JSON.parse(line);
  let reply;
  try {{ reply = {{ id: args.id, result: await ops[args.op](args) }}; }}
  catch (error) {{ reply = {{ id: args.id, error: {{ name: error.name, message: error.message }} }}; }}
  process.stdout.write(JSON.stringify(reply) + "\\n");
}});
''')
    bridge = Bridge(deployment)
    meter = JsCoverage("langgraphjs", bridge, {name: tuple(paths) for name, paths in profile["scopes"].items()})
    try:
        meter.preload()
        meter.prepare()
        with meter.execution():
            pass
        assert meter.last == {}  # Loading all four modules counts nothing.
        with meter.execution():
            assert bridge.call("probe", lambda _: None, value=True) == 1
        meter.merge(meter.executed())
        first = meter.checkpoint()
        assert list(first) == ["@langchain/langgraph/index.js"]
        with pytest.raises(JsError, match="expected"), meter.execution():
            bridge.call("probe", lambda _: None, value=False)
        meter.merge(meter.executed())
        assert meter.checkpoint()  # Failure paths still count.
        with meter.execution():
            pass
        assert meter.last == {}  # No counters from either earlier execution.
        with meter.execution():
            bridge.stop()
        meter.merge(meter.executed())
        assert meter.unmeasured == 1
    finally:
        bridge.stop()
