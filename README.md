# α-Smith

α-Smith fuzzes agent frameworks at the workflow level. It synthesizes workflows in a unified workflow language, guided by a contract system that keeps them well formed, runs each through the native APIs of a framework, and checks the run against a reference semantics. This repository holds α-Smith and the data of its evaluation in the paper *α-Smith: Workflow-Level Fuzzing for Agent Frameworks*.

## Frameworks

| Framework | Language | Version | Bugs |
|---|---|---:|---:|
| [LangGraph](https://github.com/langchain-ai/langgraph) | Python | 1.2.18 | 27 |
| [Microsoft Agent Framework](https://github.com/microsoft/agent-framework) | Python | 1.23.0 | 9 |
| [Google ADK](https://github.com/google/adk-python) | Python | 2.13.0 | 8 |
| [LlamaIndex Workflows](https://github.com/run-llama/workflows-py) | Python | 2.26.1 | 9 |
| [CrewAI Flows](https://github.com/crewAIInc/crewAI) | Python | 1.15.28 | 18 |
| [LangGraph.js](https://github.com/langchain-ai/langgraphjs) | TypeScript | 1.5.3 | 19 |
| [Mastra](https://github.com/mastra-ai/mastra) | TypeScript | 1.80.0 | 18 |

## Build

Requires Python 3.12, [uv](https://docs.astral.sh/uv/), and Node 22 for LangGraph.js and Mastra.

```bash
cd tool
uv venv -p python3.12 .venv && uv pip sync -p .venv/bin/python requirements.lock
uv pip install -p .venv/bin/python --no-deps -e . && source .venv/bin/activate
```

[`tool/README.md`](tool/README.md) covers CrewAI, which has an environment of its own, the frameworks in Node, and every command.

## Example

Fuzz LangGraph for ten minutes. The campaign prints a line of progress every minute and ends with its report, `out/condensed.tsv`, which lists the distinct failures it found with test cases that reveal each. The details, every failing test case and the full record of the campaign, stay in `out/`:

```bash
agentsmith --corpus out run langgraph --max-seconds 600
```

Bug `langgraph-18`: a subgraph compiled with `checkpointer=True` returns the output of its previous run. Its test case replays on the reference and on LangGraph, with the full record in `replay.json`:

```bash
$ agentsmith --corpus out replay langgraph ../rq2/tests/langgraph-18.json > replay.json
verdict: finding
langgraph: output_mismatch
observed: {"outputs": [{"flag": true, "text": " ", "x": 0, "x2": -9223372036854775808, "x3": -43}], "failure": null, "replies": {}, "heap": []}
expected: {"outputs": [{"flag": true, "text": " ", "x": 0, "x2": -9223372036854775808, "x3": -25}], "failure": null, "replies": {}, "heap": []}
```

The same test case as a plain LangGraph application, which runs without α-Smith:

```bash
$ python ../rq2/applications/langgraph-18.py
observed: {"outputs": [{"flag": true, "text": " ", "x": 0, "x2": -9223372036854775808, "x3": -43}], "failure": null, "replies": {}, "heap": []}
expected: {"outputs": [{"flag": true, "text": " ", "x": 0, "x2": -9223372036854775808, "x3": -25}], "failure": null, "replies": {}, "heap": []}
Traceback (most recent call last):
  ...
AssertionError: the run differs from the expected one
```

## Data

| Path | Contents |
|---|---|
| [`frameworks.tsv`](frameworks.tsv) | The frameworks under test: packages, size and popularity |
| [`rq1/`](rq1) | 24-hour campaigns of α-Smith, LogicHunter and Fuzz4All, and the coverage of their test cases |
| [`rq2/`](rq2) | The 108 bugs, a test case that reveals each, and that test case as a standalone application |
| [`rq3/`](rq3) | Contract-guided construction against random generation, and runs with other workflow sizes and without the framework-specific conditions |

Test cases are JSON files, described in [`tool/README.md`](tool/README.md).

<details><summary><b>rq1</b></summary>

- `alpha-smith/campaigns/<framework>.tar.gz`: every failing test case of the campaign, grouped by signature, that is, by verdict and by where the run failed. A signature is not a bug.
- `alpha-smith/runs.tsv`: the version, duration, workflow size and generated test cases of each campaign.
- `alpha-smith/triaged.tsv`: the 620 reported test cases, the earliest and two drawn at random of each signature (`agentsmith condense --seed 20261111`), with the bugs that each reveals.
- `logichunter/`, `fuzz4all/`: the same for the baselines, with their reported test cases in `reported/` and the cost of their model calls in `runs.tsv`. Bugs there that `rq2/bugs.tsv` does not list are numbered after those it lists.
- `coverage/statement-coverage.tsv`: the statement coverage of each technique over time. Campaigns of α-Smith record their progress only at intervals, while coverage rises fastest in the first seconds, so those seconds are replayed test case by test case and joined to the replay of the rest.
- `coverage/edge-coverage.tsv`: the full-context edges covered as up to 1,000 randomly drawn test cases of each technique accumulate, on each Python framework.
- `coverage/executed-statements.tsv.gz`: the statements that each test case run on a Python framework executes.

</details>

<details><summary><b>rq2</b></summary>

- `bugs.tsv`: the 108 bugs, 89 of them new, with their status, verdict, oracle, consequence, workflow size, and the framework version on which the selected test case reveals the bug. A silent failure has the verdict `finding`; its oracle is the checking that reveals it, `result differential` (result-level) or `execution check` (execution-level). The consequence of a new bug is its type. Issue numbers, titles and links are left out for anonymous review.
- `tests/`: the selected test case of each bug.
- `applications/`: each selected test case as an application of its framework (`.mjs` for LangGraph.js and Mastra), written by `agentsmith export`.
- `patches/`: timing-only changes that make five timing-dependent bugs show in every replay, and the condition that `crewai-16` needs.
- `real_model.py`, `real-model/`: the check that replaces the scripted models of each test case with a real language model, and its results with DeepSeek-V4.

A test case replays with the framework in the version that `bugs.tsv` gives. Some replay only with `--avoid none`, which turns off the steering away from known framework defects. Nine bugs depend on timing and show in some replays only. A JavaScript application runs with `node` from a folder whose `node_modules` holds its framework.

</details>

<details><summary><b>rq3</b></summary>

- `construction/`: the valid workflows that contract-guided construction and random generation (`rejection`) make by `generate.py` in the same time, five 30-second runs per framework. `runs.tsv` gives the time, the workflows made and the valid ones.
- `n30/`, `n10/`, `n60/`, `no-conditions/`: four-hour runs on each framework, three repetitions each, in the form of `rq1/alpha-smith/` (`condense --seed 20261115`): `n30` with the configuration of α-Smith, `n10` and `n60` with workflows of at most 10 and 60 nodes, and `no-conditions` without the framework-specific conditions. In the archives, the campaign folders of `n30` and `no-conditions` are named `base` and `no-admissibility`. In `no-conditions`, `triaged.tsv` names the condition that each reported test case violates, and `runs.tsv` counts the violating test cases of each run.

</details>
