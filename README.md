# α-Smith

α-Smith fuzzes agent frameworks at the workflow level. It synthesizes workflows in a unified workflow language, guided by a contract system that keeps them well formed. It then runs each workflow through the native APIs of a framework and checks the run against a reference semantics. This repository contains the tool and the evaluation data of the paper *α-Smith: Workflow-Level Fuzzing for Agent Frameworks*.

## Frameworks

α-Smith supports seven agent frameworks. The table gives the version used in the experiments and the number of bugs found in each framework.

| Framework | Language | Version | Bugs |
|---|---|---:|---:|
| [LangGraph](https://github.com/langchain-ai/langgraph) | Python | 1.2.18 | 27 |
| [Microsoft Agent Framework](https://github.com/microsoft/agent-framework) | Python | 1.23.0 | 9 |
| [Google ADK](https://github.com/google/adk-python) | Python | 2.13.0 | 8 |
| [LlamaIndex Workflows](https://github.com/run-llama/workflows-py) | Python | 2.26.1 | 9 |
| [CrewAI Flows](https://github.com/crewAIInc/crewAI) | Python | 1.15.28 | 18 |
| [LangGraph.js](https://github.com/langchain-ai/langgraphjs) | TypeScript | 1.5.3 | 19 |
| [Mastra](https://github.com/mastra-ai/mastra) | TypeScript | 1.80.0 | 18 |

## Setup

You need Python 3.12 and [uv](https://docs.astral.sh/uv/). These commands install α-Smith with every Python framework except CrewAI:

```bash
cd tool
uv venv -p python3.12 .venv && uv pip sync -p .venv/bin/python requirements.lock
uv pip install -p .venv/bin/python --no-deps -e . && source .venv/bin/activate
```

CrewAI needs a separate environment, and LangGraph.js and Mastra need Node 22. [`tool/README.md`](tool/README.md) explains how to set them up and describes every command.

## Example

This command runs a ten-minute fuzzing campaign on LangGraph and prints its progress every minute:

```bash
agentsmith --corpus out run langgraph --max-seconds 600
```

At the end, the campaign writes a report to `out/condensed.tsv`, which lists test cases for every distinct failure. The folder `out/` also holds all failing test cases and the full record of the campaign.

Every saved test case can be replayed. For example, in bug `langgraph-18`, a subgraph compiled with `checkpointer=True` returns the output of its previous run. The replay shows that LangGraph returns -43 for `x3`, while the reference gives -25:

```bash
$ agentsmith --corpus out replay langgraph ../rq2/tests/langgraph-18.json > replay.json
verdict: finding
langgraph: output_mismatch
observed: {"outputs": [{"flag": true, "text": " ", "x": 0, "x2": -9223372036854775808, "x3": -43}], "failure": null, "replies": {}, "heap": []}
expected: {"outputs": [{"flag": true, "text": " ", "x": 0, "x2": -9223372036854775808, "x3": -25}], "failure": null, "replies": {}, "heap": []}
```

The same test case is also available as a plain LangGraph application, which runs without α-Smith:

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
| [`rq1/`](rq1) | The 24-hour campaigns of α-Smith, LogicHunter and Fuzz4All, and the coverage that they reach |
| [`rq2/`](rq2) | The 108 bugs, each with a test case that reveals it and the same test case as a standalone application |
| [`rq3/`](rq3) | The ablation: random generation, no framework-specific conditions, and other workflow sizes |

Test cases are JSON files. [`tool/README.md`](tool/README.md#a-test-case) describes their format.

<details><summary><b>rq1</b></summary>

- `alpha-smith/campaigns/<framework>.tar.gz`: all failing test cases of the campaign on a framework, grouped by signature, that is, by the verdict and by how and where the run failed.
- `alpha-smith/triaged.tsv`: the 620 failing test cases that α-Smith reports, with the bugs that each reveals. [`tool/README.md`](tool/README.md#read-the-report) explains how they are selected, here with the seed 20261111.
- `alpha-smith/runs.tsv`: the framework version, duration, maximum workflow size and number of generated test cases of each campaign.
- `logichunter/`, `fuzz4all/`: the same data for the two baselines. `reported/` holds their reported test cases, and `runs.tsv` also gives the cost of their model calls. Bugs that are not in `rq2/bugs.tsv` continue its numbering.
- `coverage/statement-coverage.tsv`: the statement coverage of each technique over time. Coverage rises fastest in the first seconds of a campaign, so for α-Smith we measured these seconds separately, one test case at a time.
- `coverage/edge-coverage.tsv`: the number of full-context edges covered by up to 1,000 randomly drawn test cases of each technique, on each Python framework.
- `coverage/executed-statements.tsv.gz`: the number of statements that each test case executes, on each Python framework.

</details>

<details><summary><b>rq2</b></summary>

- `bugs.tsv`: the 108 bugs, 89 of them new. For each bug, it gives the status, how the bug was detected, the size of the workflow that reveals it, and the framework version to replay it on. New bugs also have a consequence, which is their type in the paper. Issue numbers, titles and links are left out for anonymous review.
- `tests/`: one test case for each bug.
- `applications/`: the same test cases as standalone applications, written by `agentsmith export`.
- `real_model.py`, `real-model/`: a check that runs the test cases with a real language model instead of scripted replies, and its results with DeepSeek-V4.

The verdict in `bugs.tsv` is `crash`, `hang` or, for a silent failure, `finding`. The oracle of a silent failure is the check that reveals it: `result differential` for result-level checking, or `execution check` for execution-level checking.

To replay a test case, use the framework version given in `bugs.tsv`. Some bugs do not show in every replay. Nine of them depend on timing. Another, `crewai-16`, is hidden by `crewai-17`, and we found it only after fixing `crewai-17` locally.

To run a JavaScript application, put it in a folder whose `node_modules` contains the framework, and run it with `node`.

</details>

<details><summary><b>rq3</b></summary>

- `construction/`: contract-guided construction compared with random generation, which the files call `rejection`. Each ran five times for 30 seconds per framework. The folder holds the valid workflows, and `runs.tsv` gives the number of workflows made and how many of them are valid. `generate.py` runs the comparison.
- `n30/`: α-Smith with the same setting as in RQ1, that is, at most 30 nodes per workflow.
- `n10/`, `n60/`: the same, but with at most 10 and 60 nodes per workflow.
- `no-conditions/`: the same as `n30/`, but without the framework-specific conditions. Its `triaged.tsv` also names the condition that a reported test case violates, and its `runs.tsv` counts all test cases that violate one.

The last four settings each ran three times on every framework, for four hours per run. Their folders have the same layout as `rq1/alpha-smith/`, and the seed of their reports is 20261115. Inside the archives, the campaign folders of `n30` are named `base`, and those of `no-conditions` are named `no-admissibility`.

</details>
