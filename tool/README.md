# α-Smith

α-Smith tests agent frameworks with generated workflows. Guided by a contract system, it synthesizes a well-formed workflow in a unified workflow language, together with its inputs. It then runs this test case through the native APIs of a framework. Three oracles judge the run: crash detection, a liveness check, and a differential oracle that compares both the result and the execution with a reference semantics.

A run needs no language model or network service. Workflows can contain model nodes, but the replies of the model are scripted as part of the input.

The commands refer to a framework by its name in this table:

| Name | Framework | Version | Options |
|---|---|---|---|
| `langgraph` | LangGraph | 1.2.18 | 28 |
| `langgraphjs` | LangGraph.js | 1.5.3 | 24 |
| `microsoft` | Microsoft Agent Framework | 1.23.0 | 18 |
| `adk` | Google ADK | 2.13.0 | 24 |
| `llamaindex` | LlamaIndex Workflows | 2.26.1 | 20 |
| `crewai` | CrewAI Flows | 1.15.28 | 16 |
| `mastra` | Mastra | 1.80.0 | 26 |

An option is a choice that a framework offers for building or running a workflow, such as the authoring API, the run API or the checkpointer. Every test case sets all options of its framework.

By design, a framework may handle a few compositions of components differently from the reference. The framework-specific conditions in `src/agentsmith/specs/core.py` exclude them, so that these differences are not reported as bugs.

## Setup

You need Python 3.12 and [uv](https://docs.astral.sh/uv/). LangGraph.js, Mastra and the coverage of JavaScript code also need Node 22. CrewAI gets its own environment, because its dependencies conflict with those of the other frameworks. All dependencies are pinned in the two requirements files and in each `package-lock.json`.

```sh
# every Python framework except CrewAI
uv venv -p python3.12 .venv && uv pip sync -p .venv/bin/python requirements.lock
uv pip install -p .venv/bin/python --no-deps -e .

# CrewAI
uv venv -p python3.12 .venv-crewai && uv pip sync -p .venv-crewai/bin/python requirements-crewai.lock
uv pip install -p .venv-crewai/bin/python --no-deps -e .

# LangGraph.js, Mastra, and the coverage of JavaScript code
(cd src/agentsmith/backends/langgraphjs/js && npm ci)
(cd src/agentsmith/backends/mastra/js && npm ci)
(cd src/agentsmith/coverage && npm ci)
```

Activate `.venv` before you use the commands below, or `.venv-crewai` for CrewAI. To check the installation, run `python -m pytest tests`. It skips the frameworks that are not installed in the environment.

## Commands

```sh
agentsmith catalog langgraph                               # list components, options and known defects
agentsmith generate langgraph --seed 42                    # print one test case with its inferred contracts
agentsmith --corpus OUT run langgraph --max-seconds 3600   # run a campaign
agentsmith --corpus OUT condense --seed 1                  # write the report again, with another seed
agentsmith --corpus OUT replay langgraph TEST.json         # replay a saved test case
agentsmith export langgraph TEST.json --out application.py # turn a saved test case into an application
agentsmith coverage langgraph --kind contexts --tests TEST.json...   # measure coverage
```

Results go to the folder given by `--corpus` (`corpus` by default) or to the file given by `--out`. α-Smith removes its temporary files. CrewAI itself stores a key under the home directory when it is imported.

### Run a campaign

`run` starts a campaign, which generates and runs test cases until it reaches `--max-seconds` or `--max-cases`. The folder given by `--corpus` must be new or empty. Every 60 seconds (`--interval`), the campaign prints the time and the counts so far.

A campaign can be repeated, since its framework, seed and arguments determine which test cases it generates. Attempt i uses the seed `--start-seed` + i, so `--first-attempt a --max-cases n` repeats only the n attempts from a on. `--no-conditions` turns off the framework-specific conditions.

Each test case gets one of these verdicts:

| Verdict | Meaning |
|---|---|
| `passed` | The run agrees with the reference. |
| `finding` | The result or the execution differs from the reference. |
| `crash` | The framework raises an exception of its own, or its process dies. |
| `hang` | The run stalls, and stalls again when it is repeated in a fresh process. |
| `inconclusive` | The run stalls or runs out of time, but no repeated stall confirms a hang. |
| `invalid` | The reference itself cannot run the workflow, for example because a number leaves the value range. |

The exit code of `run` is 0 only if every verdict is `passed`.

### Read the report

When a campaign ends, it reports its failing test cases in `condensed.tsv`.

A campaign can find thousands of failing test cases, and many of them repeat the same failure. The report therefore groups them by signature, which combines the verdict with how and where the run failed. It covers every signature, with up to three test cases for each, so that all of them can be inspected by hand.

Different bugs can fail in the same way and share a signature, so one test case per signature would not be enough. The report lists the first one found, which shows when the failure first appeared, and two more drawn at random, which can reveal other bugs. The random draw favors no test case. It is also seeded, so the same folder and seed always give the same report.

`condense` writes the report again, with another draw (`--seed`) or with more test cases per signature (`--keep`). It also writes the report of a campaign that was killed.

Besides the report, the folder of a campaign contains:

- `finding-<signature>/`: all distinct failing test cases of a signature, including those that the report does not list. Its file `seen` tells how often the signature occurred and which test case showed it first.
- `summary.json`: the full record, with the arguments, versions, verdicts and signatures. It is updated during the campaign.
- `stderr.log`: what the frameworks print while they run.

### Replay a test case

`replay` runs a saved test case on the reference and on the framework. It prints the full record as JSON on standard output, and the verdict and the difference from the reference on standard error. It exits with 1 unless the verdict is `passed`. The test case of a [known defect](#known-defects) also needs `--avoid none`.

### Export a test case

`export` writes a saved test case as a standalone application, which uses only the native APIs of the framework. The failure can then be read, run and reported without α-Smith. The application is a Python file, or a JavaScript file for LangGraph.js and Mastra. Node looks for packages from the folder of the file, so write a JavaScript application next to the packages of its framework, as in `--out src/agentsmith/backends/langgraphjs/js/application.mjs`.

The application ends by printing what it observed and what the reference gives, and asserts that they are equal. This assertion cannot show every failure, such as one that only a check during the run reveals. The first lines of the file therefore state what α-Smith observed. The application has no time limit, so one that hangs must be stopped by hand.

### Measure coverage

`coverage` runs each saved test case once, for at most 120 seconds (`--timeout`), and measures the code of the framework that it covers. There are two kinds:

- `--kind statements`: statement coverage, for all seven frameworks.
- `--kind contexts`: context-sensitive edge coverage, for the five Python frameworks. It counts a step from one statement to the next once for every distinct call stack.

`src/agentsmith/backends/catalog.py` lists what counts as the code of each framework.

To measure JavaScript code, Istanbul adds counters to the packages of the framework. Use a copy of the tool for this, so that campaigns keep running on the original packages:

```sh
rsync -a --exclude node_modules ./ ../tool-coverage/
node src/agentsmith/coverage/instrument.mjs src/agentsmith/backends/langgraphjs/js/node_modules \
    ../tool-coverage/src/agentsmith/backends/langgraphjs/js/node_modules langgraphjs
cd ../tool-coverage && PYTHONPATH=src agentsmith coverage langgraphjs --kind statements --tests TEST.json...
```

## Known defects

Some bugs that α-Smith found occur so often that they would end or stall many test cases before these reach other bugs. By default, α-Smith therefore avoids the bugs in this table. It either changes the setting that triggers the bug, or discards the workflow and generates a new one.

| Framework | Issue | What goes wrong | How α-Smith avoids it |
|---|---|---|---|
| LangGraph | [#9280](https://github.com/langchain-ai/langgraph/issues/9280) | Under the Functional API, a run deadlocks when its waiting tasks take every slot of `max_concurrency` or of the thread pool. | Never sets `max_concurrency` to 1, and generates a new workflow if the waiting tasks need more slots than there are. |
| LangGraph | [#9394](https://github.com/langchain-ai/langgraph/issues/9394) | With a `max_concurrency` of 1, a synchronous stream deadlocks if it waits for its output in a task of its own. | Removes the limit. |
| LangGraph | [#9478](https://github.com/langchain-ai/langgraph/issues/9478) | When a retried subgraph pauses and is resumed, LangGraph continues the attempt that failed and discards the answer to the pause. | Turns off the approval of tool calls if a model node is inside a retry that handles a failure. |
| LangGraph.js | [#3194](https://github.com/langchain-ai/langgraphjs/issues/3194) | Under the Functional API with breakpoints after each task, the entrypoint stops at its first task call and leaves nothing to continue. | Sets the breakpoints before each task. |
| CrewAI | [#8971](https://github.com/crewAIInc/crewAI/issues/8971) | CrewAI cannot restore a flow from a persistence that is written to its documented interface. | Also gives the persistence the name of its class, by which CrewAI then finds it. |

This also applies to a replay. To replay the test case of a bug in the table, turn the avoidance off with `--avoid none`:

```sh
agentsmith --corpus OUT replay langgraph ../rq2/tests/langgraph-9394.json --avoid none
```

To avoid only some of these bugs, name them, as in `--avoid langgraph#9280`.

## A test case

A test case is a JSON object with a workflow and its inputs:

```
case
├── program
│   ├── schema     the fields of the initial state with their types (int, bool, str)
│   └── root       the workflow: a tree of nodes {op, params, children, uid}
└── inputs
    ├── calls      the initial state of each call, 1 to 5
    ├── replies    the replies that each interacting node receives, in order
    ├── config     the options of the framework
    └── resumes    how often a failed call is resumed, 0 to 2
```

The `uid` of a node is its path from the root, such as `r`, `r.0` or `r.0.1`. Its `op` is one of 21 components:

- 12 atoms: `add`, `assign`, `render`, `length`, `put`, `get`, `invoke`, `store`, `fail`, `flaky`, `request`, `model`
- 9 composites: `sequence`, `choice`, `repeat`, `loop`, `parallel`, `map`, `retry`, `recover`, `subgraph`

The paper uses other names for four of them: agent (`model`), seq (`sequence`), par (`parallel`) and sub (`subgraph`).

## Configuration of the experiments

Every campaign in the paper uses this command, with the defaults for all other arguments:

```sh
agentsmith --corpus OUT run FRAMEWORK --start-seed SEED --max-seconds SECONDS \
    --max-nodes 30 --max-invocations 5 --require-model --timeout 10 --stall-window 2
```

- A workflow has at most 30 nodes, at least one of them a model node.
- A test case calls its workflow up to 5 times.
- An execution has 10 seconds. If it runs out of time, or makes no CPU progress for 2 seconds, it is repeated once in a fresh process with 60 seconds. A repeated stall is a hang.

In RQ3, `n10` and `n60` set `--max-nodes` to 10 and 60, and `no-conditions` adds `--no-conditions`.

## Code

```
src/agentsmith/
  contracts.py      types, schemas and contracts (I, O, E, R, D)
  ir.py             the language as data: a test case, and the form of a component specification
  specs/core.py     the 21 components: parameters, inference rules, framework-specific conditions
  analysis.py       contract inference, validity of a test case, what a run of a workflow may do
  generation.py     contract-guided construction of workflows, and their inputs
  tools.py          the tool programs that `invoke` and model nodes call
  models.py         model nodes: agents, scripted replies, the answer a run must give
  functions.py      the functions of the computing atoms, shared by the backends
  backends/
    reference.py    the reference semantics
    native.py       shared by the backends: contract checks, perturbed schedules, scripted models
    catalog.py      the frameworks, their measured code, the selection of components and conditions
    <framework>/    the lowering and driver of a framework (for those in Node: bridge.py and js/server.mjs)
  execution.py      one execution within a budget, and its observation
  events.py         the trace of an execution: its calls, its nodes and their inputs
  protocol.py       the checks of the events of a run against the workflow
  oracles.py        the verdict over the observations of the reference and the framework
  runner.py         one test case through the reference and the framework
  isolation.py      executions in disposable worker processes; the confirmation of hangs
  processes.py      worker processes that end with the process that started them
  fuzzing/          the campaign and its diagnostics
  coverage/         the coverage meters
  export.py         a test case as a standalone application; export_parts.* hold the definitions it copies
  artifacts.py      saved test cases, signatures, the environment record
  cli.py            the commands
tests/              the tests; scenarios/ holds test cases of known issues that they replay
```
