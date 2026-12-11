# α-Smith

α-Smith tests agent frameworks. Guided by a contract system, it synthesizes well-formed workflows in a unified workflow language, together with their inputs, and runs each test case through the native APIs of a framework. Three oracles judge each run: crash detection, a liveness check, and a differential oracle that checks both the result and the execution against a reference semantics. Model nodes are part of the language and their replies are scripted inputs, so no language model or network service takes part in a run.

| Name | Framework | Version | Options |
|---|---|---|---|
| `langgraph` | LangGraph | 1.2.18 | 28 |
| `langgraphjs` | LangGraph.js | 1.5.3 | 24 |
| `microsoft` | Microsoft Agent Framework | 1.23.0 | 18 |
| `adk` | Google ADK | 2.13.0 | 24 |
| `llamaindex` | LlamaIndex Workflows | 2.26.1 | 20 |
| `crewai` | CrewAI Flows | 1.15.28 | 16 |
| `mastra` | Mastra | 1.80.0 | 26 |

Options are the ways a framework offers to build and run a workflow, such as its authoring API, run API and checkpointer. A test case fixes each of them. The framework-specific conditions, defined in `src/agentsmith/specs/core.py`, exclude the few compositions that a framework handles differently from the reference by design.

## Setup

Python 3.12, [uv](https://docs.astral.sh/uv/), and Node 22 for LangGraph.js, Mastra and the coverage of JavaScript. Every dependency is pinned: in `requirements.lock`, in `requirements-crewai.lock` for CrewAI, whose dependencies conflict with those of the other frameworks, and in each `package-lock.json`.

```sh
uv venv -p python3.12 .venv && uv pip sync -p .venv/bin/python requirements.lock
uv pip install -p .venv/bin/python --no-deps -e .
uv venv -p python3.12 .venv-crewai && uv pip sync -p .venv-crewai/bin/python requirements-crewai.lock
uv pip install -p .venv-crewai/bin/python --no-deps -e .
(cd src/agentsmith/backends/langgraphjs/js && npm ci)
(cd src/agentsmith/backends/mastra/js && npm ci)
(cd src/agentsmith/coverage && npm ci)
```

The commands below use `.venv`, or `.venv-crewai` for CrewAI. `python -m pytest tests` runs the tests in either environment and skips the frameworks that it does not install.

## Use

```sh
agentsmith catalog langgraph                          # components, options and known defects
agentsmith generate langgraph --seed 42               # one test case with its inferred contracts
agentsmith --corpus OUT run langgraph --max-seconds 3600   # a campaign, which ends with its report
agentsmith --corpus OUT condense --seed 1             # the report again, from another draw
agentsmith --corpus OUT replay langgraph TEST.json
agentsmith export langgraph TEST.json --out application.py
agentsmith coverage langgraph --kind contexts --tests TEST.json...
```

A command writes its results to the folder given by `--corpus` (`corpus` by default) or the file given by `--out`, and removes what it puts in the temporary directory. CrewAI itself keeps a key under the home directory once it is imported.

**A campaign** (`run`) generates and runs test cases until `--max-seconds` or `--max-cases` and writes to the folder given by `--corpus`, which must be new or empty. Every `--interval` seconds (60 by default), it prints a line on standard error with the time and the counts so far. Attempt i draws its decisions from `Random(start_seed + i)`, so a campaign is determined by its framework, seed and arguments, and `--first-attempt a --max-cases n` runs attempts a to a + n − 1 again. `--no-conditions` runs without the framework-specific conditions.

**The verdict** of a test case is `passed`; `finding`, where the result or the execution departs from the reference; `crash`; `hang`; `inconclusive`, where an execution ran out of time without a repeated stall; or `invalid`, where the reference itself cannot run the workflow within its contracts, for instance because its arithmetic leaves the value range, so no framework runs it.

**The report**, `condensed.tsv` in the folder of a campaign, is its result: for each signature, the first test case met and two drawn at random. A signature groups failing test cases by verdict and by how and where the run failed. It is not a bug, since one bug can show under several signatures and one signature can hold several bugs. A campaign writes the report when it ends and prints where it is, with the number of test cases run, their verdicts and the number of signatures. `condense` writes it again: from another draw (`--seed`), with another number of test cases per signature (`--keep`), or for a campaign that was archived or killed. The draw is seeded by `--seed` (0 in a campaign), the folder name and the signature, so the same folder always yields the same report.

**The details** stay in the same folder: `summary.json`, the full record, rewritten every `--interval` seconds with the arguments, versions, attempts, verdicts and signatures; one folder `finding-<signature>` per signature, which holds each distinct failing test case and, in `seen`, how often the signature was met and its first test case; and `stderr.log`, with what the frameworks themselves print as they run.

**A replay** (`replay`) runs a saved test case on the reference and on the framework, prints both observations and the verdict, adds on standard error how the run departs from the reference, and exits with 1 unless the verdict is `passed`.

**An export** (`export`) writes a saved test case as an application of the framework, built with its native APIs under the options that the test case fixes, so that a failure can be read, run and reported without α-Smith. The application is in Python, or in JavaScript for LangGraph.js and Mastra. Since Node resolves packages from the location of a file, a JavaScript application is written and run beside the packages of its framework (`--out src/agentsmith/backends/<framework>/js/application.mjs`). It ends by printing what it observed beside what the reference gives and by asserting that the two are equal. Its first lines state what the tool observed when it ran the test case, which also covers a crash, a hang, or a failure that only the checks inside a run reveal. An application has no time bound of its own.

**Coverage** (`coverage`) of the code of a framework comes in two kinds: statement coverage (`--kind statements`, all seven frameworks), measured with coverage.py and Istanbul, and context coverage (`--kind contexts`, the five frameworks in Python), which counts each edge from one statement to the next once for every chain of calls that leads to it. Each saved test case runs once, within `--timeout` (120 seconds by default). What counts as the code of each framework is listed in `src/agentsmith/backends/catalog.py`. Istanbul measures JavaScript by rewriting the packages of a framework with counters, so it works on a copy of the tool and leaves the packages that campaigns run on untouched:

```sh
rsync -a --exclude node_modules ./ ../tool-coverage/
node src/agentsmith/coverage/instrument.mjs src/agentsmith/backends/langgraphjs/js/node_modules \
    ../tool-coverage/src/agentsmith/backends/langgraphjs/js/node_modules langgraphjs
cd ../tool-coverage && PYTHONPATH=src agentsmith coverage langgraphjs --kind statements --tests TEST.json...
```

## Configuration of the experiments

Every campaign in the experiments runs with

```sh
agentsmith --corpus OUT run FRAMEWORK --start-seed SEED --max-seconds SECONDS \
    --max-nodes 30 --max-invocations 5 --require-model --timeout 10 --stall-window 2
```

and the defaults otherwise. A workflow has at most 30 nodes and contains a model node, a test case makes up to 5 calls, an execution has 10 seconds, and 2 seconds without CPU progress make it suspect. A suspect execution is repeated once in a fresh process with 60 seconds, and a stall that repeats is a hang. In RQ3, `n10` and `n60` set `--max-nodes` to 10 and 60, and `no-conditions` adds `--no-conditions`.

## Known defects

Each backend lists the known defects of its framework that would otherwise end or stall a large share of test cases, each a bug that α-Smith found and reported. In the versions before the fix, a campaign steers a test case away from a listed defect, under another value of one option or by drawing the workflow again.

| Framework | Issue | The defect | A campaign instead |
|---|---|---|---|
| LangGraph | [#9280](https://github.com/langchain-ai/langgraph/issues/9280) | A Functional API run deadlocks once its waiting tasks hold every slot of `max_concurrency` or of the thread pool. | Runs without a limit of 1, and draws again a workflow whose waiting tasks would exceed the slots. |
| LangGraph | [#9394](https://github.com/langchain-ai/langgraph/issues/9394) | A synchronous stream that waits for its output in a task of its own deadlocks under a `max_concurrency` of 1. | Runs without the limit. |
| LangGraph | [#9478](https://github.com/langchain-ai/langgraph/issues/9478) | Resuming a retried subgraph continues the attempt that failed and discards the answer to the pause of the retried attempt. | A model inside a retried body that handles a failure asks no approval of its tool calls. |
| LangGraph.js | [#3194](https://github.com/langchain-ai/langgraphjs/issues/3194) | Under the Functional API with breakpoints after each task, the entrypoint stops at its first task call and leaves nothing to continue. | Breaks before each task. |
| CrewAI | [#8971](https://github.com/crewAIInc/crewAI/issues/8971) | A flow persistence written to the documented interface of CrewAI cannot be restored from. | The persistence of the application also names its own class, under which CrewAI then finds it. |

`--avoid none` runs every test case as generated, and `--avoid ISSUE...` (such as `langgraph#9280`) avoids only the named defects.

## A test case

A test case is a JSON object with a workflow and an input:

```
case
├── program
│   ├── schema     the fields of the initial state with their types (int, bool, str)
│   └── root       the workflow: a tree of nodes {op, params, children, uid}
└── inputs
    ├── calls      the initial state of each call, 1 to 5
    ├── replies    per interacting node, the replies of its environment, in order
    ├── config     the options of the framework
    └── resumes    how often a failed call is resumed, 0 to 2
```

The `uid` of a node is its path from the root (`r`, `r.0`, `r.0.1`). The language has 12 atoms (`add`, `assign`, `render`, `length`, `put`, `get`, `invoke`, `store`, `fail`, `flaky`, `request`, `model`) and 9 composites (`sequence`, `choice`, `repeat`, `loop`, `parallel`, `map`, `retry`, `recover`, `subgraph`). The paper names four of them differently: agent (`model`), seq (`sequence`), par (`parallel`) and sub (`subgraph`).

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
  protocol.py       the checks of the events of a run against the workflow
  oracles.py        the verdict over the observations of the reference and the framework
  runner.py         one test case through the reference and the framework
  isolation.py      executions in disposable worker processes; the confirmation of hangs
  fuzzing/          the campaign and its diagnostics
  coverage/         the coverage meters
  artifacts.py      saved test cases, signatures, the environment record
  cli.py            the commands
tests/              the tests; scenarios/ holds test cases of known issues that they replay
```
