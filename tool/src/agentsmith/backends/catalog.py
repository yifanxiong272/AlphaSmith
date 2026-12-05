"""Select frameworks; their native bindings determine which components they execute."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from ..contracts import INT64, require, use_ints
from ..ir import Registry, under


@dataclass(frozen=True)
class Project:
    backend: Callable
    # Named path prefixes select the coverage manifest from these installed distributions.
    packages: tuple[str, ...] = ()
    scopes: dict[str, tuple[str, ...]] = field(default_factory=dict)
    javascript: bool = False


JAVASCRIPT = json.loads(Path(__file__).with_name("javascript_coverage.json").read_text())


# Backends import their framework lazily, so a command imports only the selected frameworks.
def _langgraph():
    from .langgraph import LangGraphBackend
    return LangGraphBackend()


def _microsoft():
    from .microsoft import MicrosoftBackend
    return MicrosoftBackend()


def _adk():
    from .adk import AdkBackend
    return AdkBackend()


def _langgraphjs():
    from .langgraphjs import LangGraphJSBackend
    return LangGraphJSBackend()


def _llamaindex():
    from .llamaindex import LlamaIndexBackend
    return LlamaIndexBackend()


def _crewai():
    from .crewai import CrewAIBackend
    return CrewAIBackend()


def _mastra():
    from .mastra import MastraBackend
    return MastraBackend()


PROJECTS = {
    "langgraph": Project(
        _langgraph,
        packages=("langgraph", "langgraph-checkpoint", "langgraph-prebuilt", "langchain-core", "langchain"),
        scopes={"langgraph": ("langgraph/",),  # Includes channels, types and internal scheduling helpers.
                "langgraph.graph": ("langgraph/graph/",), "langgraph.func": ("langgraph/func/",),
                "langgraph.pregel": ("langgraph/pregel/",),
                "langgraph.store": ("langgraph/store/",), "langgraph.cache": ("langgraph/cache/",),
                "langgraph.checkpoint": ("langgraph/checkpoint/",),
                "langgraph.prebuilt": ("langgraph/prebuilt/",), "langchain_core": ("langchain_core/",),
                "langchain.agents": ("langchain/agents/",)},
    ),
    "microsoft": Project(
        _microsoft, packages=("agent-framework-core",),
        scopes={"microsoft": ("agent_framework/",), "microsoft.workflows": ("agent_framework/_workflows/",)},
    ),
    "adk": Project(
        _adk, packages=("google-adk",),
        # The mechanisms the backend maps; ADK's integrations, CLI and evaluation are excluded.
        scopes={"adk.workflow": ("google/adk/workflow/",), "adk.flows": ("google/adk/flows/",),
                "adk.agents": ("google/adk/agents/",),
                "adk.models": ("google/adk/models/base_llm.py", "google/adk/models/llm_request.py",
                               "google/adk/models/llm_response.py"),
                "adk.runtime": ("google/adk/runners.py", "google/adk/sessions/", "google/adk/events/"),
                "adk.tools": ("google/adk/tools/function_tool.py", "google/adk/tools/base_tool.py",
                              "google/adk/tools/tool_context.py")},
    ),
    "langgraphjs": Project(_langgraphjs, javascript=True,
                           scopes={name: tuple(paths) for name, paths in JAVASCRIPT["langgraphjs"]["scopes"].items()}),
    "mastra": Project(_mastra, javascript=True,
                      scopes={name: tuple(paths) for name, paths in JAVASCRIPT["mastra"]["scopes"].items()}),
    "llamaindex": Project(
        _llamaindex, packages=("llama-index-workflows", "llama-index-core"),
        scopes={"llamaindex.workflows": ("workflows/",), "llamaindex.agent": ("llama_index/core/agent/",),
                "llamaindex.tools": ("llama_index/core/tools/",),
                "llamaindex.llms": ("llama_index/core/llms/", "llama_index/core/base/llms/"),
                "llamaindex.storage": ("llama_index/core/storage/kvstore/",)},
    ),
    "crewai": Project(
        _crewai, packages=("crewai",),
        # The mechanisms the backend maps: flows, their state and events, and the agent loop of model nodes.
        scopes={"crewai.flow": ("crewai/flow/",), "crewai.state": ("crewai/state/",),
                "crewai.events": ("crewai/events/",), "crewai.tools": ("crewai/tools/",),
                "crewai.agent": ("crewai/agent/", "crewai/agents/", "crewai/experimental/agent_executor.py",
                                 "crewai/hooks/"),
                "crewai.llms": ("crewai/llms/base_llm.py",)},
    ),
}


def select(projects: tuple[str, ...], universal: Registry):
    """Backends, and the components of `universal` that all of them execute natively, under the
    framework-specific conditions that any of them needs: a workflow on which each framework agrees with the
    reference is one on which they all agree with it, and with each other."""
    require(bool(projects) and len(projects) == len(set(projects)), "select one or more distinct projects")
    require(all(project in PROJECTS for project in projects), f"unknown projects: {projects}")
    backends = tuple(PROJECTS[project].backend() for project in projects)
    every = frozenset(item.name for spec in universal.values() for item in spec.conditions)
    for backend in backends:
        require(getattr(backend, "conditions", every) <= every, f"unknown conditions of {backend.name}")
    registry = under({name: spec for name, spec in universal.items()
                      if all(name in backend.bindings for backend in backends)},
                     frozenset().union(*(getattr(backend, "conditions", every) for backend in backends)))
    require(bool(registry), "selected projects have no common executable operators")
    use_ints(integers(backends))
    return backends, registry


def integers(backends) -> range:
    """The integers every backend stores exactly: 64-bit, unless a backend narrows them (`ints`)."""
    ints = [getattr(backend, "ints", INT64) for backend in backends]
    return range(max(item[0] for item in ints), min(item[-1] for item in ints) + 1)


def mappings(backend, registry: Registry):
    return {name: f"{binding.__module__}.{binding.__name__}"
            for name, binding in backend.bindings.items() if name in registry}
