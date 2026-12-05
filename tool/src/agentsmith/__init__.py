"""Typed, spec-driven workflow generation and differential correctness testing."""

from .analysis import analyze
from .backends.reference import ReferenceBackend
from .contracts import Contract, Type
from .generation import generate
from .ir import Case, Context, Node, OpSpec
from .runner import Runner


__all__ = ["Contract", "Type", "Case", "Context", "Node", "OpSpec", "analyze", "generate", "ReferenceBackend", "Runner"]
