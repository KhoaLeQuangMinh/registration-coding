"""The four kinds of parts the adapter is built from. Each has exactly one method.

The runner only knows these interfaces, never the concrete classes. To add a capability, write a new class in the
matching folder (sources/, steps/, checks/, targets/) and register it; nothing else changes.
"""
from __future__ import annotations

from collections.abc import Collection, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from adapter.mesh import Mesh


class Source(Protocol):
    """Finds input meshes and converts them to Mesh (metres). `cases`, when given, limits which cases are read."""

    def load(self, cases: Collection[str] | None = None) -> Iterable[Mesh]: ...


class Step(Protocol):
    """Checks or changes one thing. Must return a Mesh (the same one if it changes nothing)."""

    def apply(self, mesh: Mesh) -> Mesh: ...


@dataclass(frozen=True)
class CheckResult:
    passed: bool
    details: dict = field(default_factory=dict)      # measurements, shown in the report
    problem: str = ""                                 # one line saying what is wrong, when not passed


class Check(Protocol):
    """Measures one property of a mesh. Never changes it. Run by the `validate` step."""

    def measure(self, mesh: Mesh) -> CheckResult: ...


class Target(Protocol):
    """Writes a Mesh in the format one consumer expects. Built with `out_dir`, the folder to write into."""

    def write(self, mesh: Mesh) -> Path: ...


class StepFailed(Exception):
    """Raised by a step that cannot continue. Carries the mesh as it was, so its log still reaches the report."""

    def __init__(self, message: str, mesh: Mesh):
        super().__init__(message)
        self.mesh = mesh
