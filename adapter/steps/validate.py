"""Step: run checks on the mesh and record the results. Never changes the geometry."""
from __future__ import annotations

from adapter.interfaces import StepFailed
from adapter.mesh import Mesh
from adapter.registry import build, register


@register("step", "validate")
class Validate:
    """Runs each check in `checks` (names, or dicts with parameters) and logs what they measured.

    on_fail  "error": stop this case when a check fails (use after fixes: the mesh must be good now)
             "warn":  record the failure and continue (use before fixes: documents the problem)
    label    optional name for this run of checks in the report, e.g. "before" / "after"
    """

    def __init__(self, checks: list, on_fail: str = "error", label: str = ""):
        if on_fail not in ("error", "warn"):
            raise ValueError(f"on_fail must be 'error' or 'warn', got {on_fail!r}")
        if not checks:
            raise ValueError("validate needs at least one check")
        self.checks = [(spec if isinstance(spec, str) else spec["type"], build("check", spec)) for spec in checks]
        self.on_fail = on_fail
        self.label = label

    def apply(self, mesh: Mesh) -> Mesh:
        results = {name: check.measure(mesh) for name, check in self.checks}
        problems = [f"{name}: {r.problem}" for name, r in results.items() if not r.passed]
        entry = {"kind": "step", "type": "validate", "label": self.label, "passed": not problems,
                 "problems": problems,
                 "checks": {name: {"passed": r.passed, **r.details} for name, r in results.items()}}
        mesh = mesh.logged(entry)
        if problems and self.on_fail == "error":
            raise StepFailed("; ".join(problems), mesh)
        return mesh
