"""Check: the surface is closed (watertight), so it can be filled with tetrahedra for simulation."""
from __future__ import annotations

from adapter import geometry
from adapter.interfaces import CheckResult
from adapter.mesh import Mesh
from adapter.registry import register


@register("check", "closed")
class Closed:
    """Passes when no edge borders a hole and no edge is shared by more than two triangles."""

    def measure(self, mesh: Mesh) -> CheckResult:
        rims = geometry.boundary_edges(mesh.faces)
        tangled = geometry.non_manifold_edges(mesh.faces)
        holes = geometry.count_groups(rims)
        details = {"holes": holes, "hole_rim_edges": len(rims), "non_manifold_edges": len(tangled)}
        if holes == 0 and len(tangled) == 0:
            details["volume_ml"] = round(geometry.enclosed_volume(mesh.vertices, mesh.faces) * 1e6, 1)
            return CheckResult(passed=True, details=details)
        problems = []
        if holes:
            problems.append(f"{holes} hole(s) ({len(rims)} rim edges)")
        if len(tangled):
            problems.append(f"{len(tangled)} edge(s) shared by more than two triangles")
        return CheckResult(passed=False, details=details, problem="not closed: " + ", ".join(problems))
