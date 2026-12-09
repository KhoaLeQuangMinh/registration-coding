"""Check: how many triangles cut through other triangles of the same surface (open3d)."""
from __future__ import annotations

import numpy as np
import open3d as o3d

from adapter.interfaces import CheckResult
from adapter.mesh import Mesh
from adapter.registry import register


@register("check", "self_intersections")
class SelfIntersections:
    """Passes when at most `max_fraction` of the triangles intersect another one (0: none allowed).

    Triangles that only share a corner or an edge do not count. Takes a few seconds on a 100k-triangle mesh.
    """

    def __init__(self, max_fraction: float = 0.0):
        if not 0 <= max_fraction <= 1:
            raise ValueError(f"max_fraction must be between 0 and 1, got {max_fraction}")
        self.max_fraction = max_fraction

    def measure(self, mesh: Mesh) -> CheckResult:
        surface = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.array(mesh.vertices)),   # open3d needs
                                            o3d.utility.Vector3iVector(mesh.faces.astype(np.int32)))  # writable copies
        pairs = np.asarray(surface.get_self_intersecting_triangles())
        count = len(np.unique(pairs)) if len(pairs) else 0
        fraction = count / len(mesh.faces) if len(mesh.faces) else 0.0
        details = {"intersecting_triangles": count, "percent": round(100 * fraction, 2)}
        if fraction <= self.max_fraction:
            return CheckResult(passed=True, details=details)
        return CheckResult(passed=False, details=details,
                           problem=f"{count} triangles ({100 * fraction:.1f}%) intersect other triangles")
