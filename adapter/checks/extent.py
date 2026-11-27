"""Check: the object's size is plausible. Catches wrong units (a 1000x error) before they reach a simulation."""
from __future__ import annotations

from adapter import geometry
from adapter.interfaces import CheckResult
from adapter.mesh import Mesh
from adapter.registry import register


@register("check", "extent")
class Extent:
    """Passes when the longest side of the bounding box lies within [min_m, max_m] metres."""

    def __init__(self, min_m: float, max_m: float):
        if not 0 < min_m < max_m:
            raise ValueError(f"need 0 < min_m < max_m, got {min_m}, {max_m}")
        self.min_m, self.max_m = min_m, max_m

    def measure(self, mesh: Mesh) -> CheckResult:
        size = geometry.extent(mesh.vertices)
        longest = float(size.max())
        details = {"size_m": [round(float(s), 4) for s in size]}
        if self.min_m <= longest <= self.max_m:
            return CheckResult(passed=True, details=details)
        return CheckResult(passed=False, details=details,
                           problem=f"longest side {longest:.4g} m is outside [{self.min_m}, {self.max_m}] m")
