"""Check: the mesh is a single connected piece (no loose fragments)."""
from __future__ import annotations

from adapter import geometry
from adapter.interfaces import CheckResult
from adapter.mesh import Mesh
from adapter.registry import register


@register("check", "one_piece")
class OnePiece:
    def measure(self, mesh: Mesh) -> CheckResult:
        pieces = geometry.count_pieces(mesh.faces)
        if pieces == 1:
            return CheckResult(passed=True, details={"pieces": 1})
        return CheckResult(passed=False, details={"pieces": pieces}, problem=f"{pieces} separate pieces, expected 1")
