"""Step: close the surface by patching its holes (pymeshfix). Existing vertices do not move."""
from __future__ import annotations

import numpy as np
import pymeshfix

from adapter import geometry
from adapter.interfaces import StepFailed
from adapter.mesh import Mesh
from adapter.registry import register


@register("step", "fill_holes")
class FillHoles:
    """Patches every hole with new triangles.

    max_hole_perimeter_mm  refuse (stop this case) when a hole's rim is longer than this: a large missing region
                           should be looked at, not silently invented. None: patch any size.

    pymeshfix also merges vertices that sit at exactly the same place and renumbers vertices; no vertex moves, so the
    transform is unchanged. A mesh without holes is passed through untouched.
    """

    def __init__(self, max_hole_perimeter_mm: float | None = None):
        if max_hole_perimeter_mm is not None and max_hole_perimeter_mm <= 0:
            raise ValueError(f"max_hole_perimeter_mm must be positive, got {max_hole_perimeter_mm}")
        self.max_hole_perimeter_mm = max_hole_perimeter_mm

    def apply(self, mesh: Mesh) -> Mesh:
        perimeters_mm = [p * 1000 for p in geometry.hole_perimeters(mesh.vertices, mesh.faces)]
        entry = {"kind": "step", "type": "fill_holes", "hole_perimeters_mm": [round(p, 1) for p in perimeters_mm]}
        if not perimeters_mm:
            return mesh.logged({**entry, "holes_filled": 0})
        if self.max_hole_perimeter_mm is not None and perimeters_mm[0] > self.max_hole_perimeter_mm:
            raise StepFailed(f"fill_holes: a hole's rim is {perimeters_mm[0]:.0f} mm, longer than the allowed "
                             f"{self.max_hole_perimeter_mm:.0f} mm", mesh.logged({**entry, "holes_filled": 0}))

        fixer = pymeshfix.PyTMesh()
        fixer.set_quiet(True)
        fixer.load_array(np.ascontiguousarray(mesh.vertices), np.ascontiguousarray(mesh.faces, dtype=np.int32))
        filled = fixer.fill_small_boundaries(nbe=0, refine=True)
        vertices, faces = fixer.return_arrays()
        return mesh.replace(vertices=vertices, faces=faces).logged({
            **entry, "holes_filled": filled,
            "vertices": [len(mesh.vertices), len(vertices)], "faces": [len(mesh.faces), len(faces)],
        })
