"""Source: mesh files found by a path pattern, one file per case."""
from __future__ import annotations

import glob
import re
from collections.abc import Collection, Iterator

from adapter.mesh import Mesh
from adapter.mesh_io import read_surface
from adapter.registry import register
from adapter.units import to_metres


@register("source", "mesh_files")
class MeshFiles:
    """Every file matching `pattern` becomes one Mesh.

    pattern  path with one `{case}` placeholder, which becomes the case id, e.g.
             "dataset/liver-registration/{case}/model/reconstructed_mesh_world_m.obj"
    units    the files' length unit: "m", "cm" or "mm"
    name     what the meshes are, e.g. "liver"
    """

    def __init__(self, pattern: str, units: str, name: str):
        if pattern.count("{case}") != 1:
            raise ValueError(f"pattern must contain exactly one {{case}}: {pattern!r}")
        self.pattern = pattern
        self.scale = to_metres(units)
        self.units = units
        self.name = name
        before, after = pattern.split("{case}")
        self._case_regex = re.compile(re.escape(before) + r"(?P<case>[^/]+)" + re.escape(after) + r"\Z")

    def load(self, cases: Collection[str] | None = None) -> Iterator[Mesh]:
        paths = sorted(glob.glob(self.pattern.replace("{case}", "*")))
        if not paths:
            raise FileNotFoundError(f"no files match {self.pattern!r}")
        for path in paths:
            case = self._case_regex.match(path)["case"]
            if cases is not None and case not in cases:
                continue
            vertices, faces = read_surface(path)
            yield Mesh(
                case=case,
                name=self.name,
                vertices=vertices * self.scale,
                faces=faces,
                log=({"kind": "source", "type": "mesh_files", "path": path, "units": self.units,
                      "vertices": len(vertices), "faces": len(faces)},),
            )
