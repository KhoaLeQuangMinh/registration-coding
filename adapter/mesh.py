"""The one object every part of the adapter passes around."""
from __future__ import annotations

import dataclasses

import numpy as np


@dataclasses.dataclass(frozen=True, eq=False)
class Mesh:
    """A triangle surface of one object (e.g. the liver) of one case (e.g. patient 01).

    Rules that every source, step and target can rely on:
      - `vertices` are always in METRES.
      - `transform` maps the source file's frame to the current frame. Every step that moves the mesh updates it.
      - A Mesh is never modified: steps return a new one (`replace`, `logged`). Its arrays are read-only.
    """

    case: str
    name: str
    vertices: np.ndarray                      # (N, 3) float, metres
    faces: np.ndarray                         # (M, 3) int, indices into vertices
    transform: np.ndarray = dataclasses.field(default_factory=lambda: np.eye(4))
    log: tuple[dict, ...] = ()                # what each part did or found, in order; becomes the report

    def __post_init__(self):
        vertices = np.array(self.vertices, dtype=float)
        faces = np.array(self.faces, dtype=np.int64)
        transform = np.array(self.transform, dtype=float)
        if vertices.ndim != 2 or vertices.shape[1] != 3:
            raise ValueError(f"vertices must be (N, 3), got {vertices.shape}")
        if faces.ndim != 2 or faces.shape[1] != 3:
            raise ValueError(f"faces must be (M, 3) triangles, got {faces.shape}")
        if faces.size and (faces.min() < 0 or faces.max() >= len(vertices)):
            raise ValueError("faces refer to vertices that do not exist")
        if transform.shape != (4, 4):
            raise ValueError(f"transform must be 4 x 4, got {transform.shape}")
        for field, array in (("vertices", vertices), ("faces", faces), ("transform", transform)):
            array.flags.writeable = False
            object.__setattr__(self, field, array)
        object.__setattr__(self, "log", tuple(self.log))

    def replace(self, **changes) -> Mesh:
        """A copy with some fields changed."""
        return dataclasses.replace(self, **changes)

    def logged(self, entry: dict) -> Mesh:
        """A copy with one more log entry."""
        return self.replace(log=self.log + (entry,))

    def __repr__(self) -> str:
        return f"Mesh(case={self.case!r}, name={self.name!r}, {len(self.vertices)} vertices, {len(self.faces)} faces)"
