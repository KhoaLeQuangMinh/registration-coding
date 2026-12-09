"""Step: turn the mesh so its axes match the consumer's (e.g. so gravity pulls the right way)."""
from __future__ import annotations

import numpy as np

from adapter.mesh import Mesh
from adapter.registry import register

AXES = {"x": 0, "y": 1, "z": 2}


@register("step", "orient")
class Orient:
    """Rotates about the origin by saying where each source axis should point.

    axes  e.g. {x: +x, y: -z, z: +y}: source +x stays +x, source +y becomes -z, source +z becomes +y.
          Must be a rotation: each output axis used once, and no mirroring (a mirrored liver is a different liver).

    The rotation is added to the mesh's transform, so the report says exactly how to map results back.
    """

    def __init__(self, axes: dict):
        if set(axes) != set(AXES):
            raise ValueError(f"axes must say where x, y and z go, got {sorted(axes)}")
        rotation = np.zeros((3, 3))
        for source, goes_to in axes.items():
            goes_to = str(goes_to).strip()
            if len(goes_to) != 2 or goes_to[0] not in "+-" or goes_to[1] not in AXES:
                raise ValueError(f"axes: {source} -> {goes_to!r}; use +x, -x, +y, -y, +z or -z")
            rotation[AXES[goes_to[1]], AXES[source]] = 1.0 if goes_to[0] == "+" else -1.0
        if not np.allclose(np.abs(rotation).sum(axis=1), 1):
            raise ValueError(f"axes: two source axes point the same way: {axes}")
        if np.linalg.det(rotation) < 0:
            raise ValueError(f"axes {axes} would mirror the mesh; flip the sign of one axis")
        self.axes = {k: str(v).strip() for k, v in axes.items()}
        self.rotation = rotation

    def apply(self, mesh: Mesh) -> Mesh:
        step = np.eye(4)
        step[:3, :3] = self.rotation
        return mesh.replace(vertices=mesh.vertices @ self.rotation.T, transform=step @ mesh.transform).logged(
            {"kind": "step", "type": "orient", "axes": self.axes, "rotation": self.rotation})
