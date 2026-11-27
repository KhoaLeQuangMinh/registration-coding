"""Small made-up meshes for the adapter tests (no patient data needed)."""
from pathlib import Path

import numpy as np
import pytest

from adapter.mesh import Mesh

# Unit cube, triangles facing outwards.
CUBE_VERTICES = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                          [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=float)
CUBE_FACES = np.array([[0, 2, 1], [0, 3, 2],      # bottom
                       [4, 5, 6], [4, 6, 7],      # top
                       [0, 1, 5], [0, 5, 4],      # front
                       [3, 7, 6], [3, 6, 2],      # back
                       [0, 4, 7], [0, 7, 3],      # left
                       [1, 2, 6], [1, 6, 5]])     # right


def cube(size_m=0.1, case="c1", name="liver") -> Mesh:
    """Closed cube with sides of size_m metres."""
    return Mesh(case=case, name=name, vertices=CUBE_VERTICES * size_m, faces=CUBE_FACES)


def open_cube(size_m=0.1, case="c1", name="liver") -> Mesh:
    """Cube with one triangle missing: one hole with 3 rim edges."""
    return Mesh(case=case, name=name, vertices=CUBE_VERTICES * size_m, faces=CUBE_FACES[1:])


def two_cubes(size_m=0.1) -> Mesh:
    """Two separate closed cubes in one mesh."""
    vertices = np.vstack([CUBE_VERTICES, CUBE_VERTICES + 3]) * size_m
    return Mesh(case="c1", name="liver", vertices=vertices, faces=np.vstack([CUBE_FACES, CUBE_FACES + 8]))


def write_obj(path: Path, vertices: np.ndarray, faces: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"v {x} {y} {z}" for x, y, z in vertices] + [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in faces]
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.fixture
def make_obj():
    return write_obj
