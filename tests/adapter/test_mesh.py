import numpy as np
import pytest

from adapter.mesh import Mesh
from conftest import CUBE_FACES, CUBE_VERTICES, cube


def test_arrays_cannot_be_changed():
    mesh = cube()
    with pytest.raises(ValueError):
        mesh.vertices[0, 0] = 5.0
    with pytest.raises(ValueError):
        mesh.faces[0, 0] = 1


def test_input_arrays_are_copied():
    vertices = CUBE_VERTICES.copy()
    mesh = Mesh(case="c1", name="liver", vertices=vertices, faces=CUBE_FACES)
    vertices[0, 0] = 99.0
    assert mesh.vertices[0, 0] == 0.0


def test_replace_and_logged_return_new_meshes():
    mesh = cube()
    moved = mesh.replace(vertices=mesh.vertices + 1)
    logged = mesh.logged({"step": "x"})
    assert mesh.vertices[0, 0] == 0.0 and moved.vertices[0, 0] == 1.0
    assert mesh.log == () and logged.log == ({"step": "x"},)


def test_default_transform_is_identity():
    assert np.array_equal(cube().transform, np.eye(4))


@pytest.mark.parametrize("vertices, faces", [
    (np.zeros((4, 2)), [[0, 1, 2]]),          # 2-D points
    (np.zeros((4, 3)), [[0, 1, 2, 3]]),       # quads instead of triangles
    (np.zeros((4, 3)), [[0, 1, 4]]),          # refers to a vertex that does not exist
])
def test_bad_geometry_is_rejected(vertices, faces):
    with pytest.raises(ValueError):
        Mesh(case="c1", name="liver", vertices=vertices, faces=faces)
