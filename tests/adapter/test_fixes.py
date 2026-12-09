"""The steps that change meshes (fill_holes, orient) and the self_intersections check."""
import numpy as np
import pytest
from scipy.spatial import cKDTree

from adapter import geometry
from adapter.checks.closed import Closed
from adapter.checks.self_intersections import SelfIntersections
from adapter.interfaces import StepFailed
from adapter.mesh import Mesh
from adapter.steps.fill_holes import FillHoles
from adapter.steps.orient import Orient
from conftest import CUBE_FACES, CUBE_VERTICES, cube, open_cube

SUPINE = {"x": "+x", "y": "-z", "z": "+y"}         # patient's back (+y) points down (-z)


# --- geometry: hole size -------------------------------------------------------------------------------------------

def test_hole_perimeter_of_a_missing_triangle():
    # The missing bottom triangle (0, 2, 1) of a 10 cm cube has sides 0.1, 0.1 and the diagonal 0.1 * sqrt(2).
    assert geometry.hole_perimeters(open_cube().vertices, open_cube().faces) == pytest.approx([0.1 * (2 + 2 ** 0.5)])
    assert geometry.hole_perimeters(cube().vertices, cube().faces) == []


# --- fill_holes ----------------------------------------------------------------------------------------------------

def test_fill_holes_closes_the_surface_without_moving_vertices():
    before = open_cube()
    after = FillHoles().apply(before)
    assert Closed().measure(after).passed
    assert cKDTree(after.vertices).query(before.vertices)[0].max() == pytest.approx(0)     # nothing moved
    assert np.array_equal(after.transform, before.transform)
    assert after.log[-1]["holes_filled"] == 1


def test_fill_holes_leaves_a_closed_mesh_untouched():
    before = cube()
    after = FillHoles().apply(before)
    assert np.array_equal(after.vertices, before.vertices) and np.array_equal(after.faces, before.faces)
    assert after.log[-1]["holes_filled"] == 0


def test_fill_holes_refuses_a_hole_that_is_too_big():
    with pytest.raises(StepFailed, match="longer than the allowed 100 mm") as failure:
        FillHoles(max_hole_perimeter_mm=100).apply(open_cube())               # rim is ~341 mm
    assert failure.value.mesh.log[-1]["hole_perimeters_mm"] == [pytest.approx(341.4, abs=0.1)]
    assert FillHoles(max_hole_perimeter_mm=400).apply(open_cube()).log[-1]["holes_filled"] == 1


# --- orient --------------------------------------------------------------------------------------------------------

def test_orient_turns_the_back_downwards():
    # A mesh whose only point sits 1 m towards the patient's back (+y) and 2 m towards the head (+z).
    point = Mesh(case="c1", name="x", vertices=[[0, 1, 2], [0, 0, 0], [1, 0, 0]], faces=[[0, 1, 2]])
    turned = Orient(axes=SUPINE).apply(point)
    assert np.allclose(turned.vertices[0], [0, 2, -1])                        # head -> +y, back -> down (-z)


def test_orient_records_the_rotation_in_the_transform():
    once = Orient(axes=SUPINE).apply(cube())
    twice = Orient(axes=SUPINE).apply(once)
    for mesh in (once, twice):
        source_h = np.c_[CUBE_VERTICES * 0.1, np.ones(8)]                      # original points, homogeneous
        assert np.allclose((source_h @ mesh.transform.T)[:, :3], mesh.vertices)  # transform maps source -> now
    assert np.allclose(twice.transform[:3, :3], np.diag([1, -1, -1]))         # two quarter turns about x


def test_orient_keeps_the_shape():
    turned = Orient(axes=SUPINE).apply(cube())
    assert Closed().measure(turned).details["volume_ml"] == pytest.approx(1000.0)


@pytest.mark.parametrize("axes, message", [
    ({"x": "+x", "y": "+y"}, "where x, y and z go"),
    ({"x": "+x", "y": "+y", "z": "up"}, "use \\+x"),
    ({"x": "+x", "y": "+x", "z": "+z"}, "point the same way"),
    ({"x": "-x", "y": "+y", "z": "+z"}, "mirror"),
])
def test_orient_rejects_anything_but_a_rotation(axes, message):
    with pytest.raises(ValueError, match=message):
        Orient(axes=axes)


# --- self_intersections --------------------------------------------------------------------------------------------

def test_self_intersections():
    assert SelfIntersections().measure(cube()).details["intersecting_triangles"] == 0
    overlapping = Mesh(case="c1", name="x", vertices=np.vstack([CUBE_VERTICES, CUBE_VERTICES + 0.5]),
                       faces=np.vstack([CUBE_FACES, CUBE_FACES + 8]))
    result = SelfIntersections().measure(overlapping)
    assert not result.passed and result.details["intersecting_triangles"] > 0
    assert SelfIntersections(max_fraction=1.0).measure(overlapping).passed
