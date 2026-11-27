import numpy as np
import pytest

from adapter.checks.closed import Closed
from adapter.checks.extent import Extent
from adapter.checks.one_piece import OnePiece
from adapter.interfaces import StepFailed
from adapter.mesh import Mesh
from adapter.steps.validate import Validate
from conftest import cube, open_cube, two_cubes


def test_closed_cube_passes_and_reports_its_volume():
    result = Closed().measure(cube(size_m=0.1))
    assert result.passed
    assert result.details["volume_ml"] == pytest.approx(1000.0)      # (10 cm)^3 = 1 L


def test_missing_triangle_is_one_hole_with_three_rim_edges():
    result = Closed().measure(open_cube())
    assert not result.passed
    assert result.details["holes"] == 1 and result.details["hole_rim_edges"] == 3
    assert "1 hole" in result.problem


def test_edge_shared_by_three_triangles_is_not_closed():
    fin = Mesh(case="c1", name="x", vertices=np.eye(3).tolist() + [[0, 0, 0], [1, 1, 1]],
               faces=[[0, 1, 2], [0, 1, 3], [0, 1, 4]])
    result = Closed().measure(fin)
    assert not result.passed and result.details["non_manifold_edges"] == 1


def test_one_piece():
    assert OnePiece().measure(cube()).passed
    result = OnePiece().measure(two_cubes())
    assert not result.passed and result.details["pieces"] == 2


def test_extent_catches_wrong_units():
    assert Extent(min_m=0.05, max_m=0.5).measure(cube(size_m=0.2)).passed
    result = Extent(min_m=0.05, max_m=0.5).measure(cube(size_m=200))     # a mm mesh read as metres
    assert not result.passed and "outside" in result.problem


def test_extent_rejects_impossible_limits():
    with pytest.raises(ValueError):
        Extent(min_m=0.5, max_m=0.1)


def test_validate_warn_records_and_continues():
    mesh = Validate(checks=["closed", "one_piece"], on_fail="warn", label="before").apply(open_cube())
    entry = mesh.log[-1]
    assert entry["type"] == "validate" and entry["label"] == "before" and not entry["passed"]
    assert not entry["checks"]["closed"]["passed"] and entry["checks"]["one_piece"]["passed"]
    assert len(entry["problems"]) == 1


def test_validate_error_stops_but_keeps_the_log():
    with pytest.raises(StepFailed) as failure:
        Validate(checks=["closed"], on_fail="error").apply(open_cube())
    assert "not closed" in str(failure.value)
    assert failure.value.mesh.log[-1]["type"] == "validate"


def test_validate_passes_silently_on_a_good_mesh():
    mesh = Validate(checks=["closed", "one_piece"]).apply(cube())
    assert mesh.log[-1]["passed"] and mesh.log[-1]["problems"] == []


def test_validate_rejects_bad_settings():
    with pytest.raises(ValueError):
        Validate(checks=["closed"], on_fail="maybe")
    with pytest.raises(ValueError):
        Validate(checks=[])
