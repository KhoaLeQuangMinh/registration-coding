"""Whole runs: config -> source -> steps -> target -> reports."""
import json

import pytest

from adapter.__main__ import main
from adapter.runner import run
from conftest import CUBE_FACES, CUBE_VERTICES


@pytest.fixture
def two_cases(tmp_path, make_obj):
    """Case 'good' is a closed 10 cm cube; case 'open' misses one triangle."""
    make_obj(tmp_path / "in" / "good" / "m.obj", CUBE_VERTICES * 0.1, CUBE_FACES)
    make_obj(tmp_path / "in" / "open" / "m.obj", CUBE_VERTICES * 0.1, CUBE_FACES[1:])
    return {
        "out": str(tmp_path / "out"),
        "source": {"type": "mesh_files", "pattern": f"{tmp_path}/in/{{case}}/m.obj", "units": "m", "name": "liver"},
        "steps": [{"type": "validate", "checks": ["closed"], "on_fail": "error"}],
        "target": {"type": "nonrigid_pipeline"},
    }


def test_good_case_is_written_and_bad_case_is_reported(two_cases, tmp_path):
    summaries = {s["case"]: s for s in run(two_cases)}
    assert summaries["good"]["status"] == "ok"
    assert (tmp_path / "out" / "meshes" / "good" / "liver.vtp").exists()
    assert summaries["open"]["status"] == "failed" and "not closed" in summaries["open"]["error"]
    assert not (tmp_path / "out" / "meshes" / "open").exists()

    report = json.loads((tmp_path / "out" / "reports" / "open_liver.json").read_text())
    assert [entry["type"] for entry in report["log"]] == ["mesh_files", "validate"]
    assert report["transform"] == [[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]]
    assert (tmp_path / "out" / "config.yaml").exists()


def test_without_a_target_only_reports_are_written(two_cases, tmp_path):
    del two_cases["target"]
    two_cases["steps"][0]["on_fail"] = "warn"
    assert all(s["status"] == "ok" and s["output"] is None for s in run(two_cases))
    assert not (tmp_path / "out" / "meshes").exists()
    assert len(list((tmp_path / "out" / "reports").iterdir())) == 2


def test_a_rerun_leaves_no_stale_files(two_cases, tmp_path):
    run(two_cases)
    run(two_cases, cases=["open"])
    assert not (tmp_path / "out" / "meshes" / "good").exists()


def test_refuses_to_empty_a_folder_it_did_not_make(two_cases, tmp_path):
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "precious.txt").write_text("keep me")
    with pytest.raises(RuntimeError, match="not made by the adapter"):
        run(two_cases)
    assert (tmp_path / "out" / "precious.txt").exists()


def test_config_mistakes_are_caught_before_anything_is_written(two_cases, tmp_path):
    with pytest.raises(ValueError, match="unknown keys"):
        run({**two_cases, "stpes": []})
    two_cases["steps"] = [{"type": "no_such_step"}]
    with pytest.raises(ValueError, match="unknown step"):
        run(two_cases)
    assert not (tmp_path / "out").exists()


def test_command_line_exit_code(two_cases, tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(json.dumps(two_cases))                 # JSON is valid YAML
    assert main([str(config_path)]) == 1                           # 'open' fails
    assert main([str(config_path), "--cases", "good"]) == 0
