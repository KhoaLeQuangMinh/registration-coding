"""Reading (mesh_files source) and writing (nonrigid_pipeline target) real files."""
import numpy as np
import pytest

from adapter.mesh_io import read_surface, write_vtp
from adapter.sources.mesh_files import MeshFiles
from adapter.targets.nonrigid_pipeline import NonrigidPipeline
from conftest import CUBE_FACES, CUBE_VERTICES, cube


def test_vtp_round_trip(tmp_path):
    write_vtp(tmp_path / "c.vtp", CUBE_VERTICES * 0.1, CUBE_FACES)
    vertices, faces = read_surface(tmp_path / "c.vtp")
    assert np.allclose(vertices, CUBE_VERTICES * 0.1) and np.array_equal(faces, CUBE_FACES)


def test_unreadable_format_is_reported(tmp_path):
    with pytest.raises(ValueError, match="cannot read .xyz"):
        read_surface(tmp_path / "c.xyz")


def test_source_converts_to_metres_and_finds_cases(tmp_path, make_obj):
    for case in ("01", "02"):
        make_obj(tmp_path / case / "model" / "liver_mm.obj", CUBE_VERTICES * 100, CUBE_FACES)   # 100 mm cube
    source = MeshFiles(pattern=f"{tmp_path}/{{case}}/model/liver_mm.obj", units="mm", name="liver")
    meshes = list(source.load())
    assert [m.case for m in meshes] == ["01", "02"]
    assert np.allclose(meshes[0].vertices, CUBE_VERTICES * 0.1)                                 # 0.1 m
    assert meshes[0].name == "liver" and meshes[0].log[0]["units"] == "mm"


def test_source_reads_only_requested_cases(tmp_path, make_obj):
    for case in ("01", "02"):
        make_obj(tmp_path / case / "m.obj", CUBE_VERTICES, CUBE_FACES)
    source = MeshFiles(pattern=f"{tmp_path}/{{case}}/m.obj", units="m", name="liver")
    assert [m.case for m in source.load(cases=["02"])] == ["02"]


def test_source_settings_are_checked(tmp_path):
    with pytest.raises(ValueError, match=r"\{case\}"):
        MeshFiles(pattern=f"{tmp_path}/m.obj", units="m", name="liver")
    with pytest.raises(ValueError, match="unknown unit"):
        MeshFiles(pattern=f"{tmp_path}/{{case}}.obj", units="inch", name="liver")
    with pytest.raises(FileNotFoundError):
        list(MeshFiles(pattern=f"{tmp_path}/{{case}}.obj", units="m", name="liver").load())


def test_target_writes_millimetres_in_the_pipeline_layout(tmp_path):
    path = NonrigidPipeline(out_dir=tmp_path).write(cube(size_m=0.1, case="01"))
    assert path == tmp_path / "01" / "liver.vtp"
    vertices, _ = read_surface(path)
    assert np.allclose(vertices, CUBE_VERTICES * 100)                                            # 100 mm
