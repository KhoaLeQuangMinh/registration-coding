import pytest

from adapter.registry import available, build, register


def test_parts_are_discovered_without_imports():
    assert "mesh_files" in available("source")
    assert "validate" in available("step")
    assert {"closed", "one_piece", "extent"} <= set(available("check"))
    assert "nonrigid_pipeline" in available("target")


def test_build_from_name_or_dict():
    assert type(build("check", "closed")).__name__ == "Closed"
    extent = build("check", {"type": "extent", "min_m": 0.1, "max_m": 0.3})
    assert (extent.min_m, extent.max_m) == (0.1, 0.3)


def test_build_does_not_change_the_config():
    spec = {"type": "extent", "min_m": 0.1, "max_m": 0.3}
    build("check", spec)
    assert spec == {"type": "extent", "min_m": 0.1, "max_m": 0.3}


def test_unknown_name_lists_what_exists():
    with pytest.raises(ValueError, match="available: .*closed"):
        build("check", "no_such_check")


def test_bad_parameters_are_reported():
    with pytest.raises(ValueError, match="bad parameters for check 'extent'"):
        build("check", {"type": "extent", "smallest": 1})


def test_a_name_cannot_be_taken_twice():
    @register("check", "test_only_duplicate")
    class First:
        pass

    with pytest.raises(ValueError, match="already registered"):
        @register("check", "test_only_duplicate")
        class Second:
            pass


def test_unknown_kind_is_rejected():
    with pytest.raises(ValueError, match="unknown kind"):
        register("widget", "x")
