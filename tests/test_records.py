"""Run records: provenance (git, GPU, library versions) travels with every result."""

import re

import numpy as np
import pytest

from lbm.params import SimulationParams
from lbm.records import RunRecord, environment_info, params_summary, read_record, write_record


def _record(**overrides) -> RunRecord:
    fields = dict(
        case="demo",
        params={"shape": [8, 8], "tau": 0.8},
        backend="numpy",
        steps=10,
        wall_seconds=0.5,
        mlups=None,
        results={"drag": np.float64(1.25), "profile": np.arange(3.0), "n": np.int64(4)},
        environment=environment_info(),
    )
    return RunRecord(**{**fields, **overrides})


def test_round_trip_preserves_fields(tmp_path):
    record = _record()
    loaded = read_record(write_record(record, tmp_path))
    assert loaded.results == {"drag": 1.25, "profile": [0.0, 1.0, 2.0], "n": 4}
    assert isinstance(loaded.results["drag"], float)
    assert loaded.case == record.case and loaded.params == record.params
    assert loaded.backend == "numpy" and loaded.steps == 10
    assert loaded.wall_seconds == 0.5 and loaded.mlups is None
    assert loaded.environment == record.environment


def test_environment_has_git_sha_and_utc_timestamp():
    env = environment_info()
    assert re.fullmatch(r"[0-9a-f]{40}|unknown", env["git_sha"])
    assert env["timestamp_utc"].endswith("Z")
    assert "hostname" not in env and "username" not in env
    expected = {"python", "numpy", "cupy", "gpu_name", "gpu_driver", "cuda_runtime", "git_dirty"}
    assert expected <= set(env)


def test_params_summary_2d_and_3d():
    two = params_summary(SimulationParams(nx=6, ny=4, tau=0.8))
    assert two["shape"] == (4, 6) and two["d"] == 2 and two["lattice"] == "D2Q9"
    assert two["storage"] is None and two["collision"] == "bgk"
    three = params_summary(SimulationParams(nx=6, ny=4, nz=3, tau=0.8, collision="trt"))
    assert three["d"] == 3 and three["lattice"] == "D3Q19" and three["shape"] == (3, 4, 6)
    assert three["collision"] == "trt" and three["dtype"] == "float32"
    assert three["viscosity"] > 0 and three["force"] == (0.0, 0.0, 0.0)


def test_params_summary_records_the_relaxation_profile(tmp_path):
    """Runs with and without an inlet ramp must give different records; the values reproduce it."""
    profile = np.array([0.6, 0.62, 0.68, 0.74, 0.8, 0.8])
    ramped = params_summary(SimulationParams(nx=6, ny=4, tau=0.8, tau_profile_x=profile))
    uniform = params_summary(SimulationParams(nx=6, ny=4, tau=0.8))
    assert uniform["tau_profile_x"] is None
    for summary, expected in ((ramped, profile.tolist()), (uniform, None)):
        loaded = read_record(write_record(_record(params=summary), tmp_path))
        assert loaded.params["tau_profile_x"] == expected


def test_write_record_creates_directory(tmp_path):
    target = tmp_path / "a" / "b"
    path = write_record(_record(), target)
    assert path.parent == target and path.is_file()
    assert re.fullmatch(r"demo-\d{8}T\d{6}Z\.json", path.name)


def test_same_record_written_twice_gives_two_files(tmp_path):
    record = _record()
    first, second = write_record(record, tmp_path), write_record(record, tmp_path)
    assert first != second and first.is_file() and second.is_file()
    assert len(list(tmp_path.glob("*.json"))) == 2
    assert read_record(first) == read_record(second)


def test_filename_stamp_comes_from_environment_timestamp(tmp_path):
    env = {**environment_info(), "timestamp_utc": "2026-01-02T03:04:05Z"}
    path = write_record(_record(environment=env), tmp_path)
    assert path.name == "demo-20260102T030405Z.json"


def test_gpu_fields_are_none_without_cupy(monkeypatch):
    import lbm.backends

    def no_cupy():
        raise lbm.backends.BackendUnavailable("no CuPy")

    lbm.backends.gpu_available.cache_clear()
    monkeypatch.setattr(lbm.backends, "import_cupy", no_cupy)
    try:
        env = environment_info()
    finally:
        lbm.backends.gpu_available.cache_clear()
    assert env["cupy"] is env["gpu_name"] is env["gpu_driver"] is env["cuda_runtime"] is None


@pytest.mark.gpu
def test_gpu_fields_describe_the_device():
    env = environment_info()
    assert isinstance(env["gpu_name"], str) and env["gpu_name"]
    assert isinstance(env["cupy"], str) and env["cupy"]
    assert env["gpu_driver"].isdigit() and env["cuda_runtime"].isdigit()


# ------------------------------------------------- provenance without git, strict JSON

SHA_A = "a" * 40
SHA_B = "b" * 40


def _no_git(monkeypatch):
    """A machine without git or without ``.git`` (the L4 VM gets a tarball)."""
    import lbm.records

    monkeypatch.setattr(lbm.records, "_git", lambda *args: None)


def test_git_sha_falls_back_to_the_environment_variable_without_git(monkeypatch):
    _no_git(monkeypatch)
    monkeypatch.setenv("LBM_GIT_SHA", SHA_A)
    monkeypatch.setenv("LBM_GIT_DIRTY", "1")
    env = environment_info()
    assert env["git_sha"] == SHA_A and env["git_dirty"] is True
    monkeypatch.setenv("LBM_GIT_DIRTY", "false")
    assert environment_info()["git_dirty"] is False


def test_git_sha_is_unknown_without_git_or_a_valid_environment_variable(monkeypatch):
    _no_git(monkeypatch)
    monkeypatch.delenv("LBM_GIT_SHA", raising=False)
    monkeypatch.delenv("LBM_GIT_DIRTY", raising=False)
    env = environment_info()
    assert env["git_sha"] == "unknown" and env["git_dirty"] is None
    monkeypatch.setenv("LBM_GIT_SHA", "not-a-sha")
    assert environment_info()["git_sha"] == "unknown"


def test_git_repository_wins_over_the_environment_variable(monkeypatch):
    import lbm.records

    answers = {("rev-parse", "HEAD"): SHA_B, ("status", "--porcelain"): ""}
    monkeypatch.setattr(lbm.records, "_git", lambda *args: answers[args])
    monkeypatch.setenv("LBM_GIT_SHA", SHA_A)
    monkeypatch.setenv("LBM_GIT_DIRTY", "1")
    env = environment_info()
    assert env["git_sha"] == SHA_B and env["git_dirty"] is False


def test_non_finite_floats_are_written_as_null(tmp_path):
    """Bare NaN / Infinity is not JSON; strict parsers (JS, older jq) reject the file."""
    import json

    results = {"nan": float("nan"), "inf": np.float64(np.inf), "arr": np.array([1.0, np.nan])}
    path = write_record(_record(results=results), tmp_path)

    def reject(constant):
        raise ValueError(f"non-standard JSON constant {constant}")

    loaded = json.loads(path.read_text(), parse_constant=reject)
    assert loaded["results"] == {"nan": None, "inf": None, "arr": [1.0, None]}
