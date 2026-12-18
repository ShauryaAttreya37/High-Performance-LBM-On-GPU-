"""Sphere wake (3D, Bouzidi sphere, open box): drag, lift and Strouhal number.

The first two tests are CPU smoke tests of the case machinery on a tiny grid
(history file, run record, the partial record of a diverged run). The GPU
tests below them check the physics against Johnson & Patel (1999).
"""

import json
import signal
import subprocess
import sys
import time
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

import lbm.cases.sphere_wake as sw
from lbm.cases.sphere_wake import JOHNSON_PATEL, SphereWakeConfig, build_params, run_sphere_wake
from lbm.params import StabilityWarning
from lbm.records import read_record
from lbm.solver import SimulationDiverged

TINY = dict(diameter=6, length_d=8.0, width_d=4.0, upstream_d=3.0, backend="numpy")


def record_paths(directory):
    """The run records in ``directory``, without the ``*-volume.json`` snapshot headers.

    A run with volume snapshots writes both kinds of JSON file, and the order of
    a bare ``glob("*.json")`` depends on the file system.
    """
    return sorted(p for p in directory.glob("*.json") if not p.name.endswith("-volume.json"))


def only_record(directory):
    (path,) = record_paths(directory)
    return read_record(path)


def test_sphere_wake_smoke(tmp_path):
    u = 0.05
    config = SphereWakeConfig(
        reynolds=30.0, u_inlet=u, convective_times=200 * u / 6, sample_every=10, **TINY
    )
    result = run_sphere_wake(config, tmp_path)
    assert result.steps == 200
    assert len(result.time) == len(result.cd) == len(result.cl_y) == 20
    assert np.all(np.isfinite(result.cd)) and np.isfinite(result.cd_mean)
    assert result.cd_mean > 0
    assert result.time[-1] == pytest.approx(200 * u / 6)
    histories = [p for p in tmp_path.glob("*.npz") if not p.name.endswith("-slices.npz")]
    records = record_paths(tmp_path)
    assert len(histories) == 1 and len(records) == 1
    with np.load(histories[0]) as history:
        np.testing.assert_array_equal(history["cd"], result.cd)
    record = read_record(records[0])
    assert record.case == "sphere_wake" and record.steps == 200
    assert record.results["status"] == "completed"
    assert record.results["cd_mean"] == pytest.approx(result.cd_mean)
    assert record.results["history"] == histories[0].name
    assert record.results["slices"] == histories[0].name.replace(".npz", "-slices.npz")
    assert record.results["run_stamp"] in histories[0].name
    assert not list(tmp_path.glob("*.tmp*"))
    json.dumps(record.results)


def test_sphere_wake_writes_partial_record_on_divergence(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", StabilityWarning)
        config = SphereWakeConfig(
            reynolds=1e5, u_inlet=0.4, collision="bgk", convective_times=2000 * 0.4 / 6,
            sample_every=10, **TINY,
        )  # fmt: skip
        with pytest.raises(SimulationDiverged):
            run_sphere_wake(config, tmp_path)
    record = only_record(tmp_path)
    assert record.results["status"] == "diverged"
    assert 0 < record.steps < 2000
    assert record.results["diverged_at_step"] > 0
    assert record.results["strouhal"] is None
    with np.load(tmp_path / record.results["history"]) as history:
        assert record.steps // 10 - 1 <= len(history["cd"]) <= record.steps // 10


def test_a_rerun_keeps_the_earlier_runs_files(tmp_path, monkeypatch):
    monkeypatch.setattr(sw, "_now_stamp", lambda: "20260101T000000Z")  # same second
    config = SphereWakeConfig(reynolds=30.0, convective_times=100 * 0.05 / 6, **TINY)
    run_sphere_wake(config, tmp_path)
    run_sphere_wake(config, tmp_path)
    records = [read_record(p) for p in record_paths(tmp_path)]
    histories = {r.results["history"] for r in records}
    assert len(records) == 2 and len(histories) == 2
    assert all((tmp_path / name).exists() for name in histories)


def _interrupt_at(step):
    original = sw._Run.sample

    def sample(self, solver):
        if solver.time_step >= step:
            raise KeyboardInterrupt
        original(self, solver)

    return sample


def test_interrupted_run_writes_a_partial_record(tmp_path, monkeypatch):
    monkeypatch.setattr(sw._Run, "sample", _interrupt_at(100))
    config = SphereWakeConfig(reynolds=30.0, convective_times=2000 * 0.05 / 6, **TINY)
    with pytest.raises(KeyboardInterrupt):
        run_sphere_wake(config, tmp_path)
    record = only_record(tmp_path)
    assert record.results["status"] == "interrupted"
    assert record.results["interrupted_at_step"] == 100
    assert record.results["strouhal"] is None
    with np.load(tmp_path / record.results["history"]) as history:
        assert len(history["cd"]) == 9  # samples at steps 10 .. 90


def test_sigterm_ends_a_cli_run_with_a_partial_record(tmp_path):
    """The L4 job's ``timeout`` and spot preemption send SIGTERM."""
    command = [
        sys.executable, "-m", "lbm.cases.sphere_wake", "--reynolds", "30", "--diameter", "6",
        "--length-d", "8", "--width-d", "4", "--upstream-d", "3", "--backend", "numpy",
        "--convective-times", "40", "--sample-every", "10", "--out", str(tmp_path),
    ]  # fmt: skip
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    deadline = time.monotonic() + 120
    while not list(tmp_path.glob("*.npz")) and time.monotonic() < deadline:
        time.sleep(0.2)
    assert process.poll() is None, process.communicate()
    process.send_signal(signal.SIGTERM)
    _, stderr = process.communicate(timeout=60)
    assert process.returncode == 130, stderr.decode()
    record = only_record(tmp_path)
    assert record.results["status"] == "interrupted"
    with np.load(tmp_path / record.results["history"]) as history:
        assert len(history["cd"]) > 0 and np.isfinite(history["cd"]).all()


def test_slice_resolution_is_configurable_and_recorded(tmp_path):
    u = 0.05
    config = SphereWakeConfig(
        reynolds=30.0, u_inlet=u, convective_times=240 * u / 6, slice_nodes_per_d=3, **TINY
    )
    run_sphere_wake(config, tmp_path)
    record = only_record(tmp_path)
    assert record.results["slice_stride"] == 2 and not record.results["slice_stride_capped"]
    with np.load(tmp_path / record.results["slices"]) as s:
        assert s["xz_ux"].shape == (4, 12, 25)
        assert float(s["slice_spacing_d"]) == pytest.approx(2 / 6)


def test_full_resolution_slices_are_capped_to_the_size_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(sw.fields_out, "SLICE_BUDGET_BYTES", 100_000)
    u = 0.05
    config = SphereWakeConfig(reynolds=30.0, u_inlet=u, convective_times=240 * u / 6, **TINY)
    run_sphere_wake(config, tmp_path)
    record = only_record(tmp_path)
    assert record.results["slice_stride"] > 1 and record.results["slice_stride_capped"]


def test_volume_snapshots_hold_q_vorticity_and_speed(tmp_path):
    u = 0.05
    config = SphereWakeConfig(
        reynolds=30.0, u_inlet=u, convective_times=240 * u / 6, volume_snapshots=3,
        volume_stride=2, **TINY,
    )  # fmt: skip
    run_sphere_wake(config, tmp_path)
    record = only_record(tmp_path)
    header = json.loads((tmp_path / record.results["volume_header"]).read_text())
    files = record.results["volume_files"]
    assert len(files) == 3 and files == header["files"]
    assert all(record.results["run_stamp"] in name for name in files)
    assert header["time"] == sorted(header["time"]) and header["time"][-1] == pytest.approx(2.0)
    assert header["spacing_d"] == pytest.approx(2 / 6) and header["sphere_radius_d"] == 0.5
    # default crop x in [-1, 12] D, |y|, |z| <= 2 D, clipped to the box and to the fluid
    # columns (x = 49 is the closed outlet layer): x nodes 13..48, y and z 0..23 (the
    # whole 4 D cross-section), every 2nd node
    nz, ny, nx = 12, 12, 18
    assert header["shape"] == [nz, ny, nx]
    assert header["origin_d"] == pytest.approx([(13 - 19.0) / 6, -11.5 / 6, -11.5 / 6])
    assert header["crop_d"] == [-1.0, 12.0, 2.0]
    with np.load(tmp_path / files[-1]) as v:
        for key in ("q", "omega_x", "speed"):
            assert v[key].dtype == np.float16 and v[key].shape == (nz, ny, nx)
        assert float(v["time"]) == pytest.approx(2.0)
        assert np.nanmax(v["speed"]) > 0.9  # |u| / U ~ 1 in the free stream
        # Q and omega_x are 0 on and next to the sphere's solid nodes; no wall spike
        fluid = v["fluid"]
        assert fluid.dtype == np.uint8 and fluid.shape == (nz, ny, nx)
        assert (fluid == 0).any() and (fluid == 1).any()
        for key in ("q", "omega_x"):
            assert np.all(v[key][fluid < 2] == 0)
        # masked |Q| <= 2.92 (U/D)^2 here; unmasked, the sphere skin reaches 4.3, the
        # node next to the outlet 4.5 and the inlet layer 18 (= D^2 / 2)
        assert np.abs(v["q"].astype(np.float64)).max() < 3.5
        # data contract of the Makie renderer: geometry travels with every snapshot
        assert float(v["spacing_d"]) == pytest.approx(2 / 6)
        np.testing.assert_allclose(v["origin_d"], header["origin_d"])
        np.testing.assert_array_equal(v["sphere_centre_d"], [0.0, 0.0, 0.0])
        assert float(v["sphere_radius_d"]) == 0.5
        assert str(v["stamp"]) == record.results["run_stamp"] and int(v["snapshot"]) == 2
        assert float(v["reynolds"]) == 30.0 and int(v["diameter"]) == 6
        assert int(v["stride"]) == 2 and str(v["storage"]) == "float64"


def test_volume_every_start_crop_and_fields(tmp_path):
    u = 0.05
    config = SphereWakeConfig(
        reynolds=30.0, u_inlet=u, convective_times=240 * u / 6, volume_every=0.25,
        volume_start=1.0, volume_stride=1, volume_crop=(-0.5, 1.0, 0.5), volume_fields=("q",),
        **TINY,
    )  # fmt: skip
    run_sphere_wake(config, tmp_path)
    record = only_record(tmp_path)
    header = json.loads((tmp_path / record.results["volume_header"]).read_text())
    assert header["time"] == pytest.approx([1.0, 1.25, 1.5, 1.75, 2.0])
    assert header["shape"] == [6, 6, 10]  # x nodes 16..25, y and z 9..14
    assert header["origin_d"] == pytest.approx([-3 / 6, -2.5 / 6, -2.5 / 6])
    assert header["fields"] == ["q"]
    with np.load(tmp_path / header["files"][0]) as v:
        assert v["q"].shape == (6, 6, 10) and "omega_x" not in v and "speed" not in v


def test_a_cropped_volume_equals_the_same_nodes_of_the_whole_field():
    rng = np.random.default_rng(4)
    shape, centre, diameter = (24, 24, 50), (19.0, 11.5, 11.5), 6
    z, y, x = np.indices(shape)
    u = [0.05 * np.sin(0.3 * x + 0.2 * y - 0.25 * z + p) for p in rng.uniform(0, 6, 3)]
    fields = SimpleNamespace(u=u, solid=np.zeros(shape, dtype=bool))
    crop = (-0.5, 1.0, 0.5)
    part = sw.fields_out.volume_arrays(fields, centre, diameter, 0.05, 2, crop, ("q", "omega_x"))
    whole = sw.fields_out.volume_arrays(fields, centre, diameter, 0.05, 1, (-9, 9, 9), ("q",))
    z0, y0, x0 = (s.start for s in sw.fields_out.crop_box(shape, centre, diameter, crop))
    x0 -= sw.fields_out.crop_box(shape, centre, diameter, (-9, 9, 9))[2].start  # x = 1
    expected = whole["q"][z0 : z0 + 6 : 2, y0 : y0 + 6 : 2, x0 : x0 + 10 : 2]
    np.testing.assert_array_equal(part["q"], expected)


def test_volume_options_are_validated():
    with pytest.raises(ValueError, match="volume_every"):
        SphereWakeConfig(volume_snapshots=3, volume_every=0.1)
    with pytest.raises(ValueError, match="volume_fields"):
        SphereWakeConfig(volume_every=0.1, volume_fields=("q", "pressure"))
    with pytest.raises(ValueError, match="volume_crop"):
        SphereWakeConfig(volume_every=0.1, volume_crop=(2.0, 1.0, 1.0))


def test_strouhal_ignores_the_boxs_acoustic_mode():
    """D = 24 float16s: the lift's strongest line was the transverse acoustic mode
    (St 1.43); the shedding (St 0.131) is what the case must report."""
    config = SphereWakeConfig(reynolds=300.0, diameter=24, sample_every=10)
    steps = np.arange(1, 9601) * 10
    t = steps * config.u_inlet / config.diameter
    lift = 0.07 + 0.01 * np.sin(2 * np.pi * 0.131 * t) + 0.04 * np.sin(2 * np.pi * 1.43 * t)
    samples = [(step, 0.72, a, 0.0) for step, a in zip(steps, lift, strict=True)]
    fake = SimpleNamespace(
        config=config, samples=samples, mass=[(0, 1.0), (steps[-1], 1.0)], wall_seconds=1.0,
        solver=SimpleNamespace(time_step=int(steps[-1])), params=SimpleNamespace(shape=(1, 1, 1)),
    )  # fmt: skip
    assert sw.summarise(fake).strouhal == pytest.approx(0.131, rel=5e-3)


def test_inlet_ramp_is_on_by_default_above_the_inlet_limit():
    with warnings.catch_warnings():
        warnings.simplefilter("error", StabilityWarning)
        high = SphereWakeConfig(reynolds=300.0, diameter=16)
        low = SphereWakeConfig(reynolds=80.0, diameter=16)
    assert high.uses_inlet_ramp and not low.uses_inlet_ramp
    assert SphereWakeConfig(reynolds=100.0, diameter=16, inlet_ramp=True).uses_inlet_ramp
    at_limit = SphereWakeConfig(reynolds=300.0, diameter=48)
    assert at_limit.cell_reynolds == 6.25 and at_limit.uses_inlet_ramp


def test_warns_when_the_limit_is_exceeded_without_the_ramp():
    with pytest.warns(StabilityWarning, match="cell Reynolds"):
        SphereWakeConfig(reynolds=300.0, diameter=16, inlet_ramp=False)


def test_build_params_puts_the_ramp_on_the_inlet_columns():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", StabilityWarning)
        config = SphereWakeConfig(reynolds=300.0, **TINY)
    params, _ = build_params(config)
    tau = params.tau_profile_x
    assert tau is not None and tau.shape == (params.nx,)
    assert tau[1] == pytest.approx(0.6) and tau[-1] == pytest.approx(config.tau)
    assert build_params(SphereWakeConfig(reynolds=30.0, **TINY))[0].tau_profile_x is None
    assert "ramp" in config.tag


def test_config_rejects_bad_values():
    with pytest.raises(ValueError, match="collision"):
        SphereWakeConfig(collision="mrt")
    with pytest.raises(ValueError, match="outlet"):
        SphereWakeConfig(outlet="sponge")
    with pytest.raises(ValueError, match="upstream"):
        SphereWakeConfig(upstream_d=20.0, length_d=16.0)


def test_wake_slices_hold_planes_and_vorticity(tmp_path):
    u = 0.05
    config = SphereWakeConfig(
        reynolds=30.0, u_inlet=u, convective_times=240 * u / 6, sample_every=10, **TINY
    )
    run_sphere_wake(config, tmp_path)
    with np.load(next(tmp_path.glob("*-slices.npz"))) as s:
        # half a convective time = 60 steps apart: steps 60, 120, 180, 240
        np.testing.assert_allclose(s["slice_time"], np.array([60, 120, 180, 240]) * u / 6)
        nz, ny, nx = 24, 24, 50
        assert s["xz_ux"].shape == (4, nz, nx) and s["yz_vorticity_x"].shape == (4, nz, ny)
        assert s["xy_solid"].any() and not s["yz_solid"].any()
        assert np.isfinite(s["xz_vorticity_y"]).all()
        assert s["x_d"].shape == (nx,) and s["x_d"][0] == pytest.approx(-3.0 - 1 / 6)


# ---------------------------------------------------------------- GPU validation (slow)
#
# Tolerances come from the Re 300 resolution study of 2026-12-17
# (results/sphere_wake/re300-study/summary.json; RTX 3050, TRT, ramp on, 8 D x 16 D box):
#
#   D   u      storage   C_D     C_L     St      regime
#   16  0.05   float32   0.7518  0.0633  -       steady oblique
#   24  0.05   float32   0.7255  0.0678  0.1320  periodic
#   24  0.05   float16s  0.7248  0.0675  0.1314  periodic
#   24  0.035  float32   0.7252  0.0678  0.1321  periodic
#   32  0.05   float16s  0.7065  0.0679  0.1288  periodic
#   48  0.05   float16s  0.6851  0.0679  0.1335  periodic (L4, 120 D / U)
#   J&P 1999                     0.656   0.069   0.137
#
# Each test checks two things: that the code still reproduces the study (regression,
# tight), and how far the D = 24 result sits from J&P (physics, set from the
# measured, documented bias: C_D is 10.6 % high and falls with resolution; Mach and
# 16-bit storage change it by < 0.1 %).


@pytest.mark.gpu
@pytest.mark.slow
def test_re100_steady_drag_matches_johnson_patel():
    """Re 100, D = 16, u = 0.05, TRT, 100 D / U (~3 min on an idle 3050).

    Re / D = 6.25 sits on the inlet limit, so the inlet ramp is on (auto).
    Measured: C_D = 1.1371 with the ramp, 1.1369 without (J&P 1.10, +3.4 %;
    Liska & Colonius 1.084-1.086, Kim et al. 1.087), steady, C_D half
    peak-to-peak over the second half 0.0020 with the ramp (0.0035 without),
    mass drift 1e-8. With the Zou-He pressure outlet the mean is the same
    (1.1370) but the ripple is +-0.19 (17 %).
    """
    config = SphereWakeConfig(reynolds=100.0, diameter=16, convective_times=100.0)
    r = run_sphere_wake(config)
    assert r.cd_mean == pytest.approx(1.1371, rel=0.005)  # regression
    assert r.cd_mean == pytest.approx(JOHNSON_PATEL[100]["cd"], rel=0.05)  # physics
    assert r.strouhal is None
    assert r.cd_amplitude < 0.01 * r.cd_mean
    assert abs(r.mass_drift) < 1e-6


def _free_device_bytes() -> int:
    from lbm.backends import import_cupy

    return int(import_cupy().cuda.runtime.memGetInfo()[0])


RE300 = SphereWakeConfig(reynolds=300.0, diameter=24, u_inlet=0.05, inlet_ramp=True)
"""D = 24, float32, ramp on, 200 D / U (~30 min on the 3050): the middle grid of the study."""
RESIDENT_BYTES_PER_NODE = {None: 89, "float16s": 51, "float16c": 51}
"""Device memory per node held by cuda-aa: 19 populations (4 or 2 B), the
wall-velocity field (12 B) and the node flags (1 B)."""
MEMORY_MARGIN_BYTES = 1 << 30
"""Rules, force probe, CuPy pool slack and whatever else shares the GPU."""


def _needed_bytes(config: SphereWakeConfig) -> int:
    nz, ny, nx = sw.box_shape(config)
    return nz * ny * nx * RESIDENT_BYTES_PER_NODE[config.storage] + MEMORY_MARGIN_BYTES


@pytest.fixture(scope="module")
def re300(tmp_path_factory):
    """Re 300, shared by the two tests below; skipped if the GPU lacks the memory."""
    need, free = _needed_bytes(RE300), _free_device_bytes()
    if free < need:
        pytest.skip(f"Re 300 at D = 24 needs {need / 1e9:.1f} GB; {free / 1e9:.1f} GB free")
    return run_sphere_wake(RE300, tmp_path_factory.mktemp("sphere_wake"))


@pytest.mark.gpu
@pytest.mark.slow
def test_re300_wake_is_periodic_with_expected_strouhal(re300):
    """Study at D = 24: St 0.1320 (J&P 0.137: -3.6 %), C_L 0.0678 (J&P 0.069: -1.7 %).

    Regression: St within 1 %, C_L within 2 % of the study. Physics: St and C_L
    within 5 % of J&P (D = 32 gives St 0.1288, -6 %: St does not converge
    towards J&P in this 8 D periodic box; see the task report).
    """
    assert re300.strouhal is not None
    assert re300.strouhal == pytest.approx(0.1320, rel=0.01)
    assert re300.strouhal == pytest.approx(JOHNSON_PATEL[300]["st"], rel=0.05)
    assert re300.cl_mean == pytest.approx(0.0678, rel=0.02)
    assert re300.cl_mean == pytest.approx(JOHNSON_PATEL[300]["cl"], rel=0.05)
    assert abs(re300.mass_drift) < 1e-6


@pytest.mark.gpu
@pytest.mark.slow
def test_re300_mean_drag(re300):
    """Study at D = 24: C_D 0.7255, +10.6 % on J&P (0.656); D = 32: 0.7065 (+7.7 %).

    The excess falls with resolution (second-order Richardson from D 24 / 32:
    0.682, +4 %) and is not Mach (u 0.035: 0.7252) or 16-bit storage (0.7248).
    Regression: within 1 % of the study. Physics: within 12 % of J&P at D = 24.
    """
    assert re300.cd_mean == pytest.approx(0.7255, rel=0.01)
    assert re300.cd_mean == pytest.approx(JOHNSON_PATEL[300]["cd"], rel=0.12)
