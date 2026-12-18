"""The Python half of the figure pipeline: reading results/ into the arrays Makie draws.

No Julia here: these check the data contracts (file layouts, keys, units) that
``figures/make_figures.py`` relies on, on small synthetic inputs.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "figures"))

import data_benchmarks as bench  # noqa: E402
import data_misc as misc  # noqa: E402
import data_validation as val  # noqa: E402
import data_wake as wake  # noqa: E402
import synthetic_fixtures  # noqa: E402

SUMMARY_HEADER = (
    "gpu,dim,variant,dtype,storage,size,mlups,bandwidth_gbs,copy_peak_gbs,pct_of_copy_peak,"
    "bytes_per_update,flops_per_update,arithmetic_intensity,gflops,fp32_peak_gflops,"
    "l2_resident,source\n"
)


def _summary(tmp_path, rows):
    path = tmp_path / "summary.csv"
    path.write_text(SUMMARY_HEADER + "".join(f"{r}\n" for r in rows))
    return bench.read_summary(path)


def test_throughput_table_takes_median_and_range_over_sizes(tmp_path):
    rows = _summary(tmp_path, [
        "g,2,cuda-aa,float32,float32,1024,2000,144,150,96,72,180,2.5,360,5500,False,a.csv",
        "g,2,cuda-aa,float32,float32,2048,2100,151,150,100,72,180,2.5,378,5500,False,a.csv",
        "g,2,cuda-aa,float32,float32,4096,1900,137,150,91,72,180,2.5,342,5500,False,a.csv",
        "g,2,numpy,float32,float32,256,9,0.6,,,72,180,2.5,1.6,5500,False,b.csv",
    ])  # fmt: skip
    t = bench.throughput_table(rows, "g")
    assert t["variant"] == ["cuda-aa"]  # CPU rows are left out
    assert t["mlups_med"][0] == 2000 and t["mlups_lo"][0] == 1900 and t["mlups_hi"][0] == 2100
    assert t["pct_med"][0] == 96
    roof = bench.roofline_table(rows, "g")
    assert roof["variant"] == ["cuda-aa"] and roof["ai"][0] == 2.5
    assert bench.roofs(rows, "g") == {"copy_peak_gbs": 150.0, "fp32_peak_gflops": 5500.0}


def _write_record(directory, name, results, stamp):
    record = {"case": name, "results": results, "environment": {"timestamp_utc": stamp}}
    (directory / f"{name}-{stamp}.json").write_text(json.dumps(record))


def test_validation_rows_from_both_record_layouts_and_newest_wins(tmp_path):
    st = {"test": "2D-1", "n": 40, "measured": {"cd": 5.58, "dp": 0.11699},
          "intervals": {"cd": [5.57, 5.59], "dp": [0.1172, 0.1176]}}  # fmt: skip
    _write_record(
        tmp_path, "st", {**st, "measured": {"cd": 9.0, "dp": 9.0}}, "2026-01-01T00:00:00Z"
    )
    _write_record(tmp_path, "st", st, "2026-02-01T00:00:00Z")
    sphere = {"reynolds": 20.0, "n": 10, "cd": 2.77, "reference_clift_grace_weber": 2.735}
    _write_record(tmp_path, "sphere", sphere, "2026-01-01T00:00:00Z")
    t = val.validation_table(tmp_path)
    assert len(t["label"]) == 3
    assert t["measured"][:2] == [2.77, 5.58]  # sorted by case name, newest st record
    dp = t["label"].index(next(lbl for lbl in t["label"] if "Delta p" in lbl))
    assert t["gate_lo"][dp] == pytest.approx(0.11679)  # the documented N = 40 gate
    assert t["gate_hi"][0] == pytest.approx(2.735 * 1.03)  # sphere: 3 % on CGW


def test_lift_spectrum_peaks_at_the_strouhal_number():
    t = np.arange(4000) * 0.05
    st, power = wake.lift_spectrum(t, 0.07 + 0.01 * np.sin(2 * np.pi * 0.137 * t))
    assert st[np.argmax(power)] == pytest.approx(0.137, rel=0.02)
    assert power.max() == 1.0


def test_wake_loader_reads_the_producer_layout(tmp_path):
    synthetic_fixtures.write_sphere_wake(tmp_path)
    runs = wake.wake_runs(tmp_path / "sphere_wake")
    groups = wake.wake_groups(runs)
    assert list(groups) == [(300.0, "trt", "nonreflecting")]
    e = wake.evidence_data(groups[(300.0, "trt", "nonreflecting")])
    assert e["diameter"] == 32 and e["storage"] == "float32" and e["plane"] == "xy"
    k, nx, ny = e["frames"].shape
    assert (k, nx, ny) == (8, len(e["x"]), len(e["lateral"]))
    assert e["x"][0] >= wake.WINDOW_X[0] and e["x"][-1] <= wake.WINDOW_X[1]
    assert np.isnan(e["frames"]).any()  # the sphere is masked
    assert sorted(e["convergence"]["storage"]) == ["float16s", "float32", "float32", "float32"]


def test_long_table_orders_groups_and_fills_gaps(tmp_path):
    path = tmp_path / "accuracy.csv"
    path.write_text(
        "case,metric,storage,value\nA,err,float16s,2\nA,err,float32,1\nB,err,float32,3\n"
    )
    t = misc.long_table(path, "storage", misc.STORAGE_ORDER)
    assert t["groups"] == ["float32", "float16s"] and t["cases"] == ["A", "B"]
    assert t["values"][0].tolist() == [1, 2] and np.isnan(t["values"][1, 1])


def test_case_data_writers_save_the_figure_keys(tmp_path):
    from lbm.cases import lid_driven_cavity, poiseuille, taylor_green

    tg = [taylor_green.run_taylor_green(n=n, decay_times=0.2) for n in (8, 16)]
    taylor_green.write_figure_data(tg, tmp_path / "tg.npz", 0.8, "trt", "numpy")
    cavity = lid_driven_cavity.run_cavity(reynolds=100, n=12, tol=1e-3)
    lid_driven_cavity.write_figure_data(cavity, tmp_path / "cavity.npz")
    runs = {(c, 1.0): poiseuille.run_poiseuille(6, 1.0, c, tol=1e-6) for c in ("bgk", "trt")}
    poiseuille.write_figure_data(runs, tmp_path / "poiseuille.npz")
    assert set(misc.load_npz(tmp_path / "tg.npz")) >= {"n", "l2_error", "tau", "collision"}
    c = misc.load_npz(tmp_path / "cavity.npz")
    assert c["vorticity"].shape == (12, 12) and len(c["ghia_u"]) == len(c["ghia_y"])
    p = misc.load_npz(tmp_path / "poiseuille.npz")
    assert p["collision"] == ["bgk", "trt"] and p["u"].shape == (2, 6)


def test_ibm_adapter_reads_the_case_module_layout(tmp_path):
    import data_ibm as ibm

    synthetic_fixtures.write_ibm(tmp_path)
    [(stem, d)] = ibm.oscillating_cylinder_runs(tmp_path / "ibm")
    assert stem == "oscillating_cylinder-D40-synthetic"
    assert d["time_periods"][0] == pytest.approx(0.25)  # Dütsch time starts a quarter in
    assert np.all(np.diff(d["reference_phase_deg"]) >= 0)
    assert d["omega"].shape == (8, len(d["x_d"]), len(d["y_d"]))
    assert abs(d["body_x_d"]).max() == pytest.approx(5 / (2 * np.pi), rel=1e-3)  # A / D


def test_legacy_figures_never_simulate_without_refresh(tmp_path, monkeypatch):
    import make_figures

    monkeypatch.setattr(make_figures, "DATA", tmp_path)
    calls = []
    with pytest.raises(SystemExit, match="--refresh"):
        make_figures.cached("missing", lambda: calls.append(1), refresh=False)
    assert calls == []


def test_only_plausible_shedding_counts_as_shedding():
    assert wake.is_shedding(300.0, 0.137)
    assert not wake.is_shedding(100.0, 1.91)  # Re 100 pressure outlet: acoustic ringing
    assert not wake.is_shedding(300.0, 1.91)  # outside the sphere's shedding range
    assert not wake.is_shedding(300.0, float("nan"))


def test_benchmark_tables_leave_out_l2_resident_grids(tmp_path):
    rows = _summary(tmp_path, [
        "g,2,cuda-aa,float32,float16s,256,5100,184,150,125,36,180,5.0,918,5500,True,a.csv",
        "g,2,cuda-aa,float32,float16s,2048,3900,140,150,93,36,180,5.0,702,5500,False,a.csv",
    ])  # fmt: skip
    t = bench.throughput_table(rows, "g")
    assert t["mlups_med"].tolist() == [3900.0] and t["pct_hi"].tolist() == [93.0]


def test_collision_split_into_stability_and_accuracy(tmp_path):
    import data_collision as coll

    details = {m: {"energy": [2.0, 1.5, 1.0], "times": [0, 50, 100], "steps_per_tc": 50.0,
                   "diverged_at": None if m == "regularized" else 100}
               for m in ("bgk", "trt", "regularized")}  # fmt: skip
    record = {"results": {"case": "TGV 3D", "details": details}}
    (tmp_path / "collision-tgv-1.json").write_text(json.dumps(record))
    (tmp_path / "comparison.csv").write_text(
        "case,metric,model,value\nTGV 3D,steps,trt,100\n"
        "Cavity,err,trt,0.005\nCavity,err,bgk,0.006\n"
    )
    stability = coll.stability_cases(tmp_path)
    (case,) = stability
    assert case["models"] == ["bgk", "trt", "regularized"]
    assert case["curves"]["trt"]["diverged_tc"] == 2.0 and case["curves"]["trt"]["e"][-1] == 0.5
    assert np.isnan(case["curves"]["regularized"]["diverged_at"])
    acc = coll.accuracy_table(tmp_path / "comparison.csv", stability)
    assert acc["cases"] == ["Cavity"] and acc["groups"] == ["bgk", "trt"]


def test_section_radius_of_an_off_centre_cut():
    assert wake.section_radius(np.array([-4.0]), 16) == pytest.approx(0.5)  # cut through centre
    z = np.array([-(64.5) / 16])  # centre at node 64.5: the cut at 64 is half a node off
    assert wake.section_radius(z, 16) == pytest.approx(np.sqrt(0.25 - (0.5 / 16) ** 2))


def test_wake_runs_keep_the_newest_record_of_a_configuration(tmp_path):
    synthetic_fixtures.write_sphere_wake(tmp_path)
    directory = tmp_path / "sphere_wake" / "synthetic-re300"
    record = json.loads(next(directory.glob("sphere_wake-20261220T000000Z.json")).read_text())
    record["results"]["cd_mean"] = 9.9
    record["environment"]["timestamp_utc"] = "2026-12-21T00:00:00Z"
    (directory / "sphere_wake-20261221T000000Z.json").write_text(json.dumps(record))
    runs = wake.wake_runs(tmp_path / "sphere_wake")
    d16 = [r for r in runs if r["diameter"] == 16]
    assert len(d16) == 1 and d16[0]["cd_mean"] == 9.9


def test_wake3d_loader_reads_snapshots_in_time_order(tmp_path):
    synthetic_fixtures.write_wake3d(tmp_path, snapshots=3)
    directory = tmp_path / "sphere_wake" / "re300-3d"
    assert wake.wake3d_directories(tmp_path / "sphere_wake") == [directory]
    files = wake.wake3d_files(directory)
    snaps = [wake.wake3d_snapshot(p) for p in files]
    assert [s["time"] for s in snaps] == sorted(s["time"] for s in snaps)
    d = snaps[-1]
    assert d["q"].shape == (len(d["x"]), len(d["y"]), len(d["z"])) and d["q"].dtype == np.float32
    (x0, x1), (y0, y1), _ = wake.WAKE3D_WINDOW
    assert x0 - 1e-9 <= d["x"][0] and d["x"][-1] <= x1 + 1e-9 and y0 - 1e-9 <= d["y"][0]
    assert d["x"][1] - d["x"][0] == pytest.approx(synthetic_fixtures.WAKE3D_SPACING)
    assert d["radius"] == 0.5 and d["storage"] == "float32"
    xx, yy, zz = np.meshgrid(d["x"], d["y"], d["z"], indexing="ij")
    near = np.sqrt(xx**2 + yy**2 + zz**2) < 0.5 + 0.5 * d["spacing"]
    assert np.abs(d["q"][near]).max() < 0.5  # masked at the wall (smoothing leaks a little)
    level = wake.wake3d_iso_level(d["q"], d["x"])
    assert level in (0.1, 0.2, 0.5, 1.0, 2.0, 5.0) and (d["q"] >= level).any()


def test_gaussian_smooth_keeps_the_mean_and_spreads_a_spike():
    a = np.zeros((9, 9, 9))
    a[4, 4, 4] = 1.0
    s = wake.gaussian_smooth(a, 1.0)
    assert s.sum() == pytest.approx(1.0) and s[4, 4, 4] < 0.1 and s[4, 4, 5] > 0


def test_nice_level_rounds_to_1_2_5():
    assert [wake.nice_level(v) for v in (0.13, 0.31, 0.74, 1.6, 40.0)] == [0.1, 0.2, 1.0, 2.0, 50.0]


def test_band_strouhal_ignores_a_stronger_peak_outside_the_shedding_band():
    t = np.arange(20000) * 0.01
    lift = 0.07 + 0.01 * np.sin(2 * np.pi * 0.133 * t) + 0.05 * np.sin(2 * np.pi * 2.83 * t)
    assert wake.band_strouhal(t, lift) == pytest.approx(0.133, rel=5e-3)


def test_wake3d_loader_accepts_missing_speed_and_uses_the_fluid_flags(tmp_path):
    synthetic_fixtures.write_wake3d(tmp_path, snapshots=1)
    (path,) = wake.wake3d_files(tmp_path / "sphere_wake" / "re300-3d")
    with np.load(path) as data:
        arrays = {k: data[k] for k in data.files if k != "speed"}
    fluid = np.full(arrays["q"].shape, 2, dtype=np.uint8)
    fluid[:, :, 5:8] = 1  # flag x = -1.0 ... -0.8 D (inside the drawn window) as wall-adjacent
    arrays["q"] = np.full(arrays["q"].shape, 9.0, dtype=np.float16)
    np.savez(path, **arrays, fluid=fluid)
    d = wake.wake3d_snapshot(wake.wake3d_files(path.parent)[0])
    assert "speed" not in d and "fluid" not in d
    assert d["q"][-1, 0, 0] == pytest.approx(9.0)  # unflagged far field keeps its value
    assert d["x"][1] == pytest.approx(-0.9) and d["q"][1, 0, 0] < 4.5  # flagged band masked
