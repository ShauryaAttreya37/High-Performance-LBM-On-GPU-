"""Pure helpers of the evidence scripts (no GPU): CSV contracts, labels, metric bookkeeping.

The three scripts in ``benchmarks/`` (``precision_study``, ``collision_study``,
``ibm_throughput``) write the CSVs that ``figures/data_misc.py`` reads. These
tests pin the contract columns, the baseline-row rule of the long tables, and
that what is written reads back through the figure loaders unchanged.
"""

import csv
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from benchmarks import collision_study, ibm_throughput, precision_study

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "figures"))

import data_misc as misc  # noqa: E402


def header(path: Path) -> list[str]:
    with path.open(newline="") as handle:
        return next(csv.reader(handle))


# ---------------------------------------------------------------- ibm_throughput


def fake_samples() -> dict:
    return {
        version: {
            backend: {"empty": [2000.0, 2010.0], "ibm": [scale * 1000.0, scale * 900.0]}
            for backend in ibm_throughput.BACKENDS
        }
        for version, scale in (("before", 0.4), ("after", 1.8))
    }


def test_throughput_rows_take_the_best_sample_and_ratio_to_empty():
    rows = ibm_throughput.throughput_rows(fake_samples())
    assert [r["config"] for r in rows] == [
        ibm_throughput.config_label(b) for b in ibm_throughput.BACKENDS
    ]
    assert rows[0]["before_mlups"] == 400.0 and rows[0]["after_mlups"] == 1800.0
    assert rows[0]["after_ratio"] == pytest.approx(1800.0 / 2010.0)


def test_best_rejects_no_samples():
    with pytest.raises(ValueError, match="no samples"):
        ibm_throughput.best([])


def test_throughput_csv_has_contract_columns_first_and_reads_back(tmp_path):
    rows = ibm_throughput.throughput_rows(fake_samples())
    path = ibm_throughput.write_throughput_csv(rows, tmp_path / "ibm" / "throughput.csv")
    assert tuple(header(path)[:3]) == ("config", "before_mlups", "after_mlups")
    loaded = misc.ibm_throughput(path)
    assert loaded["config"] == [r["config"] for r in rows]
    np.testing.assert_allclose(loaded["after"], [1800.0, 1800.0])


def test_process_summary_drops_paths_and_arguments():
    line = "562272, /home/someone/.local/opt/app/app --type=gpu-process --x=1, 3 MiB"
    assert ibm_throughput.process_summary(line) == "app, 3 MiB"


def test_throughput_steps_must_be_even():
    with pytest.raises(SystemExit):
        ibm_throughput.parse_args(["--steps", "101"])


def test_before_ref_defaults_to_the_last_commit_before_the_fused_ibm():
    # "before" must stay the CuPy pre-pass code after the fused IBM is committed.
    assert ibm_throughput.parse_args([]).before_ref == "1fc9edc"
    assert ibm_throughput.parse_args(["--before-ref", "abc123"]).before_ref == "abc123"


def _has_commit(ref: str) -> bool:
    """False in a shallow clone (CI's default checkout) that lacks ``ref``."""
    done = subprocess.run(
        ["git", "-C", str(ibm_throughput.REPO), "cat-file", "-e", f"{ref}^{{commit}}"],
        capture_output=True, check=False,
    )  # fmt: skip
    return done.returncode == 0


needs_before_ref = pytest.mark.skipif(
    not _has_commit(ibm_throughput.BEFORE_REF),
    reason="before-ref commit not in this clone (shallow checkout)",
)


@needs_before_ref
def test_extract_src_archives_the_requested_ref_not_head(tmp_path):
    src = ibm_throughput.extract_committed_src(tmp_path, ibm_throughput.BEFORE_REF)
    assert (src / "lbm" / "ibm.py").is_file()
    # The fused IBM kernels were added after 1fc9edc.
    assert not (src / "lbm" / "backends" / "kernels" / "ibm.cu").exists()


@needs_before_ref
def test_code_versions_name_the_before_ref_and_its_full_sha():
    versions = ibm_throughput.code_versions(ibm_throughput.BEFORE_REF)
    assert versions["before_ref"] == "1fc9edc"
    assert versions["before_sha"].startswith("1fc9edc") and len(versions["before_sha"]) == 40
    assert versions["before_sha"] in versions["before_code"]
    assert versions["after_code"] == "working tree src"


# ---------------------------------------------------------------- precision_study


@pytest.mark.parametrize(("height", "tau", "expected"), [(8, 1.0, 384.0), (16, 0.8, 2560.0)])
def test_h2_over_nu(height, tau, expected):
    assert precision_study.h2_over_nu(height, tau) == pytest.approx(expected)


def test_precision_rows_round_trip_through_the_figure_loader(tmp_path):
    values = {"float16c": 4e-3, "float32": 2e-6, "float16s": 5e-3}
    rows = precision_study.long_rows("Poiseuille H = 8", "relative L2 error", values)
    assert [r["storage"] for r in rows] == ["float32", "float16s", "float16c"]
    path = precision_study.write_accuracy_csv(rows, tmp_path / "accuracy.csv")
    assert header(path) == ["case", "metric", "storage", "value"]
    table = misc.long_table(path, "storage", misc.STORAGE_ORDER)
    assert table["groups"] == ["float32", "float16s", "float16c"]
    np.testing.assert_allclose(table["values"], [[2e-6, 5e-3, 4e-3]])


def test_precision_contract_needs_a_float32_row():
    rows = precision_study.long_rows("case", "metric", {"float16s": 1e-3})
    with pytest.raises(ValueError, match="no float32 row"):
        precision_study.check_contract(rows)


@pytest.mark.parametrize("bad", [-1e-3, float("nan"), float("inf")])
def test_precision_contract_needs_finite_non_negative_values(bad):
    rows = precision_study.long_rows("case", "metric", {"float32": 1e-6, "float16s": bad})
    with pytest.raises(ValueError, match="finite and non-negative"):
        precision_study.check_contract(rows)


def test_storage_injection_swaps_storage_into_the_case_params():
    from types import SimpleNamespace

    from lbm import SimulationParams

    calls = []
    module = SimpleNamespace(make_solver=lambda params, backend="numpy": calls.append(params))
    params = SimulationParams(nx=4, ny=4, tau=0.8)
    for storage in ("float32", "float16c"):
        seen = []
        with precision_study.storage_injected(module, storage, seen):
            module.make_solver(params, backend="numpy")
        assert seen == calls[-1:]
    assert calls[0].storage is None and calls[1].storage == "float16c"
    assert calls[1].tau == params.tau and calls[1].shape == params.shape


def test_precision_storages_must_include_float32():
    with pytest.raises(SystemExit):
        precision_study.parse_args(["--storages", "float16s"])


# ---------------------------------------------------------------- collision_study


def test_tgv_tau_matches_the_reynolds_number():
    tau = collision_study.tgv_tau(32)
    k = 2 * math.pi / 32
    assert collision_study.TGV_VELOCITY / (k * (tau - 0.5) / 3) == pytest.approx(1600.0)
    assert tau == pytest.approx(0.50095, abs=1e-5)


def test_sample_steps_are_even_and_increasing():
    steps = collision_study.sample_steps(50.93, 20)
    assert len(steps) == 20 and all(s % 2 == 0 for s in steps)
    assert steps == sorted(steps) and steps[-1] == 1018


def test_taylor_green_3d_fields_have_zero_mean_momentum():
    rho, ux, uy, uz = collision_study.taylor_green_3d_fields(8)
    assert rho.shape == ux.shape == (8, 8, 8)
    assert abs(ux.mean()) < 1e-15 and abs(uy.mean()) < 1e-15 and not uz.any()


def trajectory(diverged_at=None, last_tc=20):
    t = collision_study.Trajectory(steps_per_tc=50.93)
    t.times = [0, *collision_study.sample_steps(t.steps_per_tc, last_tc)]
    t.energy = [1.0 / (1 + i) for i in range(len(t.times))]
    t.max_speed = [0.1] * len(t.times)
    t.diverged_at = diverged_at
    return t


def test_tgv_metrics_of_a_surviving_run():
    metrics = collision_study.tgv_metrics(trajectory())
    assert metrics["steps run before divergence (horizon 1018)"] == 1018
    assert metrics["E/E0 at t_c = 10"] == pytest.approx(1 / 11)
    assert metrics["max |u|/U before end or divergence"] == pytest.approx(1.0)


def test_tgv_metrics_of_a_diverged_run_are_nan_after_divergence():
    metrics = collision_study.tgv_metrics(trajectory(diverged_at=290, last_tc=5))
    assert metrics["steps run before divergence (horizon 1018)"] == 290
    assert metrics["E/E0 at t_c = 5"] == pytest.approx(1 / 6)
    assert math.isnan(metrics["E/E0 at t_c = 10"]) and math.isnan(metrics["E/E0 at t_c = 20"])


def test_comparison_rows_need_trt_and_round_trip_with_nan(tmp_path):
    result = collision_study.CaseResult(
        slug="x", case="TGV", metrics={"E/E0": {"regularized": 0.5, "trt": float("nan")}},
        details={},
    )  # fmt: skip
    rows = collision_study.long_rows(result)
    assert [r["model"] for r in rows] == ["trt", "regularized"]
    path = collision_study.write_comparison_csv(rows, tmp_path / "comparison.csv")
    assert header(path) == ["case", "metric", "model", "value"]
    table = misc.long_table(path, "model", misc.MODEL_ORDER)
    assert table["groups"] == ["trt", "regularized"]
    assert math.isnan(table["values"][0, 0]) and table["values"][0, 1] == 0.5
    with pytest.raises(ValueError, match="no trt row"):
        collision_study.check_contract(rows[1:])
