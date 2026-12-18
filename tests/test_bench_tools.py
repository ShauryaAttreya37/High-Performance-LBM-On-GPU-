"""Pure-Python helpers of the benchmark and aggregation tools (no GPU needed).

The numbers are the ones the memory-bound argument rests on: a node update
moves Q populations in and Q out, so D3Q19 in float32 costs 2 * 19 * 4 =
152 bytes and in 16-bit storage 76; D2Q9 costs 72 and 36.
"""

import csv
import json
from argparse import Namespace

import pytest

from benchmarks import bench_mlups, collect_benchmarks

MIB = 2**20
L4_L2_BYTES = 48 * MIB


@pytest.mark.parametrize(
    ("q", "storage_bytes", "expected"),
    [(19, 4, 152), (19, 2, 76), (9, 4, 72), (9, 2, 36)],
)
def test_bytes_per_update(q, storage_bytes, expected):
    assert bench_mlups.bytes_per_update(q, storage_bytes) == expected


@pytest.mark.parametrize(
    ("name", "slug"),
    [
        ("NVIDIA GeForce RTX 3050 6GB Laptop GPU", "rtx3050-6gb-laptop"),
        ("NVIDIA L4", "l4"),
        ("Tesla T4", "tesla-t4"),
    ],
)
def test_gpu_slug(name, slug):
    assert bench_mlups.gpu_slug(name) == slug


def test_sizes_beyond_l2_keeps_128_cubed_and_drops_64_cubed_on_l4():
    kept = bench_mlups.sizes_beyond_l2(
        [64, 128], dim=3, bytes_per_node=152, l2_bytes=L4_L2_BYTES, multiple=4
    )
    assert kept == [128]


def test_sizes_beyond_l2_multiple_zero_keeps_everything():
    sizes = [8, 16]
    assert bench_mlups.sizes_beyond_l2(sizes, 2, 72, L4_L2_BYTES, 0) == sizes


def test_flops_per_update_scales_with_q():
    assert collect_benchmarks.flops_per_update(19) > collect_benchmarks.flops_per_update(9) > 0


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _plan_args(backends, storage, sizes=(64, 128), dim=3):
    return Namespace(
        backends=backends, storage=storage, sizes=list(sizes), dim=dim,
        dtype="float32", min_l2_multiple=4.0,
    )  # fmt: skip


def test_plan_skips_16_bit_storage_for_non_cuda_backends():
    runs, notes = bench_mlups.plan_runs(
        _plan_args(["cupy", "cuda-aa"], ["float32", "float16s"], sizes=(256,)), L4_L2_BYTES
    )
    assert ("cupy", "float16s", 256) not in runs
    assert ("cupy", "float32", 256) in runs
    assert ("cuda-aa", "float16s", 256) in runs
    assert any("cupy float16s" in note for note in notes)


def test_plan_applies_the_l2_filter_per_storage():
    runs, _ = bench_mlups.plan_runs(_plan_args(["cuda-aa"], ["float32", "float16s"]), L4_L2_BYTES)
    assert ("cuda-aa", "float32", 128) in runs
    assert all(size == 128 for _, _, size in runs)


def test_collect_reads_real_old_csv_headers(tmp_path):
    # Header copied from results/benchmarks/rtx3050-6gb-laptop/mlups_float32.csv:
    # no dim, no peak_gbs.
    old = {
        "backend": "cuda-naive", "dtype": "float32", "size": 1024, "steps": 222,
        "seconds": 0.8, "mlups": 280.0, "bandwidth_gbs": 40.0,
        "fraction_of_peak": 0.26, "fits_in_l2": False,
    }  # fmt: skip
    _write_csv(tmp_path / "rtx3050-6gb-laptop" / "mlups_float32.csv", [old])
    (row,) = collect_benchmarks.collect(tmp_path)
    assert (row.dim, row.storage, row.bytes_per_update) == (2, "float32", 72)
    assert row.pct_of_copy_peak == pytest.approx(26.0)
    assert row.copy_peak_gbs != row.copy_peak_gbs  # NaN: the old file has no peak


def test_collect_keeps_float64_apart_from_float32(tmp_path):
    base = {
        "backend": "cuda-aa", "dim": 3, "size": 64, "steps": 1, "seconds": 1.0,
        "peak_gbs": 150.0, "fraction_of_peak": 0.5, "fits_in_l2": False,
    }  # fmt: skip
    _write_csv(
        tmp_path / "gpu-x" / "a.csv",
        [
            base | {"dtype": "float32", "mlups": 600.0, "bandwidth_gbs": 91.0},
            base | {"dtype": "float64", "mlups": 130.0, "bandwidth_gbs": 40.0},
        ],
    )
    rows = collect_benchmarks.collect(tmp_path)
    assert {(r.dtype, r.storage, r.bytes_per_update) for r in rows} == {
        ("float32", "float32", 152),
        ("float64", "float64", 304),
    }


def test_summary_has_roofline_inputs(tmp_path):
    row = {
        "backend": "cuda-aa", "dtype": "float32", "dim": 3, "size": 128, "steps": 1,
        "seconds": 1.0, "mlups": 600.0, "bandwidth_gbs": 91.2, "peak_gbs": 150.0,
        "fraction_of_peak": 0.608, "fits_in_l2": False, "storage": "float16s",
        "bytes_per_update": 76, "pct_of_copy_peak": 60.8, "l2_resident": False,
    }  # fmt: skip
    _write_csv(tmp_path / "l4" / "a.csv", [row])
    out = tmp_path / "summary.csv"
    collect_benchmarks.write_summary(collect_benchmarks.collect(tmp_path), out)
    (written,) = list(csv.DictReader(out.open()))
    assert written["gpu"] == "l4"
    assert float(written["arithmetic_intensity"]) == pytest.approx(380 / 76)
    assert float(written["gflops"]) == pytest.approx(600e6 * 380 / 1e9)
    assert float(written["fp32_peak_gflops"]) == 30300.0
    assert float(written["copy_peak_gbs"]) == 150.0


def test_publish_copies_csv_and_writes_record(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(bench_mlups, "OUTPUT", tmp_path / "outputs")
    csv_path = tmp_path / "mlups_test.csv"
    csv_path.write_text("a\n1\n")
    measurement = bench_mlups.Measurement(
        backend="cuda-aa", dtype="float32", dim=2, size=8, steps=2, seconds=1.0, mlups=5.0,
        bandwidth_gbs=1.0, peak_gbs=2.0, fraction_of_peak=0.5, fits_in_l2=False,
        gpu_name="NVIDIA L4", storage="float32", bytes_per_update=72,
        pct_of_copy_peak=50.0, l2_resident=False,
    )  # fmt: skip
    args = Namespace(dim=2, dtype="float32", sizes=[8], backends=["cuda-aa"],
                     storage=["float32"], min_l2_multiple=0.0)  # fmt: skip
    record = bench_mlups.publish([measurement], csv_path, args)
    assert record.parent == bench_mlups.PUBLISH_ROOT / "l4"
    assert record.exists()
    assert (record.parent / "mlups_test.csv").read_text() == "a\n1\n"


_OLD_ROW = {
    "backend": "cuda-aa", "dtype": "float32", "size": 2048, "steps": 1, "seconds": 1.0,
    "mlups": 1667.0, "bandwidth_gbs": 120.0, "fraction_of_peak": 0.98, "fits_in_l2": False,
}  # fmt: skip


def test_collect_prefers_the_newer_schema_over_the_later_file_name(tmp_path):
    """The real case: an old-format CSV sorts after the newer one by name."""
    new = _OLD_ROW | {"dim": 2, "mlups": 2122.0, "peak_gbs": 156.0}
    _write_csv(tmp_path / "g" / "a_new_format.csv", [new])
    _write_csv(tmp_path / "g" / "z_old_format.csv", [_OLD_ROW])
    (row,) = collect_benchmarks.collect(tmp_path)
    assert row.mlups == 2122.0 and row.source == "a_new_format.csv"


def test_collect_prefers_the_newest_run_record(tmp_path):
    first = _OLD_ROW | {"dim": 2, "peak_gbs": 156.0, "mlups": 1.0}
    second = first | {"mlups": 2.0}
    _write_csv(tmp_path / "g" / "b.csv", [first])
    _write_csv(tmp_path / "g" / "a.csv", [second])
    for name, stamp in (("b.csv", "2026-01-01T00:00:00Z"), ("a.csv", "2026-02-01T00:00:00Z")):
        record = {"results": {"csv": name}, "environment": {"timestamp_utc": stamp}}
        (tmp_path / "g" / f"{name}.json").write_text(json.dumps(record))
    (row,) = collect_benchmarks.collect(tmp_path)
    assert row.mlups == 2.0  # a.csv: newer record, although b.csv sorts later by name
