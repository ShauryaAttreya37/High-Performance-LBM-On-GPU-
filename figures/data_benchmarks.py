"""Benchmark data for the Makie figures: read ``results/benchmarks/summary.csv``.

The table is written by ``benchmarks/collect_benchmarks.py`` (one row per
gpu, dim, variant, dtype, storage, size). Columns used here: ``gpu``,
``dim``, ``variant``, ``storage``, ``size``, ``mlups``, ``pct_of_copy_peak``,
``copy_peak_gbs``, ``arithmetic_intensity``, ``gflops``, ``fp32_peak_gflops``.

Each figure shows one value per (dim, variant, storage): the median over the
grid sizes, with the range over sizes as whiskers. Grids flagged
``l2_resident`` (they fit in the L2 cache, so they can beat DRAM bandwidth)
are left out; above that, throughput no longer depends on the size, which is
why sizes are not on the axes.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

CPU_VARIANTS = ("numpy",)
"""Not GPU kernels: left out of the GPU throughput and roofline figures."""


def read_summary(path: Path) -> list[dict]:
    """Rows of ``summary.csv`` with numbers parsed (empty cells become NaN)."""
    numeric = {
        "mlups",
        "pct_of_copy_peak",
        "copy_peak_gbs",
        "arithmetic_intensity",
        "gflops",
        "fp32_peak_gflops",
        "bandwidth_gbs",
    }
    rows = []
    with Path(path).open(newline="") as handle:
        for raw in csv.DictReader(handle):
            row = dict(raw)
            for key in numeric:
                text = (row.get(key) or "").strip()
                row[key] = float(text) if text else math.nan
            row["dim"], row["size"] = int(row["dim"]), int(row["size"])
            rows.append(row)
    return rows


def is_l2_resident(row: dict) -> bool:
    return str(row.get("l2_resident", "")).strip().lower() in {"true", "1", "yes"}


def gpus(rows: list[dict]) -> list[str]:
    return sorted({r["gpu"] for r in rows})


def _stats(values: list[float]) -> tuple[float, float, float]:
    finite = np.asarray([v for v in values if math.isfinite(v)], dtype=float)
    if finite.size == 0:
        return math.nan, math.nan, math.nan
    return float(np.median(finite)), float(finite.min()), float(finite.max())


def _groups(rows: list[dict], gpu: str, keep) -> dict[tuple, list[dict]]:
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        if r["gpu"] == gpu and keep(r) and not is_l2_resident(r):
            groups.setdefault((r["dim"], r["variant"], r["storage"]), []).append(r)
    return groups


def throughput_table(rows: list[dict], gpu: str) -> dict:
    """Median / min / max over sizes of MLUPS and % of copy peak, CUDA kernels only."""
    groups = _groups(rows, gpu, lambda r: r["variant"].startswith("cuda-"))
    out: dict[str, list] = {k: [] for k in ("dim", "variant", "storage", "sizes")}
    for key in ("mlups", "pct"):
        for stat in ("med", "lo", "hi"):
            out[f"{key}_{stat}"] = []
    for (dim, variant, storage), members in sorted(groups.items()):
        out["dim"].append(dim)
        out["variant"].append(variant)
        out["storage"].append(storage)
        out["sizes"].append(", ".join(str(m["size"]) for m in members))
        for key, column in (("mlups", "mlups"), ("pct", "pct_of_copy_peak")):
            med, lo, hi = _stats([m[column] for m in members])
            out[f"{key}_med"].append(med)
            out[f"{key}_lo"].append(lo)
            out[f"{key}_hi"].append(hi)
    return _as_arrays(out)


def roofline_table(rows: list[dict], gpu: str) -> dict:
    """One point per (dim, variant, storage) on the GPU: intensity and median GFLOP/s."""
    groups = _groups(rows, gpu, lambda r: r["variant"] not in CPU_VARIANTS)
    out: dict[str, list] = {k: [] for k in ("dim", "variant", "storage", "ai", "gflops")}
    for (dim, variant, storage), members in sorted(groups.items()):
        out["dim"].append(dim)
        out["variant"].append(variant)
        out["storage"].append(storage)
        out["ai"].append(members[0]["arithmetic_intensity"])
        out["gflops"].append(_stats([m["gflops"] for m in members])[0])
    return _as_arrays(out)


def roofs(rows: list[dict], gpu: str) -> dict:
    """Bandwidth roof (median measured copy peak, GB/s) and the FP32 roof (GFLOP/s)."""
    mine = [r for r in rows if r["gpu"] == gpu]
    return {
        "copy_peak_gbs": _stats([r["copy_peak_gbs"] for r in mine])[0],
        "fp32_peak_gflops": _stats([r["fp32_peak_gflops"] for r in mine])[0],
    }


def _as_arrays(columns: dict[str, list]) -> dict:
    """Numbers as float arrays (dim as int); strings stay lists for juliacall."""
    out = {}
    for key, values in columns.items():
        if key == "dim":
            out[key] = np.asarray(values, dtype=np.int64)
        elif values and isinstance(values[0], str):
            out[key] = list(values)
        else:
            out[key] = np.asarray(values, dtype=float)
    return out
