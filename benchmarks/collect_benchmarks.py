"""Aggregate the published benchmark CSVs into one tidy table (data only).

Reads ``results/benchmarks/*/*.csv`` (one directory per GPU, written by
``bench_mlups.py --publish``) and writes ``results/benchmarks/summary.csv``,
one row per (gpu, dim, variant, dtype, storage, size). Plots are not drawn
here: every figure in this project is made with Makie in Julia from this
table, which carries the roofline inputs next to the measurements.

Columns: ``mlups``, ``bandwidth_gbs`` (achieved), ``copy_peak_gbs`` (measured
device copy, read + write), ``pct_of_copy_peak``, ``bytes_per_update``,
``flops_per_update``, ``arithmetic_intensity`` (FLOP per DRAM byte),
``gflops`` (achieved), ``fp32_peak_gflops`` (flat roof; the slanted roof is
``copy_peak_gbs * arithmetic_intensity``), ``l2_resident``, ``source``.

FLOP count of one ``collide_node`` update, counting a fused multiply-add as
two operations and leaving out forcing and boundary link rules:

* moments (density and momentum): about 3 adds per direction;
* equilibrium: about 10 per direction (c.u, the quadratic terms, the weight);
* relaxation of each opposite pair (two non-equilibrium parts, symmetric and
  antisymmetric relaxation, two updates): about 14 per pair, 7 per direction.

That is roughly 20 FLOP per population: ~180 for D2Q9 and ~380 for D3Q19.
Against 72 or 152 DRAM bytes that is 2.5 FLOP/byte, far below the ridge
point of any current GPU (roughly 20-70 FLOP/byte), so the kernels sit on the
bandwidth roof and storage precision, not arithmetic, is the lever.

CSVs from before the ``dim``/``storage``/``peak_gbs`` columns existed are read
too: a missing ``dim`` means 2 (3D runs always wrote it), a missing storage
is labelled with the compute dtype, a missing peak stays empty.

When the same key appears in several files, the row from the newest file wins.
"Newest" is decided, in this order, by: the timestamp of the run record that
``bench_mlups.py --publish`` writes beside a CSV (``results.csv`` names it);
the CSV's schema generation (files from a newer ``bench_mlups`` carry more of
``NEWER_COLUMNS``; copied files lose their real modification times, the
columns they were written with do not); the file's modification time; its name.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path

RESULTS = Path("results/benchmarks")
FLOPS_PER_POPULATION = 20
"""Approximate FLOP per population per update (see the module docstring)."""

FP32_PEAK_GFLOPS = {
    "rtx3050-6gb-laptop": 5500.0,
    "l4": 30300.0,
}
"""Approximate peak FP32 GFLOP/s: 2 x CUDA cores x boost clock (laptop GPU clocks vary
with power state, so that entry is a round estimate); L4 from NVIDIA's datasheet."""

_Q_BY_DIM = {2: 9, 3: 19}
_ITEMSIZE = {"float32": 4, "float64": 8}
_SIXTEEN_BIT = ("float16s", "float16c")


@dataclass(frozen=True)
class SummaryRow:
    gpu: str
    dim: int
    variant: str
    dtype: str
    storage: str
    size: int
    mlups: float
    bandwidth_gbs: float
    copy_peak_gbs: float
    pct_of_copy_peak: float
    bytes_per_update: int
    flops_per_update: int
    arithmetic_intensity: float
    gflops: float
    fp32_peak_gflops: float
    l2_resident: bool
    source: str


def flops_per_update(q: int) -> int:
    return FLOPS_PER_POPULATION * q


def _number(raw: dict[str, str], key: str) -> float:
    text = (raw.get(key) or "").strip()
    return float(text) if text else math.nan


def _truthy(text: str) -> bool:
    return text.strip().lower() in {"true", "1", "yes"}


def _parse_row(raw: dict[str, str], gpu: str, source: str) -> SummaryRow:
    dim = int(raw["dim"]) if raw.get("dim") else 2
    dtype = raw["dtype"]
    storage = raw.get("storage") or dtype
    q = _Q_BY_DIM[dim]
    itemsize = 2 if storage in _SIXTEEN_BIT else _ITEMSIZE[dtype]
    per_update = int(raw["bytes_per_update"]) if raw.get("bytes_per_update") else 2 * q * itemsize
    mlups = float(raw["mlups"])
    flops = flops_per_update(q)
    peak = _number(raw, "peak_gbs")
    pct = _number(raw, "pct_of_copy_peak")
    if math.isnan(pct):
        pct = 100 * _number(raw, "fraction_of_peak")
    resident = raw.get("l2_resident") or raw.get("fits_in_l2") or ""
    return SummaryRow(
        gpu=gpu,
        dim=dim,
        variant=raw["backend"],
        dtype=dtype,
        storage=storage,
        size=int(raw["size"]),
        mlups=mlups,
        bandwidth_gbs=mlups * 1e6 * per_update / 1e9,
        copy_peak_gbs=peak,
        pct_of_copy_peak=pct,
        bytes_per_update=per_update,
        flops_per_update=flops,
        arithmetic_intensity=flops / per_update,
        gflops=mlups * 1e6 * flops / 1e9,
        fp32_peak_gflops=FP32_PEAK_GFLOPS.get(gpu, math.nan),
        l2_resident=_truthy(resident),
        source=source,
    )


NEWER_COLUMNS = ("dim", "peak_gbs", "storage", "pct_of_copy_peak", "bytes_per_update")
"""Columns added to bench_mlups' CSV over time; more of them = a newer file."""


def _record_stamps(directory: Path) -> dict[str, str]:
    """CSV name -> newest UTC stamp of a run record in ``directory`` that names it."""
    stamps: dict[str, str] = {}
    for path in directory.glob("*.json"):
        try:
            record = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        name = (record.get("results") or {}).get("csv")
        stamp = (record.get("environment") or {}).get("timestamp_utc") or ""
        if name and stamp > stamps.get(name, ""):
            stamps[name] = stamp
    return stamps


def _schema_generation(path: Path) -> int:
    with path.open(newline="") as handle:
        header = next(csv.reader(handle), [])
    return sum(column in header for column in NEWER_COLUMNS)


def csv_files_oldest_first(root: Path) -> list[Path]:
    """``root/*/*.csv`` ordered so that a later file is newer (see the module docstring)."""
    stamps = {d: _record_stamps(d) for d in {p.parent for p in root.glob("*/*.csv")}}

    def vintage(path: Path) -> tuple:
        record = stamps[path.parent].get(path.name, "")
        return (record, _schema_generation(path), path.stat().st_mtime, path.name)

    return sorted(root.glob("*/*.csv"), key=vintage)


def collect(root: Path = RESULTS) -> list[SummaryRow]:
    """All rows under ``root/*/*.csv``, one per key (the newest file's), in a stable order."""
    latest: dict[tuple, SummaryRow] = {}
    for path in csv_files_oldest_first(root):
        with path.open(newline="") as handle:
            for raw in csv.DictReader(handle):
                row = _parse_row(raw, path.parent.name, path.name)
                latest[(row.gpu, row.dim, row.variant, row.dtype, row.storage, row.size)] = row
    return [latest[key] for key in sorted(latest)]


def write_summary(rows: list[SummaryRow], path: Path) -> None:
    names = [f.name for f in fields(SummaryRow)]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=names)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: ("" if isinstance(v, float) and math.isnan(v) else v)
                    for k, v in asdict(row).items()
                }
            )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=RESULTS)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    rows = collect(args.root)
    if not rows:
        raise SystemExit(f"no benchmark CSVs under {args.root}/*/")
    out = args.out or args.root / "summary.csv"
    write_summary(rows, out)
    print(f"{len(rows)} rows from {len({r.gpu for r in rows})} GPU(s) written to {out}")


if __name__ == "__main__":
    main()
