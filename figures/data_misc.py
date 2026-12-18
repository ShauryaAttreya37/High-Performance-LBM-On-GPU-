"""Data for the smaller figure families: IBM throughput, 16-bit accuracy, collision models, cases.

Data contracts (what each producer writes under ``results/``):

IBM oscillating cylinder: see ``data_ibm.py`` (it reads the producer's own layout).

IBM throughput, ``results/ibm/throughput.csv``: ``config, before_mlups, after_mlups,
before_empty_mlups, after_empty_mlups`` (the empty-domain MLUPS of the same grid; the
producer also writes ``before_ratio, after_ratio``). "Before" is the previous release
(git HEAD), "after" the working tree.

16-bit accuracy, ``results/precision/accuracy.csv`` (long format):
``case, metric, storage, value`` with storage in float32 / float16s / float16c
and value the metric (e.g. relative error vs the reference) for that storage.

Collision models, ``results/collision/comparison.csv``: ``case, metric, model,
value`` with model in trt / regularized (bgk optional).

Cases (``python -m lbm.cases.<case> --plot`` writes these to ``outputs/``;
copy them to ``results/cases/`` to publish): ``taylor_green_convergence.npz``,
``cavity_re<Re>_n<n>.npz``, ``poiseuille.npz`` (keys in each case module).
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

STORAGE_ORDER = ("float32", "float16s", "float16c")
MODEL_ORDER = ("bgk", "trt", "regularized")


def _npz(path: Path) -> dict:
    with np.load(path) as data:
        return {k: (data[k].item() if data[k].ndim == 0 else data[k]) for k in data.files}


def ibm_throughput(path: Path) -> dict:
    with Path(path).open(newline="") as handle:
        rows = list(csv.DictReader(handle))

    def column(name: str) -> np.ndarray:
        return np.array([float(r.get(name) or "nan") for r in rows])

    return {
        "config": [r["config"] for r in rows],
        "before": column("before_mlups"),
        "after": column("after_mlups"),
        "before_empty": column("before_empty_mlups"),
        "after_empty": column("after_empty_mlups"),
    }


def long_table(path: Path, group_column: str, order: tuple[str, ...]) -> dict:
    """``case, metric, <group>, value`` -> rows (case, metric) x groups matrix (NaN if absent)."""
    with Path(path).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    keys: list[tuple[str, str]] = []
    for r in rows:
        if (r["case"], r["metric"]) not in keys:
            keys.append((r["case"], r["metric"]))
    present = {r[group_column] for r in rows}
    groups = [g for g in order if g in present] + sorted(present - set(order))
    values = np.full((len(keys), len(groups)), np.nan)
    for r in rows:
        values[keys.index((r["case"], r["metric"])), groups.index(r[group_column])] = float(
            r["value"]
        )
    return {
        "cases": [c for c, _ in keys],
        "metrics": [m for _, m in keys],
        "groups": groups,
        "values": values,
    }


def case_files(directory: Path) -> dict[str, list[Path]]:
    """The case-figure data files present in ``directory`` (results/cases)."""
    d = Path(directory)
    return {
        "taylor_green": sorted(d.glob("taylor_green_convergence*.npz")),
        "cavity": sorted(d.glob("cavity_re*_n*.npz")),
        "poiseuille": sorted(d.glob("poiseuille*.npz")),
    }


def load_npz(path: Path) -> dict:
    """npz as a dict; 0-d arrays become Python scalars, string arrays lists."""
    data = _npz(path)
    return {
        k: (v.tolist() if isinstance(v, np.ndarray) and v.dtype.kind == "U" else v)
        for k, v in data.items()
    }
