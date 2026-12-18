"""Validation-summary rows from the run records in ``results/validation/*.json``.

Each row is one gated quantity: what was measured, the published reference
interval, and the acceptance gate used by ``tests/validation`` (which can be
wider than the reference, e.g. a documented grid error). Three record
layouts are understood (``RunRecord.results``):

* generic (preferred for new producers): ``results["gates"]`` maps a
  quantity name to ``{"measured": x, "reference": [lo, hi], "accept": [lo, hi],
  "source": "name of the reference"}``;
  an optional ``results["labels"]`` maps the quantity to a LaTeX label;
* Schaefer-Turek (``lbm.cases.cylinder_benchmark``): ``results["measured"]``
  and ``results["intervals"]`` keyed by ``cd``, ``cl``, ``dp`` (2D-1) or
  ``cd``, ``cl``, ``st`` (2D-2), plus ``test`` and ``n``;
* sphere drag (``lbm.cases.sphere_drag``): ``results["cd"]`` against
  ``results["reference_clift_grace_weber"]`` at ``reynolds`` and ``n``.

When a record carries no gate, the gate is taken from ``FALLBACK_GATES``,
which copies the tolerances in ``tests/validation``. Only the newest record
of each case is used (file names end in a UTC stamp, so they sort by time).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

QUANTITY_LABELS = {
    "cd": r"$C_D$",
    "cl": r"$C_L$",
    "dp": r"$\Delta p$",
    "st": r"$\mathrm{St}$",
    "cd_max": r"$C_{D,\max}$",
    "cl_max": r"$C_{L,\max}$",
}

SCHAEFER_TUREK = "Schäfer & Turek (1996) interval"
CLIFT_GRACE_WEBER = "Clift–Grace–Weber correlation"
"""Reference names printed beside each row: the sphere-drag gate uses the empirical
Clift-Grace-Weber correlation (1.087 at Re 100), not Johnson & Patel's DNS value
(1.10) that the sphere-wake figures compare with; the two are never shown as one."""

FALLBACK_GATES = {
    # tests/validation/test_cylinder_benchmark.py: dp at N = 40 is a documented
    # 0.45 % grid error, gated at DP_N40 = 0.11699 +- 2e-4 instead of the interval.
    ("2D-1", 40, "dp"): (0.11699 - 2e-4, 0.11699 + 2e-4),
    # tests/validation/test_sphere_drag.py: relative tolerance on Clift-Grace-Weber.
    ("sphere", 20, "cd"): 0.03,
    ("sphere", 100, "cd"): 0.04,
}


def _row(
    case: str, quantity: str, measured: float, reference, accept, label=None, source=""
) -> dict:
    lo, hi = (float(v) for v in reference)
    a_lo, a_hi = (float(v) for v in accept)
    name = label or QUANTITY_LABELS.get(quantity, quantity)
    return {
        "label": f"{case}: {name}",
        "measured": float(measured),
        "ref_lo": lo,
        "ref_hi": hi,
        "gate_lo": a_lo,
        "gate_hi": a_hi,
        "reference_name": source,
    }


def _generic_rows(case: str, results: dict) -> list[dict]:
    labels = results.get("labels", {})
    return [
        _row(case, q, g["measured"], g["reference"], g.get("accept", g["reference"]),
             labels.get(q), g.get("source", ""))
        for q, g in results["gates"].items()
    ]  # fmt: skip


def _schaefer_turek_rows(results: dict) -> list[dict]:
    test, n = results["test"], int(results["n"])
    case = f"Schäfer–Turek {test}, $N = {n}$"
    rows = []
    for q, value in results["measured"].items():
        interval = results["intervals"].get(q)
        if interval is None:
            continue
        accept = FALLBACK_GATES.get((test, n, q), interval)
        # 2D-2 reports the maxima over a shedding period under the keys cd, cl.
        name = f"{q}_max" if test == "2D-2" and q in ("cd", "cl") else q
        rows.append(_row(case, name, value, interval, accept, source=SCHAEFER_TUREK))
    return rows


def _sphere_drag_rows(results: dict) -> list[dict]:
    re, n = round(results["reynolds"]), int(results["n"])
    ref = results["reference_clift_grace_weber"]
    tolerance = FALLBACK_GATES.get(("sphere", re, "cd"))
    accept = (ref, ref) if tolerance is None else (ref * (1 - tolerance), ref * (1 + tolerance))
    case = f"Sphere drag, $\\mathrm{{Re}} = {re}$, $D = {n}$"
    return [_row(case, "cd", results["cd"], (ref, ref), accept, source=CLIFT_GRACE_WEBER)]


def record_rows(record: dict) -> list[dict]:
    """Rows for one record; empty when the layout is not recognised."""
    results = record.get("results", {})
    if "gates" in results:
        return _generic_rows(record["case"], results)
    if "measured" in results and "intervals" in results:
        return _schaefer_turek_rows(results)
    if "reference_clift_grace_weber" in results:
        return _sphere_drag_rows(results)
    return []


def latest_records(directory: Path) -> list[dict]:
    """The newest record of each case in ``directory`` (sorted by case)."""
    newest: dict[str, tuple[str, dict]] = {}
    for path in sorted(Path(directory).glob("*.json")):
        record = json.loads(path.read_text())
        case = record.get("case", path.stem)
        stamp = record.get("environment", {}).get("timestamp_utc") or path.name
        if case not in newest or stamp >= newest[case][0]:
            newest[case] = (stamp, record)
    return [newest[case][1] for case in sorted(newest)]


def validation_table(directory: Path) -> dict:
    """Column arrays for ``validation_summary`` in Julia (rows in display order)."""
    rows = [row for record in latest_records(directory) for row in record_rows(record)]
    if not rows:
        raise FileNotFoundError(f"no recognised validation records in {directory}")
    columns = {key: [row[key] for row in rows] for key in rows[0]}
    for key, values in columns.items():
        if key not in ("label", "reference_name") and any(not math.isfinite(v) for v in values):
            raise ValueError(f"non-finite {key} in a validation record under {directory}")
    return columns
