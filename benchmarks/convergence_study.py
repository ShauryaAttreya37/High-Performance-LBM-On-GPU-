"""Grid convergence of the Re 300 sphere wake: extrapolated C_D and St (data only).

Reads the completed sphere-wake run records under ``results/sphere_wake/`` (the
source of truth; nothing is simulated), keeps one set-up (Re 300, TRT,
non-reflecting outlet, the standard 16 D x 8 D x 8 D box with the sphere 4 D
behind the inlet, one inlet speed and one storage format) and fits

    C(h) = C_inf + a h^p,    h = 1 / D  (D: sphere diameter in nodes)

by least squares, to the mean drag coefficient and to the Strouhal number.
The fit is separable: for a fixed order p it is linear in (C_inf, a), so p is
found by a one-dimensional search over ``P_RANGE`` (grid, then golden section).
An optimum on the edge of ``P_RANGE`` means the data do not single out an
order (no power-law convergence in that range); such a fit is reported but not
used.

Fits: all grids, the three finest, and every leave-one-out subset (three grids,
so those fits interpolate exactly; for each, the value it predicts at the grid
it left out is stored). Estimate:

* central value: the all-grid fit when its p is interior;
* band: the spread of C_inf over every interior fit that contains the finest
  grid (a fit without it is an extrapolation the finest run already tests);
* otherwise (no interior all-grid fit, as for St): the mean of the two finest
  grids, with their range as the band ("plateau").

St is recomputed from each force history the way ``summary.json`` does it
(lift along the mean lateral force, second half, Hann window, strongest peak in
St 0.05-0.5), because a 16-bit run's own record can hold the acoustic line.
C_D and C_L are the records' second-half means. Each grid also stores the
difference between the means over the two quarters of the averaging window
(stationarity check).

Writes ``<out>/convergence.json`` (inputs, fits, estimates, literature table,
error budget), ``<out>/convergence.csv`` (one row per fit) and a run-free run
record ``sphere_wake_convergence-<stamp>.json``.

Usage::

    uv run python benchmarks/convergence_study.py
    uv run python benchmarks/convergence_study.py --storage float32 --out /tmp/conv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results" / "sphere_wake"
REYNOLDS = 300.0
STANDARD_BOX = {"width_d": 8.0, "length_d": 16.0, "upstream_d": 4.0}
P_RANGE = (0.25, 8.0)
"""Orders p searched; an optimum on either edge counts as 'no order found'."""
P_GRID = 400
ST_BAND = (0.05, 0.5)
"""Strouhal numbers a sphere can shed at (same band as lbm.cases.sphere_wake)."""
STEADY_LIFT_RMS = 1e-3
JOHNSON_PATEL = {"cd": 0.656, "cl": 0.069, "st": 0.137}
ERROR_BUDGET_D24 = {
    "source": "README 'Sphere wake at Re = 300' and task-4 study (D = 24 unless noted)",
    "mach_u_0.05_to_0.035": -0.0004,
    "storage_float16s_vs_float32": -0.001,
    "outlet_length_16D_to_24D": 0.0,
    "width_8D_to_12D_or_16D": -0.004,
    "inlet_distance_4D_to_6D_at_D16_steady": -0.007,
    "note": "relative changes of C_D; box effects are not applied to C_inf",
}

LC17 = ("Liska & Colonius 2017, J. Comput. Phys. 331, 257-279, Table 5 "
        "(arXiv:1604.01814, read 2026-12-18)")  # fmt: skip
HDN22 = ("Hou, Deng & Noack 2022, Phys. Fluids, 'Trajectory-optimized cluster-based network "
         "model for the sphere wake', Table III (arXiv:2205.05999, read 2026-12-18)")  # fmt: skip
HDN24 = ("Hou, Deng & Noack, 'Dynamics-augmented cluster-based network model', "
         "Table 3 (arXiv:2310.10311v2, read 2026-12-18)")  # fmt: skip
YSKG24 = ("Yang, Scovazzi, Krishnamurthy & Ganapathysubramanian 2024, shifted boundary method "
          "on octree meshes, Table 2 (arXiv:2411.00272v3, read 2026-12-18)")  # fmt: skip


def _lit(study, cd, cl, st, verified, reference_set, note=""):
    return {"study": study, "cd": cd, "cl": cl, "st": st, "verified_via": list(verified),
            "kind": "secondary", "reference_set": reference_set, "note": note}  # fmt: skip


LITERATURE = [
    _lit(
        "Johnson & Patel 1999, J. Fluid Mech. 378, 19-70 (DNS)",
        0.656,
        0.069,
        0.137,
        (LC17, HDN22, HDN24, YSKG24),
        True,
        "same values in all four tables",
    ),
    _lit(
        "Tomboulides & Orszag 2000, J. Fluid Mech. 416, 45-73 (spectral element DNS)",
        0.671,
        None,
        0.136,
        (LC17,),
        True,
    ),
    _lit(
        "Kim, Kim & Choi 2001, J. Comput. Phys. 171, 132-150 (immersed boundary)",
        0.657,
        0.067,
        0.134,
        (LC17, HDN22, HDN24),
        True,
        "St conflicts between secondary sources: 0.134 in LC17, 0.137 in HDN22/HDN24",
    ),
    _lit(
        "Ploumhans et al. 2002, J. Comput. Phys. 178, 427-463 (vortex method, unbounded)",
        0.683,
        0.061,
        0.135,
        (LC17,),
        True,
    ),
    _lit(
        "Constantinescu & Squires 2003, Flow Turbul. Combust. 70, 267-298",
        0.655,
        0.065,
        0.136,
        (LC17,),
        True,
    ),
    _lit(
        "Giacobello, Ooi & Balachandar 2009, J. Fluid Mech. 621, 103-130",
        0.658,
        0.067,
        0.134,
        (HDN22, HDN24),
        True,
    ),
    _lit(
        "Wang & Zhang 2011, J. Comput. Phys. 230, 3479-3499 (immersed boundary)",
        0.680,
        0.071,
        0.135,
        (LC17, YSKG24),
        True,
        "LC17 prints C_D as 0.68",
    ),
    _lit(
        "Rajamuni, Thompson & Hourigan 2018, J. Fluid Mech. 837, 931-966",
        0.665,
        0.070,
        0.137,
        (HDN22, HDN24),
        True,
    ),
    {
        **_lit(
            "Liska & Colonius 2017, fine grid (B)",
            0.656,
            0.065,
            0.134,
            (LC17,),
            True,
            "coarse grid (A): 0.665 / 0.067 / 0.133",
        ),
        "kind": "primary",
    },
    _lit(
        "Marella et al. 2005, J. Comput. Phys. 210, 1-31 (sharp-interface IB)",
        0.621,
        None,
        0.133,
        (YSKG24,),
        False,
        "outside the reference set (single later compilation)",
    ),
    _lit(
        "Vanella, Rabenold & Balaras 2010, J. Comput. Phys. 229, 6427-6449",
        0.634,
        None,
        0.132,
        (YSKG24,),
        False,
        "outside the reference set (single later compilation)",
    ),
    _lit(
        "Roos & Willmarth 1971, AIAA J. 9, 285-291 (experiment, interpolated to Re 300)",
        0.629,
        None,
        None,
        (YSKG24,),
        False,
        "experiment; interpolated value",
    ),
]
"""Published Re 300 sphere values. 'secondary': read in the comparison tables listed
(the original papers were not accessible). The reference set is the simulations
tabulated by LC17 plus those tabulated by HDN22."""


def _residual(h: np.ndarray, y: np.ndarray, p: float) -> tuple[np.ndarray, float]:
    a = np.column_stack([np.ones_like(h), h**p])
    coef = np.linalg.lstsq(a, y, rcond=None)[0]
    return coef, float(np.sum((y - a @ coef) ** 2))


def fit_power_law(diameters, values, p_range=P_RANGE) -> dict:
    """Least-squares C_inf + a h^p (h = 1 / D): grid search on p, then golden section."""
    h = 1.0 / np.asarray(diameters, dtype=float)
    y = np.asarray(values, dtype=float)
    if h.size < 3:
        raise ValueError(f"a three-parameter fit needs >= 3 grids; got {h.size}")
    grid = np.linspace(*p_range, P_GRID)
    k = int(np.argmin([_residual(h, y, p)[1] for p in grid]))
    lo, hi = grid[max(k - 1, 0)], grid[min(k + 1, grid.size - 1)]
    ratio = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(80):
        m1, m2 = hi - ratio * (hi - lo), lo + ratio * (hi - lo)
        if _residual(h, y, m1)[1] <= _residual(h, y, m2)[1]:
            hi = m2
        else:
            lo = m1
    p = 0.5 * (lo + hi)
    (c_inf, a), sse = _residual(h, y, p)
    tol = 1e-3 * (p_range[1] - p_range[0])
    return {"c_inf": float(c_inf), "a": float(a), "p": float(p),
            "rms": math.sqrt(sse / h.size),
            "interior": bool(p_range[0] + tol < p < p_range[1] - tol)}  # fmt: skip


def predict(fit: dict, diameters) -> np.ndarray:
    return fit["c_inf"] + fit["a"] * (1.0 / np.asarray(diameters, dtype=float)) ** fit["p"]


def _subsets(n: int) -> list[tuple[str, list[int]]]:
    subsets = [("all grids", list(range(n)))]
    if n >= 4:
        subsets.append(("three finest", list(range(n - 3, n))))
        subsets += [(f"leave out #{k}", [i for i in range(n) if i != k]) for k in range(n)]
    return subsets


def fit_family(diameters, values) -> list[dict]:
    """All-grid, three-finest and leave-one-out fits (D ascending; duplicates removed)."""
    d = np.asarray(diameters, dtype=float)
    y = np.asarray(values, dtype=float)
    order = np.argsort(d)
    d, y = d[order], y[order]
    fits, seen = [], set()
    for name, idx in _subsets(d.size):
        if tuple(idx) in seen:
            continue
        seen.add(tuple(idx))
        fit = fit_power_law(d[idx], y[idx])
        left = sorted(set(range(d.size)) - set(idx))
        fit.update(
            name=name.replace(f"#{left[0]}", f"D = {d[left[0]]:g}") if left else name,
            grids=[float(v) for v in d[idx]],
            includes_finest=d.size - 1 in idx,
        )
        if len(left) == 1:
            guess = float(predict(fit, [d[left[0]]])[0])
            fit.update(
                left_out=float(d[left[0]]),
                predicted=guess,
                prediction_error=guess - float(y[left[0]]),
            )
        fits.append(fit)
    return fits


def estimate(diameters, values, fits: list[dict]) -> dict:
    """Central value and band (see the module docstring for the rule)."""
    order = np.argsort(np.asarray(diameters, dtype=float))
    y = np.asarray(values, dtype=float)[order]
    main = fits[0]
    if main["interior"]:
        used = [f for f in fits if f["interior"] and f["includes_finest"]]
        lo, hi = min(f["c_inf"] for f in used), max(f["c_inf"] for f in used)
        return {"method": "power law (all grids)", "value": main["c_inf"], "p": main["p"],
                "band": [lo, hi], "fits_in_band": [f["name"] for f in used]}  # fmt: skip
    finest = y[-2:]
    return {"method": "plateau: no interior power-law order; mean of the two finest grids",
            "value": float(finest.mean()), "p": None,
            "band": [float(finest.min()), float(finest.max())], "fits_in_band": []}  # fmt: skip


def lift_strouhal(history: Path) -> float:
    """St of the lift along the mean lateral force, second half, band ST_BAND (NaN: none)."""
    from lbm.spectra import strouhal

    with np.load(history) as h:
        t = np.asarray(h["time"], dtype=float)
        cl_y, cl_z = np.asarray(h["cl_y"], float), np.asarray(h["cl_z"], float)
    half = slice(len(t) // 2, None)
    mean = np.array([cl_y[half].mean(), cl_z[half].mean()])
    lift = cl_y if not np.hypot(*mean) else (mean @ np.vstack([cl_y, cl_z])) / np.hypot(*mean)
    if lift[half].std() < STEADY_LIFT_RMS:
        return math.nan
    dt = float(np.median(np.diff(t[half])))
    try:
        return float(strouhal(lift[half], dt, 1.0, 1.0, band=ST_BAND))
    except ValueError:
        return math.nan


def quarter_drift(history: Path) -> float:
    """C_D mean over the last quarter minus that over the third quarter of the record."""
    with np.load(history) as h:
        t, cd = np.asarray(h["time"], float), np.asarray(h["cd"], float)
    q2, q3 = t[0] + 0.5 * (t[-1] - t[0]), t[0] + 0.75 * (t[-1] - t[0])
    return float(cd[t >= q3].mean() - cd[(t >= q2) & (t < q3)].mean())


def _matches(c: dict, storage: str, u_inlet: float) -> bool:
    box = all(math.isclose(float(c.get(k, v)), v) for k, v in STANDARD_BOX.items())
    return (box and math.isclose(float(c["reynolds"]), REYNOLDS)
            and (c.get("storage") or "float32") == storage
            and math.isclose(float(c["u_inlet"]), u_inlet)
            and c.get("collision", "trt") == "trt"
            and c.get("outlet", "nonreflecting") == "nonreflecting")  # fmt: skip


def _grid_row(path: Path, record: dict, directory: Path) -> dict:
    r = record["results"]
    history = path.parent / r["history"]
    return {"diameter": int(r["config"]["diameter"]),
            "record": str(path.relative_to(directory)),
            "timestamp_utc": record["environment"]["timestamp_utc"],
            "gpu": record["environment"].get("gpu_name", ""),
            "convective_times": float(r["config"]["convective_times"]),
            "cd_mean": float(r["cd_mean"]), "cl_mean": float(r["cl_mean"]),
            "strouhal": lift_strouhal(history), "record_strouhal": r.get("strouhal"),
            "cd_quarter_drift": quarter_drift(history)}  # fmt: skip


def select_grids(directory: Path, storage: str, u_inlet: float) -> tuple[list[dict], list]:
    """Newest completed record per D of the set-up, and the older duplicates (checked)."""
    by_d: dict[int, list[dict]] = {}
    for path in sorted(Path(directory).rglob("sphere_wake-*.json")):
        record = json.loads(path.read_text())
        r = record.get("results") or {}
        if r.get("status") != "completed" or not r.get("history"):
            continue
        if _matches(r["config"], storage, u_inlet):
            row = _grid_row(path, record, Path(directory))
            by_d.setdefault(row["diameter"], []).append(row)
    grids, duplicates = [], []
    for d in sorted(by_d):
        rows = sorted(by_d[d], key=lambda row: row["timestamp_utc"])
        grids.append(rows[-1])
        duplicates += [{"diameter": d, "record": row["record"],
                        "cd_difference": row["cd_mean"] - rows[-1]["cd_mean"]}
                       for row in rows[:-1]]  # fmt: skip
    return grids, duplicates


def analyse(grids: list[dict], key: str) -> dict:
    """Fits and estimate of one quantity over the shedding grids."""
    rows = [g for g in grids if math.isfinite(g["strouhal"])]  # periodic regime only
    d = [g["diameter"] for g in rows]
    y = [g[key] for g in rows]
    fits = fit_family(d, y)
    est = estimate(d, y, fits)
    ref = JOHNSON_PATEL["cd" if key == "cd_mean" else "st"]
    est["vs_johnson_patel"] = est["value"] / ref - 1.0
    est["band_vs_johnson_patel"] = [b / ref - 1.0 for b in est["band"]]
    return {"diameters": d, "values": y, "fits": fits, "estimate": est}


def literature_range(key: str) -> list[float]:
    values = [e[key] for e in LITERATURE if e["reference_set"] and e[key] is not None]
    return [min(values), max(values)]


def build_summary(directory: Path, storage: str, u_inlet: float) -> dict:
    grids, duplicates = select_grids(directory, storage, u_inlet)
    if len([g for g in grids if math.isfinite(g["strouhal"])]) < 3:
        raise SystemExit(f"fewer than 3 shedding grids for {storage}, u = {u_inlet}")
    cd, st = analyse(grids, "cd_mean"), analyse(grids, "strouhal")
    lit = {k: literature_range(k) for k in ("cd", "st", "cl")}
    cd_value, st_value = cd["estimate"]["value"], st["estimate"]["value"]
    return {
        "method": __doc__.split("\n\n")[1].replace("\n", " "),
        "setup": {"reynolds": REYNOLDS, **STANDARD_BOX, "storage": storage,
                  "u_inlet": u_inlet, "collision": "trt", "outlet": "nonreflecting"},
        "p_range": list(P_RANGE), "grids": grids, "duplicates": duplicates,
        "cd": cd, "st": st,
        "cl_finest": {"diameter": grids[-1]["diameter"], "value": grids[-1]["cl_mean"],
                      "vs_johnson_patel": grids[-1]["cl_mean"] / JOHNSON_PATEL["cl"] - 1.0},
        "johnson_patel_1999": JOHNSON_PATEL, "literature": LITERATURE,
        "literature_range": lit,
        "inside_literature_range": {
            "cd": lit["cd"][0] <= cd_value <= lit["cd"][1],
            "cd_band_overlaps": cd["estimate"]["band"][0] <= lit["cd"][1]
            and cd["estimate"]["band"][1] >= lit["cd"][0],
            "st": lit["st"][0] <= st_value <= lit["st"][1]},
        "error_budget": ERROR_BUDGET_D24,
    }  # fmt: skip


CSV_COLUMNS = ("quantity", "fit", "grids", "c_inf", "a", "p", "rms", "interior",
               "includes_finest", "left_out", "predicted", "prediction_error")  # fmt: skip


def write_outputs(summary: dict, out: Path) -> tuple[Path, Path]:
    out.mkdir(parents=True, exist_ok=True)
    json_path, csv_path = out / "convergence.json", out / "convergence.csv"
    text = json.dumps(summary, indent=2, allow_nan=False)
    json_path.write_text(text + "\n")
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for quantity in ("cd", "st"):
            for fit in summary[quantity]["fits"]:
                grids = " ".join(f"{g:g}" for g in fit["grids"])
                writer.writerow({**fit, "quantity": quantity, "fit": fit["name"], "grids": grids})
    return json_path, csv_path


def _clean(value):
    """NaN -> None, recursively (JSON has no NaN)."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(v) for v in value]
    return value


def write_run_record(summary: dict, seconds: float, out: Path) -> Path:
    """Run-free record: no steps, no GPU work; the analysis and its inputs."""
    from lbm.records import RunRecord, environment_info, write_record

    record = RunRecord(
        case="sphere_wake_convergence", params=summary["setup"], backend="none (analysis)",
        steps=0, wall_seconds=seconds, mlups=None,
        results={"json": "convergence.json", "csv": "convergence.csv",
                 "inputs": [g["record"] for g in summary["grids"]],
                 "cd": summary["cd"]["estimate"], "st": summary["st"]["estimate"],
                 "literature_range": summary["literature_range"]},
        environment=environment_info(),
    )  # fmt: skip
    return write_record(record, out)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=RESULTS, help="sphere-wake records")
    parser.add_argument("--out", type=Path, default=RESULTS, help="where the outputs go")
    parser.add_argument("--storage", default="float16s", help="storage of the series")
    parser.add_argument("--u-inlet", type=float, default=0.05)
    parser.add_argument("--no-record", action="store_true", help="skip the run record")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    start = time.perf_counter()
    summary = _clean(build_summary(args.results, args.storage, args.u_inlet))
    paths = write_outputs(summary, args.out)
    if not args.no_record:
        paths += (write_run_record(summary, time.perf_counter() - start, args.out),)
    for name in ("cd", "st"):
        e = summary[name]["estimate"]
        print(f"{name}: {e['value']:.4f} band [{e['band'][0]:.4f}, {e['band'][1]:.4f}] "
              f"({e['vs_johnson_patel']:+.1%} vs J&P; {e['method']})")  # fmt: skip
    print("literature range:", summary["literature_range"])
    for path in paths:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
