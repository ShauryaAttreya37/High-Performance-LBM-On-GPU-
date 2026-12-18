"""Accuracy of 16-bit population storage against float32, on cases with a known answer.

The solver can store populations as float32 or in one of two 16-bit formats
(``float16s``: IEEE half of the scaled shifted population; ``float16c``: a
custom 4-bit-exponent format with one more mantissa bit). The arithmetic stays
float32 in every case: only what is written back to memory is rounded. That
halves the memory traffic, and the question this study answers is what it
costs in accuracy.

Cases (all ``cuda-aa``, TRT, float32 arithmetic; each one is run by its own
``lbm.cases`` module, with the storage swapped in):

* Poiseuille channel at H^2 / nu = 384 (H = 8, tau = 1.0) and 2560 (H = 16,
  tau = 0.8): relative L2 error of the steady profile against the analytic
  parabola. TRT with Lambda = 3/16 is exact to round-off here, so the float32
  value is pure round-off and the 16-bit value is the storage error. Slow
  steady flow is the worst case for 16-bit storage: near steady state each
  step changes a population by less than half an ulp, rounding returns the
  old value and the run freezes at a fixed point of the rounded map
  ("stagnation"). That error grows like ulp * H^2 / nu, hence two H^2 / nu.
* Taylor-Green vortex (N = 64, tau = 0.8, one viscous decay time): relative
  error of the viscosity fitted to the kinetic-energy decay. Unsteady flow
  keeps every population moving, so no stagnation is expected.
* 2D lid-driven cavity, Re = 100, N = 64: largest centreline deviation from
  Ghia et al. (1982), in units of the lid speed. Here the float32 value is
  the discretisation error, so it shows whether 16-bit storage is visible
  next to it. Steady means a change below 1e-4 U per lid transit for all
  three storages (16-bit storage never gets below ~8e-5, see CAVITY_TOL).

Writes ``<out>/accuracy.csv`` in the long format ``case, metric, storage,
value`` (one float32 row for every (case, metric), values non-negative so the
figure can take ratios to float32) and one run record per case.

Usage::

    uv run python benchmarks/precision_study.py
    uv run python benchmarks/precision_study.py --cases poiseuille taylor_green --out /tmp/p
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
COLUMNS = ("case", "metric", "storage", "value")
STORAGES = ("float32", "float16s", "float16c")
BASELINE = "float32"
BACKEND = "cuda-aa"
POISEUILLE = ((8, 1.0, 0.05), (16, 0.8, 0.01))
"""(H, tau, u_max) of the two channels: H^2 / nu = 384 and 2560."""
CASES = ("poiseuille", "taylor_green", "cavity")
CAVITY_TOL = 1e-4
"""Steady-state threshold of the cavity (change of u / U per lid transit), for every storage.

16-bit storage keeps a rounding noise floor of 6-8e-5 U per transit at Re = 100,
N = 64, so the case default (1e-6) is never met; float32 at 1e-4 differs from
float32 at 1e-6 by 1.4 % of its Ghia deviation (0.00536 vs 0.00543).
"""


@dataclasses.dataclass(frozen=True)
class CaseResult:
    """One case run with every storage: the CSV rows plus what the run record keeps."""

    slug: str
    case: str
    metric: str
    values: dict
    """storage -> non-negative metric value."""
    details: dict
    """storage -> extra measured quantities (signed errors, steps, seconds)."""
    params: object
    """SimulationParams of the float32 run (for the record)."""


def h2_over_nu(height: int, tau: float) -> float:
    """H^2 / nu with nu = (tau - 1/2) / 3, the stagnation parameter."""
    return height**2 / ((tau - 0.5) / 3.0)


def long_rows(case: str, metric: str, values: dict) -> list[dict]:
    """CSV rows of one (case, metric): one row per storage, in STORAGES order."""
    order = [s for s in STORAGES if s in values] + sorted(set(values) - set(STORAGES))
    return [{"case": case, "metric": metric, "storage": s, "value": values[s]} for s in order]


def check_contract(rows: list[dict]) -> None:
    """Every (case, metric) needs a float32 row; values must be finite and >= 0."""
    keys = {(r["case"], r["metric"]) for r in rows}
    baseline = {(r["case"], r["metric"]) for r in rows if r["storage"] == BASELINE}
    missing = sorted(keys - baseline)
    if missing:
        raise ValueError(f"no {BASELINE} row for {missing}")
    bad = [r for r in rows if not (r["value"] >= 0.0 and r["value"] < float("inf"))]
    if bad:
        raise ValueError(f"values must be finite and non-negative: {bad}")


def write_accuracy_csv(rows: list[dict], path: Path) -> Path:
    """Check the data contract, then write ``case, metric, storage, value``."""
    check_contract(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(COLUMNS))
        writer.writeheader()
        writer.writerows({**r, "value": f"{r['value']:.6g}"} for r in rows)
    return path


@contextmanager
def storage_injected(module: ModuleType, storage: str, seen: list) -> Iterator[None]:
    """Run ``module``'s case builder with ``storage`` swapped into its parameters.

    The case modules build their own ``SimulationParams`` and do not take a
    storage argument; wrapping the ``make_solver`` they call adds it without
    copying their physics. ``float32`` passes no storage at all (the solver's
    default). Every params object built is appended to ``seen``.
    """
    original = module.make_solver

    def make_solver(params, backend="numpy", **options):
        if storage != BASELINE:
            params = dataclasses.replace(params, storage=storage)
        seen.append(params)
        return original(params, backend=backend, **options)

    with mock.patch.object(module, "make_solver", make_solver):
        yield


def per_storage(module: ModuleType, run: Callable, storages) -> tuple[dict, object]:
    """``run()`` once per storage under :func:`storage_injected`; (results, float32 params)."""
    results, params = {}, None
    for storage in storages:
        seen: list = []
        start = time.perf_counter()
        with storage_injected(module, storage, seen):
            results[storage] = (run(), time.perf_counter() - start)
        if storage == BASELINE:
            params = seen[0]
        print(f"    {storage:>9}: {time.perf_counter() - start:6.1f} s", flush=True)
    return results, params


def poiseuille_case(height: int, tau: float, u_max: float, storages, backend) -> CaseResult:
    """Relative L2 error of the steady channel profile (``lbm.cases.poiseuille``)."""
    from lbm.cases import poiseuille

    def run():
        return poiseuille.run_poiseuille(
            height=height, tau=tau, max_velocity=u_max, backend=backend, dtype="float32",
            max_steps=400_000,
        )  # fmt: skip

    runs, params = per_storage(poiseuille, run, storages)
    ratio = h2_over_nu(height, tau)
    return CaseResult(
        slug=f"poiseuille-H{height}",
        case=f"Poiseuille H = {height}, H²/ν = {ratio:.0f}",
        metric="relative L2 error vs analytic",
        values={s: r.l2_error for s, (r, _) in runs.items()},
        details={
            s: {"steps": r.steps, "seconds": t, "h2_over_nu": ratio, "u_max": u_max}
            for s, (r, t) in runs.items()
        },  # fmt: skip
        params=params,
    )


def taylor_green_case(storages, backend, n: int = 64, tau: float = 0.8) -> CaseResult:
    """Viscosity from the energy decay over one decay time (``lbm.cases.taylor_green``)."""
    from lbm.cases import taylor_green

    def run():
        return taylor_green.run_taylor_green(n=n, tau=tau, backend=backend, dtype="float32")

    runs, params = per_storage(taylor_green, run, storages)
    signed = {s: r.decay_rate / r.exact_decay_rate - 1.0 for s, (r, _) in runs.items()}
    return CaseResult(
        slug=f"taylor-green-N{n}",
        case=f"Taylor–Green N = {n}",
        metric="|ν_fit/ν − 1| from energy decay",
        values={s: abs(v) for s, v in signed.items()},
        details={
            s: {
                "nu_fit_over_nu_minus_1": signed[s],
                "l2_error": r.l2_error,
                "steps": r.steps,
                "seconds": t,
            }
            for s, (r, t) in runs.items()
        },  # fmt: skip
        params=params,
    )


def cavity_case(storages, backend, n: int = 64, reynolds: int = 100) -> CaseResult:
    """Largest centreline deviation from Ghia (``lbm.cases.lid_driven_cavity``)."""
    from lbm.cases import lid_driven_cavity

    def run():
        return lid_driven_cavity.run_cavity(
            reynolds=reynolds, n=n, backend=backend, dtype="float32", tol=CAVITY_TOL,
            max_steps=400_000,
        )  # fmt: skip

    runs, params = per_storage(lid_driven_cavity, run, storages)
    return CaseResult(
        slug=f"cavity-Re{reynolds}-N{n}",
        case=f"Lid-driven cavity Re = {reynolds}, N = {n}",
        metric="max |u − Ghia| on centrelines / U",
        values={s: r.max_error for s, (r, _) in runs.items()},
        details={s: {"steps": r.steps, "seconds": t} for s, (r, t) in runs.items()},
        params=params,
    )


def write_case_record(result: CaseResult, backend: str, out: Path) -> Path:
    """One run record per case: float32 params, every storage's value and details."""
    from lbm.records import RunRecord, environment_info, params_summary, write_record

    steps = max(d.get("steps", 0) for d in result.details.values())
    record = RunRecord(
        case=f"precision-{result.slug}",
        params=params_summary(result.params) | {"storages": list(result.values)},
        backend=backend,
        steps=steps,
        wall_seconds=sum(d["seconds"] for d in result.details.values()),
        mlups=None,
        results={
            "case": result.case,
            "metric": result.metric,
            "values": result.values,
            "details": result.details,
            "csv": "accuracy.csv",
        },  # fmt: skip
        environment=environment_info(),
    )
    return write_record(record, out)


def run_cases(names, storages, backend) -> list[CaseResult]:
    """Run the selected cases in a fixed order, printing progress."""
    results = []
    if "poiseuille" in names:
        for height, tau, u_max in POISEUILLE:
            print(f"Poiseuille H = {height}, tau = {tau}", flush=True)
            results.append(poiseuille_case(height, tau, u_max, storages, backend))
    if "taylor_green" in names:
        print("Taylor-Green N = 64", flush=True)
        results.append(taylor_green_case(storages, backend))
    if "cavity" in names:
        print("Cavity Re = 100, N = 64", flush=True)
        results.append(cavity_case(storages, backend))
    return results


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=REPO / "results" / "precision")
    parser.add_argument("--cases", nargs="+", default=list(CASES), choices=CASES)
    parser.add_argument("--storages", nargs="+", default=list(STORAGES), choices=STORAGES)
    parser.add_argument("--backend", default=BACKEND, choices=("cuda-naive", "cuda-tiled", BACKEND))
    args = parser.parse_args(argv)
    if BASELINE not in args.storages:
        parser.error(f"--storages must include {BASELINE} (the baseline of every row)")
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    results = run_cases(args.cases, args.storages, args.backend)
    rows = [row for r in results for row in long_rows(r.case, r.metric, r.values)]
    path = write_accuracy_csv(rows, args.out / "accuracy.csv")
    for result in results:
        print(write_case_record(result, args.backend, args.out))
    for row in rows:
        print(f"{row['case']:<36} {row['storage']:>9} {row['value']:.3e}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
