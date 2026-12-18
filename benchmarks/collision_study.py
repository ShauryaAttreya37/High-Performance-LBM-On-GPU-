"""BGK, TRT and regularized collision on the same cases: stability and accuracy.

The three collision operators differ only in how the non-equilibrium part of
the populations relaxes. BGK relaxes everything at one rate 1/tau; TRT gives
the odd moments their own rate (Lambda = 3/16); the regularized model first
projects the non-equilibrium part onto its second-order Hermite (stress)
component, so the higher "ghost" moments that carry grid-scale noise are reset
every step. The claim to test is that this projection buys stability where
tau -> 1/2 (high Reynolds number on a coarse grid) without losing accuracy
where all three run.

Cases (``cuda-aa``, float32 arithmetic and storage):

* Stability: 3D Taylor-Green vortex, Re = 1600, U = 0.1, N = 32 and 64
  (tau = 0.50095 / 0.50191), run for 20 convective times t_c = 1 / (k U).
  Metrics: steps run before divergence (a surviving run shows the full
  horizon), E/E0 at t_c = 5, 10, 20 (NaN once the run has diverged), and the
  largest |u| / U seen at the per-t_c samples before the end or divergence.
  The vortex is under-resolved at these N, so E/E0 measures each model's own
  numerical dissipation, not the DNS answer.
* Accuracy where all three are stable (each run by its ``lbm.cases`` module):
  2D Taylor-Green vortex, N = 32, one viscous decay time, at Re = 100
  (U = 0.05, tau = 0.5076) and Re = 1 (U = 0.02, tau = 0.806): relative error of
  the viscosity fitted to the energy decay and the relative L2 velocity error
  against the exact solution; 2D lid-driven cavity, Re = 100,
  N = 64: largest centreline deviation from Ghia et al. (1982) / U.

The 3D Taylor-Green initial condition is set up here (no ``lbm.cases`` module
has the 3D vortex): u = U (sin x cos y cos z, -cos x sin y cos z, 0) with the
matching incompressible pressure in the density, the same field as
``tests/validation/test_regularized.py``.

Writes ``<out>/comparison.csv`` in the long format ``case, metric, model,
value`` (one trt row for every (case, metric); NaN marks a quantity a diverged
run never reached) and one run record per case.

Usage::

    uv run python benchmarks/collision_study.py
    uv run python benchmarks/collision_study.py --sizes 32 --out /tmp/collision
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
COLUMNS = ("case", "metric", "model", "value")
MODELS = ("bgk", "trt", "regularized")
BASELINE = "trt"
BACKEND = "cuda-aa"
TGV_REYNOLDS = 1600.0
TGV_VELOCITY = 0.1
ENERGY_TIMES = (5, 10, 20)
"""Convective times at which E/E0 is reported; the last one is the horizon."""
CHECK_EVERY = 10
"""Steps between divergence checks: the divergence step is known to within this."""
STABLE_TG = (
    {"n": 32, "reynolds": 100.0, "velocity": 0.05},
    {"n": 32, "reynolds": 1.0, "velocity": 0.02},
)
"""2D Taylor-Green runs where all models are stable: Re = 100 (tau = 0.5076) and the
viscous Re = 1 (tau = 0.806, near the diffusive set-up of ``lbm.cases.taylor_green``)."""
STABLE_CAVITY = {"n": 64, "reynolds": 100}


@dataclass(frozen=True)
class CaseResult:
    """One case run with every model: CSV metrics plus what the run record keeps."""

    slug: str
    case: str
    metrics: dict
    """metric name -> {model: value}."""
    details: dict
    """model -> extra measured quantities."""
    params: dict = field(default_factory=dict)


@dataclass
class Trajectory:
    """What one 3D Taylor-Green run produced, sampled once per convective time."""

    steps_per_tc: float
    times: list = field(default_factory=list)
    energy: list = field(default_factory=list)
    max_speed: list = field(default_factory=list)
    diverged_at: int | None = None
    message: str = ""


def tgv_tau(n: int, reynolds: float = TGV_REYNOLDS, velocity: float = TGV_VELOCITY) -> float:
    """tau for Re = U / (k nu) with k = 2 pi / n and nu = (tau - 1/2) / 3."""
    k = 2.0 * math.pi / n
    return 0.5 + 3.0 * velocity / (k * reynolds)


def taylor_green_3d_fields(n: int, velocity: float = TGV_VELOCITY):
    """(rho, ux, uy, uz) of the 3D Taylor-Green vortex on an n^3 periodic grid."""
    k = 2.0 * np.pi / n
    z, y, x = (np.mgrid[0:n, 0:n, 0:n] + 0.5) * k
    ux = velocity * np.sin(x) * np.cos(y) * np.cos(z)
    uy = -velocity * np.cos(x) * np.sin(y) * np.cos(z)
    rho = 1.0 + 3.0 * velocity**2 / 16.0 * (np.cos(2 * x) + np.cos(2 * y)) * (np.cos(2 * z) + 2)
    return rho, ux, uy, np.zeros_like(ux)


def energy_and_speed(solver) -> tuple[float, float]:
    """Mean kinetic energy per node (rho = 1) and the largest speed."""
    fields = solver.macroscopic()
    speed2 = fields.ux**2 + fields.uy**2 + fields.uz**2
    return float(0.5 * np.mean(speed2)), float(np.sqrt(np.max(speed2)))


def sample_steps(steps_per_tc: float, horizon_tc: int) -> list[int]:
    """Even step counts closest to t_c = 1, 2, ..., horizon (AA advances in pairs)."""
    return [max(2, 2 * round(t * steps_per_tc / 2)) for t in range(1, horizon_tc + 1)]


def run_tgv(n: int, model: str, horizon_tc: int = ENERGY_TIMES[-1]) -> tuple[Trajectory, object]:
    """Run the 3D vortex to ``horizon_tc`` or until it diverges; returns (trajectory, params)."""
    from lbm import SimulationParams, make_solver
    from lbm.solver import SimulationDiverged

    params = SimulationParams(nx=n, ny=n, nz=n, tau=tgv_tau(n), collision=model, dtype="float32")
    solver = make_solver(params, backend=BACKEND)
    solver.initialize(*taylor_green_3d_fields(n))
    trajectory = Trajectory(steps_per_tc=n / (2.0 * math.pi * TGV_VELOCITY))
    energy, speed = energy_and_speed(solver)
    trajectory.times.append(0)
    trajectory.energy.append(energy)
    trajectory.max_speed.append(speed)
    for target in sample_steps(trajectory.steps_per_tc, horizon_tc):
        try:
            solver.run(target - solver.time_step, check_every=CHECK_EVERY)
        except SimulationDiverged as error:
            trajectory.diverged_at, trajectory.message = error.step, str(error)
            break
        energy, speed = energy_and_speed(solver)
        trajectory.times.append(solver.time_step)
        trajectory.energy.append(energy)
        trajectory.max_speed.append(speed)
    return trajectory, params


def tgv_metrics(trajectory: Trajectory, horizon_tc: int = ENERGY_TIMES[-1]) -> dict:
    """CSV metrics of one run: steps survived, E/E0 at ENERGY_TIMES, max |u| / U."""
    horizon = sample_steps(trajectory.steps_per_tc, horizon_tc)[-1]
    survived = horizon if trajectory.diverged_at is None else trajectory.diverged_at
    metrics = {f"steps run before divergence (horizon {horizon})": float(survived)}
    for t_c in ENERGY_TIMES:
        step = sample_steps(trajectory.steps_per_tc, t_c)[-1]
        ratio = float("nan")  # the run diverged before t_c
        if step in trajectory.times:
            ratio = trajectory.energy[trajectory.times.index(step)] / trajectory.energy[0]
        metrics[f"E/E0 at t_c = {t_c}"] = ratio
    metrics["max |u|/U before end or divergence"] = max(trajectory.max_speed) / TGV_VELOCITY
    return metrics


def stability_case(n: int, models) -> CaseResult:
    """3D Taylor-Green at Re 1600 for every model."""
    metrics: dict = {}
    details, params = {}, None
    for model in models:
        start = time.perf_counter()
        trajectory, params = run_tgv(n, model)
        seconds = time.perf_counter() - start
        status = f"diverged by step {trajectory.diverged_at}" if trajectory.diverged_at else "ok"
        print(f"    {model:>11}: {status}, {seconds:.1f} s", flush=True)
        for name, value in tgv_metrics(trajectory).items():
            metrics.setdefault(name, {})[model] = value
        details[model] = {**vars(trajectory), "seconds": seconds}
    return CaseResult(
        slug=f"taylor-green-3d-Re1600-N{n}",
        case=f"3D Taylor–Green Re = 1600, N = {n}",
        metrics=metrics,
        details=details,
        params=_summary(params) | {"tau": tgv_tau(n), "velocity": TGV_VELOCITY},
    )


def _summary(params) -> dict:
    from lbm.records import params_summary

    return params_summary(params)


def stable_taylor_green_case(models, n: int, reynolds: float, velocity: float) -> CaseResult:
    """2D Taylor-Green (``lbm.cases.taylor_green``): viscosity and L2 velocity error."""
    from lbm.cases.taylor_green import run_taylor_green

    tau = tgv_tau(n, reynolds, velocity)
    nu_metric, l2_metric = "|ν_fit/ν − 1| from energy decay", "relative L2 velocity error"
    metrics = {nu_metric: {}, l2_metric: {}}
    details = {}
    for model in models:
        r = run_taylor_green(
            n=n, tau=tau, collision=model, backend=BACKEND, dtype="float32", velocity=velocity
        )
        metrics[nu_metric][model] = r.decay_rate_error
        metrics[l2_metric][model] = r.l2_error
        details[model] = {"steps": r.steps, "nu_fit_over_nu_minus_1":
                          r.decay_rate / r.exact_decay_rate - 1.0}  # fmt: skip
        print(f"    {model:>11}: steps {r.steps}, nu error {r.decay_rate_error:.2e}", flush=True)
    return CaseResult(
        slug=f"taylor-green-2d-Re{reynolds:g}-N{n}",
        case=f"2D Taylor–Green Re = {reynolds:g}, N = {n} (τ = {tau:.4f})",
        metrics=metrics,
        details=details,
        params={"n": n, "tau": tau, "velocity": velocity, "reynolds": reynolds, "dtype": "float32"},
    )


def stable_cavity_case(models) -> CaseResult:
    """2D cavity at Re 100 (``lbm.cases.lid_driven_cavity``): deviation from Ghia."""
    from lbm.cases.lid_driven_cavity import run_cavity

    n, reynolds = STABLE_CAVITY["n"], STABLE_CAVITY["reynolds"]
    values, details = {}, {}
    for model in models:
        r = run_cavity(reynolds=reynolds, n=n, collision=model, backend=BACKEND, dtype="float32")
        values[model] = r.max_error
        details[model] = {"steps": r.steps}
        print(f"    {model:>11}: steps {r.steps}, max error {r.max_error:.4f}", flush=True)
    return CaseResult(
        slug=f"cavity-Re{reynolds}-N{n}",
        case=f"Lid-driven cavity Re = {reynolds}, N = {n}",
        metrics={"max |u − Ghia| on centrelines / U": values},
        details=details,
        params={"n": n, "reynolds": reynolds, "lid_velocity": 0.1, "dtype": "float32"},
    )


def long_rows(result: CaseResult) -> list[dict]:
    """CSV rows of one case: one per (metric, model), models in MODELS order."""
    rows = []
    for metric, values in result.metrics.items():
        order = [m for m in MODELS if m in values] + sorted(set(values) - set(MODELS))
        rows += [{"case": result.case, "metric": metric, "model": m, "value": values[m]}
                 for m in order]  # fmt: skip
    return rows


def check_contract(rows: list[dict]) -> None:
    """Every (case, metric) needs a trt row (its value may be NaN: diverged)."""
    keys = {(r["case"], r["metric"]) for r in rows}
    baseline = {(r["case"], r["metric"]) for r in rows if r["model"] == BASELINE}
    missing = sorted(keys - baseline)
    if missing:
        raise ValueError(f"no {BASELINE} row for {missing}")


def write_comparison_csv(rows: list[dict], path: Path) -> Path:
    """Check the data contract, then write ``case, metric, model, value``."""
    check_contract(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(COLUMNS))
        writer.writeheader()
        writer.writerows({**r, "value": f"{r['value']:.6g}"} for r in rows)
    return path


def write_case_record(result: CaseResult, seconds: float, out: Path) -> Path:
    """One run record per case with every metric and the per-model details."""
    from lbm.records import RunRecord, environment_info, write_record

    steps = [d.get("steps", max(d.get("times", [0]))) for d in result.details.values()]
    record = RunRecord(
        case=f"collision-{result.slug}", params=result.params, backend=BACKEND,
        steps=int(max(steps)), wall_seconds=seconds, mlups=None,
        results={"case": result.case, "metrics": result.metrics, "details": result.details,
                 "csv": "comparison.csv"},
        environment=environment_info(),
    )  # fmt: skip
    return write_record(record, out)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=REPO / "results" / "collision")
    parser.add_argument("--sizes", type=int, nargs="+", default=[32, 64], help="3D vortex N")
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    parser.add_argument("--skip-stable", action="store_true", help="only the 3D vortex")
    args = parser.parse_args(argv)
    if BASELINE not in args.models:
        parser.error(f"--models must include {BASELINE} (the baseline of every row)")
    return args


def run_cases(args) -> list[tuple[CaseResult, float]]:
    """Every selected case with its wall time, printing progress."""
    jobs = [(f"3D Taylor-Green Re 1600, N = {n}", lambda n=n: stability_case(n, args.models))
            for n in args.sizes]  # fmt: skip
    if not args.skip_stable:
        for config in STABLE_TG:
            title = f"2D Taylor-Green Re {config['reynolds']:g}"
            jobs.append((title, lambda c=config: stable_taylor_green_case(args.models, **c)))
        jobs.append(("Cavity Re 100", lambda: stable_cavity_case(args.models)))
    done = []
    for title, job in jobs:
        print(title, flush=True)
        start = time.perf_counter()
        done.append((job(), time.perf_counter() - start))
    return done


def main(argv=None) -> None:
    args = parse_args(argv)
    done = run_cases(args)
    rows = [row for result, _ in done for row in long_rows(result)]
    path = write_comparison_csv(rows, args.out / "comparison.csv")
    for result, seconds in done:
        print(write_case_record(result, seconds, args.out))
    for r in rows:
        print(f"{r['case']:<36} {r['metric']:<46} {r['model']:>11} {r['value']:.4g}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
