"""In-line oscillating cylinder in fluid at rest (Duetsch et al. 1998), Re = 100, KC = 5.

A circular cylinder of diameter D oscillates along x in a fluid at rest,
x(t) = -A sin(2 pi t / T). Two numbers set the flow:

    Re = U_max D / nu = 100           KC = U_max T / D = 5

with U_max = 2 pi A / T, so A = KC D / (2 pi) ~ 0.8 D. At these values the
flow is two-dimensional, periodic and symmetric about the axis of motion:
each stroke sheds a symmetric vortex pair that the cylinder meets again on
its way back. Duetsch, Durst, Becker & Lienhart (1998, J. Fluid Mech. 360,
249-271) measured it with LDA and computed it on body-fitted grids; it is the
standard test for moving-body solvers.

Published force data. The in-line force on the cylinder is summarised by
the Morison equation, fitted over a cycle:

    F_x = -1/2 rho D c_d xdot |xdot| - pi/4 rho D^2 c_i xddot

Duetsch et al. report c_d = 2.09 and c_i = 1.45 (finest grid). The paper is
paywalled; the values are as tabulated by Wang & Zhong (2019, arXiv:1906.01813,
Table II, which also lists Uzunoglu et al. 2001: 2.10 / 1.45). The
comparison here is therefore on (c_d, c_i) fitted to the phase-averaged
force, and on the r.m.s. distance between that force and the Morison curve
with the published coefficients.

Lattice set-up. A square periodic box ``box_d`` D on a side, fluid at rest,
the cylinder represented by IBM markers (``lbm.ibm``, prescribed
``RigidMotion``) at its centre. The period is rounded to an even number of
steps (AA advances in pairs), then U_max = KC D / T and nu = U_max D / Re.
The motion starts a quarter period late, at the turning point x = -A, so the
velocity starts at 0 rather than at U_max: an impulsive start would launch a
pressure pulse that rings in the periodic box for thousands of steps. The
first cycles are transient; forces are phase-averaged over the last
``average_cycles`` cycles. The force sample of step n -> n + 1 is placed at
t = n + 1/2. In the box the cylinder blocks pi/4 (D / L)^2 of the area (0.2 %
at 20 D), and the fluid as a whole picks up a small oscillating drift; both
are well below the resolution error.

Resolution study (cuda-aa, float32, box 20 D, U_max = 0.05, 6 cycles, last
3 averaged; run 2026-12-17, records in ``results/ibm/``):

======  ======  ======  =================
D       c_d     c_i     r.m.s. vs Morison
======  ======  ======  =================
20      2.076   1.668   0.16
40      2.064   1.551   0.11
ref     2.09    1.45
======  ======  ======  =================

c_d is right at both resolutions. c_i is 15 % and 7 % high: the IBM wall is
smeared over ~3 nodes, the cylinder acts slightly larger than D, and added
mass scales with D^2. The error is first order (it halves with D); the
Richardson extrapolation 2 c_i(40) - c_i(20) = 1.435 is 1.0 % below 1.45, and
most of the r.m.s. distance to the published Morison curve is this c_i
error. A 30 D box, or U_max = 0.025 (half the Mach number), moved c_d and
c_i by < 1 %. Single cycles differ by ~4 % r.m.s. (high-frequency IBM force
noise as markers cross grid lines), so per-cycle fits scatter by ~0.5 %.
The tolerances of ``tests/validation/test_oscillating_cylinder.py`` are set
from this study.

Saved data (no plots; figures are drawn in Makie from the .npz): the force
history (t, F_x, F_y), body position and velocity, the phase-averaged
in-line force, and ``snapshots`` downsampled vorticity fields over the last
cycle in a window around the cylinder.

Usage::

    python -m lbm.cases.oscillating_cylinder --diameter 20 40 --backend cuda-aa --out results/ibm
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from lbm.backends import BACKENDS, make_solver
from lbm.cases.common import even
from lbm.diagnostics import vorticity
from lbm.geometry import circle
from lbm.ibm import ImmersedBoundary, RigidMotion
from lbm.params import SimulationParams
from lbm.records import RunRecord, environment_info, params_summary, write_record

CASE = "oscillating_cylinder"
REYNOLDS = 100.0
KEULEGAN_CARPENTER = 5.0
DUETSCH_CD = 2.09
"""Morison drag coefficient of Duetsch et al. (1998), finest grid."""
DUETSCH_CI = 1.45
"""Morison inertia (added-mass) coefficient of Duetsch et al. (1998), finest grid."""


@dataclass(frozen=True)
class OscillatingCylinderConfig:
    diameter: int = 20
    u_target: float = 0.05
    box_d: float = 20.0
    cycles: int = 6
    average_cycles: int = 3
    snapshots: int = 8
    backend: str = "numpy"
    dtype: str = "float32"
    collision: str = "trt"

    def __post_init__(self) -> None:
        if not 0 < self.average_cycles <= self.cycles:
            raise ValueError("need 0 < average_cycles <= cycles")
        if self.box_d < 6:
            raise ValueError("the box must be at least 6 D wide (amplitude ~0.8 D each way)")

    @property
    def period(self) -> int:
        """Steps per cycle: T = KC D / U, rounded to an even number."""
        return even(KEULEGAN_CARPENTER * self.diameter / self.u_target)

    @property
    def u_max(self) -> float:
        return KEULEGAN_CARPENTER * self.diameter / self.period

    @property
    def amplitude(self) -> float:
        return KEULEGAN_CARPENTER * self.diameter / (2.0 * math.pi)

    @property
    def viscosity(self) -> float:
        return self.u_max * self.diameter / REYNOLDS

    @property
    def tau(self) -> float:
        return 0.5 + 3.0 * self.viscosity

    @property
    def size(self) -> int:
        return int(round(self.box_d * self.diameter))

    @property
    def sample_every(self) -> int:
        return 2 if self.backend == "cuda-aa" else 1


def motion(config: OscillatingCylinderConfig) -> RigidMotion:
    """Duetsch's x(t) = c - A sin(2 pi t / T), entered a quarter period late (at rest)."""
    centre = np.full(2, config.size / 2.0)
    base = RigidMotion.oscillating(config.amplitude, config.period, axis=0, centre=centre)
    lag = config.period / 4.0
    return RigidMotion(lambda t: base.position(t + lag), lambda t: base.velocity(t + lag))


def build_params(config: OscillatingCylinderConfig) -> SimulationParams:
    rigid = motion(config)
    start = rigid.position(0.0)
    body = ImmersedBoundary.from_ball(circle(*start, config.diameter / 2.0), motion=rigid)
    return SimulationParams(
        nx=config.size,
        ny=config.size,
        tau=config.tau,
        collision=config.collision,
        dtype=config.dtype,
        immersed=body,
    )


def morison(phase: np.ndarray, cd: float, ci: float, config: OscillatingCylinderConfig):
    """Morison in-line force at Duetsch phase 2 pi t / T (rho = 1, lattice units)."""
    omega = 2.0 * math.pi / config.period
    a, d = config.amplitude, config.diameter
    xdot = -a * omega * np.cos(phase)
    xddot = a * omega**2 * np.sin(phase)
    return -0.5 * d * cd * xdot * np.abs(xdot) - 0.25 * math.pi * d * d * ci * xddot


def fit_morison(phase: np.ndarray, force: np.ndarray, config: OscillatingCylinderConfig):
    """Least-squares (c_d, c_i): the Morison force is linear in both."""
    columns = np.stack([morison(phase, 1.0, 0.0, config), morison(phase, 0.0, 1.0, config)], 1)
    (cd, ci), *_ = np.linalg.lstsq(columns, force, rcond=None)
    return float(cd), float(ci)


@dataclass
class _History:
    """What the run keeps: forces every sample, vorticity snapshots in the last cycle."""

    time: list = field(default_factory=list)
    force: list = field(default_factory=list)
    snapshot_time: list = field(default_factory=list)
    snapshots: list = field(default_factory=list)


def _window(config: OscillatingCylinderConfig) -> tuple[slice, slice]:
    """Rows and columns of a 8 D x 5 D window around the box centre, ~10 points per D."""
    c, d = config.size // 2, config.diameter
    stride = max(1, d // 10)
    return slice(c - int(2.5 * d), c + int(2.5 * d), stride), slice(c - 4 * d, c + 4 * d, stride)


def _snapshot_steps(config: OscillatingCylinderConfig) -> set[int]:
    """Time steps of the vorticity snapshots: evenly over the last cycle (even steps)."""
    start = (config.cycles - 1) * config.period
    return {start + even(k * config.period / config.snapshots) for k in range(config.snapshots)}


def _observer(config: OscillatingCylinderConfig, history: _History):
    snaps = _snapshot_steps(config)
    rows, cols = _window(config)

    def observe(solver) -> None:
        history.time.append(solver.time_step - 0.5)
        history.force.append(solver.immersed_force)
        if solver.time_step in snaps:
            u = solver.macroscopic().u
            history.snapshot_time.append(solver.time_step)
            history.snapshots.append(vorticity(*u)[rows, cols].astype(np.float32))

    return observe


@dataclass(frozen=True)
class OscillatingCylinderResult:
    config: OscillatingCylinderConfig
    cd: float
    ci: float
    rms_vs_reference: float
    """r.m.s. of (phase-averaged F_x - Morison with Duetsch's c_d, c_i) / r.m.s. of the latter."""
    phase: np.ndarray
    force_mean: np.ndarray
    history: _History
    mlups: float
    wall_seconds: float
    record_path: Path | None = None


def _phase_average(config: OscillatingCylinderConfig, history: _History):
    """Duetsch phase and in-line force averaged over the last ``average_cycles`` cycles."""
    per_cycle = config.period // config.sample_every
    fx = np.asarray(history.force)[:, 0]
    tail = fx[-config.average_cycles * per_cycle :].reshape(config.average_cycles, per_cycle)
    t = np.asarray(history.time[-per_cycle:])
    phase = 2.0 * math.pi * (t + config.period / 4.0) / config.period
    return np.mod(phase, 2.0 * math.pi), tail.mean(axis=0)


def run_oscillating_cylinder(
    config: OscillatingCylinderConfig, out_dir: Path | None = None
) -> OscillatingCylinderResult:
    """Run the case; with ``out_dir``, write the .npz data and a run record there."""
    params = build_params(config)
    solver = make_solver(params, backend=config.backend)
    history = _History()
    steps = config.cycles * config.period
    start = time.perf_counter()
    solver.run(
        steps,
        every=config.sample_every,
        callback=_observer(config, history),
        check_every=config.period,
    )
    wall = time.perf_counter() - start
    phase, force = _phase_average(config, history)
    cd, ci = fit_morison(phase, force, config)
    reference = morison(phase, DUETSCH_CD, DUETSCH_CI, config)
    rms = float(np.sqrt(np.mean((force - reference) ** 2) / np.mean(reference**2)))
    mlups = math.prod(params.shape) * steps / wall / 1e6
    result = OscillatingCylinderResult(config, cd, ci, rms, phase, force, history, mlups, wall)
    if out_dir is None:
        return result
    path = _save(result, params, Path(out_dir))
    return replace(result, record_path=path)


def _save(result: OscillatingCylinderResult, params, out_dir: Path) -> Path:
    c, h = result.config, result.history
    env = environment_info()
    stamp = env["timestamp_utc"].replace("-", "").replace(":", "")
    out_dir.mkdir(parents=True, exist_ok=True)
    data = out_dir / f"{CASE}-D{c.diameter}-{stamp}.npz"
    t = np.asarray(h.time)
    rigid = motion(c)
    np.savez_compressed(
        data,
        time=t,
        force=np.asarray(h.force),
        position=np.stack([rigid.position(s + 0.5) for s in t]),
        velocity=np.stack([rigid.velocity(s + 0.5) for s in t]),
        phase=result.phase,
        force_phase_mean=result.force_mean,
        morison_reference=morison(result.phase, DUETSCH_CD, DUETSCH_CI, c),
        snapshot_time=np.asarray(h.snapshot_time),
        vorticity=np.asarray(h.snapshots),
        window_stride=max(1, c.diameter // 10),
    )
    record = RunRecord(
        case=f"{CASE}-D{c.diameter}",
        params=params_summary(params),
        backend=c.backend,
        steps=c.cycles * c.period,
        wall_seconds=result.wall_seconds,
        mlups=result.mlups,
        results={
            "config": asdict(c),
            "period": c.period,
            "u_max": c.u_max,
            "amplitude": c.amplitude,
            "cd": result.cd,
            "ci": result.ci,
            "reference": {"source": "Duetsch et al. 1998 via Wang & Zhong 2019 Table II",
                          "cd": DUETSCH_CD, "ci": DUETSCH_CI},
            "rms_vs_reference": result.rms_vs_reference,
            "data": data.name,
        },
        environment=env,
    )  # fmt: skip
    return write_record(record, out_dir)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    defaults = OscillatingCylinderConfig()
    parser.add_argument("--diameter", type=int, nargs="+", default=[defaults.diameter])
    parser.add_argument("--u", type=float, default=defaults.u_target)
    parser.add_argument("--box-d", type=float, default=defaults.box_d)
    parser.add_argument("--cycles", type=int, default=defaults.cycles)
    parser.add_argument("--average-cycles", type=int, default=defaults.average_cycles)
    parser.add_argument("--backend", default=defaults.backend, choices=BACKENDS)
    parser.add_argument("--dtype", default=defaults.dtype, choices=("float32", "float64"))
    parser.add_argument("--out", type=Path, default=Path("results/ibm"))
    return parser


def main(argv=None) -> None:
    args = _parser().parse_args(argv)
    for diameter in args.diameter:
        config = OscillatingCylinderConfig(
            diameter=diameter,
            u_target=args.u,
            box_d=args.box_d,
            cycles=args.cycles,
            average_cycles=args.average_cycles,
            backend=args.backend,
            dtype=args.dtype,
        )
        r = run_oscillating_cylinder(config, args.out)
        print(
            f"D={diameter}: c_d={r.cd:.3f} (Duetsch {DUETSCH_CD}), c_i={r.ci:.3f} "
            f"(Duetsch {DUETSCH_CI}), rms vs Morison {r.rms_vs_reference:.3f}, "
            f"{r.mlups:.0f} MLUPS, record {r.record_path}"
        )


if __name__ == "__main__":
    main()
