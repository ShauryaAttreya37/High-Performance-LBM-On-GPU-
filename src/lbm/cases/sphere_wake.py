"""Wake of a sphere at Re = 100 to 300 (3D): drag, lift and Strouhal number.

Johnson & Patel (1999, J. Fluid Mech. 378, 19-70) mapped how the wake of a
fixed sphere in uniform flow changes with Re = U D / nu:

* Re <= ~210: steady and axisymmetric (a ring-shaped recirculation bubble);
  no lift.
* 210 < Re < ~270: still steady, but the bubble tilts to one side; the wake
  keeps one plane of symmetry, and the sphere feels a constant lift in it.
* Re = 300: periodic. Hairpin vortices shed from one side, all in that same
  plane; drag and lift oscillate at one frequency.

Their computed values (body-fitted grid; Delta is the oscillation amplitude):

====  ======  =========  ======  =========  =====
Re    C_D     Delta C_D  C_L     Delta C_L  St
====  ======  =========  ======  =========  =====
100   1.10
200   0.7759
250   0.70               0.062
300   0.656   0.0035     0.069   0.016      0.137
====  ======  =========  ======  =========  =====

The paper itself is paywalled; these are J&P's numbers as tabulated by
Liska & Colonius (2017, J. Comput. Phys. 331, Table 5; Re 100, Re 250 C_L,
Re 300) and by Lacis, Olivieri, Mazzino & Bagheri (2017, Phys. Rev. E 96,
013107; arXiv:1610.03601, Table I; Re 200, also wake length 1.458 D). The
Re 250 C_D (0.70) is J&P as quoted by arXiv:2309.08882, Table VI, which also
gives C_L 0.061; Liska & Colonius list no J&P drag at Re 250, so that value
is from a single secondary source and unverified. Other secondary tables
quote St = 0.135 or 0.136 at Re 300; J&P's own experiment gave
St = 0.148-0.165.
C = F / (1/2 rho U^2 pi D^2 / 4).

Lattice set-up. The sphere (diameter D nodes, Bouzidi interpolated
bounce-back, force by momentum exchange) sits ``upstream_d`` diameters behind
a Zou-He velocity inlet with uniform inflow U, in a box ``length_d`` D long
and ``width_d`` D wide that ends in an outlet:

* The sides are periodic. Free-slip walls would add corner nodes where the
  wall meets the Zou-He faces, which need special care (see
  ``lbm.open_boundaries``), and would reflect sound; periodic sides need
  neither. At 8 D the sphere blocks 1.2 % of the cross-section, about the
  same as a free-slip box of that size.
* The outlet is non-reflecting by default (``lbm.open_boundaries``). With
  the Zou-He pressure outlet, sound rings between the two ends of a box
  without walls. Measured at Re 100, D = 16 (steady flow, 100 D / U, last
  quarter): C_D r.m.s. 4.0e-2 (3.5 % of C_D, peak-to-peak 21 %) with the
  pressure outlet, 3.3e-4 (0.03 %) with the non-reflecting one, and still
  decaying. The mean is the same (1.1367 vs 1.1369), so the outlet's
  wake-pressure side effect (``lbm.open_boundaries``) is below 0.02 % on
  the drag. J&P's drag oscillation at Re 300 is 0.0035 (0.5 %): only the
  non-reflecting outlet can resolve it.
* The run starts from the uniform inflow, not from rest (an impulsive start
  launches strong sound waves), plus a small uniform sideways velocity
  ``SEED`` U, oblique to the grid axes. A symmetric start would leave the
  wake axisymmetric for a long time at Re 300: the instability has to grow
  from float32 round-off. The seed decays within one flow-through and only
  picks the initial asymmetry; the wake chooses its own plane.

Inlet ramp. The first fluid column behind the inlet carries a mode that
grows at low viscosity whatever the inlet closure (``lbm.open_boundaries``,
"Inlet instability"); without help it stays stable only for U dx / nu =
Re / D <= ~6.25 (Re 300 would need D >= 48). A smooth viscosity ramp over the
first 4 inlet columns (tau 0.6 -> bulk, ``inlet_ramp``) removes it: linearised
|lambda| 1.0297 -> 0.9987 at tau 0.508. It is on by default above the limit
(``inlet_ramp=None``); runs above the limit without it warn. Dev runs at
D = 16 without the ramp (2026-12-17): Re 100 steady, C_D = 1.1369 (J&P 1.10);
Re 200 and 300 diverged at the inlet within 1020 and 750 steps.

Saved data (no figures; they are drawn later from these files), named with
the run's UTC start stamp so a re-run never overwrites an earlier run: the
force history ``<case>-<tag>-<stamp>.npz`` (rewritten every ~5 % of the run,
each time to a temporary file renamed into place, so a kill mid-write keeps
the last complete copy), and ``<case>-<tag>-<stamp>-slices.npz`` with
``SNAPSHOTS`` snapshots, ``SNAPSHOT_SPACING_D`` convective times
apart, at the end of the run (about two shedding periods at Re 300): rho and
the three velocity components on the two mid-planes through the sphere
centre (x-y at z = centre, x-z at y = centre) and on the cross-stream plane
``sphere_wake_fields.CROSS_PLANE_D`` diameters behind it, with the vorticity component normal
to each plane, at full resolution unless ``slice_nodes_per_d`` asks for less or
the file would pass ~100 MB (``sphere_wake_fields.SLICE_BUDGET_BYTES``; the record then says
``slice_stride_capped``); the spacing is stored as ``slice_spacing_d``.
Coordinates are in diameters from the sphere centre. Optionally
(``volume_snapshots`` > 0, off by default), 3D snapshots for iso-surface
renders: ``<case>-<tag>-<stamp>-volNN.npz`` with float16 Q (``lbm.vortex_id``,
in (U / D)^2), streamwise vorticity w_x D / U and |u| / U on every
``volume_stride``-th node, evenly spaced over the last two expected shedding
periods (``VOLUME_SPAN_D``), plus ``<case>-<tag>-<stamp>-volume.json`` with
the grid geometry and the time of each file.

The run record (``lbm.records``) names both files and has ``status``
"completed", "diverged" or "interrupted" (Ctrl-C, or SIGTERM under the CLI,
which is what ``timeout`` and spot preemption send); the last two keep every
sample taken and report no Strouhal number.

Statistics (means, amplitudes, Strouhal number) use the second half of the
record. The lift direction is that of the mean lateral force; the Strouhal
number is the dominant frequency of the lift component along it
(``lbm.spectra``), or None when that component is steady
(r.m.s. below ``STEADY_LIFT_RMS``).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import tempfile
import time
import warnings
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from lbm.backends import BACKENDS, make_solver
from lbm.cases import sphere_wake_fields as fields_out
from lbm.forces import ForceProbe
from lbm.geometry import sphere, voxelize, wall_links
from lbm.lattice import CS2, D3Q19
from lbm.link_rules import LinkRules, bouzidi_rules
from lbm.open_boundaries import INLET_CELL_REYNOLDS_LIMIT, OUTLETS, inlet_ramp, open_channel
from lbm.params import COLLISION_MODELS, SimulationParams, StabilityWarning
from lbm.records import RunRecord, environment_info, params_summary, write_record
from lbm.solver import SimulationDiverged
from lbm.spectra import MIN_SAMPLES, strouhal

CASE = "sphere_wake"
SEED = 0.02
"""Initial sideways velocity, as a fraction of U (see the module docstring)."""
SEED_ANGLE = math.radians(30.0)
"""Direction of the seed in the (y, z) plane, measured from y."""
STROUHAL_BAND = (0.05, 0.5)
"""St range searched for the shedding line: physically plausible for a sphere wake
(St ~0.13-0.2 up to Re ~1e3). The periodic box's transverse acoustic mode sits at
St = (D / U)(cs / W) ~ 1.4 (W = 8 D, U = 0.05); with 16-bit storage at tau ~0.508 it
outweighs the shedding in the raw lift spectrum (D = 24 float16s: 1.43 vs 0.131)."""
STEADY_LIFT_RMS = 1e-3
"""Lift r.m.s. (second half) below which the wake counts as steady."""
FLUSHES = 20
"""The history is written this many times per run (every ~5 %)."""
SNAPSHOTS = 32
"""Flow-field slices saved at the end of the run."""
SNAPSHOT_SPACING_D = 0.5
"""Snapshots every half convective time over the last 16 D / U: ~2 shedding periods
at Re 300 (period D / (St U) = 7.3 D / U), ~15 frames per period for an animation."""
VOLUME_SPAN_D = 2.0 / 0.137
"""3D snapshots cover the last two expected shedding periods (J&P St 0.137 at Re 300),
at most half the run."""

JOHNSON_PATEL = {
    100: {"cd": 1.10},
    200: {"cd": 0.7759},
    250: {"cd": 0.70, "cl": 0.062},  # cd: single secondary source, unverified
    300: {"cd": 0.656, "cd_amplitude": 0.0035, "cl": 0.069, "cl_amplitude": 0.016, "st": 0.137},
}
"""Johnson & Patel (1999) computed values (see the module docstring for sources)."""


@dataclass(frozen=True)
class SphereWakeConfig:
    reynolds: float = 300.0
    diameter: int = 24
    u_inlet: float = 0.05
    length_d: float = 16.0
    width_d: float = 8.0
    upstream_d: float = 4.0
    collision: str = "trt"
    storage: str | None = None
    backend: str = "cuda-aa"
    convective_times: float = 200.0
    sample_every: int = 10
    outlet: str = "nonreflecting"
    volume_snapshots: int = 0
    """3D snapshots (Q, w_x, |u|) over the last ~2 shedding periods; 0: none."""
    volume_stride: int = 2
    """Keep every stride-th node of the 3D snapshots along each axis."""
    volume_every: float | None = None
    """Alternative to ``volume_snapshots``: a 3D snapshot every this many D / U."""
    volume_start: float | None = None
    """With ``volume_every``: first snapshot time t U / D (None: two periods before the end)."""
    volume_crop: tuple[float, float, float] = (-1.0, 12.0, 2.0)
    """3D snapshot box (x0, x1, r) in D: x0 <= x <= x1, |y|, |z| <= r around the sphere."""
    volume_fields: tuple[str, ...] = fields_out.VOLUME_FIELDS
    """Which of q, omega_x, speed the 3D snapshots hold."""
    slice_nodes_per_d: int | None = None
    """Mid-plane slice resolution; None: every node (capped by ``SLICE_BUDGET_BYTES``)."""
    inlet_ramp: bool | None = None
    """Viscosity ramp on the inlet columns (``lbm.open_boundaries.inlet_ramp``);
    None: on when Re / D >= ``INLET_CELL_REYNOLDS_LIMIT`` (at the limit itself the
    linearised growth factor is 1.00005 without it; the ramp costs +0.02 % on C_D)."""

    def __post_init__(self) -> None:
        if self.collision not in COLLISION_MODELS:
            raise ValueError(f"collision must be one of {COLLISION_MODELS}; got {self.collision!r}")
        if self.outlet not in OUTLETS:
            raise ValueError(f"outlet must be one of {OUTLETS}; got {self.outlet!r}")
        if self.backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}; got {self.backend!r}")
        if not 0.5 + 0.5 / self.diameter < self.upstream_d < self.length_d - 1.0:
            raise ValueError(
                f"upstream_d must leave room for the sphere and 1 D of wake; got "
                f"upstream_d={self.upstream_d}, length_d={self.length_d}"
            )
        if self.slice_nodes_per_d is not None and self.slice_nodes_per_d < 1:
            raise ValueError("slice_nodes_per_d must be >= 1 or None (full resolution)")
        self._check_volume_options()
        positive = (self.reynolds, self.diameter, self.u_inlet, self.width_d, self.sample_every)
        if min(positive) <= 0 or self.convective_times <= 0:
            raise ValueError("reynolds, diameter, u_inlet, sizes and counts must be positive")
        if self.cell_reynolds >= INLET_CELL_REYNOLDS_LIMIT and not self.uses_inlet_ramp:
            warnings.warn(
                f"cell Reynolds number Re / D = {self.cell_reynolds:.3g} exceeds the inlet's "
                f"stability limit {INLET_CELL_REYNOLDS_LIMIT} and the inlet ramp is off: expect "
                f"the inlet to diverge; enable the ramp or use D >= "
                f"{math.ceil(self.reynolds / INLET_CELL_REYNOLDS_LIMIT)}",
                StabilityWarning,
                stacklevel=3,
            )

    def _check_volume_options(self) -> None:
        if self.volume_snapshots < 0 or self.volume_stride < 1:
            raise ValueError("volume_snapshots must be >= 0 and volume_stride >= 1")
        if self.volume_every is not None and (self.volume_every <= 0 or self.volume_snapshots):
            raise ValueError(
                "volume_every must be > 0 and cannot be combined with volume_snapshots"
            )
        unknown = set(self.volume_fields) - set(fields_out.VOLUME_FIELDS)
        if unknown or not self.volume_fields:
            raise ValueError(f"volume_fields must be some of {fields_out.VOLUME_FIELDS}")
        x0, x1, r = self.volume_crop
        if not (x0 < x1 and r > 0):
            raise ValueError(f"volume_crop must be (x0 < x1, r > 0); got {self.volume_crop}")

    @property
    def wants_volumes(self) -> bool:
        return bool(self.volume_snapshots) or self.volume_every is not None

    @property
    def uses_inlet_ramp(self) -> bool:
        if self.inlet_ramp is None:
            return self.cell_reynolds >= INLET_CELL_REYNOLDS_LIMIT
        return bool(self.inlet_ramp)

    @property
    def cell_reynolds(self) -> float:
        """U dx / nu = Re / D: what limits the inlet (``lbm.open_boundaries``)."""
        return self.reynolds / self.diameter

    @property
    def tau(self) -> float:
        return self.u_inlet * self.diameter / self.reynolds / CS2 + 0.5

    @property
    def steps(self) -> int:
        """Time steps for ``convective_times`` D / U, a whole number of samples."""
        samples = round(self.convective_times * self.diameter / self.u_inlet / self.sample_every)
        return max(1, samples) * self.sample_every

    @property
    def dtype(self) -> str:
        """float64 for the NumPy reference (tests), float32 on the GPU or with 16-bit storage."""
        return "float64" if self.backend == "numpy" and self.storage is None else "float32"

    @property
    def tag(self) -> str:
        storage = self.storage or self.dtype
        return (
            f"Re{self.reynolds:g}-D{self.diameter}-u{self.u_inlet:g}-{self.collision}-{storage}"
            f"-{self.outlet}{'-ramp' if self.uses_inlet_ramp else ''}"
        )


@dataclass(frozen=True, eq=False)
class SphereWakeResult:
    config: SphereWakeConfig
    time: np.ndarray
    """Sample times t U / D."""
    cd: np.ndarray
    cl_y: np.ndarray
    cl_z: np.ndarray
    cd_mean: float
    cl_mean: float
    """Magnitude of the mean lateral force coefficient."""
    cd_amplitude: float
    """Half the peak-to-peak C_D over the second half."""
    cl_amplitude: float
    """Half the peak-to-peak lift (along the mean lift direction)."""
    strouhal: float | None
    mass_drift: float
    """Relative change of the fluid mass over the second half."""
    mlups: float
    wall_seconds: float
    steps: int
    record_path: Path | None = None


@dataclass
class _Run:
    """What a run needs while it advances: solver, probe and the growing history."""

    config: SphereWakeConfig
    params: SimulationParams
    solver: object
    probe: ForceProbe
    centre: tuple[float, float, float]
    stamp: str = field(default_factory=lambda: _now_stamp())
    """UTC start time; part of every file name, so a re-run never overwrites a run."""
    claimed: bool = False
    """True once this run's file names are reserved in the output directory."""
    samples: list = field(default_factory=list)
    mass: list = field(default_factory=list)
    slices: list = field(default_factory=list)
    slices_written: int = 0
    volumes: list = field(default_factory=list)
    """(file name, t U / D) of every 3D snapshot written."""
    wall_seconds: float = 0.0

    def sample(self, solver) -> None:
        c = self.config
        scale = 0.5 * c.u_inlet**2 * math.pi * c.diameter**2 / 4.0
        force = self.probe.evaluate(solver) / scale
        self.samples.append((solver.time_step, *force))

    def observe(self, snapshot: bool = False):
        """Record the fluid mass, and with ``snapshot`` also the wake slices; return the fields."""
        fields = self.solver.macroscopic()
        self.mass.append((self.solver.time_step, fields.total_mass))
        if snapshot:
            stride = slice_stride(self.config)[0]
            planes = fields_out.wake_slices(fields, self.centre, self.config.diameter, stride)
            self.slices.append((self.solver.time_step, planes))
        return fields


def box_shape(config: SphereWakeConfig) -> tuple[int, int, int]:
    """(nz, ny, nx): the box plus the two closed x layers of the open ends."""
    width = round(config.width_d * config.diameter)
    return (width, width, round(config.length_d * config.diameter) + 2)


def sphere_centre(config: SphereWakeConfig) -> tuple[float, float, float]:
    """(x, y, z) of the sphere centre in node coordinates."""
    width = box_shape(config)[0]
    return (1.0 + config.upstream_d * config.diameter, 0.5 * (width - 1), 0.5 * (width - 1))


def build_params(config: SphereWakeConfig):
    """``(params, links)``: box, sphere, Bouzidi rules and open ends for ``config``."""
    n = config.diameter
    shape = box_shape(config)
    width, length = shape[0], shape[-1]
    body = sphere(*sphere_centre(config), 0.5 * n)
    inflow = np.zeros((3, width, width))
    inflow[0] = config.u_inlet
    solid, rules = open_channel(D3Q19, voxelize(body, shape), inflow, outlet=config.outlet)
    links = wall_links(D3Q19, body, solid)
    rules = LinkRules.concat(rules, bouzidi_rules(D3Q19, links, solid))
    extra = {} if config.storage is None else {"storage": config.storage}
    if config.uses_inlet_ramp:
        extra["tau_profile_x"] = inlet_ramp(length, config.tau)
    params = SimulationParams(
        nx=length,
        ny=width,
        nz=width,
        tau=config.tau,
        collision=config.collision,
        solid=solid,
        dtype=config.dtype,
        link_rules=rules,
        **extra,
    )
    return params, links


def slice_stride(config: SphereWakeConfig) -> tuple[int, bool]:
    """(stride, capped) of the mid-plane slices of ``config`` (``sphere_wake_fields``)."""
    snapshots = len(_end_steps(config, SNAPSHOTS, SNAPSHOT_SPACING_D))
    return fields_out.slice_stride(
        box_shape(config), config.diameter, snapshots, config.slice_nodes_per_d
    )


def _start(config: SphereWakeConfig) -> _Run:
    params, links = build_params(config)
    solver = make_solver(params, backend=config.backend)
    u = config.u_inlet
    fluid = params.fluid
    solver.initialize(
        1.0,
        np.where(fluid, u, 0.0),
        np.where(fluid, SEED * u * math.cos(SEED_ANGLE), 0.0),
        np.where(fluid, SEED * u * math.sin(SEED_ANGLE), 0.0),
    )
    run = _Run(config, params, solver, ForceProbe.build(params, links), sphere_centre(config))
    run.observe()
    return run


def _history(run: _Run) -> dict:
    c = run.config
    data = np.asarray(run.samples, dtype=np.float64).reshape(-1, 4)
    mass = np.asarray(run.mass, dtype=np.float64).reshape(-1, 2)
    return {
        "time": data[:, 0] * c.u_inlet / c.diameter,
        "cd": data[:, 1],
        "cl_y": data[:, 2],
        "cl_z": data[:, 3],
        "mass_time": mass[:, 0] * c.u_inlet / c.diameter,
        "mass": mass[:, 1],
    }


def _now_stamp() -> str:
    """UTC time in the run records' format."""
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def _file_stem(run: _Run) -> str:
    return f"{CASE}-{run.config.tag}-{run.stamp}"


def _claim_names(run: _Run, out_dir: Path) -> None:
    """Give a run started in the same second as an earlier one its own suffix."""
    if run.claimed:
        return
    base, n = run.stamp, 1
    while (out_dir / f"{_file_stem(run)}.npz").exists():
        n += 1
        run.stamp = f"{base}-{n}"
    run.claimed = True


def _atomic_savez(path: Path, compressed: bool = False, **arrays) -> None:
    """Write an .npz next to ``path`` and rename it into place.

    ``os.replace`` within one directory is atomic, so a run killed mid-write
    leaves the previous complete file, never a truncated one.
    """
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as handle:
        (np.savez_compressed if compressed else np.savez)(handle, **arrays)
    os.replace(tmp, path)


def _save_slices(run: _Run, out_dir: Path) -> str | None:
    """Write the slices file when a snapshot was added since the last write (it is
    the largest file, ~100 MB, and most flushes do not change it)."""
    if not run.slices:
        return None
    c = run.config
    path = out_dir / f"{_file_stem(run)}-slices.npz"
    if run.slices_written == len(run.slices) and path.exists():
        return path.name
    steps = np.array([step for step, _ in run.slices], dtype=np.float64)
    stacked = {k: np.stack([s[k] for _, s in run.slices]) for k in run.slices[0][1]}
    times = {"slice_time": steps * c.u_inlet / c.diameter, "u_inlet": c.u_inlet}
    coordinates = fields_out.slice_coordinates(
        run.params.shape, run.centre, c.diameter, slice_stride(c)[0]
    )
    _atomic_savez(path, True, **times, **coordinates, **stacked)
    run.slices_written = len(run.slices)
    return path.name


def _flush(run: _Run, out_dir: Path | None) -> tuple[str | None, str | None]:
    """Write the history and the slices so far; return their file names."""
    if out_dir is None:
        return None, None
    out_dir.mkdir(parents=True, exist_ok=True)
    _claim_names(run, out_dir)
    path = out_dir / f"{_file_stem(run)}.npz"
    _atomic_savez(path, **_history(run))
    return path.name, _save_slices(run, out_dir)


def _volume_header(run: _Run) -> dict:
    c = run.config
    geometry = fields_out.volume_geometry(
        run.params.shape, run.centre, c.diameter, c.volume_stride, c.volume_crop, c.volume_fields
    )
    files = {"files": [name for name, _ in run.volumes], "time": [t for _, t in run.volumes]}
    return files | geometry


def save_volume(run: _Run, fields, out_dir: Path) -> str:
    """Write one 3D snapshot (``sphere_wake_fields.volume_arrays``) and refresh the header."""
    c = run.config
    out_dir.mkdir(parents=True, exist_ok=True)
    _claim_names(run, out_dir)
    arrays = fields_out.volume_arrays(
        fields, run.centre, c.diameter, c.u_inlet, c.volume_stride, c.volume_crop,
        c.volume_fields, xp=run.solver.xp,
    )  # fmt: skip
    t = run.solver.time_step * c.u_inlet / c.diameter
    name = f"{_file_stem(run)}-vol{len(run.volumes):02d}.npz"
    identity = {"stamp": run.stamp, "snapshot": len(run.volumes), "reynolds": c.reynolds,
                "diameter": c.diameter, "storage": c.storage or c.dtype}  # fmt: skip
    metadata = fields_out.volume_metadata(_volume_header(run), t, identity)
    _atomic_savez(out_dir / name, True, **metadata, **arrays)
    run.volumes.append((name, t))
    header = out_dir / f"{_file_stem(run)}-volume.json"
    tmp = header.with_name(header.name + ".tmp")
    tmp.write_text(json.dumps(_volume_header(run), indent=2) + "\n")
    os.replace(tmp, header)
    return name


def _end_steps(config: SphereWakeConfig, count: int, spacing_d: float) -> list[int]:
    """``count`` steps ending at the last one, ``spacing_d`` D / U apart (whole samples)."""
    every, total = config.sample_every, config.steps
    spacing = spacing_d * config.diameter / config.u_inlet
    period = max(every, round(spacing / every) * every)
    return [total - k * period for k in range(count) if total - k * period > 0]


def _volume_steps(config: SphereWakeConfig) -> list[int]:
    """3D snapshot steps: N over the last two expected periods, or one every ``volume_every``.

    Steps are whole samples (multiples of ``sample_every``), so ``volume_every`` is
    rounded to the nearest such multiple (at D = 48: 0.05 D / U = 48 steps; use
    ``sample_every`` 8 or 16 to keep it exact). Times are stored with each file.
    """
    if config.volume_snapshots:
        span = min(VOLUME_SPAN_D, 0.5 * config.convective_times)
        return _end_steps(config, config.volume_snapshots, span / config.volume_snapshots)
    if config.volume_every is None:
        return []
    every, total = config.sample_every, config.steps
    per_d = config.diameter / config.u_inlet  # steps per D / U
    start_d = config.volume_start
    if start_d is None:
        start_d = max(
            0.0, config.convective_times - min(VOLUME_SPAN_D, 0.5 * config.convective_times)
        )
    interval = max(every, round(config.volume_every * per_d / every) * every)
    first = max(every, math.ceil(start_d * per_d / every) * every)
    return list(range(first, total + 1, interval))


def _stops(config: SphereWakeConfig) -> list[tuple[int, frozenset]]:
    """(step, {"slice", "volume"} snapshots due) at every flush (~5 %) and snapshot time."""
    every, total = config.sample_every, config.steps
    chunk = math.ceil(total // every / FLUSHES) * every
    stops = {step: set() for step in range(chunk, total, chunk)} | {total: set()}
    for step in _end_steps(config, SNAPSHOTS, SNAPSHOT_SPACING_D):
        stops.setdefault(step, set()).add("slice")
    for step in _volume_steps(config):
        stops.setdefault(step, set()).add("volume")
    return sorted((step, frozenset(kinds)) for step, kinds in stops.items())


def _advance(run: _Run, out_dir: Path | None) -> None:
    """Run all steps, stopping at each flush / snapshot point (``_stops``)."""
    c = run.config
    for stop, kinds in _stops(c):
        steps = stop - run.solver.time_step
        start = time.perf_counter()
        try:
            run.solver.run(steps, every=c.sample_every, callback=run.sample, check_every=steps)
        finally:
            run.wall_seconds += time.perf_counter() - start
        fields = run.observe("slice" in kinds)
        if "volume" in kinds and out_dir is not None and c.wants_volumes:
            save_volume(run, fields, out_dir)
        _flush(run, out_dir)


def _lift_along_mean(cl_y: np.ndarray, cl_z: np.ndarray) -> tuple[np.ndarray, float]:
    """Lift component along the mean lateral force, and the magnitude of that mean."""
    mean = np.array([cl_y.mean(), cl_z.mean()])
    magnitude = float(np.hypot(*mean))
    if magnitude == 0.0:
        return cl_y, 0.0
    direction = mean / magnitude
    return direction[0] * cl_y + direction[1] * cl_z, magnitude


def _mass_drift(history: dict) -> float:
    mass, t = history["mass"], history["mass_time"]
    half = int(np.searchsorted(t, 0.5 * t[-1]))
    half = min(half, len(mass) - 1)
    return float(mass[-1] / mass[half] - 1.0)


def summarise(run: _Run, record_path: Path | None = None) -> SphereWakeResult:
    """Statistics over the second half of the record."""
    c = run.config
    h = _history(run)
    window = slice(len(h["cd"]) // 2, None)
    cd, cl_y, cl_z = h["cd"][window], h["cl_y"][window], h["cl_z"][window]
    lift, cl_mean = _lift_along_mean(cl_y, cl_z)
    st = None
    if len(lift) >= MIN_SAMPLES and lift.std() >= STEADY_LIFT_RMS:
        try:
            st = strouhal(lift, c.sample_every, c.diameter, c.u_inlet, band=STROUHAL_BAND)
        except ValueError:  # a settling, non-oscillating lift: no line in the St band
            st = None
    steps = run.solver.time_step
    nodes = math.prod(run.params.shape)
    return SphereWakeResult(
        config=c,
        time=h["time"],
        cd=h["cd"],
        cl_y=h["cl_y"],
        cl_z=h["cl_z"],
        cd_mean=float(cd.mean()) if len(cd) else math.nan,
        cl_mean=cl_mean,
        cd_amplitude=0.5 * float(np.ptp(cd)) if len(cd) else math.nan,
        cl_amplitude=0.5 * float(np.ptp(lift)) if len(lift) else math.nan,
        strouhal=st,
        mass_drift=_mass_drift(h),
        mlups=nodes * steps / max(run.wall_seconds, 1e-12) / 1e6,
        wall_seconds=run.wall_seconds,
        steps=steps,
        record_path=record_path,
    )


def _write_record_atomically(record: RunRecord, out_dir: Path) -> Path:
    """``write_record`` into a private temporary directory, then rename into ``out_dir``."""
    with tempfile.TemporaryDirectory(dir=out_dir, prefix=".record-") as tmp:
        written = write_record(record, Path(tmp))
        final = out_dir / written.name
        os.replace(written, final)
    return final


def _write_record(run: _Run, out_dir: Path, status: str, extra: dict) -> Path:
    """Flush the history, then write the run record (``status``: completed / diverged /
    interrupted). Only a completed run reports a Strouhal number: a cut-off record
    holds a transient, whose dominant frequency means nothing."""
    r = summarise(run)
    c = run.config
    history, slices = _flush(run, out_dir)
    results = {
        "status": status,
        "config": asdict(c),
        "reference_johnson_patel_1999": JOHNSON_PATEL.get(round(c.reynolds)),
        "cd_mean": r.cd_mean,
        "cl_mean": r.cl_mean,
        "cd_amplitude": r.cd_amplitude,
        "cl_amplitude": r.cl_amplitude,
        "strouhal": r.strouhal if status == "completed" else None,
        "mass_drift": r.mass_drift,
        "seed": SEED,
        "inlet_ramp": run.params.tau_profile_x is not None,
        "run_stamp": run.stamp,
        "history": history,
        "slices": slices,
        "slice_stride": slice_stride(c)[0],
        "slice_spacing_d": slice_stride(c)[0] / c.diameter,
        "slice_stride_capped": slice_stride(c)[1],
        "volume_header": f"{_file_stem(run)}-volume.json" if run.volumes else None,
        "volume_files": [name for name, _ in run.volumes],
        **extra,
    }
    record = RunRecord(
        case=CASE,
        params=params_summary(run.params),
        backend=c.backend,
        steps=r.steps,
        wall_seconds=r.wall_seconds,
        mlups=r.mlups,
        results=results,
        environment=environment_info(),
    )
    return _write_record_atomically(record, out_dir)


def run_sphere_wake(config: SphereWakeConfig, out_dir: Path | None = None) -> SphereWakeResult:
    """Run the case; with ``out_dir``, keep the history (.npz) and a run record there.

    Raises:
        SimulationDiverged: after writing the partial history and a record with
            ``results["status"] = "diverged"`` (when ``out_dir`` is given).
        KeyboardInterrupt: Ctrl-C, or SIGTERM under ``main``; the same, with
            ``status = "interrupted"``. The record path is added as a note.
    """
    out_dir = None if out_dir is None else Path(out_dir)
    run = _start(config)
    try:
        _advance(run, out_dir)
    except SimulationDiverged as exc:
        if out_dir is not None:
            extra = {"diverged_at_step": exc.step, "diverged_location": list(exc.location)}
            exc.add_note(f"partial run record: {_write_record(run, out_dir, 'diverged', extra)}")
        raise
    except KeyboardInterrupt as exc:
        if out_dir is not None:
            extra = {"interrupted_at_step": run.solver.time_step}
            path = _write_record(run, out_dir, "interrupted", extra)
            exc.add_note(f"partial run record: {path}")
        raise
    path = None if out_dir is None else _write_record(run, out_dir, "completed", {})
    return summarise(run, path)


INTERRUPTED_EXIT_CODE = 130
"""Exit status after Ctrl-C or SIGTERM (128 + SIGINT, the shell convention)."""


def _raise_keyboard_interrupt(signum, frame) -> None:
    """SIGTERM handler: take the same clean path as Ctrl-C (partial record, then exit)."""
    raise KeyboardInterrupt(f"signal {signum}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    defaults = SphereWakeConfig()
    parser.add_argument("--reynolds", type=float, default=defaults.reynolds)
    parser.add_argument("--diameter", type=int, default=defaults.diameter)
    parser.add_argument("--u", type=float, default=defaults.u_inlet)
    parser.add_argument("--collision", default=defaults.collision, choices=COLLISION_MODELS)
    parser.add_argument("--storage", default=None)
    parser.add_argument("--backend", default=defaults.backend, choices=BACKENDS)
    parser.add_argument("--outlet", default=defaults.outlet, choices=OUTLETS)
    parser.add_argument("--volume-snapshots", type=int, default=defaults.volume_snapshots)
    parser.add_argument("--volume-stride", type=int, default=defaults.volume_stride)
    parser.add_argument("--volume-every", type=float, default=None, help="3D snapshot every D/U")
    parser.add_argument("--volume-start", type=float, default=None, help="first one at t U/D")
    parser.add_argument(
        "--volume-crop", type=float, nargs=3, default=list(defaults.volume_crop),
        metavar=("X0", "X1", "R"), help="x0 <= x <= x1 and |y|, |z| <= r, in D",
    )  # fmt: skip
    parser.add_argument("--volume-fields", default=",".join(defaults.volume_fields))
    parser.add_argument(
        "--slice-nodes-per-d", type=int, default=None,
        help="mid-plane slice resolution (default: every node, capped at ~100 MB per file)",
    )  # fmt: skip
    parser.add_argument(
        "--inlet-ramp", default="auto", choices=("auto", "on", "off"),
        help="viscosity ramp on the inlet columns; auto: on when Re / D > the inlet limit",
    )  # fmt: skip
    parser.add_argument("--convective-times", type=float, default=defaults.convective_times)
    parser.add_argument("--sample-every", type=int, default=defaults.sample_every)
    parser.add_argument("--length-d", type=float, default=defaults.length_d)
    parser.add_argument("--width-d", type=float, default=defaults.width_d)
    parser.add_argument("--upstream-d", type=float, default=defaults.upstream_d)
    parser.add_argument("--out", type=Path, default=Path("results/sphere_wake"))
    return parser


def main(argv=None) -> None:
    args = _parser().parse_args(argv)
    config = SphereWakeConfig(
        reynolds=args.reynolds,
        diameter=args.diameter,
        u_inlet=args.u,
        length_d=args.length_d,
        width_d=args.width_d,
        upstream_d=args.upstream_d,
        collision=args.collision,
        storage=args.storage,
        backend=args.backend,
        convective_times=args.convective_times,
        sample_every=args.sample_every,
        outlet=args.outlet,
        inlet_ramp={"auto": None, "on": True, "off": False}[args.inlet_ramp],
        volume_snapshots=args.volume_snapshots,
        volume_stride=args.volume_stride,
        volume_every=args.volume_every,
        volume_start=args.volume_start,
        volume_crop=tuple(args.volume_crop),
        volume_fields=tuple(f.strip() for f in args.volume_fields.split(",") if f.strip()),
        slice_nodes_per_d=args.slice_nodes_per_d,
    )
    print(f"Sphere wake {config.tag}: tau = {config.tau:.5f}, {config.steps} steps", flush=True)
    stride, capped = slice_stride(config)
    if capped:
        print(f"slices sub-sampled to every {stride}th node to stay under ~100 MB", flush=True)
    signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)
    try:
        r = run_sphere_wake(config, args.out)
    except KeyboardInterrupt as exc:
        notes = "; ".join(getattr(exc, "__notes__", [])) or "no record (stopped during setup)"
        print(f"interrupted: {notes}", file=sys.stderr, flush=True)
        raise SystemExit(INTERRUPTED_EXIT_CODE) from None
    st = "steady" if r.strouhal is None else f"{r.strouhal:.4f}"
    print(
        f"C_D = {r.cd_mean:.4f} (+-{r.cd_amplitude:.4f})  C_L = {r.cl_mean:.4f} "
        f"(+-{r.cl_amplitude:.4f})  St = {st}  mass drift = {r.mass_drift:.2e}  "
        f"{r.mlups:.0f} MLUPS, {r.wall_seconds:.0f} s  record: {r.record_path}"
    )


if __name__ == "__main__":
    main()
