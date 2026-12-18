"""Oscillating-cylinder (IBM) data for the Makie figures, read from ``results/ibm/``.

Producer: ``lbm.cases.oscillating_cylinder`` (Dütsch et al. 1998: a cylinder
oscillating in-line in fluid at rest, Re = 100, KC = 5). Per run it writes

* a run record ``oscillating_cylinder-D<D>-<stamp>.json``; ``results`` holds
  ``config`` (``diameter``, ...), ``period`` (steps), ``u_max``, ``reference``
  (``source``, Morison ``cd``, ``ci``) and ``data`` (the npz file name);
  ``params.shape`` gives the box (the cylinder oscillates about its centre);
* ``<data>.npz``: ``time`` (steps; force samples), ``force`` (n, 2) in lattice
  units, ``position`` (n, 2) cylinder centre in nodes, ``phase`` (Dütsch phase
  of the last cycle's samples, rad) with ``morison_reference`` (the Morison
  force with Dütsch's c_d, c_i at those phases, lattice units),
  ``snapshot_time`` (k,) steps, ``vorticity`` (k, rows, cols) in lattice units
  on a window 8 D wide and 5 D high around the box centre, sub-sampled by
  ``window_stride``.

The run starts a quarter period into Dütsch's motion x(t) = x0 - A sin(2 pi t / T),
so the Dütsch time is (t + T/4) / T. Forces are made dimensionless as
C_x = F_x / (rho U_m^2 D / 2) with rho = 1, vorticity as omega D / U_m, and
lengths as (node - box centre) / D.

Figure input (``oscillating_cylinder_force`` / ``_animation`` in ibm_figures.jl):
``time_periods``, ``cx``, ``reynolds``, ``kc``, ``diameter``,
``reference_phase_deg``, ``reference_cx``, ``reference_label``, and for the
animation ``frame_time_periods``, ``x_d``, ``y_d``, ``omega`` (k, nx, ny),
``body_x_d``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REYNOLDS, KC = 100.0, 5.0


def _window_coordinates(size: int, d: int, stride: int) -> tuple[np.ndarray, np.ndarray]:
    """x and y (in D from the box centre) of the producer's 8 D x 5 D window."""
    c = size // 2
    cols = np.arange(c - 4 * d, c + 4 * d, stride)
    rows = np.arange(c - int(2.5 * d), c + int(2.5 * d), stride)
    return (cols - size / 2.0) / d, (rows - size / 2.0) / d


def _reference(data, scale: float, ref: dict) -> dict:
    order = np.argsort(data["phase"])
    return {
        "reference_phase_deg": np.degrees(data["phase"][order]),
        "reference_cx": data["morison_reference"][order] / scale,
        "reference_label": f"Morison force with Dütsch et al. (1998) $C_d = {ref['cd']}$, "
        f"$C_i = {ref['ci']}$",
    }


def _frames(data, size: int, d: int, u_max: float, period: float) -> dict:
    x, y = _window_coordinates(size, d, int(data["window_stride"]))
    t = np.asarray(data["snapshot_time"], dtype=float)
    body = np.interp(t, data["time"], data["position"][:, 0])
    omega = data["vorticity"] * d / u_max
    return {
        "frame_time_periods": (t + period / 4) / period,
        "x_d": x,
        "y_d": y,
        "omega": np.ascontiguousarray(omega.transpose(0, 2, 1), dtype=np.float32),
        "body_x_d": (body - size / 2.0) / d,
    }


def oscillating_cylinder_run(record_path: Path) -> dict:
    """Figure input for one run record (see the module docstring)."""
    record = json.loads(Path(record_path).read_text())
    r = record["results"]
    d, period, u_max = int(r["config"]["diameter"]), float(r["period"]), float(r["u_max"])
    size = int(record["params"]["shape"][-1])
    scale = 0.5 * u_max**2 * d
    with np.load(Path(record_path).parent / r["data"]) as data:
        out = {
            "time_periods": (data["time"] + period / 4) / period,
            "cx": data["force"][:, 0] / scale,
            "reynolds": REYNOLDS,
            "kc": KC,
            "diameter": float(d),
            **_reference(data, scale, r["reference"]),
        }
        if data["vorticity"].size:
            out.update(_frames(data, size, d, u_max, period))
    return out


def oscillating_cylinder_runs(directory: Path) -> list[tuple[str, dict]]:
    """(stem, figure input) for every oscillating-cylinder record in ``directory``."""
    paths = sorted(Path(directory).glob("oscillating_cylinder*.json"))
    return [(p.stem, oscillating_cylinder_run(p)) for p in paths]
