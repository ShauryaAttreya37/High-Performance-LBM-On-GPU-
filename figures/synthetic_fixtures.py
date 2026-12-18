"""Synthetic ``results/``-shaped data for checking the figure pipeline (not evidence).

Writes, under a root directory that is NOT ``results/``, small files in the
exact layout the producers use (see the docstrings of ``data_wake.py`` and
``data_misc.py``), filled with made-up but physically shaped signals:

* ``sphere_wake/synthetic-re300/``: Re 300 runs at D = 16, 24, 32 (float32)
  and D = 32 (float16s) with a periodic drag and lift at St ~ 0.137 and a
  convected street of alternating vortices in the slices;
* ``ibm/oscillating_cylinder-D40-synthetic.{json,npz}`` (the case module's
  layout, with animation frames) and ``ibm/throughput.csv``;
* ``precision/accuracy.csv`` and ``collision/comparison.csv``;
* ``sphere_wake/re300-3d/wake3d-SYNTHETIC-*.npz``: 3D snapshots of Q, omega_x and
  |u| with hairpin-like vortex tubes behind a unit sphere.

Usage::

    uv run python figures/synthetic_fixtures.py <root>
    uv run --group figures python figures/make_figures.py results --results <root>
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

RNG = np.random.default_rng(7)
U = 0.05
ST, CD, CL = 0.137, 0.656, 0.069


def _record(directory: Path, stamp: str, config: dict, results: dict) -> None:
    record = {
        "case": "sphere_wake",
        "params": {},
        "backend": "synthetic",
        "steps": 0,
        "wall_seconds": 0.0,
        "mlups": None,
        "results": {"status": "completed", "config": config, **results},
        "environment": {"timestamp_utc": stamp, "note": "SYNTHETIC fixture"},
    }
    (directory / f"sphere_wake-{stamp.replace('-', '').replace(':', '')}.json").write_text(
        json.dumps(record, indent=2)
    )


def _wake_history(st: float, cd: float) -> dict:
    t = np.linspace(200 / 6400, 200, 6400)  # 200 D / U, as many samples at every D
    ramp = 1.0 - np.exp(-t / 20.0)
    phase = 2 * np.pi * st * t
    return {
        "time": t,
        "cd": cd + 12.0 * np.exp(-t / 0.3) + 0.0035 * ramp * np.sin(2 * phase),
        "cl_y": ramp * (CL + 0.016 * np.sin(phase)) + 1e-4 * RNG.standard_normal(t.size),
        "cl_z": ramp * 0.002 * np.sin(phase),
        "mass_time": t[::100],
        "mass": np.ones(t[::100].size),
    }


def _vortex_street(x: np.ndarray, y: np.ndarray, t: float, st: float) -> np.ndarray:
    """omega (lattice units / step) of alternating Gaussian vortices convected at 0.8 U."""
    xx, yy = np.meshgrid(x, y)
    omega = np.zeros_like(xx)
    spacing = 0.8 / st / 2  # half a wavelength between opposite-signed vortices
    for k in range(-2, 16):
        xc = 0.7 + 0.8 * (t * 1.0) % (2 * spacing) + k * spacing
        sign = 1 if k % 2 else -1
        omega += sign * 6.0 * np.exp(-((xx - xc) ** 2 + (yy - 0.3 * sign) ** 2) / 0.08)
    return omega * U / 16  # back to lattice units for D = 16


def _wake_slices(diameter: int, times: np.ndarray, st: float) -> dict:
    x, y = np.arange(-4, 12, 1 / 12), np.arange(-4, 4, 1 / 12)
    xy = np.stack([_vortex_street(x, y, t, st) for t in times]).astype(np.float32)
    solid = np.broadcast_to(np.add.outer(y**2, x**2) <= 0.25, xy.shape)
    xz = (0.3 * xy).astype(np.float32)
    omega_scale = 16 / diameter  # stored as lattice units for this D
    return {
        "slice_time": times,
        "u_inlet": U,
        "x_d": x,
        "y_d": y,
        "z_d": y,
        "cross_plane_x_d": 2.0,
        "xy_vorticity_z": xy * omega_scale,
        "xz_vorticity_y": xz * omega_scale,
        "xy_solid": solid,
        "xz_solid": solid,
    }


def write_sphere_wake(root: Path) -> None:
    out = root / "sphere_wake" / "synthetic-re300"
    out.mkdir(parents=True, exist_ok=True)
    runs = [(16, "float32", 0.131, 0.70), (24, "float32", 0.135, 0.672),
            (32, "float32", 0.136, 0.662), (32, "float16s", 0.1362, 0.663)]  # fmt: skip
    for i, (d, storage, st, cd) in enumerate(runs):
        tag = f"Re300-D{d}-u{U}-trt-{storage}-nonreflecting"
        np.savez(out / f"sphere_wake-{tag}.npz", **_wake_history(st, cd))
        np.savez_compressed(
            out / f"sphere_wake-{tag}-slices.npz",
            **_wake_slices(d, np.arange(193.0, 201.0), st),
        )
        config = {"reynolds": 300.0, "diameter": d, "u_inlet": U, "collision": "trt",
                  "storage": None if storage == "float32" else storage,
                  "outlet": "nonreflecting"}  # fmt: skip
        results = {
            "cd_mean": cd,
            "strouhal": st,
            "reference_johnson_patel_1999": {"cd": CD, "cl": CL, "st": ST},
            "history": f"sphere_wake-{tag}.npz",
            "slices": f"sphere_wake-{tag}-slices.npz",
        }
        _record(out, f"2026-12-20T00:0{i}:00Z", config, results)


# ---------------------------------------------------------------- 3D wake snapshots

WAKE3D_SPACING = 0.1
WAKE3D_ORIGIN = (-1.5, -2.5, -2.5)
WAKE3D_SHAPE = (51, 51, 106)  # (z, y, x), as the solver orders fields


def _segment_distance2(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    t = np.clip(((points - a) @ ab) / (ab @ ab), 0.0, 1.0)
    return np.sum((points - a - t[:, None] * ab) ** 2, axis=1)


def _hairpin_segments(x0: float) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """(start, end, sign of omega_x) of one hairpin: two counter-rotating legs and a head."""
    p = [np.array(v) for v in ((x0, -0.25, 0.0), (x0 + 1.2, -0.2, 0.7), (x0 + 1.35, 0.0, 0.85),
                               (x0 + 1.2, 0.2, 0.7), (x0, 0.25, 0.0))]  # fmt: skip
    return [(p[0], p[1], -1.0), (p[1], p[2], 0.0), (p[2], p[3], 0.0), (p[3], p[4], 1.0)]


def _wake3d_fields(points: np.ndarray, t: float) -> dict:
    q = np.zeros(len(points))
    wx = np.zeros(len(points))
    for k in range(4):  # hairpins shed every 3.5 D/U, convected at 0.8 U
        x0 = 0.6 + 0.8 * ((t % 3.5) + 3.5 * k)
        if x0 > 9.0:
            continue
        for a, b, sign in _hairpin_segments(x0):
            g = np.exp(-_segment_distance2(points, a, b) / 0.15**2)
            q += 3.0 * g
            wx += sign * 6.0 * g * abs((b - a)[0]) / np.linalg.norm(b - a)
    r = np.hypot(points[:, 1], points[:, 2])
    q += 1.5 * np.exp(-((points[:, 0] - 0.35) ** 2 + (r - 0.55) ** 2) / 0.12**2)  # shear layer
    speed = 1.0 - 0.7 * np.exp(-(r**2) / 0.4) * (points[:, 0] > 0.3) * np.exp(-points[:, 0] / 8)
    inside = np.sum(points**2, axis=1) <= 0.25
    return {"q": np.where(inside, 0.0, q), "omega_x": np.where(inside, 0.0, wx),
            "speed": np.where(inside, 0.0, speed)}  # fmt: skip


def write_wake3d(root: Path, snapshots: int = 12) -> None:
    """3D snapshots in the contract of ``data_wake.wake3d_files`` (hairpin-like tubes)."""
    out = root / "sphere_wake" / "re300-3d"
    out.mkdir(parents=True, exist_ok=True)
    nz, ny, nx = WAKE3D_SHAPE
    x0, y0, z0 = WAKE3D_ORIGIN
    z, y, x = np.meshgrid(*(o + WAKE3D_SPACING * np.arange(n) for o, n in
                            ((z0, nz), (y0, ny), (x0, nx))), indexing="ij")  # fmt: skip
    points = np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1)
    for i in range(snapshots):
        t = 190.0 + 0.5 * i
        fields = _wake3d_fields(points, t)
        np.savez_compressed(
            out / f"wake3d-SYNTHETIC-{i:03d}.npz",
            **{k: v.reshape(WAKE3D_SHAPE).astype(np.float16) for k, v in fields.items()},
            spacing_d=WAKE3D_SPACING, origin_d=np.array(WAKE3D_ORIGIN),
            sphere_centre_d=np.zeros(3), sphere_radius_d=0.5, time=t, stamp="SYNTHETIC",
            snapshot=i, reynolds=300.0, diameter=24, storage="float32", stride=2, u_inlet=0.05,
        )  # fmt: skip


def _ibm_data(period: int, d: int, size: int) -> dict:
    """Producer-layout arrays (lbm.cases.oscillating_cylinder) with a Morison-like force."""
    t = np.arange(0, 6 * period, 2.0)
    phase = 2 * np.pi * (t + period / 4) / period
    amplitude, u = 5 * d / (2 * np.pi), 5 * d / period
    force = 0.5 * u**2 * d * (-2.2 * np.cos(phase) + 0.9 * np.abs(np.sin(phase)) * np.sin(phase))
    x = size / 2 - amplitude * np.sin(phase)
    last = t >= 5 * period
    snaps = np.arange(5 * period, 6 * period, period // 8)
    rows, cols = np.mgrid[-2.5 * d : 2.5 * d : 4, -4 * d : 4 * d : 4] / d
    body = np.interp(snaps, t, x - size / 2) / d
    s = np.sin(2 * np.pi * (snaps + period / 4) / period)
    blob = [
        np.exp(-((cols - b) ** 2 + (rows - sign * 0.6) ** 2) / 0.2)
        for b in body
        for sign in (1, -1)
    ]
    omega = np.stack([4 * u / d * si * (blob[2 * k] - blob[2 * k + 1]) for k, si in enumerate(s)])
    return {
        "time": t,
        "force": np.stack([force * (1 + 0.02 * RNG.standard_normal(t.size)), 0 * t], 1),
        "position": np.stack([x, np.full_like(x, size / 2)], 1),
        "phase": np.mod(phase[last], 2 * np.pi),
        "morison_reference": 0.5 * u**2 * d * -2.1 * np.cos(phase[last]),
        "snapshot_time": snaps,
        "vorticity": omega.astype(np.float32),
        "window_stride": 4,
    }


def write_ibm(root: Path) -> None:
    out = root / "ibm"
    out.mkdir(parents=True, exist_ok=True)
    period, d, size = 4000, 40, 800
    np.savez_compressed(
        out / "oscillating_cylinder-D40-synthetic.npz", **_ibm_data(period, d, size)
    )
    record = {
        "case": "oscillating_cylinder-D40",
        "params": {"shape": [size, size]},
        "results": {"config": {"diameter": d}, "period": period, "u_max": 5 * d / period,
                    "reference": {"source": "SYNTHETIC", "cd": 0.0, "ci": 1.0},
                    "data": "oscillating_cylinder-D40-synthetic.npz"},
        "environment": {"timestamp_utc": "2026-12-20T00:00:00Z", "note": "SYNTHETIC fixture"},
    }  # fmt: skip
    (out / "oscillating_cylinder-D40-synthetic.json").write_text(json.dumps(record, indent=2))
    rows = [["2D cylinder 1024²", 610.0, 1840.0, 2000.0, 2010.0],
            ["3D sphere 192³", 140.0, 760.0, 950.0, 960.0]]  # fmt: skip
    header = ["config", "before_mlups", "after_mlups", "before_empty_mlups", "after_empty_mlups"]
    _write_csv(out / "throughput.csv", header, rows)


def _write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def write_tables(root: Path) -> None:
    metric = "relative error vs reference"
    precision = []
    for case, base in (("Taylor–Green N = 64", 1e-3), ("Poiseuille H = 16", 3e-6),
                       ("Sphere drag Re = 100", 3.6e-2), ("Sphere wake St", 6e-3)):  # fmt: skip
        for storage, factor in (("float32", 1.0), ("float16s", 1.4), ("float16c", 1.1)):
            precision.append([case, metric, storage, base * factor])
    _write_csv(root / "precision" / "accuracy.csv", ["case", "metric", "storage", "value"],
               precision)  # fmt: skip
    collision = []
    for case, base in (("Poiseuille H = 16", 4e-13), ("Taylor–Green N = 64", 1e-3),
                       ("Cavity Re = 1000", 2.1e-2)):  # fmt: skip
        collision += [[case, metric, "trt", base], [case, metric, "regularized", base * 0.8]]
    _write_csv(root / "collision" / "comparison.csv", ["case", "metric", "model", "value"],
               collision)  # fmt: skip


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=Path, help="output directory (never results/)")
    args = parser.parse_args(argv)
    if args.root.resolve() == (Path(__file__).resolve().parents[1] / "results"):
        parser.error("refusing to write synthetic data into results/")
    write_sphere_wake(args.root)
    write_wake3d(args.root)
    write_ibm(args.root)
    write_tables(args.root)
    print(f"synthetic fixtures written under {args.root}")


if __name__ == "__main__":
    main()
