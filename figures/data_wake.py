"""Sphere-wake data for the Makie figures, read from ``results/sphere_wake/``.

Producer: ``lbm.cases.sphere_wake`` (see its docstring). Per run it writes

* a run record ``sphere_wake-<stamp>.json``; ``results`` holds ``status``
  (``completed`` / ``diverged``), ``config`` (``reynolds``, ``diameter``,
  ``u_inlet``, ``collision``, ``storage``, ``outlet``, ...), ``cd_mean``,
  ``strouhal`` (None when steady; kept here only when ``is_shedding``),
  ``reference_johnson_patel_1999``
  (``cd``, ``st``, ... or None), and the file names ``history`` and ``slices``;
* the history ``<history>.npz``: ``time`` (t U / D), ``cd``, ``cl_y``, ``cl_z``;
* the slices ``<slices>.npz``: ``slice_time`` (t U / D, one per snapshot),
  ``u_inlet``, ``x_d``, ``y_d``, ``z_d`` (node coordinates in D from the
  sphere centre), and per snapshot ``xy_vorticity_z`` (k, ny, nx),
  ``xz_vorticity_y`` (k, nz, nx), ``xy_solid`` / ``xz_solid`` (bool), with the
  vorticity in lattice units (1 / time step).

Here the vorticity is made dimensionless (omega D / U), the solid is masked
with NaN, the window behind the sphere is cut out, and the lift is taken
along the mean lateral force, as ``sphere_wake.summarise`` does. The
spectrum is the Hann-windowed periodogram of that lift over the second half
of the record (the window the solver's statistics use); its frequency axis,
in cycles per D / U, is the Strouhal number.
"""

from __future__ import annotations

import functools
import json
import math
from pathlib import Path

import numpy as np

WINDOW_X = (-1.0, 8.0)
"""Streamwise extent of the vorticity maps, in D from the sphere centre."""
WINDOW_LATERAL = 2.0
"""Half-width of the maps across the stream, in D."""
PADDING = 8
"""Zero padding of the spectrum (same as lbm.spectra)."""
PERIODIC_RE = 270.0
"""Above this Re the sphere wake sheds periodically (Johnson & Patel 1999: ~270-280)."""
SHEDDING_ST = (0.05, 0.5)
"""Strouhal numbers a sphere's shedding can have; a lift frequency outside is not shedding."""


def is_shedding(reynolds: float, strouhal: float) -> bool:
    """Whether a run's dominant lift frequency can be vortex shedding.

    Both must hold: the Reynolds number is in the periodic regime, and the
    frequency is in the range shedding occupies. At Re 100 the wake is steady,
    so a lift oscillation there (e.g. St 1.9 from sound ringing between a
    pressure outlet and the inlet) is a numerical artefact, not shedding.
    """
    lo, hi = SHEDDING_ST
    return reynolds > PERIODIC_RE and math.isfinite(strouhal) and lo <= strouhal <= hi


STANDARD_BOX = {"width_d": 8.0, "length_d": 16.0, "upstream_d": 4.0}
"""Default box of lbm.cases.sphere_wake (width, length, sphere-to-inlet distance, in D).
Runs in other boxes (the box-size studies) stay out of the resolution panels."""


def wake_runs(directory: Path) -> list[dict]:
    """The completed runs recorded in ``directory`` (recursively), finest grid last.

    A configuration (including the box) run twice keeps only its longest record, the
    newest of equally long ones: a longer history averages a better-settled wake (a
    120 D/U rerun of a steady D = 16 wake still drifts enough to pass for a 0.05
    lift oscillation), and history files once named by configuration alone were
    overwritten by a rerun, so an older record of the same length could point at
    newer data.
    """
    newest: dict[tuple, tuple[tuple, dict]] = {}
    for run, stamp in _all_runs(directory):
        key = tuple(
            run[k]
            for k in ("reynolds", "diameter", "u_inlet", "storage", "collision", "outlet", "box")
        )
        rank = (run["convective_times"], stamp)
        if key not in newest or rank >= newest[key][0]:
            newest[key] = (rank, run)
    runs = [run for _, run in newest.values()]
    return sorted(runs, key=lambda run: (run["diameter"], run["u_inlet"]))


def _all_runs(directory: Path):
    """(run, UTC stamp) for every completed record under ``directory``."""
    for path in sorted(Path(directory).rglob("sphere_wake-*.json")):
        record = json.loads(path.read_text())
        r = record.get("results", {})
        if r.get("status") != "completed" or not r.get("history"):
            continue
        c = r["config"]
        st = math.nan if r.get("strouhal") is None else float(r["strouhal"])
        stamp = record.get("environment", {}).get("timestamp_utc") or path.name
        yield (
            {
                "dir": path.parent,
                "reynolds": float(c["reynolds"]),
                "diameter": int(c["diameter"]),
                "u_inlet": float(c["u_inlet"]),
                "storage": c.get("storage") or "float32",
                "collision": c.get("collision", "trt"),
                "outlet": c.get("outlet", "nonreflecting"),
                "box": tuple(float(c.get(k, v)) for k, v in STANDARD_BOX.items()),
                "convective_times": float(c.get("convective_times") or 0.0),
                "cd_mean": float(r["cd_mean"]),
                "solver_strouhal": st,
                "strouhal": run_strouhal(float(c["reynolds"]), path.parent / r["history"]),
                "record": path.stem,
                "gpu": (record.get("environment") or {}).get("gpu_name") or "",
                "reference": r.get("reference_johnson_patel_1999") or {},
                "history": path.parent / r["history"],
                "slices": path.parent / r["slices"] if r.get("slices") else None,
            },
            stamp,
        )


STEADY_LIFT_RMS = 1e-3
"""Lift r.m.s. (second half) below which the wake counts as steady (as the solver)."""


def band_strouhal(time: np.ndarray, lift: np.ndarray) -> float:
    """Strouhal number of the strongest lift peak inside SHEDDING_ST (second half).

    The solver's own estimate takes the strongest peak anywhere; with 16-bit storage
    that can be a high-frequency noise peak (St ~ 2.8), so the figures search only the
    band a sphere can shed in. Peak bin refined by a parabola through log power.
    """
    st, power = lift_spectrum(time, lift)
    lo, hi = SHEDDING_ST
    band = np.flatnonzero((st >= lo) & (st <= hi))
    if band.size < 3:
        return math.nan
    k = band[np.argmax(power[band])]
    if 0 < k < len(st) - 1:
        a, b, c = np.log(power[k - 1 : k + 2] + 1e-300)
        curvature = a - 2 * b + c
        offset = 0.5 * (a - c) / curvature if curvature < 0 else 0.0
        return float(st[k] + np.clip(offset, -0.5, 0.5) * (st[1] - st[0]))
    return float(st[k])


def run_strouhal(reynolds: float, history_path: Path) -> float:
    """Band-limited St of a run in the periodic regime whose lift oscillates, else NaN."""
    if reynolds <= PERIODIC_RE:
        return math.nan
    with np.load(history_path) as h:
        time = np.asarray(h["time"], dtype=float)
        lift, _ = lift_along_mean(np.asarray(h["cl_y"], float), np.asarray(h["cl_z"], float))
    if lift[len(lift) // 2 :].std() < STEADY_LIFT_RMS:
        return math.nan
    st = band_strouhal(time, lift)
    return st if is_shedding(reynolds, st) else math.nan


def wake_groups(runs: list[dict]) -> dict[tuple, list[dict]]:
    """Runs of the same physical set-up: (Re, collision, outlet)."""
    groups: dict[tuple, list[dict]] = {}
    for run in runs:
        groups.setdefault((run["reynolds"], run["collision"], run["outlet"]), []).append(run)
    return groups


def standard_box(group: list[dict]) -> list[dict]:
    """The runs of ``group`` in STANDARD_BOX (all of them if none is)."""
    box = tuple(STANDARD_BOX.values())
    return [r for r in group if r.get("box", box) == box] or group


def main_run(group: list[dict]) -> dict:
    """The run the evidence figure shows: finest float32 grid with slices, else finest
    (standard box only)."""
    group = standard_box(group)
    with_slices = [r for r in group if r["slices"] is not None] or group
    float32 = [r for r in with_slices if r["storage"] == "float32"] or with_slices
    return max(float32, key=lambda r: (r["diameter"], r["u_inlet"]))


def lift_along_mean(cl_y: np.ndarray, cl_z: np.ndarray) -> tuple[np.ndarray, str]:
    """Lift along the mean lateral force (second half) and the plane it lies in."""
    half = slice(len(cl_y) // 2, None)
    mean = np.array([cl_y[half].mean(), cl_z[half].mean()])
    magnitude = float(np.hypot(*mean))
    if magnitude == 0.0:
        return cl_y, "xy"
    direction = mean / magnitude
    plane = "xy" if abs(direction[0]) >= abs(direction[1]) else "xz"
    return direction[0] * cl_y + direction[1] * cl_z, plane


def lift_spectrum(time: np.ndarray, lift: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(St axis, power / max power) of the lift over the second half of the record."""
    half = slice(len(time) // 2, None)
    t, signal = time[half], lift[half] - lift[half].mean()
    if signal.size < 8 or not np.ptp(signal) > 0:
        return np.zeros(0), np.zeros(0)
    dt = float(np.median(np.diff(t)))
    power = np.abs(np.fft.rfft(signal * np.hanning(signal.size), n=PADDING * signal.size)) ** 2
    st = np.fft.rfftfreq(PADDING * signal.size, d=dt)
    power[0] = 0.0
    return st[1:], power[1:] / power.max()


def _window(coord: np.ndarray, lo: float, hi: float) -> slice:
    inside = np.flatnonzero((coord >= lo) & (coord <= hi))
    return slice(int(inside[0]), int(inside[-1]) + 1)


def section_radius(normal_coord: np.ndarray, diameter: int) -> float:
    """Radius (in D) of the sphere's cut by the saved mid-plane.

    ``sphere_wake`` cuts at node ``round(c)`` along the plane normal, c the centre
    (Python rounding, as there); ``normal_coord[0] = -c / D`` gives c. Off-centre by
    delta, the cut is a circle of radius sqrt(1/4 - delta^2): the exact outline drawn
    over the node cells instead of the blocky solid mask.
    """
    centre = -float(normal_coord[0]) * diameter
    delta = (round(centre) - centre) / diameter
    return math.sqrt(max(0.0, 0.25 - delta**2))


def vorticity_frames(run: dict, plane: str) -> dict:
    """Dimensionless vorticity on ``plane`` ("xy" or "xz"), solid masked, windowed.

    Returns x (nx), lateral coordinate (ny), frames (k, nx, ny) for Makie's
    heatmap (first index along x), and the snapshot times.
    """
    normal = {"xy": "z", "xz": "y"}[plane]
    with np.load(run["slices"]) as s:
        omega = s[f"{plane}_vorticity_{normal}"] * run["diameter"] / float(s["u_inlet"])
        omega = np.where(s[f"{plane}_solid"], np.nan, omega)
        x, lateral = s["x_d"], s["y_d"] if plane == "xy" else s["z_d"]
        normal_coord = np.asarray(s["z_d"] if plane == "xy" else s["y_d"], dtype=float)
        times = np.asarray(s["slice_time"], dtype=float)
    cols = _window(x, *WINDOW_X)
    rows = _window(lateral, -WINDOW_LATERAL, WINDOW_LATERAL)
    frames = omega[:, rows, cols].transpose(0, 2, 1)
    return {
        "body_radius": section_radius(normal_coord, run["diameter"]),
        "x": np.asarray(x[cols], dtype=float),
        "lateral": np.asarray(lateral[rows], dtype=float),
        "frames": np.ascontiguousarray(frames, dtype=np.float32),
        "frame_time": times,
    }


def history(run: dict) -> dict:
    with np.load(run["history"]) as h:
        time, cd = np.asarray(h["time"]), np.asarray(h["cd"])
        lift, plane = lift_along_mean(np.asarray(h["cl_y"]), np.asarray(h["cl_z"]))
    return {"time": time, "cd": cd, "lift": lift, "plane": plane}


def _labels(run: dict) -> dict:
    ref = run["reference"]
    return {
        "reynolds": run["reynolds"],
        "diameter": float(run["diameter"]),
        "u_inlet": run["u_inlet"],
        "storage": run["storage"],
        "outlet": run["outlet"],
        "cd_mean": run["cd_mean"],
        "strouhal": run["strouhal"],
        "shedding": math.isfinite(run["strouhal"]),
        "solver_strouhal": run["solver_strouhal"],
        "gpu": run.get("gpu", ""),
        "record": run.get("record", ""),
        "cd_ref": float(ref.get("cd", math.nan)),
        "cl_ref": float(ref.get("cl", math.nan)),
        "st_ref": float(ref.get("st", math.nan)),
    }


def convergence(group: list[dict], fit: dict | None = None) -> dict:
    """C_D and St of every standard-box run in the group, with storage and inlet speed
    per point, and the stored grid-convergence fit (``convergence_fit``; empty: none)."""
    group = standard_box(group)
    return {
        "fit": fit or {},
        "diameter": np.array([r["diameter"] for r in group], dtype=float),
        "u_inlet": np.array([r["u_inlet"] for r in group], dtype=float),
        "storage": [r["storage"] for r in group],
        "cd_mean": np.array([r["cd_mean"] for r in group], dtype=float),
        "strouhal": np.array([r["strouhal"] for r in group], dtype=float),  # NaN: no shedding
    }


def evidence_data(group: list[dict], run: dict | None = None, fit: dict | None = None) -> dict:
    """Everything the evidence figure and the animation need for one group.

    ``run`` picks the run shown in the maps, histories and spectrum (default:
    ``main_run``); the resolution study always shows the whole group, with ``fit``
    (``convergence_fit``) drawn over it when given.
    """
    run = run or main_run(group)
    h = history(run)
    st_axis, power = lift_spectrum(h["time"], h["lift"])
    half = slice(len(h["time"]) // 2, None)
    data = {**_labels(run), **h, "st_axis": st_axis, "power": power}
    data["lift_rms"] = float(np.std(h["lift"][half]))  # residual ripple of a steady wake
    data["cd_rms"] = float(np.std(h["cd"][half]))
    data["convergence"] = convergence(group, fit)
    data["has_frames"] = run["slices"] is not None
    if data["has_frames"]:
        frames = vorticity_frames(run, h["plane"])
        frames["frame_lift"] = np.interp(frames["frame_time"], h["time"], h["lift"])
        data.update(frames)
    return data


CURVE_POINTS = 120
"""Samples of the fitted C(D) curve drawn in the resolution panel."""
FIT_FILE = "convergence.json"
"""Written by benchmarks/convergence_study.py next to the sphere-wake records."""


def _fit_overlay(q: dict, lit: list, d_max: float) -> dict:
    est = q["estimate"]
    fit = q["fits"][0]  # all grids
    power_law = est["p"] is not None
    d = np.linspace(min(q["diameters"]), d_max, CURVE_POINTS) if power_law else np.zeros(0)
    curve = fit["c_inf"] + fit["a"] * d ** (-fit["p"]) if power_law else np.zeros(0)
    return {"curve_d": [float(v) for v in d], "curve": [float(v) for v in curve],
            "value": float(est["value"]), "lo": float(est["band"][0]),
            "hi": float(est["band"][1]), "p": float(est["p"]) if power_law else math.nan,
            "lit_lo": float(lit[0]), "lit_hi": float(lit[1])}  # fmt: skip


def convergence_fit(directory: Path, key: tuple) -> dict:
    """The stored grid-convergence analysis of the group ``key`` (Re, collision, outlet)
    as curves and bands per quantity (keys as in ``convergence``), or {} if none."""
    path = Path(directory) / FIT_FILE
    if not path.exists():
        return {}
    s = json.loads(path.read_text())
    setup = s["setup"]
    reynolds, collision, outlet = key
    if not (math.isclose(float(setup["reynolds"]), reynolds)
            and (setup["collision"], setup["outlet"]) == (collision, outlet)):  # fmt: skip
        return {}
    d_max = float(max(s["cd"]["diameters"]))
    return {
        "storage": s["setup"]["storage"],
        "cd_mean": _fit_overlay(s["cd"], s["literature_range"]["cd"], d_max),
        "strouhal": _fit_overlay(s["st"], s["literature_range"]["st"], d_max),
    }


def run_stem(run: dict) -> str:
    """File stem of a single run's figures, e.g. ``sphere_wake_re300_D48_float16s``."""
    return f"sphere_wake_re{run['reynolds']:g}_D{run['diameter']}_{run['storage']}"


def group_stem(key: tuple) -> str:
    """File stem of a group's figures, e.g. ``sphere_wake_re300`` (+ non-default set-up)."""
    reynolds, collision, outlet = key
    stem = f"sphere_wake_re{reynolds:g}"
    if collision != "trt":
        stem += f"_{collision}"
    if outlet != "nonreflecting":
        stem += f"_{outlet}"
    return stem


# ---------------------------------------------------------------- 3D snapshots

WAKE3D_FIELDS = ("q", "omega_x")
"""Required 3D float16 arrays of each snapshot, ordered (z, y, x) like the solver's
fields: Q-criterion in (U / D)^2 and streamwise vorticity omega_x D / U."""
WAKE3D_OPTIONAL = ("speed", "fluid")
"""Optional arrays: ``speed`` |u| / U, and ``fluid`` (uint8: 0 solid, 1 fluid next to
the wall with Q and omega_x already zeroed, 2 fluid). Cells with fluid < 2 are masked."""
WAKE3D_HEADER = ("spacing_d", "origin_d", "sphere_centre_d", "sphere_radius_d", "time")
"""Required scalars / vectors: grid spacing [D], origin (x, y, z of node 0) [D],
sphere centre (x, y, z) [D] and radius [D], time t U / D. Optional: ``stamp`` (run),
``snapshot`` (index), ``reynolds``, ``diameter``, ``storage``, ``stride``."""


def _scalar(value):
    value = np.asarray(value)
    return value.item() if value.ndim == 0 else value


def wake3d_files(directory: Path) -> list[Path]:
    """Snapshot files of the newest run in ``directory``, in time order.

    A file belongs to the contract when it holds ``WAKE3D_FIELDS`` and
    ``WAKE3D_HEADER``; when several runs (``stamp``) are present, only the newest
    is used (stamps sort as UTC times).
    """
    found = []
    for path in sorted(Path(directory).glob("*.npz")):
        with np.load(path) as data:
            if not all(k in data.files for k in (*WAKE3D_FIELDS, *WAKE3D_HEADER)):
                continue
            stamp = str(_scalar(data["stamp"])) if "stamp" in data.files else ""
            found.append((stamp, float(_scalar(data["time"])), path))
    if not found:
        return []
    newest = max(stamp for stamp, _, _ in found)
    return [path for stamp, _, path in sorted(found) if stamp == newest]


WAKE3D_WINDOW = ((-1.0, 12.0), (-1.6, 1.6), (-1.6, 1.6))
"""Region drawn (x, y, z in D from the sphere centre): the sphere and 12 D of wake;
the hairpins stay within |y|, |z| < 1.2 D at Re 300."""
WALL_MASK_CELLS = 1.5
"""Q is set to 0 within this many (saved) grid cells of the sphere surface: next to the
wall it is dominated by the solid nodes, the first Bouzidi layer and 16-bit noise in
the finite differences, and would wrap the sphere in a shell."""
DISPLAY_SIGMA = 1.0
DISPLAY_SIGMA_D = 1.0 / 12.0
"""Gaussian smoothing of Q and omega_x before marching cubes, for display only: it
removes the pitted / ringed texture that 16-bit noise gives the surface. The width is
DISPLAY_SIGMA_D in D (one saved cell at D = 24 with stride 2), and never below
DISPLAY_SIGMA saved cells, so finer grids are smoothed over the same physical width."""


def gaussian_smooth(a: np.ndarray, sigma: float = DISPLAY_SIGMA) -> np.ndarray:
    """Separable Gaussian filter (radius 3 sigma, edge values repeated)."""
    radius = max(1, int(round(3 * sigma)))
    k = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    k /= k.sum()
    for axis in range(a.ndim):
        pad = [(radius, radius) if i == axis else (0, 0) for i in range(a.ndim)]
        p = np.pad(a, pad, mode="edge")
        n = a.shape[axis]
        a = sum(w * np.take(p, np.arange(j, j + n), axis=axis) for j, w in enumerate(k))
    return a


@functools.lru_cache(maxsize=8)
def _volume_gpus(directory: str) -> dict[str, str]:
    """Volume file name -> GPU name, from the run records in ``directory`` (read once)."""
    names: dict[str, str] = {}
    for record_path in Path(directory).glob("sphere_wake-*.json"):
        try:
            record = json.loads(record_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        gpu = (record.get("environment") or {}).get("gpu_name") or ""
        for name in (record.get("results") or {}).get("volume_files") or []:
            names[name] = gpu
    return names


def _record_gpu(path: Path) -> str:
    """GPU name from the run record that lists this volume file (empty if none)."""
    return _volume_gpus(str(Path(path).parent)).get(Path(path).name, "")


def _crop(fields: dict, axes: list[np.ndarray]) -> tuple[dict, list[np.ndarray]]:
    keep = [
        (a >= lo - 1e-9) & (a <= hi + 1e-9) for a, (lo, hi) in zip(axes, WAKE3D_WINDOW, strict=True)
    ]
    index = np.ix_(*keep)
    return {k: np.ascontiguousarray(v[index]) for k, v in fields.items()}, [
        a[m] for a, m in zip(axes, keep, strict=True)
    ]


def wake3d_snapshot(path: Path) -> dict:
    """One snapshot for Makie, cropped to WAKE3D_WINDOW, as (x, y, z) float32 arrays.

    ``q`` and ``omega_x`` are the display fields: Q masked within WALL_MASK_CELLS of
    the wall, then both smoothed with a Gaussian (DISPLAY_SIGMA_D). ``speed`` is raw.
    """
    with np.load(path) as data:
        arrays = [k for k in (*WAKE3D_FIELDS, *WAKE3D_OPTIONAL) if k in data.files]
        header = {k: _scalar(data[k]) for k in data.files if k not in arrays}
        fields = {k: data[k].astype(np.float32).transpose(2, 1, 0) for k in arrays}
    h = float(header["spacing_d"])
    origin = np.asarray(header["origin_d"], dtype=float)
    centre = np.asarray(header["sphere_centre_d"], dtype=float)
    radius = float(header["sphere_radius_d"])
    axes = [origin[i] + h * np.arange(n) for i, n in enumerate(fields["q"].shape)]
    xx, yy, zz = np.meshgrid(*(a - c for a, c in zip(axes, centre, strict=True)), indexing="ij")
    near_wall = np.sqrt(xx**2 + yy**2 + zz**2) < radius + WALL_MASK_CELLS * h
    if "fluid" in fields:  # the solver's own wall flags, where the producer wrote them
        near_wall |= fields.pop("fluid") < 2
    sigma = max(DISPLAY_SIGMA, DISPLAY_SIGMA_D / h)
    fields["q"] = gaussian_smooth(np.where(near_wall, 0.0, fields["q"]), sigma).astype(np.float32)
    fields["omega_x"] = gaussian_smooth(fields["omega_x"], sigma).astype(np.float32)
    fields, (x, y, z) = _crop(fields, axes)
    out = {**fields, "x": x, "y": y, "z": z, "time": float(header["time"]), "centre": centre,
           "radius": radius, "spacing": h, "gpu": _record_gpu(path),
           "smooth_d": sigma * h}  # fmt: skip
    for key in ("reynolds", "diameter", "storage", "stamp", "snapshot", "stride"):
        if key in header:
            value = header[key]
            out[key] = value if isinstance(value, str) else float(value)
    return out


NICE = (1.0, 2.0, 5.0)


def nice_level(value: float) -> float:
    """``value`` rounded (in log) to the nearest 1, 2 or 5 times a power of ten."""
    if not value > 0:
        return 1.0
    k = math.floor(math.log10(value))
    candidates = [m * 10.0**e for e in (k - 1, k, k + 1) for m in NICE]
    return min(candidates, key=lambda c: abs(math.log(c / value)))


ISO_PERCENTILE = 99.0
ISO_FRACTION = 0.25
ISO_DOWNSTREAM_X = 2.0
"""The Q iso-level is ISO_FRACTION of the ISO_PERCENTILE-th percentile of the display Q
(masked at the wall, smoothed) downstream of x = ISO_DOWNSTREAM_X D in the last
snapshot, rounded to 1-2-5. Taking the percentile downstream keeps the strong shear
layer around the sphere from setting a level that hides the shed hairpins, whose Q
decays with distance."""


def wake3d_iso_level(q: np.ndarray, x: np.ndarray | None = None) -> float:
    down = q if x is None else q[np.asarray(x) > ISO_DOWNSTREAM_X]
    level = ISO_FRACTION * float(np.percentile(down, ISO_PERCENTILE)) if down.size else 0.0
    return nice_level(level) if level > 0 else 1.0


def wake3d_lift_direction(directory: Path) -> tuple[float, float] | None:
    """Mean lateral force direction (y, z) of the run that wrote the 3D snapshots."""
    for record_path in Path(directory).glob("sphere_wake-*.json"):
        r = json.loads(record_path.read_text()).get("results") or {}
        if not r.get("volume_files") or not r.get("history"):
            continue
        with np.load(Path(directory) / r["history"]) as h:
            half = len(h["time"]) // 2
            ly, lz = float(np.mean(h["cl_y"][half:])), float(np.mean(h["cl_z"][half:]))
        norm = math.hypot(ly, lz)
        return (ly / norm, lz / norm) if norm > 0 else None
    return None


def wake3d_omega_limit(d: dict, level: float) -> float:
    """Colour limit for omega_x: 98th percentile of |omega_x| in cells with Q >= level."""
    near = np.abs(d["omega_x"][d["q"] >= level])
    return nice_level(float(np.percentile(near, 98))) if near.size else 1.0


def wake3d_directories(base: Path) -> list[Path]:
    """Directories under ``base`` that hold 3D wake snapshots (the contract above)."""
    dirs = sorted({p.parent for p in Path(base).rglob("*.npz") if "figures" not in p.parts})
    return [d for d in dirs if wake3d_files(d)]
