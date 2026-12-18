"""Drivers of the figures drawn from ``results/`` (never re-simulated).

Each ``draw_<family>(jl, root)`` reads the data under ``root`` (normally
``results/``; a synthetic tree from ``synthetic_fixtures.py`` for checks),
calls the Makie function in ``figures/*.jl`` and returns the written stems.
A family whose data does not exist yet returns no stems and says so.
Figures go to ``<data directory>/figures/`` as PNG + PDF (animations MP4 + GIF).
"""

from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

import data_benchmarks as bench
import data_collision as coll
import data_ibm as ibm
import data_misc as misc
import data_validation as val
import data_wake as wake
import numpy as np


def _out(directory: Path, name: str) -> str:
    out = Path(directory) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    return str(out / name)


def _missing(what: Path) -> list[str]:
    print(f"  no data at {what}: skipped", flush=True)
    return []


def draw_benchmarks(jl, root: Path) -> list[str]:
    summary = root / "benchmarks" / "summary.csv"
    if not summary.exists():
        return _missing(summary)
    rows = bench.read_summary(summary)
    stems = []
    for gpu in bench.gpus(rows):
        stems.append(
            jl.benchmark_throughput(
                _out(summary.parent, f"throughput_{gpu}"), gpu, bench.throughput_table(rows, gpu)
            )
        )
        stems.append(jl.benchmark_roofline(
            _out(summary.parent, f"roofline_{gpu}"), gpu, bench.roofs(rows, gpu),
            bench.roofline_table(rows, gpu)))  # fmt: skip
    return stems


def draw_validation(jl, root: Path) -> list[str]:
    directory = root / "validation"
    if not any(directory.glob("*.json")):
        return _missing(directory)
    table = val.validation_table(directory)
    return [jl.validation_summary(_out(directory, "validation_summary"), table)]


def _julia_wake(e: dict) -> dict:
    """Plain Python scalars (juliacall leaves numpy integers as Python objects)."""
    return {k: (v.item() if isinstance(v, np.generic) else v) for k, v in e.items()}


OWN_FIGURE_MIN_D = 32
"""Runs this fine (or named with --wake-run) also get an evidence figure of their own."""


def _wake_pair(jl, e: dict, where: Path, name: str, animate: bool) -> list[str]:
    stems = [jl.sphere_wake_evidence(_out(where, f"{name}_evidence"), e)]
    if animate and e["has_frames"]:
        kind = "shedding" if e["shedding"] else "wake"  # never call a steady wake shedding
        stems.append(jl.sphere_wake_animation(_out(where, f"{name}_{kind}"), e))
    return stems


def group_key(run: dict) -> tuple:
    return (run["reynolds"], run["collision"], run["outlet"])


def draw_wake(jl, root: Path, animate: bool = True, reynolds=None, runs_wanted=None) -> list[str]:
    """Evidence figure (+ animation) per set-up, and per run for fine or named runs.

    ``reynolds`` limits everything to those Re; ``runs_wanted`` (record stems) renders
    only those runs' own figures (the group figures are then skipped).
    """
    directory = root / "sphere_wake"
    runs = wake.wake_runs(directory) if directory.exists() else []
    if reynolds:
        runs = [r for r in runs if any(math.isclose(r["reynolds"], re) for re in reynolds)]
    if not runs:
        return _missing(directory)
    groups = wake.wake_groups(runs)
    stems = []
    fits = {key: wake.convergence_fit(directory, key) for key in groups}
    if not runs_wanted:
        for key, group in sorted(groups.items()):
            e = _julia_wake(wake.evidence_data(group, fit=fits[key]))
            stems += _wake_pair(jl, e, wake.main_run(group)["dir"], wake.group_stem(key), animate)
    for run in runs:
        named = runs_wanted and run["record"] in runs_wanted
        if not named and (runs_wanted or run["diameter"] < OWN_FIGURE_MIN_D):
            continue
        group = groups[group_key(run)]
        e = _julia_wake(wake.evidence_data(group, run, fits[group_key(run)]))
        stems += _wake_pair(jl, e, run["dir"], wake.run_stem(run), animate)
    return stems


WAKE3D_VIEWS = {
    "oblique": {
        "azimuth": 1.2 * math.pi,
        "elevation": 0.15 * math.pi,
        "label": "oblique 3/4 from upstream",
    },
    "side": {
        "azimuth": 1.5 * math.pi,
        "elevation": 0.02 * math.pi,
        "label": "side, looking along +y",
    },
}
WAKE3D_FPS = 30
WAKE3D_SECONDS = 10.0
GIF_LIMIT_BYTES = 15 * 2**20
_LOADED_3D = []


def _wake3d_views(directory: Path) -> dict:
    """Oblique view, and a side view square to the shedding plane when the lift is known.

    The hairpins lie in the plane that contains the stream and the mean lift; looking
    along its normal (from the side where z > 0) shows them in profile.
    """
    views = {k: dict(v) for k, v in WAKE3D_VIEWS.items()}
    lift = wake.wake3d_lift_direction(directory)
    if lift is not None:
        ly, lz = lift
        ny, nz = (-lz, ly) if ly >= 0 else (lz, -ly)  # normal to (x, lift), with nz >= 0
        azimuth, elevation = math.atan2(ny, 0.0), math.atan2(nz, abs(ny))
        views["side"] = {
            "azimuth": azimuth,
            "elevation": elevation,
            "label": "square to the shedding plane (the plane of the mean lift), so the page's "
            "vertical is the line of the mean lift; y and z axes hidden (seen obliquely)",
            "hide_y": True,
            "hide_z": True,
        }
    return views


def _snapshot_spacing(files: list) -> float:
    times = [float(np.load(f)["time"]) for f in files]
    return float(np.median(np.diff(times))) if len(times) > 1 else float("nan")


def _hold_frames(snapshots: int) -> int:
    """Frames per snapshot: about WAKE3D_SECONDS in all, 3 to 30 frames each."""
    return int(np.clip(round(WAKE3D_SECONDS * WAKE3D_FPS / max(snapshots, 1)), 3, 30))


def mp4_to_gif(mp4: Path, gif: Path, fps: int = 15) -> str:
    """Downscaled palette GIF (system ffmpeg), shrunk until it is under 15 MB."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return "no ffmpeg on PATH: GIF skipped"
    for width in (720, 560, 420):
        scale = f"fps={fps},scale={width}:-1:flags=lanczos"
        graph = scale + ",split[a][b];[a]palettegen[p];[b][p]paletteuse"
        subprocess.run([ffmpeg, "-loglevel", "error", "-y", "-i", str(mp4), "-vf", graph, str(gif)],
                       check=True)  # fmt: skip
        if gif.stat().st_size < GIF_LIMIT_BYTES:
            return f"GIF {width} px wide, {gif.stat().st_size / 2**20:.1f} MB"
    return f"GIF still {gif.stat().st_size / 2**20:.1f} MB at 420 px"


DENSE_SNAPSHOTS = 100
"""At least this many snapshots: a smooth 60 fps film (2 frames per snapshot, 1080p)."""


def _movie_settings(files: list) -> dict:
    if len(files) >= DENSE_SNAPSHOTS:
        return {"framerate": 60, "per": 2, "hold": 60, "size": (1920, 1080), "textscale": 1.3,
                "orbit": math.radians(40), "gif_fps": 30}  # fmt: skip
    return {"framerate": WAKE3D_FPS, "per": _hold_frames(len(files)), "hold": 0,
            "size": (1440, 760), "textscale": 1.0, "orbit": math.radians(50),
            "gif_fps": 15}  # fmt: skip


def _wake3d_movie(jl, files: list, level: float, lim: float, stem: str, view: dict) -> str:
    """Snapshots in time order, each shown once; the camera starts at ``view`` and orbits.

    With ``hold`` frames the first and last snapshots are held still (camera too) at
    the ends; in between every snapshot gets the same number of frames, so time runs
    uniformly.
    """
    m = _movie_settings(files)
    total = m["per"] * len(files) + 2 * m["hold"]
    first = wake.wake3d_snapshot(files[0])
    movie = jl.wake3d_movie_begin(
        first, level, lim, total, framerate=m["framerate"], azimuth=view["azimuth"],
        elevation=view["elevation"], orbit=m["orbit"], dt=_snapshot_spacing(files),
        hold=m["hold"], size=m["size"], textscale=m["textscale"],
    )  # fmt: skip
    for k, path in enumerate(files):
        d = first if k == 0 else wake.wake3d_snapshot(path)
        extra = m["hold"] if k in (0, len(files) - 1) else 0
        jl.wake3d_movie_add_b(movie, d, m["per"] + extra)
        if k % 50 == 0:
            print(f"    snapshot {k + 1}/{len(files)}", flush=True)
    jl.wake3d_movie_end_b(movie, stem + ".mp4")
    return mp4_to_gif(Path(stem + ".mp4"), Path(stem + ".gif"), fps=m["gif_fps"])


def draw_wake3d(jl, root: Path, animate: bool = True) -> list[str]:
    """Q iso-surface stills (two views) and the shedding animation per 3D snapshot set."""
    base = root / "sphere_wake"
    directories = wake.wake3d_directories(base) if base.exists() else []
    if not directories:
        return _missing(base / "*" / "<3D snapshots>")
    if not _LOADED_3D:
        jl.include(str(Path(__file__).with_name("wake3d_figures.jl")))
        _LOADED_3D.append(True)
    stems = []
    for directory in directories:
        files = wake.wake3d_files(directory)
        last = wake.wake3d_snapshot(files[-1])
        level = wake.wake3d_iso_level(last["q"], last["x"])
        lim = wake.wake3d_omega_limit(last, level)
        views = _wake3d_views(directory)
        for name, view in views.items():
            stem = _out(directory, f"wake3d_{name}")
            backend = jl.wake3d_still(stem, last, level, lim, **view)
            print(f"  {name}: rendered with {backend}, Q = {level} (U/D)^2", flush=True)
            stems.append(stem)
        if animate:
            stem = _out(directory, "wake3d_shedding")
            print(f"  animation: {_wake3d_movie(jl, files, level, lim, stem, views['oblique'])}",
                  flush=True)  # fmt: skip
            stems.append(stem)
    return stems


def draw_ibm(jl, root: Path, animate: bool = True) -> list[str]:
    directory = root / "ibm"
    stems = []
    runs = ibm.oscillating_cylinder_runs(directory) if directory.exists() else []
    for stem, d in runs:
        stems.append(jl.oscillating_cylinder_force(_out(directory, f"{stem}_force"), d))
        if animate and "omega" in d:
            stems.append(jl.oscillating_cylinder_animation(_out(directory, f"{stem}_vorticity"), d))
    throughput = directory / "throughput.csv"
    if throughput.exists():
        t = misc.ibm_throughput(throughput)
        columns = (t[k] for k in ("config", "before", "after", "before_empty", "after_empty"))
        stems.append(jl.ibm_throughput(_out(directory, "ibm_throughput"), *columns))
    return stems or _missing(directory)


def _draw_long(jl, path: Path, column: str, order, function, name: str) -> list[str]:
    if not path.exists():
        return _missing(path)
    t = misc.long_table(path, column, order)
    return [function(_out(path.parent, name), t["cases"], t["metrics"], t["groups"], t["values"])]


def draw_precision(jl, root: Path) -> list[str]:
    return _draw_long(jl, root / "precision" / "accuracy.csv", "storage", misc.STORAGE_ORDER,
                      jl.precision_accuracy, "precision_accuracy")  # fmt: skip


def draw_collision(jl, root: Path) -> list[str]:
    path = root / "collision" / "comparison.csv"
    if not path.exists():
        return _missing(path)
    stability = coll.stability_cases(path.parent)
    accuracy = coll.accuracy_table(path, stability)
    return [jl.collision_comparison(_out(path.parent, "collision_comparison"), stability, accuracy)]


def draw_cases(jl, root: Path) -> list[str]:
    directory = root / "cases"
    files = misc.case_files(directory) if directory.exists() else {}
    stems = []
    for path in files.get("taylor_green", []):
        stems.append(jl.taylor_green_convergence(_out(directory, path.stem), misc.load_npz(path)))
    for path in files.get("cavity", []):
        d = misc.load_npz(path)
        d["vorticity"] = np.ascontiguousarray(d["vorticity"].T)  # Makie: first index along x
        stems.append(jl.cavity_figure(_out(directory, path.stem), d))
    for path in files.get("poiseuille", []):
        stems.append(jl.poiseuille_figure(_out(directory, path.stem), misc.load_npz(path)))
    return stems or _missing(directory)


FAMILIES = {
    "benchmarks": draw_benchmarks,
    "validation": draw_validation,
    "wake": draw_wake,
    "ibm": draw_ibm,
    "precision": draw_precision,
    "collision": draw_collision,
    "cases": draw_cases,
    "wake3d": draw_wake3d,
}
"""Figure families read from results/ (``make_figures.py results`` draws them all)."""
