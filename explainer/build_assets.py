"""Build the explainer's GIFs and chart data from results that already exist.

This script never runs the solver. It only reads:

* ``outputs/figures/data/*.npz``: flow fields cached by ``figures/make_figures.py``
* ``outputs/benchmarks/*.csv``: timings written by ``benchmarks/bench_mlups.py``
* ``outputs/showcase/cavity_spinup.mp4``: the existing cavity animation
* ``results/``: tracked run records' CSV tables and Makie figures, copied as is

and writes GIFs and small CSV files to ``explainer/assets/``. The stream/collide
and bounce-back GIFs are schematics: their arrows are drawn by hand, not computed.

Usage::

    uv run --group figures python explainer/build_assets.py
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path(__file__).resolve().parent / "assets"
DATA = ASSETS / "data"
FIELDS = ROOT / "outputs" / "figures" / "data"
BENCHMARKS = ROOT / "outputs" / "benchmarks"
CAVITY_MP4 = ROOT / "outputs" / "showcase" / "cavity_spinup.mp4"
RESULTS = ROOT / "results"
OSCILLATING_RUN = "oscillating_cylinder-D40-20261217T053543Z"

RESULT_ASSETS = {
    "precision/figures/precision_accuracy.png": "precision_accuracy.png",
    "collision/figures/collision_comparison.png": "collision_comparison.png",
    "ibm/figures/ibm_throughput.png": "ibm_throughput.png",
    f"ibm/figures/{OSCILLATING_RUN}_force.png": "oscillating_cylinder_force.png",
    f"ibm/figures/{OSCILLATING_RUN}_vorticity.gif": "oscillating_cylinder.gif",
    "sphere_wake/dev-d16/figures/sphere_wake_re100_evidence.png": "sphere_re100_outlet.png",
    "sphere_wake/re300-study/figures/sphere_wake_re300_evidence.png": "sphere_re300_study.png",
    "sphere_wake/re300-3d-d48/figures/wake3d_oblique.png": "wake3d_d48.png",
    "sphere_wake/re300-3d-d48/figures/wake3d_shedding.mp4": "wake3d_d48.mp4",
    "benchmarks/summary.csv": "data/bench_summary.csv",
    "sphere_wake/convergence.csv": "data/re300_convergence.csv",
}
"""Published evidence under ``results/`` and its file name in ``explainer/assets/``."""

PAGE_BG = "#0d1120"
INK = "#d4d8e8"
MUTED = "#8b90a3"
BLUE = "#3987e5"
ORANGE = "#d95926"
RED = "#e66767"

LOOP_PERIODS = 3
"""The cached wake frames span exactly three shedding periods."""
WAKE_VIEW = (0.08, 0.72)
"""Streamwise window [m]: the cylinder and about 5 D of wake."""
WAKE_VORTICITY_LIMIT = 8.0
"""Colour limit for vorticity in units of U / D; about the 99.5th percentile."""
OFF_AXIS_ROWS = (0.03125, 0.28125, 0.53125, 0.78125, 1.03125)
"""Distances from the sphere's axis [D] exported for the wake-profile slider."""
FIRST_X_BEHIND_SPHERE = 0.55
"""Start of the wake profile [D from centre]; every row is fluid from here on."""


def save_gif(frames: list[Image.Image], path: Path, frame_ms: int, colors: int = 64) -> None:
    """Write frames to an optimised looping GIF that shares one global palette."""
    sample = Image.new("RGB", (frames[0].width, frames[0].height * min(len(frames), 8)))
    step = max(1, len(frames) // 8)
    for slot, frame in enumerate(frames[::step][:8]):
        sample.paste(frame, (0, slot * frames[0].height))
    palette = sample.quantize(colors=colors, method=Image.Quantize.MEDIANCUT)
    quantized = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    quantized[0].save(
        path,
        save_all=True,
        append_images=quantized[1:],
        duration=frame_ms,
        loop=0,
        optimize=True,
        disposal=1,
    )
    print(f"wrote {path.name}: {len(frames)} frames, {path.stat().st_size / 1e6:.2f} MB")


def figure_to_image(fig) -> Image.Image:
    """Rasterise a Matplotlib figure into an RGB image."""
    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())


def wake_gif() -> None:
    """One shedding period of the cached N = 80 run, close to the cylinder."""
    data = np.load(FIELDS / "wake_loop_2d2_N80.npz")
    x, omega = data["x"], data["omega"]
    window = (x >= WAKE_VIEW[0]) & (x <= WAKE_VIEW[1])
    frames_per_period = omega.shape[0] // LOOP_PERIODS
    cmap = LinearSegmentedColormap.from_list("vorticity", [BLUE, "#16203a", RED])
    cmap.set_bad("#5b6074")

    frames = []
    for k in range(0, frames_per_period, 2):
        field = omega[k][::2, window][:, ::2]
        scaled = np.ma.masked_invalid(field) / (2 * WAKE_VORTICITY_LIMIT) + 0.5
        rgb = cmap(scaled, bytes=True)[..., :3]
        height = int(640 * rgb.shape[0] / rgb.shape[1])
        frames.append(Image.fromarray(rgb[::-1]).resize((640, height)))
    save_gif(frames, ASSETS / "wake_cycle.gif", frame_ms=50, colors=64)


def cavity_gif() -> None:
    """Re-encode the existing cavity spin-up animation at a page-friendly size."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required to re-encode the cavity animation")
    target = ASSETS / "cavity_spinup.gif"
    filters = (
        "fps=10,scale=480:-2:flags=lanczos,split[a][b];"
        "[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=none"
    )
    command = ["ffmpeg", "-v", "error", "-y", "-i", str(CAVITY_MP4), "-vf", filters, str(target)]
    subprocess.run(command, check=True)
    print(f"wrote {target.name}: {target.stat().st_size / 1e6:.2f} MB")


def _draw_arrow(ax, x, y, dx, dy, color, width=2.2) -> None:
    ax.annotate(
        "",
        xy=(x + dx, y + dy),
        xytext=(x, y),
        arrowprops={"arrowstyle": "-|>", "color": color, "lw": width, "mutation_scale": 13},
    )


def stream_collide_gif() -> None:
    """Schematic: populations stream into a node, then relax towards equilibrium."""
    directions = [(1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)]
    before = 1.7 * np.array([0.42, 0.20, 0.14, 0.20, 0.30, 0.12, 0.09, 0.12])
    after = 1.7 * np.array([0.27, 0.21, 0.20, 0.21, 0.20, 0.15, 0.13, 0.15])
    centre = 1.0
    timeline = (
        [("Start: each arrow is one population", 0.0, 0.0)] * 8
        + [("Streaming: every population moves one node", s, 0.0) for s in np.linspace(0, 1, 14)]
        + [("Streaming done: populations have arrived", 1.0, 0.0)] * 8
        + [("Collision: populations relax to equilibrium", 1.0, r) for r in np.linspace(0, 1, 12)]
        + [("Collision done: repeat from the top", 1.0, 1.0)] * 10
    )
    frames: list[Image.Image] = []
    for title, travel, mix in timeline:
        fig, ax = plt.subplots(figsize=(4.6, 5.0), dpi=100, facecolor=PAGE_BG)
        ax.set_xlim(-0.75, 2.75)
        ax.set_ylim(-0.75, 3.05)
        ax.set_aspect("equal")
        ax.axis("off")
        for i in range(3):
            for j in range(3):
                ax.plot(i, j, "o", color=MUTED, ms=5, zorder=1)
        lengths = (1 - mix) * before + mix * after
        for (dx, dy), length in zip(directions, lengths, strict=True):
            color = BLUE if abs(dx) + abs(dy) == 1 else ORANGE
            start_x = centre - dx + travel * dx
            start_y = centre - dy + travel * dy
            _draw_arrow(ax, start_x, start_y, dx * length, dy * length, color)
        ax.text(1.0, 2.8, title, color=INK, ha="center", va="center", fontsize=10)
        fig.subplots_adjust(0, 0, 1, 1)
        frames.append(figure_to_image(fig))
        plt.close(fig)
    save_gif(frames, ASSETS / "stream_collide.gif", frame_ms=110, colors=32)


def bounce_back_gif() -> None:
    """Schematic: a population reaches the wall halfway along its link and comes back."""
    timeline = (
        [("Leaving a fluid node towards the wall", s, 1.0) for s in np.linspace(0, 0.5, 12)]
        + [("Halfway along the link it meets the wall", 0.5, 1.0)] * 6
        + [("It returns with its direction reversed", s, -1.0) for s in np.linspace(0.5, 1.0, 12)]
        + [("Back at its node one time step later", 1.0, -1.0)] * 8
    )
    frames: list[Image.Image] = []
    for title, progress, sign in timeline:
        fig, ax = plt.subplots(figsize=(4.6, 3.2), dpi=100, facecolor=PAGE_BG)
        ax.set_xlim(-0.6, 2.1)
        ax.set_ylim(-0.75, 1.05)
        ax.axis("off")
        ax.add_patch(plt.Rectangle((1.0, -0.55), 1.1, 1.1, color="#2a3048", zorder=0))
        ax.plot([1.0, 1.0], [-0.55, 0.55], color=INK, lw=2.5)
        ax.text(1.55, 0, "solid", color=MUTED, ha="center", va="center", fontsize=11)
        ax.plot(0.5, 0, "o", color=INK, ms=9)
        ax.text(0.5, -0.27, "fluid node", color=INK, ha="center", fontsize=10)
        distance = progress if sign > 0 else 1.0 - progress
        head = min(0.5 + distance, 0.97)
        tail = head - 0.26 if sign > 0 else min(head + 0.26, 1.0)
        color = BLUE if sign > 0 else ORANGE
        _draw_arrow(ax, tail, 0, head - tail, 0, color, width=3)
        ax.text(0.75, 0.82, title, color=INK, ha="center", va="center", fontsize=10.5)
        fig.subplots_adjust(0, 0, 1, 1)
        frames.append(figure_to_image(fig))
        plt.close(fig)
    save_gif(frames, ASSETS / "bounce_back.gif", frame_ms=90, colors=32)


def force_history() -> None:
    """Drag and lift from the cached N = 40 run, kept at the cached sampling."""
    data = np.load(FIELDS / "cylinder_2d2_N40.npz")
    table = np.column_stack([data["t"] - data["t"][0], data["cd"], data["cl"]])
    np.savetxt(
        DATA / "forces_n40.csv", table, delimiter=",", header="t,cd,cl", comments="", fmt="%.5f"
    )
    print(f"forces: C_D max {data['cd'].max():.3f}, C_L max {data['cl'].max():.3f}")


def sphere_profiles() -> None:
    """Streamwise velocity behind the sphere, along lines parallel to its axis."""
    data = np.load(FIELDS / "sphere_re100_N16.npz")
    x, y, ux = data["x"], data["y"], data["ux"]
    keep = x >= FIRST_X_BEHIND_SPHERE
    rows = [int(np.argmin(np.abs(y - offset))) for offset in OFF_AXIS_ROWS]
    if not np.isfinite(ux[np.ix_(rows, np.flatnonzero(keep))]).all():
        raise ValueError("sphere profile rows must be entirely fluid")
    table = np.column_stack([x[keep], *(ux[row, keep] for row in rows)])
    columns = ",".join(["x", *(f"y{y[row]:.5f}" for row in rows)])
    np.savetxt(
        DATA / "sphere_wake.csv", table, delimiter=",", header=columns, comments="", fmt="%.5f"
    )
    axis = ux[rows[0], keep]
    crossing = x[keep][np.flatnonzero(axis > 0)[0]]
    print(f"sphere: ux first positive on the axis at x = {crossing:.3f} D from the centre")


def benchmark_tables() -> None:
    """Copy the benchmark CSVs the charts plot next to the notebook."""
    for name, target in (
        ("mlups_2d_float32_cuda-naive_cuda-tiled_cuda-aa.csv", "bench_2d.csv"),
        ("mlups_3d_float32_cuda-naive_cuda-aa.csv", "bench_3d.csv"),
    ):
        shutil.copyfile(BENCHMARKS / name, DATA / target)


def result_assets() -> None:
    """Copy the published figures and tables of the moving-body readiness round."""
    for source, target in RESULT_ASSETS.items():
        shutil.copyfile(RESULTS / source, ASSETS / target)


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    benchmark_tables()
    result_assets()
    force_history()
    sphere_profiles()
    wake_gif()
    cavity_gif()
    stream_collide_gif()
    bounce_back_gif()


if __name__ == "__main__":
    main()
