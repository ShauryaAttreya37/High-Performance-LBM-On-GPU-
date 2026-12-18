"""Throughput (MLUPS) and achieved memory bandwidth of every backend.

LBM is memory-bound: each node update does a few hundred floating-point
operations but must move at least Q populations in and Q out. The honest
performance metric is therefore how close a kernel gets to the GPU's DRAM
bandwidth:

    MLUPS                = million lattice-node updates per second
    bytes per update     = 2 * Q * storage bytes     (float32: 72 B D2Q9, 152 B D3Q19;
                                                      16-bit storage halves both)
    achieved bandwidth   = MLUPS * 1e6 * bytes per update
    peak bandwidth       = measured device-to-device copy (read + write)

A laptop GPU changes its memory clock with its power state, so the copy peak
itself moves between runs (by ~25 % on the RTX 3050). The peak is therefore
re-measured right before every kernel measurement, and the fraction of that
peak is the number to compare.

Grids small enough to fit in the L2 cache can exceed DRAM bandwidth; the
table flags them, since that number says nothing about large problems.
``--min-l2-multiple`` drops them up front, which is what a run on a GPU with a
large L2 (48 MiB on an L4) needs.

``--storage`` selects the population storage: ``float32`` passes no storage
argument at all (the solver's own default), ``float16s`` / ``float16c`` are the
16-bit codecs. ``--publish`` also copies the CSV and a run record to
``results/benchmarks/<gpu-slug>/``, the layout ``collect_benchmarks.py`` aggregates
(plots are drawn in Makie from its ``summary.csv``; this module writes data only).

Usage::

    python benchmarks/bench_mlups.py
    python benchmarks/bench_mlups.py --sizes 512 1024 2048 --dtype float64
    python benchmarks/bench_mlups.py --backends numpy cupy cuda-aa --sizes 256 512
    python benchmarks/bench_mlups.py --dim 3 --backends cuda-naive cuda-aa --sizes 64 128 256
    python benchmarks/bench_mlups.py --dim 3 --storage float32 float16s \\
        --min-l2-multiple 4 --publish

Results go to ``outputs/benchmarks/`` (CSV).
"""

from __future__ import annotations

import argparse
import csv
import re
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from lbm import SimulationParams, make_solver
from lbm.backends import BACKENDS, available_backends, import_cupy
from lbm.backends.cuda_solver import TWO_D_ONLY
from lbm.lattice import default_lattice

OUTPUT = Path("outputs/benchmarks")
PUBLISH_ROOT = Path("results/benchmarks")
STORAGES = ("float32", "float16s", "float16c")
STORAGE_BYTES = {"float32": 4, "float16s": 2, "float16c": 2}
"""Bytes per stored population for each ``--storage`` choice (float32: compute dtype default)."""
TARGET_SECONDS = 1.0
"""Each measurement runs long enough to take about this long."""


@dataclass(frozen=True)
class Measurement:
    backend: str
    dtype: str
    dim: int
    size: int
    steps: int
    seconds: float
    mlups: float
    bandwidth_gbs: float
    peak_gbs: float
    fraction_of_peak: float
    fits_in_l2: bool
    gpu_name: str = ""
    storage: str = "float32"
    bytes_per_update: int = 0
    pct_of_copy_peak: float = float("nan")
    l2_resident: bool = False


def bytes_per_update(q: int, storage_bytes: int) -> int:
    """DRAM bytes one node update must move: Q populations read plus Q written."""
    return 2 * q * storage_bytes


_DROPPED_WORDS = {"nvidia", "geforce", "gpu"}


def gpu_slug(name: str) -> str:
    """Directory-safe GPU name: "NVIDIA GeForce RTX 3050 6GB Laptop GPU" -> "rtx3050-6gb-laptop"."""
    words = [w for w in re.split(r"[^a-z0-9]+", name.lower()) if w and w not in _DROPPED_WORDS]
    merged: list[str] = []
    for word in words:
        if merged and merged[-1].isalpha() and word.isdigit():
            merged[-1] += word  # "rtx" "3050" -> "rtx3050"
        else:
            merged.append(word)
    return "-".join(merged)


def sizes_beyond_l2(sizes, dim: int, bytes_per_node: int, l2_bytes: int, multiple: float) -> list:
    """Keep the grid sizes whose lattice is at least ``multiple`` times the L2 cache.

    ``bytes_per_node`` is the footprint one node adds to a sweep; callers pass
    :func:`bytes_per_update` (read side plus write side, i.e. both buffers of a
    ping-pong layout). That is up to twice the single-buffer AA footprint, so the
    filter keeps some grids that are only about half as many times larger than L2
    as the multiple says (128^3 float32 on an L4 is ~3.2x L2 in AA, 6.3x ping-pong).
    """
    return [n for n in sizes if n**dim * bytes_per_node >= multiple * l2_bytes]


def storage_itemsize(dtype: str, storage: str) -> int:
    """Bytes per stored population (float32 storage means the compute dtype's size)."""
    return STORAGE_BYTES[storage] if storage != "float32" else np.dtype(dtype).itemsize


def device_name() -> str:
    cp = import_cupy()
    return cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode()


def peak_copy_bandwidth(nbytes: int = 512 * 2**20, repeats: int = 20) -> float:
    """Device-to-device copy bandwidth in GB/s (bytes read + bytes written)."""
    cp = import_cupy()
    src = cp.ones(nbytes // 4, dtype=cp.float32)
    dst = cp.empty_like(src)
    cp.copyto(dst, src)
    start, stop = cp.cuda.Event(), cp.cuda.Event()
    start.record()
    for _ in range(repeats):
        cp.copyto(dst, src)
    stop.record()
    stop.synchronize()
    seconds = cp.cuda.get_elapsed_time(start, stop) / 1e3
    return 2 * nbytes * repeats / seconds / 1e9


def l2_cache_bytes() -> int:
    cp = import_cupy()
    return int(cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["l2CacheSize"])


def _release_gpu_memory(backend: str) -> None:
    """Return cached blocks to the driver so the next, larger grid can allocate."""
    if backend != "numpy":
        import_cupy().get_default_memory_pool().free_all_blocks()


def _out_of_memory_error(backends) -> type[Exception]:
    if any(b != "numpy" for b in backends):
        return import_cupy().cuda.memory.OutOfMemoryError
    return MemoryError


def _synchronize(solver) -> None:
    if solver.xp is not np:
        solver.xp.cuda.get_current_stream().synchronize()


def _timed_run(solver, steps: int) -> float:
    _synchronize(solver)
    start = time.perf_counter()
    solver.run(steps, check_every=steps)
    _synchronize(solver)
    return time.perf_counter() - start


def grid_params(size: int, dim: int, dtype: str, storage: str = "float32") -> SimulationParams:
    """Fully periodic size^dim grid; float32 storage means "no storage argument"."""
    sizes = {"nx": size, "ny": size} | ({"nz": size} if dim == 3 else {})
    extra = {} if storage == "float32" else {"storage": storage}
    return SimulationParams(**sizes, tau=0.8, collision="trt", dtype=dtype, **extra)


def measure(
    backend: str, size: int, dim: int, dtype: str, l2_bytes: int, storage: str = "float32"
) -> Measurement:
    """Benchmark one backend on a fully periodic size^dim grid."""
    params = grid_params(size, dim, dtype, storage)
    solver = make_solver(params, backend=backend)
    rng = np.random.default_rng(0)
    velocity = (0.01 * rng.standard_normal(params.shape) for _ in range(dim))
    solver.initialize(1.0, *velocity)

    # Warm up (kernel compilation, caches), then size the timed run to ~TARGET_SECONDS.
    probe = 2 * solver.step_multiple
    _timed_run(solver, probe)
    per_step = _timed_run(solver, probe) / probe
    steps = solver.step_multiple * max(1, round(TARGET_SECONDS / per_step / solver.step_multiple))
    peak_gbs = peak_copy_bandwidth() if backend != "numpy" else 0.0
    seconds = _timed_run(solver, steps)

    del solver
    _release_gpu_memory(backend)

    q = params.lattice.q
    nodes = size**dim
    itemsize = getattr(params, "storage_bytes", None) or storage_itemsize(dtype, storage)
    per_update = bytes_per_update(q, itemsize)
    mlups = nodes * steps / seconds / 1e6
    bandwidth = mlups * 1e6 * per_update / 1e9
    fraction = bandwidth / peak_gbs if peak_gbs else float("nan")
    return Measurement(
        backend=backend,
        dtype=dtype,
        dim=dim,
        size=size,
        steps=steps,
        seconds=seconds,
        mlups=mlups,
        bandwidth_gbs=bandwidth,
        peak_gbs=peak_gbs,
        fraction_of_peak=fraction,
        fits_in_l2=q * nodes * itemsize <= l2_bytes,
        gpu_name=device_name() if backend != "numpy" else "cpu",
        storage=storage,
        bytes_per_update=per_update,
        pct_of_copy_peak=100 * fraction,
        l2_resident=q * nodes * itemsize <= l2_bytes,
    )


def write_csv(results: list[Measurement], path: Path) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(results[0])))
        writer.writeheader()
        writer.writerows(asdict(r) for r in results)


def parse_args(argv=None) -> argparse.Namespace:
    gpu_backends = [b for b in BACKENDS if b.startswith("cuda") or b == "cupy"]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backends", nargs="+", default=gpu_backends, choices=BACKENDS)
    parser.add_argument("--dim", type=int, default=2, choices=(2, 3))
    parser.add_argument("--sizes", type=int, nargs="+", default=None)
    parser.add_argument("--dtype", default="float32", choices=("float32", "float64"))
    parser.add_argument(
        "--storage", nargs="+", default=["float32"], choices=STORAGES,
        help="population storage; float32 passes no storage argument",
    )  # fmt: skip
    parser.add_argument(
        "--min-l2-multiple", type=float, default=0.0,
        help="skip grids whose lattice is smaller than this multiple of the L2 cache",
    )  # fmt: skip
    parser.add_argument(
        "--publish", action="store_true",
        help=f"also copy the CSV and a run record to {PUBLISH_ROOT}/<gpu-slug>/",
    )  # fmt: skip
    args = parser.parse_args(argv)
    if args.sizes is None:
        args.sizes = [256, 512, 1024, 2048, 4096] if args.dim == 2 else [64, 96, 128, 192, 256]
    return args


def print_kernel_resources(args) -> None:
    for backend in (b for b in args.backends if b.startswith("cuda")):
        tiny = make_solver(grid_params(8, args.dim, args.dtype), backend)
        for name, res in tiny.kernel_resources().items():
            print(
                f"  {name:>22}: {res['registers']:3d} registers/thread, "
                f"{res['local_bytes']} B local (spill), {res['shared_bytes']} B shared/block"
            )


def plan_runs(args, l2: int) -> tuple[list[tuple[str, str, int]], list[str]]:
    """(backend, storage, size) triples to measure, plus printed reasons for skipped ones.

    16-bit storage exists only in the ``cuda-*`` kernels: the NumPy/CuPy reference
    solver emulates it by rounding but keeps float32 buffers, so a row for it would
    report 16-bit traffic that never happened.
    """
    q = default_lattice(args.dim).q
    runs, notes = [], []
    for backend in args.backends:
        for storage in args.storage:
            if storage != "float32" and not backend.startswith("cuda"):
                notes.append(f"{backend} {storage}: skipped, 16-bit storage is cuda-* only")
                continue
            per_node = bytes_per_update(q, storage_itemsize(args.dtype, storage))
            sizes = sizes_beyond_l2(args.sizes, args.dim, per_node, l2, args.min_l2_multiple)
            runs.extend((backend, storage, size) for size in sizes)
    return runs, notes


def sweep(args, l2: int) -> list[Measurement]:
    """Measure every planned run; skip what does not fit or is unsupported."""
    runs, notes = plan_runs(args, l2)
    print("\n".join(notes))
    out_of_memory = _out_of_memory_error(args.backends)
    results, unsupported = [], set()
    header = ("backend", "store", "N", "MLUPS", "GB/s", "peak", "% peak")
    print(
        f"{header[0]:>11} {header[1]:>8} {header[2]:>6} " + " ".join(f"{h:>8}" for h in header[3:])
    )
    for backend, storage, size in runs:
        label = f"{backend:>11} {storage:>8} {size:6d}"
        if (backend, storage) in unsupported:
            continue
        try:
            r = measure(backend, size, args.dim, args.dtype, l2, storage)
        except out_of_memory:
            _release_gpu_memory(backend)
            print(f"{label}  skipped: out of device memory")
            continue
        except (ValueError, NotImplementedError) as error:
            if storage == "float32":
                raise
            print(f"{label}  skipped: {error}")
            unsupported.add((backend, storage))
            continue
        results.append(r)
        note = "lattice fits in L2" if r.l2_resident else ""
        print(
            f"{label} {r.mlups:9.1f} {r.bandwidth_gbs:8.1f} "
            f"{r.peak_gbs:7.1f} {r.pct_of_copy_peak:6.1f}%  {note}"
        )
    return results


def publish(results: list[Measurement], csv_path: Path, args) -> Path:
    """Copy the CSV beside a run record under results/benchmarks/<gpu-slug>/."""
    from lbm.records import RunRecord, environment_info, params_summary, write_record

    directory = PUBLISH_ROOT / gpu_slug(results[0].gpu_name)
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copy2(csv_path, directory / csv_path.name)
    record = RunRecord(
        case=f"bench_mlups_{args.dim}d",
        params=params_summary(grid_params(max(args.sizes), args.dim, args.dtype)),
        backend=",".join(args.backends),
        steps=sum(r.steps for r in results),
        wall_seconds=sum(r.seconds for r in results),
        mlups=max(r.mlups for r in results),
        results={
            "csv": csv_path.name,
            "storages": list(args.storage),
            "min_l2_multiple": args.min_l2_multiple,
            "rows": [asdict(r) for r in results],
        },
        environment=environment_info(),
    )
    return write_record(record, directory)


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.dim == 3:
        skipped = [b for b in args.backends if b.removeprefix("cuda-") in TWO_D_ONLY]
        if skipped:
            print(f"skipping 2D-only backends in 3D: {skipped}")
        args.backends = [b for b in args.backends if b not in skipped]

    unavailable = set(args.backends) - set(available_backends())
    if unavailable:
        raise SystemExit(f"backends not available on this machine: {sorted(unavailable)}")

    has_gpu = any(b != "numpy" for b in args.backends)
    l2 = l2_cache_bytes() if has_gpu else 0
    if has_gpu:
        print(f"{device_name()}: L2 cache {l2 / 2**20:.1f} MiB, {default_lattice(args.dim).name}")
    print_kernel_resources(args)

    results = sweep(args, l2)
    if not results:
        raise SystemExit("no measurements were taken (every grid skipped)")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    tag = "_".join([f"{args.dim}d", args.dtype, *args.storage, *args.backends])
    csv_path = OUTPUT / f"mlups_{tag}.csv"
    write_csv(results, csv_path)
    print(f"results written to {csv_path}")
    if args.publish:
        print(f"published to {publish(results, csv_path, args)}")


if __name__ == "__main__":
    main()
