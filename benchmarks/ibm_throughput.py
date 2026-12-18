"""IBM throughput before and after the fused immersed-boundary kernels, on the same GPU.

What is measured: million lattice updates per second (MLUPS) of a full time
step on a 2D periodic 1024^2 box holding one immersed-boundary cylinder of
diameter 100 (the set-up of ``tests/test_ibm_motion.py::test_ibm_throughput``),
float32, TRT, for ``cuda-aa`` and ``cuda-naive``. The same box without the
body gives the empty-domain MLUPS, the ceiling the IBM step is judged against.

Why "before" and "after" in one script: a laptop GPU changes clocks with its
power state, so two numbers measured on different days are not comparable. Here
both code versions run back to back on the same GPU:

* before = the code at ``--before-ref`` (default ``1fc9edc``, the last commit
  before the fused IBM; ``git archive <ref> src``, extracted read-only into a
  scratch directory), whose IBM ran as a chain of small CuPy kernels between
  the stream-collide launches. Pinned to a commit, not ``HEAD``: once the fused
  code is committed, ``HEAD`` would measure fused against fused;
* after = the working tree, with the fused ``ibm_moments`` / ``ibm_interpolate``
  / ``ibm_spread`` kernels.

Each version runs in its own subprocess with ``PYTHONPATH`` pointing at its
``src`` (the worker checks which ``lbm`` it imported), so the two never share a
module cache. Git state is never changed. Rounds alternate before / after, and
the best of all samples of each configuration is kept: other GPU work can only
slow a sample down, never speed it up.

Writes ``<out>/throughput.csv`` (contract columns ``config, before_mlups,
after_mlups`` plus the empty-domain MLUPS and IBM/empty ratios) and a run record.

Usage::

    uv run python benchmarks/ibm_throughput.py
    uv run python benchmarks/ibm_throughput.py --rounds 3 --steps 1000 --out results/ibm
    uv run python benchmarks/ibm_throughput.py --before-ref <commit>
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CONTRACT_COLUMNS = ("config", "before_mlups", "after_mlups")
EXTRA_COLUMNS = ("before_empty_mlups", "after_empty_mlups", "before_ratio", "after_ratio")
BACKENDS = ("cuda-aa", "cuda-naive")
VERSIONS = ("before", "after")
SIZE = 1024
DIAMETER = 100.0
TAU = 0.6
INLET_VELOCITY = 0.02
WARMUP_STEPS = 20
BEFORE_REF = "1fc9edc"
"""Last commit with the CuPy IBM pre-pass (before the fused IBM kernels)."""


def config_label(backend: str, size: int = SIZE, diameter: float = DIAMETER) -> str:
    """Row label of the figure: grid, body and kernel variant."""
    return f"2D cylinder {size}², D = {diameter:g}, {backend}"


def best(samples: list[float]) -> float:
    """Best (largest) MLUPS sample; interference can only lower a sample."""
    if not samples:
        raise ValueError("no samples")
    return max(samples)


def throughput_rows(samples: dict, backends=BACKENDS) -> list[dict]:
    """One CSV row per backend from ``samples[version][backend][body] -> [MLUPS, ...]``.

    ``body`` is ``"ibm"`` (with the cylinder) or ``"empty"``. The ratios are
    IBM / empty for the same version, the cost of the immersed body.
    """
    rows = []
    for backend in backends:
        row = {"config": config_label(backend)}
        for version in VERSIONS:
            ibm = best(samples[version][backend]["ibm"])
            empty = best(samples[version][backend]["empty"])
            row[f"{version}_mlups"] = ibm
            row[f"{version}_empty_mlups"] = empty
            row[f"{version}_ratio"] = ibm / empty
        rows.append(row)
    return rows


def _cell(value):
    """CSV text of a value: floats to 6 significant digits, anything else as is."""
    return f"{value:.6g}" if isinstance(value, float) else value


def write_throughput_csv(rows: list[dict], path: Path) -> Path:
    """Write the rows with the contract columns first, then the extra columns."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*CONTRACT_COLUMNS, *EXTRA_COLUMNS])
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _cell(v) for k, v in row.items()})
    return path


# ------------------------------------------------------------------ worker (runs in a subprocess)


def _timed_mlups(params, backend: str, steps: int) -> float:
    """MLUPS of ``steps`` steps after a warm-up (uses only APIs both versions have)."""
    import math

    import cupy

    from lbm import make_solver

    solver = make_solver(params, backend=backend)
    solver.initialize(ux=INLET_VELOCITY)
    solver.run(WARMUP_STEPS)
    cupy.cuda.get_current_stream().synchronize()
    start = time.perf_counter()
    solver.run(steps, check_every=steps)
    cupy.cuda.get_current_stream().synchronize()
    seconds = time.perf_counter() - start
    del solver
    cupy.get_default_memory_pool().free_all_blocks()
    return math.prod(params.shape) * steps / seconds / 1e6


def worker(backend: str, steps: int, repeats: int) -> dict:
    """Measure empty and IBM MLUPS with whichever ``lbm`` is on the path."""
    import lbm
    from lbm import SimulationParams
    from lbm.geometry import circle
    from lbm.ibm import ImmersedBoundary

    empty = SimulationParams(nx=SIZE, ny=SIZE, tau=TAU)
    body = ImmersedBoundary.from_ball(circle(SIZE / 3, SIZE / 2, DIAMETER / 2))
    with_body = SimulationParams(nx=SIZE, ny=SIZE, tau=TAU, immersed=body)
    samples = {"empty": [], "ibm": []}
    for _ in range(repeats):
        samples["empty"].append(_timed_mlups(empty, backend, steps))
        samples["ibm"].append(_timed_mlups(with_body, backend, steps))
    return {"lbm_file": lbm.__file__, "markers": len(body.markers), **samples}


# ------------------------------------------------------------------ orchestration


def extract_committed_src(scratch: Path, ref: str = BEFORE_REF) -> Path:
    """``git archive <ref> src | tar -x -C scratch`` (read-only; git state unchanged)."""
    scratch.mkdir(parents=True, exist_ok=True)
    archive = subprocess.run(
        ["git", "-C", str(REPO), "archive", ref, "src"], capture_output=True, check=True
    )
    subprocess.run(["tar", "-x", "-C", str(scratch)], input=archive.stdout, check=True)
    return scratch / "src"


def code_versions(before_ref: str) -> dict:
    """Which code "before" and "after" are, for the run record (ref and full sha)."""
    sha = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "--verify", f"{before_ref}^{{commit}}"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()  # fmt: skip
    return {
        "before_ref": before_ref,
        "before_sha": sha,
        "before_code": f"git archive {sha} src",
        "after_code": "working tree src",
    }


def run_worker(src: Path, backend: str, steps: int, repeats: int) -> dict:
    """Run :func:`worker` in a fresh interpreter importing ``lbm`` from ``src``."""
    env = {**os.environ, "PYTHONPATH": str(src)}
    command = [sys.executable, str(Path(__file__).resolve()), "--worker", backend]
    command += ["--steps", str(steps), "--repeats", str(repeats)]
    done = subprocess.run(command, env=env, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"worker failed ({src}, {backend}):\n{done.stderr}")
    result = json.loads(done.stdout.strip().splitlines()[-1])
    imported = Path(result["lbm_file"]).resolve()
    if not imported.is_relative_to(src.resolve()):
        raise RuntimeError(f"worker imported {imported}, expected a module under {src}")
    # Relative to the src root only: absolute paths can hold a user name.
    result["lbm_file"] = str(Path("src") / imported.relative_to(src.resolve()))
    return result


def process_summary(line: str) -> str:
    """``"pid, /path/to/prog --flags, 6 MiB"`` -> ``"prog, 6 MiB"``.

    Only the program name and memory are kept: full command lines can hold
    home-directory paths (a user name), which a publishable record must not.
    """
    _, rest = line.split(",", 1)
    command, memory = rest.rsplit(",", 1)
    words = command.split()
    program = Path(words[0]).name if words else "?"
    return f"{program}, {memory.strip()}"


def gpu_compute_processes() -> list[str]:
    """Compute processes on the GPU (nvidia-smi), recorded as evidence of an idle GPU."""
    try:
        done = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
             "--format=csv,noheader"],
            capture_output=True, text=True, check=True, timeout=10,
        )  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return ["nvidia-smi unavailable"]
    return [process_summary(line) for line in done.stdout.splitlines() if line.count(",") >= 2]


def measure_all(
    sources: dict, steps: int, repeats: int, rounds: int, before_ref: str = BEFORE_REF
) -> tuple[dict, dict]:
    """Alternate versions for every backend and round; returns (samples, imported files)."""
    samples = {v: {b: {"empty": [], "ibm": []} for b in BACKENDS} for v in VERSIONS}
    files, markers = {}, {}
    for round_index in range(rounds):
        for backend in BACKENDS:
            for version in VERSIONS:
                result = run_worker(sources[version], backend, steps, repeats)
                where = f"git archive {before_ref}" if version == "before" else "working tree"
                files[version] = f"{where}: {result['lbm_file']}"
                markers[version] = result["markers"]
                for body in ("empty", "ibm"):
                    samples[version][backend][body] += result[body]
                print(
                    f"round {round_index + 1} {backend:>10} {version:>6}: "
                    f"empty {max(result['empty']):7.1f}  IBM {max(result['ibm']):7.1f} MLUPS",
                    flush=True,
                )
    return samples, {"lbm_files": files, "markers": markers}


def write_run_record(rows, samples, info, args, seconds: float) -> Path:
    """Run record with every sample, the code versions and the GPU processes seen."""
    from lbm import SimulationParams
    from lbm.records import RunRecord, environment_info, params_summary, write_record

    params = params_summary(SimulationParams(nx=SIZE, ny=SIZE, tau=TAU))
    params |= {"diameter": DIAMETER, "inlet_velocity": INLET_VELOCITY, "ibm": "from_ball"}
    results = {
        "rows": rows,
        "samples": samples,
        **code_versions(args.before_ref),
        "steps_per_sample": args.steps,
        "repeats_per_worker": args.repeats,
        "rounds": args.rounds,
        "gpu_compute_processes_before": info["gpu_before"],
        "gpu_compute_processes_after": gpu_compute_processes(),
        **{k: info[k] for k in ("lbm_files", "markers")},
    }
    record = RunRecord(
        case="ibm_throughput", params=params, backend=",".join(BACKENDS), steps=args.steps,
        wall_seconds=seconds, mlups=rows[0]["after_mlups"], results=results,
        environment=environment_info(),
    )  # fmt: skip
    return write_record(record, args.out)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=REPO / "results" / "ibm")
    parser.add_argument("--steps", type=int, default=1000, help="timed steps per sample (even)")
    parser.add_argument("--repeats", type=int, default=3, help="samples per worker process")
    parser.add_argument("--rounds", type=int, default=2, help="alternations of before / after")
    parser.add_argument(
        "--before-ref", default=BEFORE_REF,
        help=f"commit whose src is 'before' (default {BEFORE_REF}: last before the fused IBM)",
    )  # fmt: skip
    parser.add_argument("--scratch", type=Path, default=None, help="where the before-ref src goes")
    parser.add_argument("--worker", choices=BACKENDS, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.steps <= 0 or args.steps % 2:
        parser.error("--steps must be a positive even number (cuda-aa advances in pairs)")
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.worker:
        print(json.dumps(worker(args.worker, args.steps, args.repeats)))
        return
    scratch = args.scratch or Path(tempfile.mkdtemp(prefix="lbm-head-"))
    sources = {"before": extract_committed_src(scratch, args.before_ref), "after": REPO / "src"}
    info = {"gpu_before": gpu_compute_processes()}
    print("GPU compute processes:", info["gpu_before"] or "none")
    start = time.perf_counter()
    samples, found = measure_all(sources, args.steps, args.repeats, args.rounds, args.before_ref)
    rows = throughput_rows(samples)
    csv_path = write_throughput_csv(rows, args.out / "throughput.csv")
    record = write_run_record(rows, samples, info | found, args, time.perf_counter() - start)
    for row in rows:
        print(
            f"{row['config']}: before {row['before_mlups']:.0f} ({row['before_ratio']:.2f} of "
            f"empty), after {row['after_mlups']:.0f} ({row['after_ratio']:.2f} of empty)"
        )
    print(f"wrote {csv_path} and {record}")


if __name__ == "__main__":
    main()
