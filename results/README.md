# Results

Evidence behind the claims in the main README. Every data file here is paired
with a run record: a JSON file written by `lbm.records.write_record` that stores
the case, parameters, measurements and the environment (library versions, GPU,
git commit, UTC time). A number without its record is not evidence.

## Layout

- `benchmarks/<gpu-slug>/` - MLUPS tables and run records per machine
  (`rtx3050-6gb-laptop/`, `l4/`); `benchmarks/summary.csv` merges them.
- `precision/` - 16-bit population storage: accuracy against float32/float64.
- `collision/` - BGK, TRT and regularized collision compared.
- `ibm/` - fused immersed-boundary throughput and the oscillating cylinder.
- `validation/` - gated validation runs (cylinder and sphere benchmarks);
  `validation/SUMMARY.md` tabulates them.
- `sphere_wake/` - 3D sphere-wake runs (drag, lift, Strouhal number):
  `dev-d16/` development runs, `re300-study/` the Re 300 resolution study (and
  `box-effects/`, `width/` for the domain-size checks), `re300-3d/` the run with
  3D snapshots, the D = 48 run at the top level.
- `*/figures/` - figures drawn from the files above (PNG, PDF, MP4, GIF).

## What is tracked and what is regenerable

Tracked in git (about 27 MB): run records (`*.json`), CSV tables, summaries
(`SUMMARY.md`, `summary.json`), the small force-history `.npz` next to each
record (they back the drag, ripple and Strouhal numbers), the
`*-volume.json` headers (grid geometry and time of each 3D snapshot), and the
figures.

Not tracked (`.gitignore`), because they are large and can be rebuilt from the
records:

- `sphere_wake/**/*-slices.npz` - mid-plane and cross-plane field slices at
  the end of a run (3-95 MB each);
- `sphere_wake/**/*-volNN.npz` - 3D snapshots (Q, streamwise vorticity, |u|;
  7 MB each);
- `**/interrupted/` - partial records of runs stopped before the end;
- `gcp/` - runtime state of a cloud VM session (PID file, logs).

A sphere-wake run writes both field files itself. To rebuild them, re-run the
case with the settings in the record's `results.config` (each key is the CLI
flag of the same name; `u_inlet` is `--u`, `inlet_ramp` `None`/`True`/`False`
is `--inlet-ramp auto`/`on`/`off`). The new files get a new UTC stamp in their
name; the flow is the same up to round-off. For example the Re 300, D = 24
float32 run of the resolution study (`re300-study/sphere_wake-20261217T074440Z.json`):

    uv run python -m lbm.cases.sphere_wake --reynolds 300 --diameter 24 --u 0.05 --out results/sphere_wake/re300-study

and the run with 3D snapshots (`re300-3d/sphere_wake-20261217T101040Z.json`;
it predates `--volume-crop`, so its snapshots cover the whole grid, which a
crop larger than the box reproduces):

    uv run python -m lbm.cases.sphere_wake --reynolds 300 --diameter 24 --u 0.05 --storage float16s \
        --volume-snapshots 24 --volume-stride 2 --volume-crop -5 13 5 --out results/sphere_wake/re300-3d

The figures of the wake fields (`sphere_wake/**/figures/*_wake*`,
`*_shedding*`, `wake3d_*`) are drawn from these files, so re-drawing them on a
fresh clone needs the field files regenerated first; every other figure reads
only tracked files.

## Code version

The records in this release were produced on 2026-12-17 from the working tree
on top of commit `1fc9edc`, before that work was committed, so they say
`git_sha: 1fc9edc...` with `git_dirty: true`. The commit that adds this file is
the code that produced them. The three L4 records say `git_sha: "unknown"`: the
cloud VM receives the code as a tarball without `.git`. Records written from
now on take the commit from the `LBM_GIT_SHA` / `LBM_GIT_DIRTY` environment
variables when git is not available (`lbm.records`).

## Regenerating

Each command writes its CSV and run records straight into `results/`
(benchmarks need the GPU extra, `uv sync --extra gpu`):

    uv run python benchmarks/bench_mlups.py --dim 2 --storage float32 float16s float16c --publish
    uv run python benchmarks/bench_mlups.py --dim 3 --backends cuda-naive cuda-aa --storage float32 float16s float16c --publish
    uv run python benchmarks/collect_benchmarks.py
    uv run python benchmarks/precision_study.py
    uv run python benchmarks/collision_study.py
    uv run python benchmarks/ibm_throughput.py --rounds 3
    LBM_PUBLISH_RECORDS=1 uv run pytest tests/validation/test_cylinder_benchmark.py tests/validation/test_sphere_drag.py

Without `--publish`, `bench_mlups.py` writes only to `outputs/` (git-ignored).
The figures are drawn with `uv run --group figures python figures/make_figures.py results`
and never re-run a simulation. The CPU test suite, including the fast
validation cases, runs with `uv run pytest -m "not gpu and not slow"`, and the
long validation runs with `uv run pytest -m slow`.
