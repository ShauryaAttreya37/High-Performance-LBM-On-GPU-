#!/usr/bin/env bash
# The work that runs ON the L4 VM, detached (started by run_l4.sh from the repo root).
#
# Order: environment log -> GPU tests -> 2D and 3D benchmarks for every storage
# -> sphere-wake runs (cheapest first). Every phase is attempted even if an
# earlier one failed, so a billed VM yields as much data as possible.
#
# Environment (set by run_l4.sh):
#   LBM_RUNS_FILE   run list: a name in scripts/gcp/ or a path from the repo root
#                   (default l4_sphere_runs.txt); one CLI line per run
#   LBM_SKIP_BENCH  1: skip the GPU tests and benchmarks (only uv sync + the runs)
#
# Time budget: the VM is deleted by Google at its --max-run-duration
# (LBM_VM_CAP_SECONDS, set by run_l4.sh). The job's own deadline is that cap minus
# the VM's uptime minus SAFETY_MARGIN (20 min, for the last copy-back); every phase
# runs under `timeout` with whatever time is left, and a phase with under a minute
# left is skipped. So the job always finishes, and results/ can be copied back,
# before the VM disappears.
#
# Progress protocol, read by run_l4.sh over short ssh calls: one line per finished
# phase appended to results/gcp/progress.txt, and results/gcp/DONE ("status=N")
# written last. run_l4.sh copies results/ back after every new line.
set -euo pipefail

SAFETY_MARGIN=$((20 * 60))
MIN_PHASE_SECONDS=60
KILL_AFTER=60

mkdir -p results/gcp
rm -f results/gcp/DONE
echo $$ > results/gcp/job.pid  # liveness check for run_l4.sh
exec > >(tee -a results/gcp/l4_job.log) 2>&1

cap="${LBM_VM_CAP_SECONDS:-$((6 * 3600))}"
uptime_s="$(cut -d. -f1 /proc/uptime)"
DEADLINE=$(($(date +%s) + cap - uptime_s - SAFETY_MARGIN))

FAILED=()
# phase NAME CMD...: run under the remaining time, record failure, mark progress.
phase() {
    local name="$1" left
    shift
    left=$((DEADLINE - $(date +%s)))
    echo
    echo "=== $name ($((left / 60)) min left): $* ==="
    if ((left < MIN_PHASE_SECONDS)); then
        echo "!!! skipped: out of time budget" >&2
        FAILED+=("$name (skipped, no time left)")
    elif ! timeout --kill-after="$KILL_AFTER" "$left" "$@"; then
        echo "!!! phase failed or timed out: $name" >&2
        FAILED+=("$name")
    fi
    echo "$name" >> results/gcp/progress.txt
}

finish() {
    local status=$?
    ((${#FAILED[@]})) && status=1
    echo "finished $(date -u +%Y-%m-%dT%H:%M:%SZ), status=$status"
    if ((${#FAILED[@]})); then
        printf 'FAILED phases:\n'
        printf '  %s\n' "${FAILED[@]}"
    fi
    sync
    echo "status=$status" > results/gcp/DONE
}
trap finish EXIT

echo "started $(date -u +%Y-%m-%dT%H:%M:%SZ); budget $(((DEADLINE - $(date +%s)) / 60)) min"
if ! command -v uv > /dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

nvidia-smi | tee results/gcp/nvidia-smi.txt
nvidia-smi -q -d CLOCK,MEMORY > results/gcp/nvidia-smi-clocks.txt || true
echo "environment" >> results/gcp/progress.txt

phase "uv sync" uv sync --extra gpu --group dev
if [[ "${LBM_SKIP_BENCH:-0}" == 1 ]]; then
    echo "GPU tests and benchmarks skipped (LBM_SKIP_BENCH=1)"
    echo "benchmarks skipped" >> results/gcp/progress.txt
else
    phase "gpu tests" uv run pytest -m "gpu and not slow" -x -q

    # L4 L2 is 48 MiB: --min-l2-multiple 4 keeps only grids that stream from DRAM.
    STORAGES=(float32 float16s float16c)
    phase "bench 2D" uv run python benchmarks/bench_mlups.py --dim 2 --sizes 2048 4096 8192 \
        --storage "${STORAGES[@]}" --min-l2-multiple 4 --publish
    phase "bench 3D" uv run python benchmarks/bench_mlups.py --dim 3 --sizes 128 192 256 320 \
        --storage "${STORAGES[@]}" --min-l2-multiple 4 --publish
fi

runs_file="${LBM_RUNS_FILE:-l4_sphere_runs.txt}"
[[ "$runs_file" == */* ]] || runs_file="scripts/gcp/$runs_file"
if [[ ! -f "$runs_file" ]]; then
    echo "!!! runs file not found: $runs_file" >&2
    FAILED+=("runs file $runs_file missing")
    exit 1
fi
echo "runs file: $runs_file"
while IFS= read -r line || [[ -n "$line" ]]; do
    [[ -z "${line//[[:space:]]/}" || "$line" == \#* ]] && continue
    phase "sphere: $line" bash -c "$line"
done < "$runs_file"
