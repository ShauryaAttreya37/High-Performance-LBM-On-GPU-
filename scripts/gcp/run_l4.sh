#!/usr/bin/env bash
# Run the portable benchmark + sphere-wake job on a one-off GCP VM with an NVIDIA L4.
#
# Why a script: the L4 (24 GB, 48 MiB L2, ~300 GB/s) is the second data point
# for the bandwidth/roofline study and the only GPU here with room for a
# D=48 sphere wake. The VM costs money while it exists, so the one rule that
# matters is that it is ALWAYS deleted: a trap on EXIT/INT/TERM deletes it
# whatever happens, and --max-run-duration plus
# --instance-termination-action=DELETE make Google delete it even if this
# shell is killed outright (laptop lid closed, network lost).
#
# Usage:
#   scripts/gcp/run_l4.sh [--zone Z] [--project P] [--on-demand] [--max-hours H]
#                         [--runs-file F] [--skip-bench] [--machine-type T]
#                         [--dry-run] [--yes]
#
#   --dry-run     print the cost estimate and every command, run none of them
#   --yes         skip the "Type yes to launch:" prompt
#   --on-demand   standard provisioning instead of SPOT (spot can be preempted)
#   --runs-file   run list for the job: a name in scripts/gcp/ or a path from the
#                 repo root (default l4_sphere_runs.txt). A "#@hours H" line before a
#                 run gives its estimated hours for the cost estimate.
#   --skip-bench  skip the GPU tests and the benchmarks on the VM
#   --machine-type g2-standard-N (default g2-standard-8, 32 GB RAM; one L4 in all of
#                 8/12/16). Setting up a run needs ~110 B of host RAM per lattice node
#                 (D=64: ~28 GB), so D=64 wants g2-standard-16 (64 GB).
#
# Flow: tar the working tree (git ls-files -co --exclude-standard) -> create VM
# -> copy + unpack -> start scripts/gcp/l4_job.sh DETACHED on the VM -> poll it
# with short ssh calls, copying results/ back whenever a phase finishes -> copy
# once more -> delete VM. Detached, so a dropped ssh connection or a closed laptop
# lid cannot kill the job, and nothing is lost if the VM is later reclaimed; the
# job itself stops its phases 20 minutes before the VM's own time limit.
set -euo pipefail

ZONE="us-central1-a"
PROJECT=""
ON_DEMAND=0
MAX_HOURS=6
DRY_RUN=0
ASSUME_YES=0
RUNS_FILE="l4_sphere_runs.txt"
SKIP_BENCH=0

MACHINE_TYPE="g2-standard-8"
ACCELERATOR="type=nvidia-l4,count=1"
# Deep Learning VM image with the NVIDIA 580 driver preinstalled (CUDA 12.9 toolkit;
# the pip wheels bring their own CUDA 13 runtime, which driver 580 supports).
IMAGE_FAMILY="common-cu129-ubuntu-2404-nvidia-580"
IMAGE_PROJECT="deeplearning-platform-release"
DISK_SIZE="100GB"

# APPROXIMATE list prices, USD/hour, g2-standard-8 + 1 L4 in us-central1 (other zones
# differ by up to ~25 %). From Google's public Compute Engine GPU pricing page as
# remembered when this script was written, NOT queried live: check
# https://cloud.google.com/compute/gpus-pricing before relying on them.
PRICE_ON_DEMAND="0.85"
PRICE_SPOT="0.30"

# Fixed phases, hours, for the runtime/cost estimate (ESTIMATES). The runs' own
# estimates come from "#@hours H" lines in the runs file (DEFAULT_RUN_HOURS if absent).
SETUP_PHASE="setup:0.1"
BENCH_PHASES=("GPU tests:0.15" "benchmarks 2D+3D x 3 storages:0.5")
DEFAULT_RUN_HOURS=1.0

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; }

while (($#)); do
    case "$1" in
        --zone) ZONE="$2"; shift 2 ;;
        --project) PROJECT="$2"; shift 2 ;;
        --on-demand) ON_DEMAND=1; shift ;;
        --max-hours) MAX_HOURS="$2"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        --yes) ASSUME_YES=1; shift ;;
        --runs-file) RUNS_FILE="$2"; shift 2 ;;
        --skip-bench) SKIP_BENCH=1; shift ;;
        --machine-type) MACHINE_TYPE="$2"; shift 2 ;;
        -h | --help) usage; exit 0 ;;
        *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if ! [[ "$MACHINE_TYPE" =~ ^g2-standard-(8|12|16)$ ]]; then
    echo "--machine-type must be g2-standard-8, -12 or -16 (one L4); got '$MACHINE_TYPE'" >&2
    exit 2
fi
if ! [[ "$MAX_HOURS" =~ ^[1-9][0-9]*$ ]]; then
    echo "--max-hours must be a positive whole number, got '$MAX_HOURS'" >&2
    exit 2
fi

REPO_ROOT="${LBM_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
# The runs file as the job sees it (relative to the repo root); checked here, before
# anything is created, against this script's own scripts/gcp/ (or the repo root).
[[ "$RUNS_FILE" == */* ]] || RUNS_FILE="scripts/gcp/$RUNS_FILE"
RUNS_PATH="$REPO_ROOT/$RUNS_FILE"
[[ -f "$RUNS_PATH" ]] || RUNS_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/$RUNS_FILE"
if [[ ! -f "$RUNS_PATH" ]]; then
    echo "--runs-file: $RUNS_FILE not found" >&2
    exit 2
fi

# Phases for the estimate: setup, benchmarks unless skipped, then one per run line.
PHASES=("$SETUP_PHASE")
((SKIP_BENCH)) || PHASES+=("${BENCH_PHASES[@]}")
run_hours="$DEFAULT_RUN_HOURS"
while IFS= read -r line || [[ -n "$line" ]]; do
    if [[ "$line" =~ ^#@hours[[:space:]]+([0-9.]+) ]]; then
        run_hours="${BASH_REMATCH[1]}"
    elif [[ -n "${line//[[:space:]]/}" && "$line" != \#* ]]; then
        PHASES+=("run: ${line//:/;}:$run_hours")
        run_hours="$DEFAULT_RUN_HOURS"
    fi
done < "$RUNS_PATH"
VM_NAME="lbm-l4-$(date +%Y%m%d-%H%M%S)-$$"
TARBALL="$(mktemp "${TMPDIR:-/tmp}/lbm-src-XXXXXX.tar.gz")"
PROJECT_ARGS=()
[[ -n "$PROJECT" ]] && PROJECT_ARGS=(--project "$PROJECT")

if ((ON_DEMAND)); then
    PROVISIONING="STANDARD"
    PRICE="$PRICE_ON_DEMAND"
    PRICE_KIND="on-demand"
else
    PROVISIONING="SPOT"
    PRICE="$PRICE_SPOT"
    PRICE_KIND="spot"
fi

# Each command is an array so quoting survives; the same arrays are printed and run.
CREATE_CMD=(gcloud compute instances create "$VM_NAME" "${PROJECT_ARGS[@]}"
    --zone "$ZONE" --machine-type "$MACHINE_TYPE" --accelerator "$ACCELERATOR"
    --image-family "$IMAGE_FAMILY" --image-project "$IMAGE_PROJECT"
    --boot-disk-size "$DISK_SIZE" --maintenance-policy TERMINATE
    --provisioning-model "$PROVISIONING" --instance-termination-action=DELETE
    "--max-run-duration=${MAX_HOURS}h" --metadata install-nvidia-driver=True --quiet)
SSH_PREFIX=(gcloud compute ssh "$VM_NAME" "${PROJECT_ARGS[@]}" --zone "$ZONE" --quiet
    "--ssh-flag=-o ServerAliveInterval=30")
UPLOAD_CMD=(gcloud compute scp "${PROJECT_ARGS[@]}" --zone "$ZONE" --quiet
    "$TARBALL" "$VM_NAME:lbm-src.tar.gz")
UNPACK="rm -rf lbm && mkdir lbm && tar xzf lbm-src.tar.gz -C lbm"
# setsid + nohup + closed stdio: the job survives the ssh session that started it.
# The VM gets a tarball without .git: hand the commit to the run records (lbm.records
# honours LBM_GIT_SHA / LBM_GIT_DIRTY).
GIT_SHA="$(git -C "$REPO_ROOT" rev-parse HEAD 2> /dev/null || echo unknown)"
GIT_DIRTY=0
[[ -n "$(git -C "$REPO_ROOT" status --porcelain 2> /dev/null)" ]] && GIT_DIRTY=1
START_JOB="cd lbm && { LBM_GIT_SHA=$GIT_SHA LBM_GIT_DIRTY=$GIT_DIRTY \
LBM_VM_CAP_SECONDS=$((MAX_HOURS * 3600)) \
LBM_RUNS_FILE=$RUNS_FILE LBM_SKIP_BENCH=$SKIP_BENCH setsid nohup bash \
scripts/gcp/l4_job.sh > /dev/null 2>&1 < /dev/null & } && echo job-started"
# Light files: run records, logs and force histories, but not slices or 3D volumes.
# Packed on every poll and copied back, so a preempted spot VM keeps most of a long run;
# the full results/ (slices, volumes) still comes back after each finished phase.
LIGHT_PACK="(cd lbm && find results -type f \\( -name '*.json' -o -name '*.txt' -o -name '*.log' \
-o -name '*.csv' -o \\( -name '*.npz' ! -name '*-slices.npz' ! -name '*-vol[0-9]*.npz' \\) \\) \
-print0 | tar --null -T - -czf ../lbm-light.tar.gz) 2>/dev/null"
# Prints the progress marks, __DONE__ and the exit status once the job finished, and
# __RUNNING__ while the job's process (pid in results/gcp/job.pid) is alive.
POLL_JOB="$LIGHT_PACK; cat lbm/results/gcp/progress.txt 2>/dev/null; \
if [ -f lbm/results/gcp/DONE ]; then echo __DONE__; cat lbm/results/gcp/DONE; fi; \
if kill -0 \"\$(cat lbm/results/gcp/job.pid 2>/dev/null)\" 2>/dev/null; then echo __RUNNING__; fi; true"
# results/gcp/ holds run logs from earlier launches; they must not ship (they would
# look like this run's progress when copied back).
TAR_CMD="(cd $(printf '%q' "$REPO_ROOT") && git ls-files -co --exclude-standard -z | \
grep -zv '^results/gcp/' | tar --null --ignore-failed-read -T - -czf $TARBALL)"
DOWNLOAD_CMD=(gcloud compute scp "${PROJECT_ARGS[@]}" --zone "$ZONE" --quiet --recurse
    "$VM_NAME:lbm/results" .)
LIGHT_TAR="$(mktemp "${TMPDIR:-/tmp}/lbm-light-XXXXXX.tar.gz")"
LIGHT_DOWNLOAD_CMD=(gcloud compute scp "${PROJECT_ARGS[@]}" --zone "$ZONE" --quiet
    "$VM_NAME:lbm-light.tar.gz" "$LIGHT_TAR")
DELETE_CMD=(gcloud compute instances delete "$VM_NAME" "${PROJECT_ARGS[@]}"
    --zone "$ZONE" --quiet)
DESCRIBE_CMD=(gcloud compute instances describe "$VM_NAME" "${PROJECT_ARGS[@]}"
    --zone "$ZONE" --format "value(status)")

estimate_hours() {
    local total=0 phase
    for phase in "${PHASES[@]}"; do
        total="$(awk -v t="$total" -v h="${phase##*:}" 'BEGIN { print t + h }')"
    done
    echo "$total"
}

cost() { awk -v p="$1" -v h="$2" 'BEGIN { printf "%.2f", p * h }'; }

print_plan() {
    local hours phase cmd
    hours="$(estimate_hours)"
    echo "GCP L4 job: $MACHINE_TYPE + 1x nvidia-l4, $PROVISIONING, zone $ZONE"
    echo "Image:      $IMAGE_PROJECT / $IMAGE_FAMILY"
    echo "Runs file:  $RUNS_FILE$( ((SKIP_BENCH)) && echo "   (GPU tests and benchmarks skipped)")"
    echo "Planned phases (hours, ESTIMATES):"
    for phase in "${PHASES[@]}"; do
        printf '  %5s h  %s\n' "${phase##*:}" "${phase%:*}"
    done
    echo "Estimated runtime ~${hours} h. Cost (APPROXIMATE list prices, not queried live;"
    echo "Google's public GPU price list, us-central1, plus a few cents/h of disk):"
    echo "  spot      ~\$$PRICE_SPOT/h x ${hours} h = ~\$$(cost "$PRICE_SPOT" "$hours")"
    echo "  on-demand ~\$$PRICE_ON_DEMAND/h x ${hours} h = ~\$$(cost "$PRICE_ON_DEMAND" "$hours")"
    [[ "$MACHINE_TYPE" == g2-standard-8 ]] ||
        echo "NOTE: prices are for g2-standard-8; $MACHINE_TYPE costs more per hour."
    echo "This run ($PRICE_KIND). Hard cap ${MAX_HOURS}h (--max-run-duration): at most"
    echo "~\$$(cost "$PRICE" "$MAX_HOURS"). The job stops its phases 20 min before the cap."
    if awk -v h="$hours" -v m="$MAX_HOURS" 'BEGIN { exit !(h + 1 / 3 > m) }'; then
        echo "WARNING: the estimate plus the 20 min margin exceeds the cap; raise --max-hours."
    fi
    echo
    echo "Commands (the VM is deleted by a trap on EXIT/INT/TERM, and by Google at the cap):"
    for cmd in "$TAR_CMD" \
        "$(printf '%q ' "${CREATE_CMD[@]}")" \
        "$(printf '%q ' "${UPLOAD_CMD[@]}")" \
        "$(printf '%q ' "${SSH_PREFIX[@]}" --command "$UNPACK && $START_JOB")" \
        "$(printf '%q ' "${SSH_PREFIX[@]}" --command "$POLL_JOB") (repeated)" \
        "$(printf '%q ' "${LIGHT_DOWNLOAD_CMD[@]}") (every poll: records + histories)" \
        "$(printf '%q ' "${DOWNLOAD_CMD[@]}")" \
        "$(printf '%q ' "${DELETE_CMD[@]}")"; do
        echo "  $cmd"
    done
    echo
}

print_plan
if ((DRY_RUN)); then
    rm -f "$TARBALL" "$LIGHT_TAR"
    echo "Dry run: nothing was executed."
    exit 0
fi

if ((!ASSUME_YES)); then
    printf 'Type yes to launch: '
    answer=""
    read -r answer || true
    if [[ "$answer" != "yes" ]]; then
        rm -f "$TARBALL" "$LIGHT_TAR"
        echo "Not confirmed, nothing launched." >&2
        exit 1
    fi
fi

VM_MAY_EXIST=0
# Messages that cannot fail: after a terminal hangup stderr is gone (EIO), and a failed
# echo must never stop the cleanup.
say() { echo "$@" >&2 || true; }

cleanup() {
    local status=$? log
    # errexit is still on inside an EXIT trap: a failing echo to a dead terminal would
    # exit before the delete.
    set +e
    # Ignore (not reset) the signals: a second Ctrl-C must not kill the delete, and an
    # ignored disposition is inherited by the gcloud child.
    trap '' INT TERM HUP PIPE
    trap - EXIT
    rm -f "$TARBALL" "$LIGHT_TAR"
    if ((VM_MAY_EXIST)); then
        say "Deleting VM $VM_NAME, please wait (do not interrupt) ..."
        # gcloud writes to a file, not to the possibly dead terminal.
        log="$(mktemp "${TMPDIR:-/tmp}/lbm-delete-XXXXXX" 2> /dev/null)" || log=/dev/null
        if ! "${DELETE_CMD[@]}" > "$log" 2>&1; then
            if ! "${DESCRIBE_CMD[@]}" > /dev/null 2>&1; then
                say "VM $VM_NAME is already gone."
            else
                say "!!! VM deletion FAILED. Delete it by hand to stop charges:"
                say "!!!   $(printf '%q ' "${DELETE_CMD[@]}")"
                say "$(cat "$log" 2> /dev/null)"
                status=1
            fi
        fi
        [[ "$log" != /dev/null ]] && rm -f "$log"
    fi
    exit "$status"
}
trap cleanup EXIT
# A dead pipe reader (`run_l4.sh 2>&1 | tee log` after a hangup) must not kill bash with
# SIGPIPE inside cleanup before the delete; the failed write is handled by say().
trap '' PIPE
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

wait_for_ssh() {
    local tries="${LBM_SSH_RETRIES:-30}" sleep_s="${LBM_SSH_SLEEP:-10}" n
    for ((n = 1; n <= tries; n++)); do
        if "${SSH_PREFIX[@]}" --command "nvidia-smi -L"; then
            return 0
        fi
        echo "ssh not ready (attempt $n/$tries)" >&2
        sleep "$sleep_s"
    done
    echo "VM never became reachable over ssh" >&2
    return 1
}

# Copy results/ back; a failed copy during polling is only a warning.
download() {
    "${DOWNLOAD_CMD[@]}" || echo "Copying results back failed (will retry)." >&2
}

# Copy the light files (records, histories) back; failure is only a warning.
download_light() {
    if "${LIGHT_DOWNLOAD_CMD[@]}" > /dev/null 2>&1 && [[ -s "$LIGHT_TAR" ]]; then
        tar xzf "$LIGHT_TAR" 2> /dev/null || echo "Unpacking the light copy failed." >&2
    fi
}

# Poll the detached job with short ssh calls. Returns 0 when the job wrote its DONE
# marker (status in $JOB_STATUS), 1 if the VM stayed unreachable, the job died, or the cap passed.
poll_job() {
    local interval="${LBM_POLL_SECONDS:-300}" max_fail="${LBM_POLL_FAILURES:-10}"
    local max_dead="${LBM_DEAD_POLLS:-2}" fails=0 dead=0 seen="" out
    local deadline=$((SECONDS + MAX_HOURS * 3600))
    while ((SECONDS < deadline)); do
        if out="$("${SSH_PREFIX[@]}" --command "$POLL_JOB")"; then
            fails=0
            download_light
            if [[ "$out" != "$seen" ]]; then
                seen="$out"
                echo "job progress: $(tr '\n' ' ' <<< "$out")"
                download
            fi
            if grep -q '^__DONE__' <<< "$out"; then
                JOB_STATUS="$(sed -n 's/^status=//p' <<< "$out" | tail -n 1)"
                return 0
            fi
            # Liveness: no done marker and no live process (the pid file can lag the
            # start by a moment, hence several polls) means the job died; stop billing.
            if grep -q '^__RUNNING__' <<< "$out"; then
                dead=0
            elif ((++dead >= max_dead)); then
                echo "Job process is gone and left no done marker; stopping." >&2
                return 1
            fi
        elif ((++fails >= max_fail)); then
            echo "VM unreachable for $fails polls, giving up." >&2
            return 1
        fi
        sleep "$interval"
    done
    echo "Time cap reached before the job finished." >&2
    return 1
}

cd "$REPO_ROOT"
# --ignore-failed-read: files deleted in the working tree but still tracked are listed by git.
{ git ls-files -co --exclude-standard -z | grep -zv '^results/gcp/' || true; } \
    | tar --null --ignore-failed-read -T - -czf "$TARBALL"

# Set before the create call: a create that times out may still have made the VM.
VM_MAY_EXIST=1
"${CREATE_CMD[@]}"
wait_for_ssh
"${UPLOAD_CMD[@]}"
"${SSH_PREFIX[@]}" --command "$UNPACK && $START_JOB"

JOB_STATUS=1
poll_job || JOB_STATUS=1
# Last copy before the trap deletes the VM, whatever happened.
"${DOWNLOAD_CMD[@]}" || { echo "Final copy of results failed." >&2; JOB_STATUS=1; }
[[ "$JOB_STATUS" == 0 ]] && exit 0
exit 1
