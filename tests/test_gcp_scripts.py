"""The GCP L4 launcher and job, exercised against a fake ``gcloud`` that only logs.

Nothing here touches the cloud: a stub ``gcloud`` first on PATH records its
arguments, so the tests can check what *would* have been sent. The property
that matters most is cost safety: a VM that was (or may have been) created
is always deleted, including when a later step fails.
"""

import os
import shutil
import signal
import stat
import subprocess
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUN_L4 = ROOT / "scripts" / "gcp" / "run_l4.sh"
L4_JOB = ROOT / "scripts" / "gcp" / "l4_job.sh"
SPHERE_RUNS = ROOT / "scripts" / "gcp" / "l4_sphere_runs.txt"
WAKE3D_RUNS = ROOT / "scripts" / "gcp" / "l4_wake3d_runs.txt"

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")

FAKE_GCLOUD = """#!/usr/bin/env bash
echo "$*" >> "$FAKE_GCLOUD_LOG"
if [[ "${FAKE_SSH_FAIL:-0}" == 1 && " $* " == *" ssh "* ]]; then
    echo "fake gcloud: ssh refused" >&2
    exit 255
fi
if [[ "$*" == *progress.txt* ]]; then
    [[ "${FAKE_POLL_FAIL:-0}" == 1 ]] && exit 255
    if [[ "${FAKE_JOB_GONE:-0}" == 1 ]]; then
        printf 'environment\\n'
    else
        printf 'environment\\n__DONE__\\nstatus=%s\\n' "${FAKE_JOB_STATUS:-0}"
    fi
fi
if [[ "$*" == *lbm-src.tar.gz* && -n "${FAKE_SAVE_TARBALL:-}" ]]; then
    for arg in "$@"; do
        [[ "$arg" == *.tar.gz && -f "$arg" ]] && cp "$arg" "$FAKE_SAVE_TARBALL"
    done
fi
if [[ " $* " == *" instances delete "* ]]; then
    sleep "${FAKE_DELETE_SLEEP:-0}"
    echo "delete-done" >> "$FAKE_GCLOUD_LOG"
fi
exit 0
"""


@pytest.fixture
def fake_env(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    gcloud = bin_dir / "gcloud"
    gcloud.write_text(FAKE_GCLOUD)
    gcloud.chmod(gcloud.stat().st_mode | stat.S_IXUSR)
    log = tmp_path / "gcloud.log"
    env = os.environ | {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "FAKE_GCLOUD_LOG": str(log),
        "LBM_SSH_RETRIES": "1",
        "LBM_SSH_SLEEP": "0",
        "LBM_POLL_SECONDS": "0",
        "LBM_POLL_FAILURES": "2",
    }
    # Safety: the --yes tests must never reach a real gcloud.
    assert shutil.which("gcloud", path=env["PATH"]) == str(gcloud)
    return env, log


def run_l4(env, *args, stdin=""):
    return subprocess.run(
        ["bash", str(RUN_L4), *args],
        input=stdin, capture_output=True, text=True, env=env, timeout=120, check=False,
    )  # fmt: skip


def read_log(log):
    return log.read_text() if log.exists() else ""


def test_dry_run_prints_l4_spot_command(fake_env):
    env, log = fake_env
    result = run_l4(env, "--dry-run")
    assert result.returncode == 0, result.stderr
    for needle in ("nvidia-l4", "SPOT", "max-run-duration", "instances delete", "g2-standard-8"):
        assert needle in result.stdout
    assert read_log(log) == ""


def test_dry_run_on_demand_uses_standard_provisioning(fake_env):
    env, _ = fake_env
    result = run_l4(env, "--dry-run", "--on-demand")
    assert result.returncode == 0, result.stderr
    assert "STANDARD" in result.stdout
    assert "SPOT" not in result.stdout.replace("on-demand", "")


def test_refuses_without_confirmation(fake_env):
    env, log = fake_env
    result = run_l4(env, stdin="no\n")
    assert result.returncode != 0
    assert "instances create" not in read_log(log)


def test_trap_deletes_vm_on_failure(fake_env):
    env, log = fake_env
    result = run_l4(env | {"FAKE_SSH_FAIL": "1"}, "--yes")
    assert result.returncode != 0
    text = read_log(log)
    assert "instances create" in text
    assert "instances delete" in text


def test_successful_run_copies_results_back_and_deletes_vm(fake_env):
    env, log = fake_env
    result = run_l4(env, "--yes")
    assert result.returncode == 0, result.stderr
    lines = read_log(log).splitlines()
    assert any("instances create" in line for line in lines)
    assert any("scp" in line and ":lbm/results" in line for line in lines)
    assert any("setsid nohup" in line for line in lines)  # job is detached
    assert all("ServerAliveInterval=30" in line for line in lines if " ssh " in f" {line} ")
    assert "instances delete" in [x for x in lines if x != "delete-done"][-1]


def test_failed_job_status_exits_nonzero_but_still_deletes_vm(fake_env):
    env, log = fake_env
    result = run_l4(env | {"FAKE_JOB_STATUS": "1"}, "--yes")
    assert result.returncode != 0
    assert "instances delete" in read_log(log)


def test_unreachable_vm_during_polling_still_copies_back_and_deletes(fake_env):
    env, log = fake_env
    result = run_l4(env | {"FAKE_POLL_FAIL": "1"}, "--yes")
    assert result.returncode != 0
    lines = read_log(log).splitlines()
    assert any("scp" in line and ":lbm/results" in line for line in lines)
    assert any("instances delete" in line for line in lines)


def test_second_sigint_during_cleanup_does_not_abort_delete(fake_env):
    env, log = fake_env
    proc = subprocess.Popen(
        ["bash", str(RUN_L4), "--yes"],
        env=env | {"FAKE_SSH_FAIL": "1", "FAKE_DELETE_SLEEP": "1"},
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
    )  # fmt: skip
    deadline = time.monotonic() + 60
    while "instances delete" not in read_log(log):
        assert time.monotonic() < deadline, "cleanup never started"
        time.sleep(0.02)
    for _ in range(2):
        os.killpg(proc.pid, signal.SIGINT)
        time.sleep(0.1)
    proc.wait(timeout=30)
    assert "delete-done" in read_log(log)


def test_cleanup_ignores_signals_while_deleting():
    text = RUN_L4.read_text()
    cleanup = text[text.index("cleanup() {") : text.index("trap cleanup EXIT")]
    assert "trap '' INT TERM HUP" in cleanup


def test_dry_run_prints_runtime_and_both_prices(fake_env):
    env, _ = fake_env
    out = run_l4(env, "--dry-run").stdout
    assert "Estimated runtime" in out
    assert "spot" in out and "on-demand" in out
    assert "max-run-duration=6h" in out


def _run_job(tmp_path, cap_seconds, extra_env=None):
    """Run l4_job.sh in a scratch dir with stub uv/nvidia-smi; return (dir, uv calls)."""
    work = tmp_path / "work"
    (work / "scripts" / "gcp").mkdir(parents=True)
    for runs in (SPHERE_RUNS, WAKE3D_RUNS):
        shutil.copy(runs, work / "scripts" / "gcp" / runs.name)
    bin_dir = tmp_path / "jobbin"
    bin_dir.mkdir()
    for name, body in {
        "uv": 'echo "$*" >> "$UV_LOG"',
        "nvidia-smi": 'echo "stub nvidia-smi"',
    }.items():
        stub = bin_dir / name
        stub.write_text(f"#!/usr/bin/env bash\n{body}\n")
        stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
    uv_log = tmp_path / "uv.log"
    env = (
        os.environ
        | {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "UV_LOG": str(uv_log),
            "LBM_VM_CAP_SECONDS": str(cap_seconds),
        }
        | (extra_env or {})
    )
    subprocess.run(
        ["bash", str(L4_JOB)], cwd=work, env=env, capture_output=True, timeout=60, check=False
    )
    calls = uv_log.read_text().splitlines() if uv_log.exists() else []
    return work, calls


def test_job_runs_every_phase_and_writes_done_marker(tmp_path):
    work, calls = _run_job(tmp_path, cap_seconds=10**7)
    assert (work / "results/gcp/DONE").read_text().strip() == "status=0"
    progress = (work / "results/gcp/progress.txt").read_text()
    assert "bench 3D" in progress and progress.count("sphere:") == 2
    sphere = [c for c in calls if "sphere_wake" in c]
    assert len(sphere) == 2
    assert "float16s" in sphere[0] and "float16s" not in sphere[1]  # cheaper run first
    assert all("--convective-times 120" in c for c in sphere)


def test_job_skips_phases_when_out_of_time_budget(tmp_path):
    work, calls = _run_job(tmp_path, cap_seconds=60)  # below the 20 min safety margin
    assert calls == []
    assert (work / "results/gcp/DONE").read_text().strip() == "status=1"
    assert "skipped" in (work / "results/gcp/l4_job.log").read_text()


def test_sphere_runs_are_cheapest_first_with_explicit_duration():
    lines = [x for x in SPHERE_RUNS.read_text().splitlines() if x.strip() and x[0] != "#"]
    assert "float16s" in lines[0]
    assert all("--convective-times 120" in line for line in lines)


def test_job_scripts_parse_and_sphere_runs_are_cli_lines():
    for script in (RUN_L4, L4_JOB):
        subprocess.run(["bash", "-n", str(script)], check=True)
    lines = [
        line for line in SPHERE_RUNS.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]  # fmt: skip
    assert len(lines) >= 2
    assert all("lbm.cases.sphere_wake" in line for line in lines)
    assert any("float16s" in line for line in lines)


def test_hangup_with_dead_stderr_still_deletes_vm(fake_env):
    env, log = fake_env
    with open("/dev/full", "w") as dead:
        result = subprocess.run(
            ["bash", str(RUN_L4), "--yes"], env=env | {"FAKE_SSH_FAIL": "1"},
            stdout=subprocess.DEVNULL, stderr=dead, timeout=120, check=False,
        )  # fmt: skip
    assert result.returncode != 0
    assert "instances delete" in read_log(log)


def test_dead_job_without_done_marker_stops_polling_copies_back_and_deletes(fake_env):
    env, log = fake_env
    result = run_l4(env | {"FAKE_JOB_GONE": "1"}, "--yes")
    assert result.returncode != 0
    lines = read_log(log).splitlines()
    polls = [x for x in lines if "progress.txt" in x]
    assert len(polls) == 2  # LBM_DEAD_POLLS default: stops, does not bill until the cap
    assert any("scp" in x and ":lbm/results" in x for x in lines)
    assert any("instances delete" in x for x in lines)


def test_stale_results_gcp_is_not_shipped(fake_env, tmp_path):
    env, _ = fake_env
    repo = tmp_path / "repo"
    (repo / "results" / "gcp").mkdir(parents=True)
    (repo / "results" / "gcp" / "progress.txt").write_text("stale\n")
    (repo / "results" / "gcp" / "DONE").write_text("status=0\n")
    (repo / "keep.txt").write_text("x\n")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    saved = tmp_path / "shipped.tar.gz"
    result = run_l4(env | {"LBM_REPO_ROOT": str(repo), "FAKE_SAVE_TARBALL": str(saved)}, "--yes")
    assert result.returncode == 0, result.stderr
    names = subprocess.run(
        ["tar", "tzf", str(saved)], capture_output=True, text=True, check=True
    ).stdout.split()
    assert "keep.txt" in names
    assert not any(n.startswith("results/gcp") for n in names)


def test_dead_pipe_reader_does_not_kill_cleanup_before_delete(fake_env):
    env, log = fake_env
    # stderr goes to a pipe whose reader has already exited: writes get SIGPIPE.
    reader = subprocess.Popen(["true"], stdin=subprocess.PIPE)
    reader.wait()
    result = subprocess.run(
        ["bash", str(RUN_L4), "--yes"], env=env | {"FAKE_SSH_FAIL": "1"},
        stdout=subprocess.DEVNULL, stderr=reader.stdin, timeout=120, check=False,
    )  # fmt: skip
    assert result.returncode != 0
    assert "instances delete" in read_log(log)


def _run_lines(path):
    return [x for x in path.read_text().splitlines() if x.strip() and not x.startswith("#")]


def test_job_takes_another_runs_file_and_can_skip_the_benchmarks(tmp_path):
    work, calls = _run_job(
        tmp_path, 10**7, {"LBM_RUNS_FILE": WAKE3D_RUNS.name, "LBM_SKIP_BENCH": "1"}
    )
    assert (work / "results/gcp/DONE").read_text().strip() == "status=0"
    assert not any("pytest" in c or "bench_mlups" in c for c in calls)
    assert any(c.startswith("sync") for c in calls)  # the environment is still set up
    sphere = [c for c in calls if "sphere_wake" in c]
    assert len(sphere) == 2 and "--volume-every 0.05" in sphere[0]
    log = (work / "results/gcp/l4_job.log").read_text()
    assert "skipped (LBM_SKIP_BENCH=1)" in log


def test_job_with_a_missing_runs_file_fails_cleanly(tmp_path):
    work, _ = _run_job(tmp_path, 10**7, {"LBM_RUNS_FILE": "nope.txt", "LBM_SKIP_BENCH": "1"})
    assert (work / "results/gcp/DONE").read_text().strip() == "status=1"


def test_dry_run_plan_follows_runs_file_and_skip_bench(fake_env):
    env, log = fake_env
    result = run_l4(env, "--dry-run", "--runs-file", WAKE3D_RUNS.name, "--skip-bench")
    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert "benchmarks 2D+3D" not in out and "h  GPU tests" not in out
    assert "--volume-every 0.05" in out  # the planned run is listed
    assert "LBM_RUNS_FILE=scripts/gcp/l4_wake3d_runs.txt" in out and "LBM_SKIP_BENCH=1" in out
    assert read_log(log) == ""


def test_default_plan_still_has_benchmarks_and_both_sphere_runs(fake_env):
    env, _ = fake_env
    out = run_l4(env, "--dry-run").stdout
    assert "benchmarks 2D+3D" in out and out.count("lbm.cases.sphere_wake") >= 2
    assert "LBM_SKIP_BENCH=0" in out


def test_runs_file_and_skip_bench_reach_the_vm_and_the_vm_is_deleted(fake_env):
    env, log = fake_env
    result = run_l4(env, "--yes", "--runs-file", WAKE3D_RUNS.name, "--skip-bench")
    assert result.returncode == 0, result.stderr
    lines = read_log(log).splitlines()
    start = [x for x in lines if "setsid nohup" in x]
    assert start and "LBM_RUNS_FILE=scripts/gcp/l4_wake3d_runs.txt" in start[0]
    assert "LBM_SKIP_BENCH=1" in start[0]
    assert "instances delete" in [x for x in lines if x != "delete-done"][-1]


def test_unknown_runs_file_is_refused_before_anything_is_created(fake_env):
    env, log = fake_env
    result = run_l4(env, "--yes", "--runs-file", "missing.txt")
    assert result.returncode == 2
    assert "instances create" not in read_log(log)


def test_wake3d_run_file_has_the_d48_volume_run_then_d64():
    line, d64 = _run_lines(WAKE3D_RUNS)
    for flag in ("--diameter 64", "--storage float16s", "--inlet-ramp on",
                 "--convective-times 120", "--out results/sphere_wake/re300-d64"):  # fmt: skip
        assert flag in d64
    assert "--volume" not in d64
    for flag in (
        "--reynolds 300", "--diameter 48", "--u 0.05", "--collision trt", "--storage float16s",
        "--inlet-ramp on", "--convective-times 120", "--sample-every 16", "--volume-every 0.05",
        "--volume-start 105", "--volume-crop -1 12 2", "--volume-fields q,omega_x",
        "--slice-nodes-per-d 48", "--out results/sphere_wake/re300-3d-d48",
    ):  # fmt: skip
        assert flag in line


def test_machine_type_can_be_raised_for_host_memory(fake_env):
    env, log = fake_env
    out = run_l4(env, "--dry-run", "--machine-type", "g2-standard-16").stdout
    assert "--machine-type g2-standard-16" in out and "g2-standard-16 + 1x nvidia-l4" in out
    assert "prices are for g2-standard-8" in out
    result = run_l4(env, "--yes", "--machine-type", "n1-standard-8")
    assert result.returncode == 2  # only g2 types carry an L4
    assert "instances create" not in read_log(log)


def test_every_poll_copies_back_the_light_files(fake_env):
    """A spot preemption must not lose a long run's history: records and force
    histories (not slices or volumes) come back on every poll."""
    env, log = fake_env
    result = run_l4(env, "--yes")
    assert result.returncode == 0, result.stderr
    lines = read_log(log).splitlines()
    polls = [x for x in lines if "progress.txt" in x]
    assert polls and all("lbm-light.tar.gz" in x for x in polls)
    assert "-slices.npz" in polls[0] and "-vol" in polls[0]  # excluded by name
    assert any("scp" in x and ":lbm-light.tar.gz" in x for x in lines)
    assert "instances delete" in [x for x in lines if x != "delete-done"][-1]


def test_on_demand_plan_for_the_wake3d_runs(fake_env):
    env, _ = fake_env
    out = run_l4(
        env, "--dry-run", "--on-demand", "--max-hours", "8", "--runs-file", WAKE3D_RUNS.name,
        "--skip-bench",
    ).stdout  # fmt: skip
    assert "STANDARD" in out and "This run (on-demand)" in out
    assert "max-run-duration=8h" in out and "benchmarks 2D+3D" not in out
    assert out.count("run: uv run python -m lbm.cases.sphere_wake") == 2


def test_start_command_carries_the_git_revision(fake_env):
    """The VM gets a tarball without .git; run records there take the commit from env."""
    env, log = fake_env
    sha = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    result = run_l4(env, "--yes")
    assert result.returncode == 0, result.stderr
    (start,) = [x for x in read_log(log).splitlines() if "setsid nohup" in x]
    assert f"LBM_GIT_SHA={sha}" in start
    assert "LBM_GIT_DIRTY=1" in start or "LBM_GIT_DIRTY=0" in start
