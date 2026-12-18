"""Run records: a result is only evidence if it says where it came from.

Every benchmark, validation or comparison run writes a small JSON file next to
its outputs. It holds the case name, the parameters, what was measured, and the
environment (library versions, GPU, git commit, UTC time). Months later a number
in a table can then be traced to the exact code and machine that produced it.

Privacy: no hostname or username is recorded, so records are safe to publish.

Without git (a machine that got the code as a tarball, such as the cloud VM),
the commit comes from the ``LBM_GIT_SHA`` environment variable (40 hex digits)
and the dirty flag from ``LBM_GIT_DIRTY`` (``1``/``true`` or ``0``/``false``),
which the launcher sets from the repository it packed. A repository, when there
is one, always wins.

Non-finite floats (NaN, inf) are written as ``null``: bare ``NaN`` is not JSON.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import platform
import re
import subprocess
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from lbm.params import SimulationParams

_GIT_TIMEOUT_SECONDS = 5
_SHA_PATTERN = re.compile(r"[0-9a-f]{40}")
_TRUE_WORDS = frozenset({"1", "true", "yes"})
_FALSE_WORDS = frozenset({"0", "false", "no"})


@dataclass(frozen=True)
class RunRecord:
    """One run: what was asked, what happened, and on which machine.

    Attributes:
        case: Short identifier, also the file-name prefix.
        params: ``params_summary`` of the simulation (or any JSON-able dict).
        backend: Backend name, e.g. ``"cuda-aa"``.
        steps: Time steps taken.
        wall_seconds: Measured wall-clock time of the stepping loop.
        mlups: Million lattice updates per second, if it was measured.
        results: Case-specific measured quantities.
        environment: ``environment_info()`` captured at run time.
    """

    case: str
    params: dict
    backend: str
    steps: int
    wall_seconds: float
    mlups: float | None
    results: dict
    environment: dict


def _git(*args: str) -> str | None:
    """Output of a git command, or None when git or the repository is missing."""
    try:
        done = subprocess.run(
            ["git", *args],
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_SECONDS,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip()


def _gpu_info() -> dict:
    """GPU name, driver and CUDA runtime versions; all None without a usable GPU."""
    info = {"cupy": None, "gpu_name": None, "gpu_driver": None, "cuda_runtime": None}
    from lbm.backends import gpu_available, import_cupy

    if not gpu_available():
        return info
    cupy = import_cupy()
    props = cupy.cuda.runtime.getDeviceProperties(cupy.cuda.Device().id)
    name = props["name"]
    info["cupy"] = cupy.__version__
    info["gpu_name"] = name.decode() if isinstance(name, bytes) else str(name)
    info["gpu_driver"] = str(cupy.cuda.runtime.driverGetVersion())
    info["cuda_runtime"] = str(cupy.cuda.runtime.runtimeGetVersion())
    return info


def _valid_sha(text: str | None) -> str | None:
    """``text`` if it is a full 40-digit commit hash, else None."""
    return text if text is not None and _SHA_PATTERN.fullmatch(text) else None


def _dirty_from_environment() -> bool | None:
    """``LBM_GIT_DIRTY`` as a bool; None when unset or unreadable."""
    word = os.environ.get("LBM_GIT_DIRTY", "").strip().lower()
    if word in _TRUE_WORDS:
        return True
    if word in _FALSE_WORDS:
        return False
    return None


def _git_provenance() -> tuple[str, bool | None]:
    """(commit sha, dirty flag) from the repository, else from ``LBM_GIT_SHA/_DIRTY``."""
    sha = _valid_sha(_git("rev-parse", "HEAD"))
    if sha is not None:
        status = _git("status", "--porcelain")
        return sha, None if status is None else bool(status)
    sha = _valid_sha(os.environ.get("LBM_GIT_SHA", "").strip().lower())
    if sha is None:
        return "unknown", None
    return sha, _dirty_from_environment()


def environment_info() -> dict:
    """Versions, GPU, git commit and UTC time of the current process."""
    sha, dirty = _git_provenance()
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        **_gpu_info(),
        "git_sha": sha,
        "git_dirty": dirty,
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def params_summary(params: SimulationParams) -> dict:
    """The parameters that identify a run, without the large mask arrays.

    ``tau_profile_x`` is kept in full (nx floats, None without a profile): an
    inlet viscosity ramp changes the flow, so a run with one must be told apart
    from a run without, and the values are needed to reproduce it.
    """
    profile = params.tau_profile_x
    return {
        "shape": tuple(params.shape),
        "d": params.d,
        "lattice": params.lattice.name,
        "tau": params.tau,
        "viscosity": params.viscosity,
        "collision": params.collision,
        "magic": params.magic,
        "dtype": params.dtype,
        "storage": getattr(params, "storage", None),
        "force": tuple(params.force),
        "tau_profile_x": None if profile is None else profile.tolist(),
    }


def _jsonable(value):
    """Plain JSON types, recursively: numpy to Python, non-finite floats to None."""
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _filename_stamp(record: RunRecord) -> str:
    """Compact UTC stamp from the record's own timestamp (one source of truth)."""
    text = record.environment.get("timestamp_utc")
    try:
        parsed = datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ")
    except (TypeError, ValueError):
        parsed = datetime.now(UTC)
    return parsed.strftime("%Y%m%dT%H%M%SZ")


def write_record(record: RunRecord, directory: Path) -> Path:
    """Write ``<case>-<YYYYmmddTHHMMSSZ>.json`` into ``directory`` and return its path.

    Existing files are never overwritten: on a name collision (same case in the
    same second) a ``-1``, ``-2``, ... suffix is added, because a record is evidence.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"{record.case}-{_filename_stamp(record)}"
    text = json.dumps(_jsonable(asdict(record)), sort_keys=True, indent=2, allow_nan=False)
    text += "\n"
    for attempt in itertools.count():
        path = directory / (f"{stem}.json" if attempt == 0 else f"{stem}-{attempt}.json")
        try:
            with path.open("x") as handle:
                handle.write(text)
        except FileExistsError:
            continue
        return path


def read_record(path: Path) -> RunRecord:
    """Load a record written by ``write_record``."""
    return RunRecord(**json.loads(Path(path).read_text()))
