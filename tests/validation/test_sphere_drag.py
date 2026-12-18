"""Sphere in uniform flow (3D): Bouzidi vs IBM vs staircase against drag correlations.

Measured: see ``lbm.cases.sphere_drag``. Re = 20, N = 10: Bouzidi 2.769,
staircase 2.829, IBM 3.112 (Clift-Grace-Weber 2.735, Schiller-Naumann 2.61).
Re = 100, N = 16: Bouzidi 1.128 (Clift-Grace-Weber 1.087).

The two Bouzidi tests gate the README's sphere numbers at the README's
resolution. Each writes a run record (plus the C_D history, ``.npz``) to a
pytest temporary directory, so test runs leave the tracked tree alone. Set
``LBM_PUBLISH_RECORDS=1`` to write them to ``results/validation/`` instead, or
use ``python -m lbm.cases.sphere_drag --record-dir results/validation``.
"""

import os
from pathlib import Path

import pytest

from lbm.cases.sphere_drag import (
    clift_grace_weber,
    run_sphere_drag,
    schiller_naumann,
    write_run_record,
)
from lbm.records import read_record

pytestmark = [pytest.mark.gpu, pytest.mark.slow]

RESULTS = Path(__file__).resolve().parents[2] / "results" / "validation"


def _write_and_check_record(result, tmp_path: Path) -> Path:
    """Write the run record (to ``results/validation`` with LBM_PUBLISH_RECORDS=1)."""
    directory = RESULTS if os.environ.get("LBM_PUBLISH_RECORDS") == "1" else tmp_path
    path = write_run_record(result, directory)
    assert read_record(path).results["cd"] == result.cd
    assert path.with_suffix(".npz").is_file()
    return path


def test_correlations_agree_at_re_100():
    assert schiller_naumann(100) == pytest.approx(clift_grace_weber(100), rel=0.01)


def test_bouzidi_sphere_drag_at_re_20(tmp_path):
    r = run_sphere_drag(10, 20.0, "bouzidi")
    _write_and_check_record(r, tmp_path)
    assert r.cd == pytest.approx(r.reference_cgw, rel=0.03)


def test_bouzidi_sphere_drag_at_re_100(tmp_path):
    """N = 16, the README resolution; the 10 D periodic box adds a little drag."""
    r = run_sphere_drag(16, 100.0, "bouzidi")
    _write_and_check_record(r, tmp_path)
    assert r.cd == pytest.approx(r.reference_cgw, rel=0.04)


def test_ibm_sphere_is_too_draggy_at_coarse_resolution():
    ibm = run_sphere_drag(10, 20.0, "ibm")
    assert 0.10 < ibm.cd / ibm.reference_cgw - 1 < 0.25
