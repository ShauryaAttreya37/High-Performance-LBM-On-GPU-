"""Schaefer-Turek cylinder benchmark (Bouzidi cylinder, Zou-He inlet/outlet).

The two ``..._schaefer_turek_intervals`` tests gate the README's claims at the
resolution the README quotes, on cuda-aa, float32, TRT. Each gated run writes
a run record to a pytest temporary directory, so test runs leave the tracked
tree alone. To publish the records to ``results/validation/`` instead (the
evidence behind ``results/validation/SUMMARY.md``), set
``LBM_PUBLISH_RECORDS=1``, or use the case CLI with ``--record-dir``.

Measured (2026-12-17, cuda-aa, float32, TRT, start from the inflow profile):

2D-1, u_max = 0.01875 (benchmark: C_D [5.57, 5.59], C_L [0.0104, 0.0110],
dp [0.1172, 0.1176]):

    N   C_D     C_L       dp
    20  5.5991  0.010746  0.11577
    30  5.5915  0.010519  0.11663
    40  5.5888  0.010581  0.11699   (float64: 5.5888, 0.010584, 0.11699)
    60  5.5873  0.010613  0.11731
    80  5.5868  0.010615  0.11745

dp rises monotonically with N and passes through the interval between N = 40
and N = 60. From N = 20 / 40 / 80 the observed order is ~1.4 and the
Richardson estimate of the N -> infinity value is ~0.1177, slightly above the
interval too (removing the u_max^2 part estimated at N = 40, ~1.4e-4, leaves
~0.1176, the interval's top). So "grid error, not a solver bug" rests on the
monotone convergence through the interval, the probe check (it agrees with
the density field to 1e-5) and the Mach check (raising u_max raises dp:
0.11741 at u_max = 0.0375), not on the limit landing inside the interval.
N = 40 dp (0.2 % below the interval's lower bound) is gated as a documented deviation.

2D-2, max over the last quarter of 150 convective times
(benchmark: C_D,max [3.22, 3.24], C_L,max [0.99, 1.01], St [0.295, 0.305]):

    N   u_max  C_D,max  C_L,max  St
    40  0.05   3.2863   1.0040   0.3014
    40  0.025  3.2508   0.9932   0.3015
    80  0.05   3.2756   1.0009   0.3017
    80  0.025  3.2379   0.9916   0.3019

C_D,max at u_max = 0.05 is ~1.1 % high at both N (weak compressibility, an
O(Ma^2) error as in 2D-1), hence the 2D-2 default u_max = 0.025. The earlier
"3.286" was N = 40 at u_max = 0.05; the README's 3.238 is N = 80 at 0.025.
Extrapolated to u_max -> 0 (a + b u_max^2, two points per N), N = 80 gives
C_D,max 3.225 but C_L,max 0.9886, just below 0.99: at u_max = 0.025 the lift
passes partly thanks to the remaining compressibility bias.
"""

import os
from pathlib import Path

import pytest

from lbm.cases.cylinder_benchmark import (
    INTERVALS,
    build,
    run_periodic,
    run_steady,
    write_run_record,
)
from lbm.records import read_record

pytestmark = [pytest.mark.gpu, pytest.mark.slow]

RESULTS = Path(__file__).resolve().parents[2] / "results" / "validation"
DP_N40 = 0.11699
"""Measured 2D-1 pressure drop at N = 40 (outside [0.1172, 0.1176], see above)."""
DP_N40_TOLERANCE = 1e-4
"""Absolute; float32 and float64 agree to 1e-5."""


def _record_directory(tmp_path_factory) -> Path:
    """``results/validation`` with LBM_PUBLISH_RECORDS=1, else a temporary directory."""
    if os.environ.get("LBM_PUBLISH_RECORDS") == "1":
        return RESULTS
    return tmp_path_factory.mktemp("records")


def _inside(value: float, interval: tuple[float, float]) -> bool:
    low, high = interval
    return low <= value <= high


@pytest.fixture(scope="module")
def steady_n40(tmp_path_factory):
    result = run_steady(40, backend="cuda-aa", dtype="float32")
    return result, write_run_record(result, _record_directory(tmp_path_factory))


@pytest.fixture(scope="module")
def periodic_n80(tmp_path_factory):
    result = run_periodic(80, backend="cuda-aa", dtype="float32")
    return result, write_run_record(result, _record_directory(tmp_path_factory))


def test_2d1_at_n40_inside_schaefer_turek_intervals(steady_n40):
    r, _ = steady_n40
    bounds = INTERVALS["2D-1"]
    assert _inside(r.cd, bounds["cd"]), r.cd
    assert _inside(r.cl, bounds["cl"]), r.cl


def test_2d1_at_n40_pressure_drop_documented_deviation(steady_n40):
    """dp at N = 40 is 0.2 % below the benchmark interval (grid error, see above)."""
    r, _ = steady_n40
    assert r.dp == pytest.approx(DP_N40, abs=DP_N40_TOLERANCE)


def test_2d2_at_n80_inside_schaefer_turek_intervals(periodic_n80):
    r, _ = periodic_n80
    bounds = INTERVALS["2D-2"]
    assert _inside(r.cd_max, bounds["cd"]), r.cd_max
    margin = r.cl_max - bounds["cl"][0]
    assert _inside(r.cl_max, bounds["cl"]), f"C_L,max {r.cl_max} (margin {margin:+.4f})"
    assert _inside(r.strouhal, bounds["st"]), r.strouhal


def test_gated_runs_write_run_records(steady_n40, periodic_n80):
    for result, path in (steady_n40, periodic_n80):
        record = read_record(path)
        assert record.backend == "cuda-aa" and record.steps == result.steps
        assert record.results["n"] == result.n
        assert record.environment["gpu_name"]
    history = periodic_n80[1].with_suffix(".npz")
    assert history.is_file()


def test_steady_2d1_drag_lift_and_pressure_drop():
    r = run_steady(20, backend="cuda-aa")
    assert r.cd == pytest.approx(5.58, rel=0.01)
    assert 0.0104 < r.cl < 0.0110
    assert r.dp == pytest.approx(0.1174, rel=0.02)


def test_periodic_2d2_shedding_frequency_and_lift():
    """Coarse check; u_max = 0.05 keeps tau = 0.52 at N = 20."""
    r = run_periodic(20, u_max=0.05)
    assert 0.295 < r.strouhal < 0.305
    assert r.cl_max == pytest.approx(1.0, rel=0.08)
    assert r.cd_max == pytest.approx(3.23, rel=0.03)


def test_build_rejects_bad_inputs():
    with pytest.raises(ValueError, match="test"):
        build("3D-1", 20)
    with pytest.raises(ValueError, match="multiple of 10"):
        build("2D-1", 25)
