"""The grid-convergence fit of benchmarks/convergence_study.py on synthetic data (CPU only)."""

import math

import numpy as np
import pytest

from benchmarks import convergence_study as cs

DIAMETERS = [16, 24, 32, 48, 64]


def synthetic(c_inf: float, a: float, p: float) -> list[float]:
    return list(c_inf + a * (1.0 / np.asarray(DIAMETERS, dtype=float)) ** p)


@pytest.mark.parametrize(("c_inf", "a", "p"), [(0.656, 3.0, 2.0), (0.137, -0.4, 1.3)])
def test_fit_recovers_known_limit_and_order(c_inf, a, p):
    fit = cs.fit_power_law(DIAMETERS, synthetic(c_inf, a, p))
    assert fit["c_inf"] == pytest.approx(c_inf, abs=1e-7)
    assert fit["p"] == pytest.approx(p, rel=1e-4)
    assert fit["a"] == pytest.approx(a, rel=1e-3)
    assert fit["interior"] and fit["rms"] < 1e-9


def test_family_and_estimate_on_exact_power_law():
    values = synthetic(0.68, 5.0, 2.0)
    fits = cs.fit_family(DIAMETERS, values)
    assert [f["name"] for f in fits][:2] == ["all grids", "three finest"]
    for f in fits:  # every subset of an exact power law finds the same limit
        assert f["c_inf"] == pytest.approx(0.68, abs=1e-6)
        if "predicted" in f:
            assert f["prediction_error"] == pytest.approx(0.0, abs=1e-6)
    est = cs.estimate(DIAMETERS, values, fits)
    assert est["method"].startswith("power law")
    assert est["band"][0] == pytest.approx(0.68, abs=1e-6)
    assert est["band"][1] == pytest.approx(0.68, abs=1e-6)


def test_no_order_falls_back_to_the_two_finest_grids():
    values = [0.1313, 0.1288, 0.1335, 0.1328]  # no monotone convergence
    fits = cs.fit_family(DIAMETERS[1:], values)
    assert not fits[0]["interior"]
    est = cs.estimate(DIAMETERS[1:], values, fits)
    assert est["method"].startswith("plateau")
    assert est["value"] == pytest.approx(0.13315)
    assert est["band"] == pytest.approx([0.1328, 0.1335])


def test_fit_needs_three_grids():
    with pytest.raises(ValueError, match=">= 3 grids"):
        cs.fit_power_law([24, 48], [0.7, 0.68])


def test_literature_reference_range_brackets_johnson_patel():
    lo, hi = cs.literature_range("cd")
    assert lo <= cs.JOHNSON_PATEL["cd"] <= hi
    assert all(math.isfinite(e["cd"]) for e in cs.LITERATURE)
