"""Dominant frequency and Strouhal number of a sampled force history."""

import numpy as np
import pytest

from lbm.spectra import dominant_frequency, strouhal


def noisy_sine(frequency, periods, dt=1.0, noise=0.05, seed=3):
    rng = np.random.default_rng(seed)
    t = np.arange(int(periods / frequency / dt)) * dt
    signal = 0.7 + np.sin(2 * np.pi * frequency * t + 0.4)
    return signal + noise * rng.standard_normal(t.size)


def test_recovers_sine_frequency():
    f = 0.0137
    measured = dominant_frequency(noisy_sine(f, periods=40), dt=1.0)
    assert measured == pytest.approx(f, rel=5e-3)


def test_sample_spacing_scales_the_frequency():
    signal = noisy_sine(0.0137, periods=40)
    assert dominant_frequency(signal, dt=10.0) == pytest.approx(
        dominant_frequency(signal, dt=1.0) / 10.0, rel=1e-12
    )


def test_constant_signal_raises():
    with pytest.raises(ValueError, match="no oscillation"):
        dominant_frequency(np.full(500, 0.656), dt=1.0)


def test_too_short_signal_raises():
    with pytest.raises(ValueError, match="at least"):
        dominant_frequency(np.array([1.0, 2.0, 1.0]), dt=1.0)


def test_strouhal_scaling():
    f, diameter, velocity = 0.0137, 24.0, 0.05
    signal = noisy_sine(f, periods=40)
    expected = dominant_frequency(signal, 1.0) * diameter / velocity
    assert strouhal(signal, 1.0, diameter, velocity) == pytest.approx(expected, rel=1e-12)
    assert strouhal(signal, 1.0, diameter, velocity) == pytest.approx(
        f * diameter / velocity, rel=5e-3
    )


def test_a_linear_drift_does_not_hide_the_oscillation():
    """A transient lift that still drifts (6x the oscillation over the record) gave
    St = 0.0597 instead of the shedding frequency before the trend was removed."""
    f = 0.0137
    signal = noisy_sine(f, periods=20, noise=0.0)
    drifting = signal + np.linspace(0.0, 12.0, signal.size)
    assert dominant_frequency(drifting, dt=1.0) == pytest.approx(f, rel=5e-3)


def test_a_pure_ramp_has_no_oscillation():
    with pytest.raises(ValueError, match="no oscillation"):
        dominant_frequency(np.linspace(0.0, 1.0, 500), dt=1.0)


def test_band_ignores_a_stronger_peak_outside_it():
    """16-bit storage at tau ~0.508 excites the box's transverse acoustic mode, which
    outweighs the shedding in the raw lift spectrum (St 1.43 instead of 0.131)."""
    t = np.arange(8000.0)
    shedding, acoustic = 0.0137, 0.15
    signal = 0.01 * np.sin(2 * np.pi * shedding * t) + 0.05 * np.sin(2 * np.pi * acoustic * t)
    assert dominant_frequency(signal, 1.0) == pytest.approx(acoustic, rel=1e-3)
    assert dominant_frequency(signal, 1.0, band=(0.001, 0.05)) == pytest.approx(shedding, rel=5e-3)


def test_band_must_hold_frequencies():
    with pytest.raises(ValueError, match="band"):
        dominant_frequency(noisy_sine(0.0137, 40), 1.0, band=(0.2, 0.1))


def test_a_band_edge_is_not_a_peak():
    """A slow oscillation just below the band (a settling, steady lift in the case):
    its flank makes the band's first bin the largest one. That is no spectral line.
    The D = 16 steady runs reported "St = 0.051" (the 0.05 band edge) this way."""
    t = np.arange(6000.0)
    slow = np.sin(2 * np.pi * 0.002 * t) + 1e-4 * np.sin(2 * np.pi * 0.2 * t)
    with pytest.raises(ValueError, match="no spectral peak inside the band"):
        dominant_frequency(slow, 1.0, band=(0.0021, 0.05))
