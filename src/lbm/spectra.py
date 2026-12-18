"""Dominant frequency of a sampled signal, and the Strouhal number built from it.

A wake sheds vortices at a frequency f; the Strouhal number St = f D / U
makes it independent of the body size and the flow speed. Behind a sphere at
Re = 300 the lift and drag oscillate at that frequency (Johnson & Patel 1999:
St = 0.137), so it can be read off a force history.

The estimate here is the peak of a windowed, zero-padded periodogram:

1. Remove the mean and a linear drift (least-squares line). The mean is the
   zero-frequency bin; for a lift with a mean of 0.07 and an oscillation of
   0.01 it would swamp the peak. A drift (a wake still settling) is worse:
   its spectrum falls off only like 1/f, and a drift of more than ~3x the
   oscillation amplitude over the record was read as the peak (a dev run at
   Re 300 reported St = 0.06 that way).
2. Multiply by a Hann window. A record of a non-integer number of periods
   is, to the FFT, a periodic signal with a jump at the ends; the jump
   spreads ("leaks") energy over all frequencies. The window tapers both ends
   to zero and confines the leakage to the neighbouring bins.
3. Zero-pad to ``PADDING`` times the length. This does not add information
   (the resolution is still 1 / record length), but it samples the same
   spectrum on a finer grid, so the peak bin lies close to the true peak.
4. Fit a parabola through the logarithm of the peak bin and its two
   neighbours. The main lobe of a Hann-windowed sine is close to a Gaussian,
   and the log of a Gaussian is an exact parabola, so the vertex lands within
   a small fraction of a bin of the true frequency.

With 40 periods and 5 % noise the frequency comes out within 4e-5 (relative),
and a clean record of only 5 periods within 1.3e-4. The
accuracy is set by the record length: a frequency that drifts during the
record (an unfinished transient) gives a broad peak whose centre is the
average frequency.
"""

from __future__ import annotations

import numpy as np

PADDING = 8
"""Zero-padded FFT length, in multiples of the signal length."""

MIN_RELATIVE_AMPLITUDE = 1e-9
"""Below this peak-to-peak / max|signal| the signal is treated as constant."""

MIN_SAMPLES = 8


def _check_oscillates(signal: np.ndarray) -> np.ndarray:
    """The signal minus its least-squares line; raise if nothing is left to analyse."""
    if signal.ndim != 1 or signal.size < MIN_SAMPLES:
        raise ValueError(f"need a 1D signal of at least {MIN_SAMPLES} samples; got {signal.shape}")
    if not np.all(np.isfinite(signal)):
        raise ValueError("the signal contains non-finite values")
    samples = np.arange(signal.size, dtype=np.float64)
    fluctuation = signal - np.polyval(np.polyfit(samples, signal, 1), samples)
    scale = float(np.abs(signal).max())
    if float(np.ptp(fluctuation)) <= MIN_RELATIVE_AMPLITUDE * scale or scale == 0.0:
        raise ValueError("the signal has no oscillation (it is constant to round-off)")
    return fluctuation


def _parabolic_vertex(left: float, centre: float, right: float) -> float:
    """Offset (in bins, within [-1/2, 1/2]) of the vertex of a parabola through three points."""
    curvature = left - 2.0 * centre + right
    if curvature >= 0.0:
        return 0.0
    return float(np.clip(0.5 * (left - right) / curvature, -0.5, 0.5))


def _search_bins(band, n_bins: int, padded: int, dt: float) -> slice:
    """FFT bins whose frequency lies in ``band`` (all bins but DC when None)."""
    if band is None:
        return slice(1, n_bins)
    low, high = band
    if not 0 <= low < high:
        raise ValueError(f"band must be (low, high) with 0 <= low < high; got {band}")
    first = max(1, int(np.ceil(low * padded * dt)))
    last = min(n_bins, int(np.floor(high * padded * dt)) + 1)
    if first >= last:
        raise ValueError(f"band {band} holds no frequency bin of this record")
    return slice(first, last)


def dominant_frequency(signal: np.ndarray, dt: float, band=None) -> float:
    """Frequency (cycles per unit of ``dt``) of the strongest oscillation in ``signal``.

    Args:
        signal: Uniformly sampled values, shape (n,).
        dt: Sample spacing (time steps, or convective times t U / D).
        band: Optional (low, high) frequency range to search, same units as
            the result. Use it when another oscillation can be stronger than
            the one sought (a box's acoustic mode against a wake's shedding).
            The maximum must then lie inside the band by more than a Hann
            main-lobe half-width (2 raw bins): closer to an edge it is the flank
            of something outside (in the sphere runs, a lift still settling).

    Raises:
        ValueError: Signal too short, non-finite, or without oscillation above
            ``MIN_RELATIVE_AMPLITUDE`` of its magnitude; or an empty band.
    """
    if not dt > 0:
        raise ValueError(f"dt must be positive; got {dt}")
    fluctuation = _check_oscillates(np.asarray(signal, dtype=np.float64))
    n = fluctuation.size
    padded = PADDING * n
    power = np.abs(np.fft.rfft(fluctuation * np.hanning(n), n=padded)) ** 2
    search = _search_bins(band, power.size, padded, dt)
    peak = search.start + int(np.argmax(power[search]))
    lobe = 2 * PADDING  # half-width of a Hann line's main lobe, in padded bins
    if band is not None and not search.start + lobe <= peak < search.stop - lobe:
        raise ValueError(f"no spectral peak inside the band {band}: the maximum is on its edge")
    if 0 < peak < power.size - 1:
        logs = np.log(power[peak - 1 : peak + 2] + np.finfo(float).tiny)
        offset = _parabolic_vertex(*logs)
    else:
        offset = 0.0
    return (peak + offset) / (padded * dt)


def strouhal(signal: np.ndarray, dt: float, diameter: float, velocity: float, band=None) -> float:
    """St = f D / U for the dominant frequency f of ``signal`` (consistent units).

    ``band``: optional (low, high) range of St to search.
    """
    if not (diameter > 0 and velocity > 0):
        raise ValueError(f"diameter and velocity must be positive; got {diameter}, {velocity}")
    scale = diameter / velocity
    f_band = None if band is None else (band[0] / scale, band[1] / scale)
    return dominant_frequency(signal, dt, f_band) * scale
