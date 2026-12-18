"""In-line oscillating cylinder (Duetsch et al. 1998, Re = 100, KC = 5): Morison coefficients.

Two-resolution study (cuda-aa, float32, 20 D periodic box, U_max = 0.05, 6
cycles, last 3 phase-averaged; 2026-12-17):

======  =====  =====
D       c_d    c_i
======  =====  =====
20      2.076  1.668
40      2.064  1.551
ref     2.09   1.45
======  =====  =====

c_d is within 1.5 % at both resolutions. c_i is too large by 15 % at D = 20
and 7 % at D = 40: the IBM smears the wall over ~3 nodes, so the cylinder
behaves as if it were slightly larger, and the added mass grows with D^2.
That error is first order, so it halves with D, and the first-order
Richardson extrapolation 2 c_i(40) - c_i(20) = 1.435 is 1.0 % below the
published 1.45. Changing the box to 30 D or halving U_max moves c_d and c_i
by < 1 % (box and Mach errors are small next to the resolution error).

Tolerances (from the study, with margin for float32 / atomics noise):
c_d within 4 %; c_i error at least 1.6x smaller at D = 40 than at D = 20 and
below 10 %; the extrapolated c_i within 4 %.
"""

import numpy as np
import pytest

from lbm.cases.oscillating_cylinder import (
    DUETSCH_CD,
    DUETSCH_CI,
    OscillatingCylinderConfig,
    run_oscillating_cylinder,
)


@pytest.mark.gpu
@pytest.mark.slow
def test_oscillating_cylinder_inline_force():
    coarse, fine = (
        run_oscillating_cylinder(OscillatingCylinderConfig(diameter=d, backend="cuda-aa"))
        for d in (20, 40)
    )
    for r in (coarse, fine):
        assert abs(r.cd / DUETSCH_CD - 1) < 0.04, r.cd
    error_coarse, error_fine = (r.ci / DUETSCH_CI - 1 for r in (coarse, fine))
    assert 0 < error_fine < 0.10
    assert error_coarse > 1.6 * error_fine
    extrapolated = 2 * fine.ci - coarse.ci
    assert abs(extrapolated / DUETSCH_CI - 1) < 0.04, extrapolated
    force = np.asarray(fine.history.force)
    assert np.abs(force[:, 1]).max() < 1e-3 * np.abs(force[:, 0]).max()  # symmetric flow
