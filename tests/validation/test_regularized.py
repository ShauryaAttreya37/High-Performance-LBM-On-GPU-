"""Regularized collision: accuracy at walls and stability where BGK fails.

Measured (2026-12-17, RTX 3050, cuda-aa unless stated):

Poiseuille (H = 8, 16, 32, float64): second order, like BGK, but with a
different slip. The regularized model resets the odd ghost moments at rate 1,
so halfway bounce-back sees the TRT magic parameter
Lambda = (tau - 1/2)(1/1 - 1/2) = (tau - 1/2)/2 instead of BGK's (tau - 1/2)^2.
The slip (2/3)(Lambda - 3/16) F / nu matches to 1e-10 relative, and the wall is
exact (L2 error 4.3e-13 on every backend, 2D and 3D) at tau = 7/8.
Errors at tau = 1.5: 3.57e-2, 8.91e-3, 2.23e-3 (BGK 9.27e-2, 2.32e-2, 5.79e-3).

3D Taylor-Green vortex, Re = 1600, U = 0.1 (tau = 0.50095 at n = 32,
0.50191 at n = 64): BGK diverges by step 500 (n = 32) / 1010 (n = 64), TRT by
step 300 / 606; regularized runs 20 convective times with a monotonic energy
decay (n = 64: E/E0 = 0.567 at 10 t_c, 0.150 at 20 t_c; float64 identical to
3 digits) and 50 000 steps at n = 32. At n = 64 it still diverges for
Re = 1e4 (tau = 0.5003).

Not a cure-all (no test pins these, they are reported): in the 2D lid-driven
cavity, whose moving lid meets the side walls in two singular corners, the
regularized model matches TRT down to tau ~ 0.55 but below it the
downstream corner node reaches |u| ~ 2 U and the flow never settles
(tau = 0.519-0.538); at Re = 1000, n = 48 (tau = 0.514) BGK diverges but the
regularized run settles on a wrong state with a reversed primary vortex
(max error 1.22 U against Ghia). In the 2D double shear layer (n = 128,
Re = 1e4) BGK survives where regularized develops grid-scale noise.
"""

import math

import numpy as np
import pytest

from lbm import SimulationParams, make_solver
from lbm.cases.lid_driven_cavity import run_cavity
from lbm.cases.poiseuille import run_poiseuille
from lbm.solver import SimulationDiverged

pytestmark = pytest.mark.slow

ROUND_OFF = 1e-10
EXACT_TAU = 7.0 / 8.0
"""(tau - 1/2)/2 = 3/16: the regularized model's own magic relaxation time."""

BACKENDS = ["numpy", *(pytest.param(b, marks=pytest.mark.gpu) for b in ("cuda-naive", "cuda-aa"))]


def regularized_slip(tau: float, height: int, max_velocity: float) -> float:
    """Uniform Poiseuille slip of halfway bounce-back with Lambda = (tau - 1/2)/2."""
    nu = (tau - 0.5) / 3.0
    force = 8.0 * nu * max_velocity / height**2
    return (2.0 / 3.0) * ((tau - 0.5) / 2.0 - 3.0 / 16.0) * force / nu


@pytest.mark.parametrize("backend", BACKENDS)
def test_regularized_poiseuille_second_order(backend):
    errors = [
        run_poiseuille(height=h, tau=1.5, collision="regularized", backend=backend).l2_error
        for h in (8, 16, 32)
    ]
    orders = [math.log2(coarse / fine) for coarse, fine in zip(errors, errors[1:], strict=False)]
    assert all(1.95 < order < 2.05 for order in orders), orders


@pytest.mark.parametrize("tau", [0.6, 1.5])
def test_regularized_poiseuille_slip_is_trt_with_lambda_half_tau(tau):
    height, max_velocity = 16, 0.01
    result = run_poiseuille(
        height=height, tau=tau, collision="regularized", max_velocity=max_velocity
    )
    slip = regularized_slip(tau, height, max_velocity)
    np.testing.assert_allclose(result.u - result.u_exact, slip, rtol=1e-8, atol=1e-15)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("nz", [None, 4], ids=["2d", "3d"])
def test_regularized_poiseuille_is_exact_at_its_magic_tau(backend, nz):
    result = run_poiseuille(tau=EXACT_TAU, collision="regularized", backend=backend, nz=nz)
    assert result.l2_error < ROUND_OFF


@pytest.mark.gpu
def test_regularized_cavity_re100_matches_ghia():
    """Moving lid and corners at moderate tau (0.692): measured 0.0060 (TRT 0.0054)."""
    result = run_cavity(
        reynolds=100, n=64, collision="regularized", backend="cuda-aa", dtype="float32"
    )
    assert result.max_error < 0.01


def taylor_green_3d(n: int, reynolds: float, collision: str, velocity: float = 0.1):
    """Periodic 3D Taylor-Green vortex u = U (sin x cos y cos z, -cos x sin y cos z, 0).

    k = 2 pi / n, Re = U / (k nu), convective time 1 / (k U). The initial
    density carries the incompressible pressure field so no acoustic burst is
    launched at t = 0.
    """
    k = 2.0 * np.pi / n
    tau = 3.0 * velocity / (k * reynolds) + 0.5
    params = SimulationParams(nx=n, ny=n, nz=n, tau=tau, collision=collision)
    z, y, x = (np.mgrid[0:n, 0:n, 0:n] + 0.5) * k
    ux = velocity * np.sin(x) * np.cos(y) * np.cos(z)
    uy = -velocity * np.cos(x) * np.sin(y) * np.cos(z)
    rho = 1.0 + 3.0 * velocity**2 / 16.0 * (np.cos(2 * x) + np.cos(2 * y)) * (np.cos(2 * z) + 2)
    solver = make_solver(params, backend="cuda-aa")
    solver.initialize(rho, ux, uy, np.zeros_like(ux))
    return solver, 1.0 / (k * velocity)


def kinetic_energy(solver) -> float:
    fields = solver.macroscopic()
    return float(0.5 * np.mean(fields.ux**2 + fields.uy**2 + fields.uz**2))


@pytest.mark.gpu
@pytest.mark.parametrize("collision", ["bgk", "trt"])
def test_bgk_and_trt_diverge_on_the_under_resolved_taylor_green_vortex(collision):
    solver, _ = taylor_green_3d(32, 1600, collision)
    with pytest.raises(SimulationDiverged):
        solver.run(2000)


@pytest.mark.gpu
def test_regularized_survives_where_bgk_diverges():
    """3D Taylor-Green, Re = 1600, n = 32 (tau = 0.50095): 50 000 steps, energy only decays."""
    solver, _ = taylor_green_3d(32, 1600, "regularized")
    energies = [kinetic_energy(solver)]
    for _ in range(25):
        solver.run(2000)
        energies.append(kinetic_energy(solver))
    assert solver.time_step == 50_000
    assert np.isfinite(energies).all()
    assert all(later <= earlier for earlier, later in zip(energies, energies[1:], strict=False))


@pytest.mark.gpu
def test_regularized_taylor_green_energy_decay_at_n64():
    """Re = 1600, n = 64, 20 convective times: measured E/E0 = 0.567 at 10 t_c, 0.150 at 20.

    A regression check on the model, not a DNS comparison: at n = 64 the
    vortex is under-resolved (that is why BGK and TRT diverge), so these
    values carry the regularized model's own numerical dissipation.
    """
    solver, convective_time = taylor_green_3d(64, 1600, "regularized")
    initial = kinetic_energy(solver)
    half = 2 * round(10 * convective_time / 2)
    solver.run(half)
    assert kinetic_energy(solver) / initial == pytest.approx(0.567, abs=0.005)
    solver.run(half)
    assert kinetic_energy(solver) / initial == pytest.approx(0.150, abs=0.005)
