"""Zou-He velocity inlet and pressure outlet as link rules."""

import numpy as np
import pytest

from lbm import SimulationParams, make_solver
from lbm.boundaries import apply_bounce_back, channel_walls
from lbm.lattice import default_lattice
from lbm.link_rules import evaluate_affine
from lbm.open_boundaries import INLET_CELL_REYNOLDS_LIMIT, inlet_ramp, open_channel
from lbm.solver import SimulationDiverged
from lbm.streaming import pull_stream


def small_open_channel(d, rho_out=1.003, dtype="float64", outlet="pressure"):
    lattice = default_lattice(d)
    nx, ny, nz = 12, 9, 5
    solid = channel_walls(nx, ny) if d == 2 else channel_walls(nx, ny, nz)
    inflow = np.zeros((d, *solid.shape[:-1]))
    inflow[0], inflow[1] = 0.04, 0.01
    if d == 3:
        inflow[2] = -0.02
    solid, rules = open_channel(lattice, solid, inflow, rho_out=rho_out, outlet=outlet)
    sizes = {"nx": nx, "ny": ny} | ({"nz": nz} if d == 3 else {})
    params = SimulationParams(
        **sizes, tau=0.7, collision="trt", solid=solid, dtype=dtype, link_rules=rules
    )
    return params, inflow


def random_solver(params, backend="numpy"):
    rng = np.random.default_rng(1)
    solver = make_solver(params, backend=backend)
    solver.initialize(
        1 + 0.01 * rng.standard_normal(params.shape),
        *(0.03 * rng.standard_normal((params.d, *params.shape))),
    )
    return solver


@pytest.mark.parametrize("d", [2, 3])
def test_zou_he_rules_impose_inlet_velocity_and_outlet_density_exactly(d):
    params, inflow = small_open_channel(d)
    lattice, shape = params.lattice, params.shape
    solver = random_solver(params)
    f = solver._f
    streamed = apply_bounce_back(lattice, pull_stream(lattice, f), f, solver._links)
    streamed.reshape(-1)[solver._rules.target] = evaluate_affine(
        solver._rules.values, f.reshape(-1)
    )
    rho = (1 + streamed.sum(0)).reshape(-1)
    u = np.tensordot(np.asarray(lattice.c, float).T, streamed, 1).reshape(d, -1) / rho
    nodes = np.unique(params.link_rules.node)
    column = np.unravel_index(nodes, shape)[-1]
    inlet, outlet = nodes[column == 1], nodes[column == shape[-1] - 2]
    assert len(inlet) and len(outlet)
    np.testing.assert_allclose(rho[outlet], 1.003, atol=1e-15)
    for a in range(1, d):
        np.testing.assert_allclose(u[a][outlet], 0.0, atol=1e-15)
    for a in range(d):
        np.testing.assert_allclose(u[a][inlet], inflow[a].reshape(-1)[0], atol=1e-15)


@pytest.mark.gpu
@pytest.mark.parametrize("outlet", ["pressure", "nonreflecting"])
@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("backend", ["cupy", "cuda-naive", "cuda-aa"])
def test_open_boundaries_on_the_gpu_match_the_reference(backend, d, outlet):
    params, _ = small_open_channel(d, outlet=outlet)
    ref, gpu = random_solver(params), random_solver(params, backend)
    for s in (ref, gpu):
        s.run(40)
    fluid = params.fluid
    assert np.abs(ref.populations()[:, fluid] - gpu.populations()[:, fluid]).max() < 1e-15


def test_parabolic_inflow_stays_poiseuille_through_the_channel():
    """Measured (U = 0.01, H = 16, L = 64): 1.1e-3 U at the inlet, 2.7e-3 U mid-channel.

    The interior error is weak compressibility, not the boundaries: the pressure
    drop makes rho fall by 0.6 % along the channel, and u = flux / rho follows.
    """
    lattice = default_lattice(2)
    height, length, u_max = 16, 64, 0.01
    y = np.arange(height) + 0.5
    profile = 4 * u_max * y * (height - y) / height**2
    inflow = np.zeros((2, height + 2))
    inflow[0, 1:-1] = profile
    solid, rules = open_channel(lattice, channel_walls(length, height + 2), inflow)
    params = SimulationParams(
        nx=length,
        ny=height + 2,
        tau=0.8,
        collision="trt",
        solid=solid,
        dtype="float64",
        link_rules=rules,
    )
    solver = make_solver(params)
    solver.run(16000)
    mass = solver.macroscopic().total_mass
    solver.run(2000)
    fields = solver.macroscopic()
    assert fields.total_mass == pytest.approx(mass, rel=1e-10)
    assert np.abs(fields.ux[1:-1, 1] - profile).max() < 2e-3 * u_max
    assert np.abs(fields.ux[1:-1, length // 2] - profile).max() < 5e-3 * u_max
    np.testing.assert_allclose(fields.rho[2:-2, -2], 1.0, atol=1e-12)


def test_open_channel_needs_room_for_both_layers():
    with pytest.raises(ValueError, match="at least 4"):
        open_channel(default_lattice(2), np.zeros((5, 3), bool), 0.01)


def outgoing_pulse_reflection(outlet, amplitude=1e-3, length=240, u=0.05):
    """Largest density left in the channel after a right-going pulse hit the outlet, / amplitude.

    The pulse is a pure outgoing acoustic wave: delta u = cs delta rho (rho0 = 1),
    so nothing travels towards the inlet. The y direction is periodic (a plane
    wave, the mode that rings between the two ends of the sphere box).
    """
    lattice = default_lattice(2)
    ny = 4
    solid, rules = open_channel(lattice, np.zeros((ny, length), bool), u, outlet=outlet)
    params = SimulationParams(
        nx=length, ny=ny, tau=0.55, collision="trt", solid=solid, dtype="float64", link_rules=rules
    )
    solver = make_solver(params)
    x = np.arange(length)
    pulse = amplitude * np.exp(-0.5 * ((x - 100) / 8.0) ** 2) * np.ones((ny, 1))
    solver.initialize(1.0 + pulse, u + np.sqrt(1 / 3) * pulse, 0.0)
    solver.run(330)  # incident front has left; a reflection would sit near x = 180
    rho = solver.macroscopic().rho
    return np.abs(rho[:, 100:-1] - 1.0).max() / amplitude


@pytest.mark.parametrize("u", [0.0, 0.05, 0.1])
def test_non_reflecting_outlet_reflects_less_than_pressure_outlet(u):
    """Measured (pressure / non-reflecting): U = 0: 0.922 / 0.0011; U = 0.05:
    0.914 / 0.0011; U = 0.1: 0.901 / 0.0010.

    A fixed-density outlet reflects a pressure wave with coefficient -1, the
    characteristic outlet (rho - rho0 = (rho0 / cs)(u - U)) ideally with 0.
    """
    pressure = outgoing_pulse_reflection("pressure", u=u)
    nonreflecting = outgoing_pulse_reflection("nonreflecting", u=u)
    assert pressure > 0.5
    assert nonreflecting <= pressure / 3


def test_non_reflecting_outlet_keeps_a_uniform_flow_exactly():
    lattice = default_lattice(3)
    solid, rules = open_channel(lattice, np.zeros((3, 4, 8), bool), 0.04, outlet="nonreflecting")
    params = SimulationParams(
        nx=8, ny=4, nz=3, tau=0.6, collision="trt", solid=solid, dtype="float64", link_rules=rules
    )
    solver = make_solver(params)
    solver.initialize(1.0, 0.04, 0.0, 0.0)
    solver.run(50)
    fields = solver.macroscopic()
    fluid = ~fields.solid
    np.testing.assert_allclose(fields.rho[fluid], 1.0, atol=1e-13)
    np.testing.assert_allclose(fields.ux[fluid], 0.04, atol=1e-13)


def test_unknown_outlet_is_rejected():
    with pytest.raises(ValueError, match="outlet must be one of"):
        open_channel(default_lattice(2), np.zeros((4, 8), bool), 0.01, outlet="sponge")


def noisy_open_box(tau, u=0.05, backend="cuda-aa", steps=2000, ramp=False):
    """Empty periodic-sided box, Zou-He inlet + non-reflecting outlet, 1e-3 density noise.

    Returns the largest density deviation on the inlet column, or inf if the run diverged.
    """
    lattice = default_lattice(3)
    shape = (48, 48, 96)
    inflow = np.zeros((3, 48, 48))
    inflow[0] = u
    solid, rules = open_channel(lattice, np.zeros(shape, bool), inflow, outlet="nonreflecting")
    params = SimulationParams(
        nx=96, ny=48, nz=48, tau=tau, collision="trt", solid=solid, link_rules=rules,
        tau_profile_x=inlet_ramp(96, tau) if ramp else None,
    )  # fmt: skip
    solver = make_solver(params, backend=backend)
    rng = np.random.default_rng(0)
    solver.initialize(1 + 1e-3 * rng.standard_normal(shape), np.where(params.fluid, u, 0), 0, 0)
    try:
        solver.run(steps, check_every=250)
    except SimulationDiverged:
        return np.inf
    return float(np.abs(solver.macroscopic().rho[:, :, 1] - 1).max())


def tau_for_cell_reynolds(cell_reynolds, u):
    return 0.5 + 3 * u / cell_reynolds


def test_cell_reynolds_limit_constant():
    assert INLET_CELL_REYNOLDS_LIMIT == 6.25
    assert tau_for_cell_reynolds(INLET_CELL_REYNOLDS_LIMIT, 0.05) == pytest.approx(0.524)


@pytest.mark.gpu
@pytest.mark.slow
def test_zou_he_inlet_is_unstable_above_a_cell_reynolds_number_of_about_6():
    """Characterises a known limitation; flip it when an inlet viscosity ramp lands.

    Measured (TRT, 1e-3 noise, 4000 steps): Re_cell = U dx / nu = 6.25 stable at
    U = 0.025, 0.05 and 0.1; 7.5 diverges at U = 0.05 (step 3750) and 0.1 (1750);
    9.4-12.5 diverge within 500-1500 steps. The mode lives on the inlet column
    (x = 1); see "Inlet instability" in ``lbm.open_boundaries`` for the linear
    analysis and why no inlet closure removes it.
    """
    stable = noisy_open_box(tau_for_cell_reynolds(INLET_CELL_REYNOLDS_LIMIT, 0.05))
    unstable = noisy_open_box(tau_for_cell_reynolds(12.5, 0.05))
    assert stable < 1e-3
    assert unstable == np.inf


def test_inlet_ramp_is_a_smooth_cosine_from_ramp_tau_to_the_bulk():
    tau = inlet_ramp(40, 0.508, ramp_tau=0.6, width=4)
    assert tau.shape == (40,)
    assert tau[1] == pytest.approx(0.6)
    expected = 0.508 + 0.092 * 0.5 * (1 + np.cos(np.pi * np.arange(4) / 4))
    np.testing.assert_allclose(tau[1:5], expected)
    np.testing.assert_array_equal(tau[5:], 0.508)
    assert tau[0] == pytest.approx(0.6)  # closed inlet layer: never collides, any valid value
    assert np.all(np.diff(tau[1:]) <= 0)
    assert np.abs(np.diff(tau[1:])).max() < 0.4 * (0.6 - 0.508)  # no sharp jump


def test_inlet_ramp_never_lowers_tau_and_checks_its_input():
    np.testing.assert_array_equal(inlet_ramp(10, 0.7, ramp_tau=0.6), 0.7)
    with pytest.raises(ValueError, match="width"):
        inlet_ramp(10, 0.508, width=0)
    with pytest.raises(ValueError, match="ramp_tau"):
        inlet_ramp(10, 0.508, ramp_tau=0.5)
    with pytest.raises(ValueError, match="nx"):
        inlet_ramp(5, 0.508, width=4)


@pytest.mark.gpu
@pytest.mark.slow
def test_inlet_ramp_keeps_the_low_viscosity_inlet_stable():
    """tau = 0.508 with through-flow (Re_cell 18.75): diverged by step 500 without the
    ramp; with it the inlet noise decays (emulated: 5.6e-6 at 1000 steps, 1.8e-8 at 4000)."""
    assert noisy_open_box(0.508, steps=3000, ramp=True) < 1e-4
    assert noisy_open_box(0.508, steps=1000) == np.inf


def _largest_growth_factor(ramp, outlet="nonreflecting", tau=0.508, u=0.05):
    """Largest |lambda| of the one-step operator linearised about uniform flow (4 x 4 x 12)."""
    lattice = default_lattice(3)
    nz, ny, nx = 4, 4, 12
    inflow = np.zeros((3, nz, ny))
    inflow[0] = u
    solid, rules = open_channel(lattice, np.zeros((nz, ny, nx), bool), inflow, outlet=outlet)
    params = SimulationParams(
        nx=nx, ny=ny, nz=nz, tau=tau, collision="trt", solid=solid, link_rules=rules,
        dtype="float64", tau_profile_x=inlet_ramp(nx, tau) if ramp else None,
    )  # fmt: skip
    solver = make_solver(params)
    solver.initialize(1.0, np.where(params.fluid, u, 0.0), 0.0, 0.0)
    f0 = solver._f.copy()
    live = np.flatnonzero(np.broadcast_to(params.fluid, f0.shape))

    def step(f):
        solver._f = f.reshape(f0.shape)
        solver._advance(1)
        return solver._f.reshape(-1)[live]

    base = step(f0.copy())
    columns = []
    for i in live:
        f = f0.copy().reshape(-1)
        f[i] += 1e-7
        columns.append((step(f) - base) / 1e-7)
    return float(np.abs(np.linalg.eigvals(np.stack(columns, axis=1))).max())


@pytest.mark.slow
def test_linearised_inlet_mode_grows_without_the_ramp_and_decays_with_it():
    """Measured (emulated per-column tau): 1.029669 without, 0.998737 with the ramp."""
    assert _largest_growth_factor(ramp=False) > 1.02
    assert _largest_growth_factor(ramp=True) < 1.0
