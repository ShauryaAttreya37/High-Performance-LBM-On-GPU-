"""Moving immersed bodies: prescribed rigid motion, the forced band, fused GPU kernels."""

import math
import time

import numpy as np
import pytest

from lbm import SimulationParams, make_solver
from lbm.boundaries import channel_walls
from lbm.geometry import circle, sphere
from lbm.ibm import ImmersedBoundary, RigidMotion


def test_rigid_motion_constant_and_oscillating():
    constant = RigidMotion.constant((0.02, -0.01), start=(5.0, 6.0))
    np.testing.assert_allclose(constant.position(100.0), [7.0, 5.0])
    np.testing.assert_allclose(constant.velocity(3.0), [0.02, -0.01])
    wave = RigidMotion.oscillating(amplitude=2.0, period=40.0, axis=0, centre=(10.0, 8.0))
    np.testing.assert_allclose(wave.position(10.0), [8.0, 8.0])  # x = c - A sin(pi/2)
    np.testing.assert_allclose(wave.velocity(0.0), [-2.0 * 2.0 * math.pi / 40.0, 0.0])
    np.testing.assert_allclose(wave.velocity(20.0), [2.0 * 2.0 * math.pi / 40.0, 0.0], atol=1e-15)
    with pytest.raises(ValueError, match="axis"):
        RigidMotion.oscillating(1.0, 10.0, axis=2, centre=(1.0, 1.0))


def test_markers_translate_rigidly():
    motion = RigidMotion.constant((0.5, 0.25), start=(10.0, 10.0))
    body = ImmersedBoundary.from_ball(circle(10.0, 10.0, 3.0), motion=motion)
    np.testing.assert_allclose(body.markers_at(4.0), body.markers + [2.0, 1.0])
    assert body.volume == pytest.approx(math.pi * 9.0)
    static = ImmersedBoundary.from_ball(circle(10.0, 10.0, 3.0))
    np.testing.assert_array_equal(static.markers_at(7.0), static.markers)


def test_moving_body_volume_from_the_marker_polygon():
    """Without an explicit volume a moving 2D body uses the area of its marker polygon."""
    ball = ImmersedBoundary.from_ball(circle(10.0, 10.0, 3.0), spacing=0.1)
    motion = RigidMotion.constant((0.01, 0.0), start=(10.0, 10.0))
    body = ImmersedBoundary(ball.markers, ball.areas, motion=motion)
    assert body.volume == pytest.approx(math.pi * 9.0, rel=1e-3)
    ball3 = ImmersedBoundary.from_ball(sphere(10.0, 10.0, 10.0, 3.0))
    motion3 = RigidMotion.constant((0.01, 0.0, 0.0), start=(10.0, 10.0, 10.0))
    with pytest.raises(ValueError, match="volume"):
        ImmersedBoundary(ball3.markers, ball3.areas, motion=motion3)


def test_band_margin_must_not_be_negative():
    with pytest.raises(ValueError, match="band_margin"):
        ImmersedBoundary.from_ball(circle(10.0, 10.0, 3.0), band_margin=-1)


def moving_cylinder(velocity, *, nx=48, ny=32, margin=4, tau=0.8, solid=None, centre=(16.0, 16.0)):
    motion = RigidMotion.constant(velocity, start=centre)
    body = ImmersedBoundary.from_ball(circle(*centre, 4.0), motion=motion, band_margin=margin)
    return SimulationParams(nx=nx, ny=ny, tau=tau, dtype="float64", solid=solid, immersed=body)


def test_comoving_body_leaves_uniform_flow_undisturbed():
    """Fluid and body move together: the markers already see U_b, so no force at all."""
    u = 0.02
    solver = make_solver(moving_cylinder((u, 0.0)))
    solver.initialize(ux=u)
    solver.run(500)
    fields = solver.macroscopic()
    assert np.abs(fields.u[0] - u).max() < 1e-6
    assert np.abs(fields.u[1]).max() < 1e-6
    np.testing.assert_allclose(solver.immersed_force, 0.0, atol=1e-10)
    assert solver._ibm.rebuilds >= 1  # moved 10 nodes with a margin of 4


def test_marker_leaving_domain_raises():
    solver = make_solver(moving_cylinder((-0.05, 0.0), centre=(9.0, 16.0)))
    with pytest.raises(ValueError, match=r"time step \d+.*inside the domain"):
        solver.run(200)


def test_marker_touching_solid_raises():
    params = moving_cylinder((0.0, -0.05), solid=channel_walls(48, 32), centre=(16.0, 12.0))
    solver = make_solver(params)
    with pytest.raises(ValueError, match=r"time step \d+.*solid"):
        solver.run(200)


def force_history(params, steps):
    solver = make_solver(params)
    forces, rebuilds = [], []
    for _ in range(steps):
        solver.run(1)
        forces.append(solver.immersed_force[0])
        rebuilds.append(solver._ibm.rebuilds)
    return np.array(forces), np.array(rebuilds), solver


def smoothly_started_cylinder(margin, u=0.05, ramp=40.0):
    """Cylinder accelerated as U (1 - exp(-t / ramp)): no impulsive start, so no sound burst.

    An impulsive start in a small periodic box rings with acoustic waves that
    swing the force by tens of per cent per step, which would hide any jump a
    rebuild might cause; with the ramp the force history is smooth.
    """
    centre = np.array([16.0, 16.0])
    e = np.array([1.0, 0.0])
    motion = RigidMotion(
        lambda t: centre + e * u * (t - ramp * (1.0 - math.exp(-t / ramp))),
        lambda t: e * u * (1.0 - math.exp(-t / ramp)),
    )
    body = ImmersedBoundary.from_ball(circle(*centre, 4.0), motion=motion, band_margin=margin)
    return SimulationParams(nx=48, ny=32, tau=0.8, dtype="float64", immersed=body)


def test_band_rebuild_counted():
    """Body moving ~10 nodes through fluid at rest: the band follows it, the force does not jump."""
    forces, rebuilds, solver = force_history(smoothly_started_cylinder(4), 260)
    assert rebuilds[-1] >= 1
    for n in np.flatnonzero(np.diff(rebuilds)) + 1:
        assert abs(forces[n] - forces[n - 1]) < 0.01 * abs(forces[n - 1])
    # The band is bookkeeping only: a band wide enough never to be rebuilt gives the same flow.
    wide_forces, wide_rebuilds, wide = force_history(smoothly_started_cylinder(14), 260)
    assert wide_rebuilds[-1] == 0
    np.testing.assert_allclose(forces, wide_forces, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(solver.populations(), wide.populations(), atol=1e-14)


def test_body_force_includes_the_inertia_of_the_fluid_inside():
    """F_body = -sum F_l dA_l + rho_f V_b dU_b/dt: the enclosed fluid moves with the body."""
    motion = RigidMotion.oscillating(amplitude=1.0, period=60.0, axis=0, centre=(24.0, 16.0))
    body = ImmersedBoundary.from_ball(circle(24.0, 16.0, 4.0), motion=motion)
    solver = make_solver(SimulationParams(nx=48, ny=32, tau=0.8, dtype="float64", immersed=body))
    solver.run(7)
    ibm = solver._ibm
    du = motion.velocity(7.0) - motion.velocity(6.0)
    expected = -np.asarray(ibm.fluid_force) + body.volume * du
    np.testing.assert_allclose(solver.immersed_force, expected, rtol=1e-14)
    assert abs(body.volume * du[0]) > 1e-3 * abs(solver.immersed_force[0])


def test_morison_fit_recovers_the_coefficients():
    from lbm.cases.oscillating_cylinder import OscillatingCylinderConfig, fit_morison, morison

    config = OscillatingCylinderConfig(diameter=20)
    phase = np.linspace(0.0, 2.0 * math.pi, 400, endpoint=False)
    cd, ci = fit_morison(phase, morison(phase, 2.09, 1.45, config), config)
    assert (cd, ci) == (pytest.approx(2.09), pytest.approx(1.45))


def test_oscillating_cylinder_cli_writes_data_and_record(tmp_path, capsys):
    """Tiny numpy run of the case: one record and one .npz with forces and snapshots."""
    from lbm.cases.oscillating_cylinder import main
    from lbm.records import read_record

    main(["--diameter", "8", "--box-d", "8", "--cycles", "2", "--average-cycles", "1",
          "--dtype", "float64", "--out", str(tmp_path)])  # fmt: skip
    assert "c_d=" in capsys.readouterr().out
    (record_path,) = tmp_path.glob("*.json")
    record = read_record(record_path)
    data = np.load(tmp_path / record.results["data"])
    assert data["force"].shape == (2 * record.results["period"], 2)
    assert data["vorticity"].shape[0] == 8
    assert np.all(np.isfinite(data["force_phase_mean"]))
    assert 1.0 < record.results["cd"] < 4.0  # 8 nodes per D: only a sanity range


# ---------------------------------------------------------------- GPU


def gpu_params(d, moving, dtype="float64", storage=None):
    """Walled box with a moving lid, a uniform force and a body that may cross the band edge."""
    if d == 2:
        sizes, solid, centre = {"nx": 45, "ny": 29}, channel_walls(45, 29), (20.3, 13.6)
        wall, force, ball = np.zeros((2, 29, 45)), (1e-5, -2e-6), circle(*centre, 5.2)
        wall[0, -1] = 0.05
        velocity = (0.04, 0.015)
    else:
        sizes = {"nx": 24, "ny": 20, "nz": 16}
        solid, centre = channel_walls(24, 20, 16), (11.3, 9.6, 7.8)
        ball = sphere(*centre, 3.6)
        wall, force = np.zeros((3, 16, 20, 24)), (1e-5, -2e-6, 3e-6)
        wall[0, :, -1] = 0.05
        velocity = (0.06, 0.0, -0.02)
    motion = RigidMotion.constant(velocity, start=centre) if moving else None
    return SimulationParams(
        **sizes,
        tau=0.7,
        collision="trt",
        force=force,
        solid=solid,
        wall_velocity=wall,
        dtype=dtype,
        storage=storage,
        immersed=ImmersedBoundary.from_ball(ball, motion=motion, band_margin=1),
    )


def run_random(params, backend, steps=40):
    rng = np.random.default_rng(1)
    solver = make_solver(params, backend=backend)
    solver.initialize(
        1 + 0.01 * rng.standard_normal(params.shape),
        *(0.02 * rng.standard_normal((params.d, *params.shape))),
    )
    solver.run(steps)
    return solver


@pytest.mark.gpu
@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("moving", [False, True], ids=["static", "moving"])
@pytest.mark.parametrize("backend", ["cuda-naive", "cuda-aa"])
def test_fused_ibm_matches_reference(backend, moving, d):
    params = gpu_params(d, moving)
    ref, gpu = run_random(params, "numpy"), run_random(params, backend)
    fluid = params.fluid
    assert np.abs(ref.populations()[:, fluid] - gpu.populations()[:, fluid]).max() < 1e-12
    np.testing.assert_allclose(gpu.immersed_force, ref.immersed_force, rtol=1e-12)
    assert gpu._ibm.rebuilds == ref._ibm.rebuilds
    if moving:
        assert ref._ibm.rebuilds >= 1


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["cuda-naive", "cuda-tiled", "cuda-aa"])
@pytest.mark.parametrize("storage", [None, "float16s", "float16c"])
def test_fused_ibm_float32_and_16_bit_storage_match_reference(backend, storage):
    """float32 compute (plain or 16-bit codes): rounding noise only; the IBM decodes populations."""
    params = gpu_params(2, moving=True, dtype="float32", storage=storage)
    ref, gpu = run_random(params, "numpy", 20), run_random(params, backend, 20)
    fluid = params.fluid
    # Measured: float32 1.1e-8 / force 8e-6; 16-bit 1.5e-5 (a few ulps) / force 4e-3.
    tol, force_rtol = (1e-7, 1e-4) if storage is None else (1e-4, 1e-2)
    assert np.abs(ref.populations()[:, fluid] - gpu.populations()[:, fluid]).max() < tol
    np.testing.assert_allclose(gpu.immersed_force, ref.immersed_force, rtol=force_rtol)


@pytest.mark.gpu
def test_fused_ibm_launches_per_step():
    """Moments, then (interpolate, spread) per multi-direct pass: 2 * iterations + 1 launches."""
    solver = make_solver(gpu_params(2, moving=True, dtype="float32"), backend="cuda-naive")
    ibm = solver._ibm
    launches = []
    for name in ("_moments", "_interpolate", "_spread"):
        kernel = getattr(ibm, name)
        setattr(ibm, name, lambda *args, k=kernel, n=name: (launches.append(n), k(*args)))
    solver.run(4)
    iterations = solver.params.immersed.iterations
    assert len(launches) == 4 * (2 * iterations + 1) == 4 * ibm.launches_per_step
    assert ibm.launches_per_step <= 2 * iterations + 3


def measure_mlups(params, backend, steps):
    solver = make_solver(params, backend=backend)
    solver.initialize(ux=0.02)
    solver.run(20)
    solver.synchronize()
    start = time.perf_counter()
    solver.run(steps, check_every=steps)
    solver.synchronize()
    return math.prod(params.shape) * steps / (time.perf_counter() - start) / 1e6


@pytest.mark.gpu
@pytest.mark.slow
def test_ibm_throughput():
    """2D 1024^2, D = 100 IBM cylinder: >= 80 % of the empty-box MLUPS (cuda-aa, float32).

    Each configuration is timed three times and the best of each is kept, so a
    burst of other GPU work slows one sample but cannot inflate the ratio. Measured
    on an idle RTX 3050 laptop GPU (2026-12-17): ~2020 vs ~1770 MLUPS, 0.87-0.88
    (the CuPy pre-pass this replaced: 0.17-0.20). Run on an idle GPU.
    """
    n, steps = 1024, 400
    empty = SimulationParams(nx=n, ny=n, tau=0.6)
    body = ImmersedBoundary.from_ball(circle(n / 3, n / 2, 50.0))
    with_body = SimulationParams(nx=n, ny=n, tau=0.6, immersed=body)
    best_empty = max(measure_mlups(empty, "cuda-aa", steps) for _ in range(3))
    best_body = max(measure_mlups(with_body, "cuda-aa", steps) for _ in range(3))
    best = best_body / best_empty
    print(f"IBM / empty throughput: {best:.3f}")
    assert best >= 0.8


@pytest.mark.gpu
@pytest.mark.slow
def test_galilean_moving_and_fixed_cylinder_agree():
    """Cylinder moving at U through fluid at rest == fixed cylinder in a stream -U.

    The two runs are the same flow seen from two frames, so for the
    Navier-Stokes equations the drag histories would be identical. Measured
    (U = 0.05, Re = 20, D = 20, float64, 2000 steps): 2.8 % r.m.s. over the
    whole window, 0.8 % after the first 200 steps, mean drag equal to 0.02 %.
    Almost all of the difference sits in the first ~20 steps, the pressure
    pulse of the impulsive start (40x the steady drag), which is a
    compressible effect: the lattice is not Galilean invariant beyond the
    O(Ma^2)-truncated equilibrium, and the two frames start from different
    equilibria. Halving U (same Re) halves it (1.3 %). What is left later does
    not depend on U: the moving markers cross grid lines, which makes the IBM
    force ripple slightly; the fixed body has no such ripple.
    """
    u, steps, radius = 0.05, 2000, 10.0
    centre = (60.0, 60.0)
    shape = {"nx": 300, "ny": 120, "tau": 0.65, "dtype": "float64"}

    def drag(motion, ux):
        body = ImmersedBoundary.from_ball(circle(*centre, radius), motion=motion)
        solver = make_solver(SimulationParams(**shape, immersed=body), backend="cuda-aa")
        solver.initialize(ux=ux)
        history = []
        solver.run(steps, every=2, callback=lambda s: history.append(s.immersed_force[0]))
        return np.array(history)

    moving = drag(RigidMotion.constant((u, 0.0), start=centre), 0.0)
    fixed = drag(None, -u)

    def rms(window):
        return np.sqrt(np.mean((moving - fixed)[window] ** 2) / np.mean(fixed[window] ** 2))

    late = slice(len(fixed) // 10, None)
    print(f"Galilean r.m.s. difference: {rms(slice(None)):.4f}, after 200 steps {rms(late):.4f}")
    assert rms(slice(None)) < 0.03
    assert rms(late) < 0.015
    assert moving[late].mean() == pytest.approx(fixed[late].mean(), rel=5e-3)
