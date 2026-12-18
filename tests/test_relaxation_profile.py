"""Per-column relaxation profile (``SimulationParams.tau_profile_x``).

A profile gives every x column its own relaxation time, so an inflow region
can carry a higher viscosity than the bulk (see ``lbm.params``). These tests
check that

- invalid profiles are refused where the parameters are built;
- a uniform profile is the scalar ``tau`` bit for bit (reference and CUDA);
- a varying profile gives every column exactly the scalar collision at its own
  rates, and the CUDA kernels reproduce the reference to round-off in every
  variant, dimension and collision model, with link rules, IBM and 16-bit storage;
- the default (no profile) kernels are unchanged: same source, no extra argument.
"""

import dataclasses

import numpy as np
import pytest

from lbm import SimulationParams, make_solver
from lbm.backends.cuda_solver import TWO_D_ONLY, VARIANTS, build_kernel_source
from lbm.boundaries import channel_walls
from lbm.collision import collide
from lbm.lattice import LATTICES
from lbm.params import StabilityWarning
from tests.helpers import compile_to_ptx, random_populations
from tests.test_cuda_backend import mixed_params, random_state

COLLISIONS = ("bgk", "trt", "regularized")
STEPS = 21
"""Odd, so the two-lattice kernels end on the swapped buffer (AA, which advances in
pairs, and the reference it is compared with run STEPS + 1: an odd number of pairs)."""


def steps_for(variant: str) -> int:
    return STEPS + 1 if variant == "aa" else STEPS


def wavy_profile(nx: int, bulk: float = 0.7) -> np.ndarray:
    """A different tau in every column (catches a wrong or transposed column index)."""
    x = np.arange(nx)
    return bulk + 0.15 * np.sin(2 * np.pi * x / nx) + 0.002 * x


def inlet_ramp(nx: int, bulk: float, inlet: float = 0.6, width: int = 4) -> np.ndarray:
    """Cosine ramp from ``inlet`` at x = 0 to ``bulk`` at x = width, then flat."""
    x = np.arange(nx, dtype=np.float64)
    s = np.clip(x / width, 0.0, 1.0)
    return bulk + (inlet - bulk) * 0.5 * (1 + np.cos(np.pi * s))


def with_profile(params: SimulationParams, profile) -> SimulationParams:
    return dataclasses.replace(params, tau_profile_x=profile)


# ---------------------------------------------------------------- parameters


def test_no_profile_by_default():
    params = SimulationParams(nx=8, ny=6, tau=0.8)
    assert params.tau_profile_x is None
    assert params.relaxation_profile is None


@pytest.mark.parametrize("bad", [np.full(7, 0.8), np.full((2, 8), 0.8), np.float64(0.8)])
def test_profile_of_wrong_shape_is_rejected(bad):
    with pytest.raises(ValueError, match="tau_profile_x"):
        SimulationParams(nx=8, ny=6, tau=0.8, tau_profile_x=bad)


@pytest.mark.parametrize("value", [0.5, 0.3, -1.0, np.nan, np.inf])
def test_profile_entry_at_or_below_half_or_non_finite_is_rejected(value):
    profile = np.full(8, 0.8)
    profile[5] = value
    with pytest.raises(ValueError, match="tau_profile_x"):
        SimulationParams(nx=8, ny=6, tau=0.8, tau_profile_x=profile)


def test_profile_close_to_half_warns_like_tau():
    profile = np.full(8, 0.8)
    profile[2] = 0.505
    with pytest.warns(StabilityWarning, match="tau"):
        SimulationParams(nx=8, ny=6, tau=0.8, tau_profile_x=profile)


def test_profile_is_a_frozen_float64_copy():
    source = np.full(8, 0.8, dtype=np.float32)
    params = SimulationParams(nx=8, ny=6, tau=0.8, tau_profile_x=source)
    source[0] = 0.9
    assert params.tau_profile_x.dtype == np.float64
    assert params.tau_profile_x[0] == np.float64(np.float32(0.8))
    assert not params.tau_profile_x.flags.writeable


@pytest.mark.parametrize("collision", COLLISIONS)
def test_relaxation_profile_gives_each_column_the_scalar_rates(collision):
    """Column x relaxes exactly like a uniform run at tau_profile_x[x] (TRT keeps Lambda)."""
    profile = wavy_profile(8)
    params = SimulationParams(nx=8, ny=6, tau=0.7, collision=collision, tau_profile_x=profile)
    omega_plus, omega_minus = params.relaxation_profile
    assert omega_plus.shape == omega_minus.shape == (8,)
    for x, tau in enumerate(profile):
        column = SimulationParams(nx=8, ny=6, tau=tau, collision=collision).relaxation_rates
        assert (omega_plus[x], omega_minus[x]) == column
    if collision == "trt":
        magic = (1 / omega_plus - 0.5) * (1 / omega_minus - 0.5)
        np.testing.assert_allclose(magic, params.magic, rtol=1e-14)


def test_bulk_tau_still_sets_the_viscosity():
    params = SimulationParams(nx=8, ny=6, tau=0.7, tau_profile_x=inlet_ramp(8, 0.7))
    assert params.viscosity == pytest.approx((0.7 - 0.5) / 3)


# ---------------------------------------------------------------- reference collision


@pytest.mark.parametrize("collision", COLLISIONS)
@pytest.mark.parametrize("name", list(LATTICES))
def test_collide_with_rate_arrays_equals_scalar_collide_per_column(name, collision):
    vs = LATTICES[name]
    f = random_populations(vs, seed=3)
    nx = f.shape[-1]
    params = SimulationParams(
        nx=nx, ny=4, tau=0.7, collision=collision, tau_profile_x=wavy_profile(nx)
    )
    omega_plus, omega_minus = params.relaxation_profile
    force = (1e-4, -3e-5, 2e-5)[: vs.d]
    regularized = collision == "regularized"
    post = collide(vs, f, omega_plus, omega_minus, force, regularized=regularized)
    for x in range(nx):
        expected = collide(vs, f, omega_plus[x], omega_minus[x], force, regularized=regularized)[
            ..., x
        ]
        np.testing.assert_array_equal(post[..., x], expected)


def run(params, backend, steps=STEPS):
    """Solver started from the shared random state and advanced ``steps`` steps."""
    solver = make_solver(params, backend=backend)
    solver.initialize(*random_state(params))
    solver.run(steps)
    return solver


@pytest.mark.parametrize("collision", COLLISIONS)
@pytest.mark.parametrize("d", [2, 3])
def test_uniform_profile_is_bit_identical_to_scalar_tau_in_the_reference(d, collision):
    params = mixed_params("float64", collision, d)
    uniform = with_profile(params, np.full(params.nx, params.tau))
    scalar, profiled = run(params, "numpy", 6), run(uniform, "numpy", 6)
    np.testing.assert_array_equal(profiled.populations(), scalar.populations())


def test_poiseuille_with_a_smooth_profile_conserves_mass():
    """Periodic force-driven channel with an inlet-style ramp: mass is conserved to round-off.

    The collision conserves mass node by node whatever its rate, so a profile
    must not change the total; the flow must also stay finite and keep its
    direction (a broken per-column rate would blow up or reverse it).
    """
    nx, ny = 24, 18
    params = SimulationParams(
        nx=nx,
        ny=ny,
        tau=0.55,
        collision="trt",
        force=(1e-6, 0.0),
        solid=channel_walls(nx, ny),
        dtype="float64",
        tau_profile_x=inlet_ramp(nx, 0.55, inlet=0.8, width=6),
    )
    solver = make_solver(params, backend="numpy")
    mass0 = solver.populations()[:, params.fluid].sum()
    solver.run(2000)
    fields = solver.macroscopic()
    assert abs(solver.populations()[:, params.fluid].sum() - mass0) < 1e-11
    ux = fields.u[0][params.fluid]
    assert np.isfinite(ux).all() and ux.min() > 0


# ---------------------------------------------------------------- CUDA source (CPU only)


@pytest.mark.parametrize("variant", VARIANTS)
def test_default_kernel_source_has_no_profile(variant):
    define = "#define TAU_PROFILE 1"
    assert define not in build_kernel_source(variant, "float32").splitlines()
    assert define in build_kernel_source(variant, "float32", tau_profile=True).splitlines()


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize(
    ("variant", "lattice_name"),
    [
        (v, lat)
        for lat in ("D2Q9", "D3Q19")
        for v in VARIANTS
        if not (lat == "D3Q19" and v in TWO_D_ONLY)
    ],
)
def test_profile_kernels_compile_and_take_one_more_argument(variant, lattice_name, dtype):
    """NVRTC only: the profile kernels have exactly one extra (pointer) parameter."""
    default = compile_to_ptx(build_kernel_source(variant, dtype, lattice=lattice_name))
    profiled = compile_to_ptx(
        build_kernel_source(variant, dtype, lattice=lattice_name, tau_profile=True)
    )
    kernels = ("aa_even", "aa_odd") if variant == "aa" else (f"stream_collide_{variant}",)
    for name in kernels:
        assert _param_count(profiled, name) == _param_count(default, name) + 1


def _param_count(ptx: str, kernel: str) -> int:
    start = ptx.index(f".entry {kernel}(")
    return ptx[start : ptx.index(")", start)].count(".param")


# ---------------------------------------------------------------- CUDA (GPU)

GPU_CASES = [(v, d) for d in (2, 3) for v in VARIANTS if not (d == 3 and v in TWO_D_ONLY)]


@pytest.mark.gpu
@pytest.mark.parametrize("collision", COLLISIONS)
@pytest.mark.parametrize(("variant", "d"), GPU_CASES)
def test_cuda_uniform_profile_is_bit_identical_to_scalar_tau(variant, d, collision):
    params = mixed_params("float64", collision, d)
    uniform = with_profile(params, np.full(params.nx, params.tau))
    scalar = run(params, f"cuda-{variant}", steps_for(variant))
    profiled = run(uniform, f"cuda-{variant}", steps_for(variant))
    np.testing.assert_array_equal(profiled.populations(), scalar.populations())


@pytest.mark.gpu
@pytest.mark.parametrize("collision", COLLISIONS)
@pytest.mark.parametrize(("variant", "d"), GPU_CASES)
def test_cuda_profile_matches_reference_float64(variant, d, collision):
    """Walls, a moving lid, an obstacle and a force; every column at its own tau."""
    params = mixed_params("float64", collision, d)
    params = with_profile(params, wavy_profile(params.nx))
    steps = steps_for(variant)
    reference, gpu = run(params, "numpy", steps), run(params, f"cuda-{variant}", steps)
    fluid = params.fluid
    diff = np.abs(reference.populations()[:, fluid] - gpu.populations()[:, fluid]).max()
    assert diff < 1e-13
    # The profile must matter: the same run at the bulk tau differs by far more.
    bulk = run(with_profile(params, None), f"cuda-{variant}", steps)
    assert np.abs(bulk.populations()[:, fluid] - gpu.populations()[:, fluid]).max() > 1e-6


@pytest.mark.gpu
@pytest.mark.parametrize("storage", [None, "float16s", "float16c"])
@pytest.mark.parametrize("variant", ["naive", "aa"])
def test_cuda_profile_with_float32_and_16_bit_storage_matches_reference(variant, storage):
    """One step pair from the same state: the GPU rounds like the reference (lockstep)."""
    params = dataclasses.replace(
        mixed_params("float32", "trt", 3), storage=storage, tau_profile_x=wavy_profile(24)
    )
    reference = make_solver(params, backend="numpy")
    gpu = make_solver(params, backend=f"cuda-{variant}")
    reference.initialize(*random_state(params))
    gpu.load_populations(reference.populations())
    reference.run(2)
    gpu.run(2)
    fluid = params.fluid
    diff = np.abs(reference.populations()[:, fluid] - gpu.populations()[:, fluid]).max()
    # Measured 4e-9 (float32), 2e-6 (16-bit, naive) and 4e-6 / 8e-6 (AA, float16c / s,
    # whose odd step rounds f* plus the lid's wall term; see tests/test_storage.py).
    assert diff < (1e-7 if storage is None else 1e-4), diff


@pytest.mark.gpu
@pytest.mark.parametrize("variant", ["naive", "aa"])
@pytest.mark.parametrize("d", [2, 3])
def test_cuda_profile_with_link_rules_and_ibm_matches_reference(variant, d):
    from tests.test_geometry_link_rules import bouzidi_params
    from tests.test_ibm import ibm_params

    for params in (bouzidi_params(d, "float64")[0], ibm_params(d, "float64")):
        params = with_profile(params, wavy_profile(params.nx))
        steps = steps_for(variant)
        reference, gpu = run(params, "numpy", steps), run(params, f"cuda-{variant}", steps)
        fluid = params.fluid
        diff = np.abs(reference.populations()[:, fluid] - gpu.populations()[:, fluid]).max()
        assert diff < 1e-13, diff


@pytest.mark.gpu
@pytest.mark.parametrize("variant", ["naive", "aa"])
def test_profile_kernels_keep_populations_in_registers(variant):
    params = SimulationParams(nx=16, ny=8, nz=8, tau=0.7, tau_profile_x=wavy_profile(16))
    resources = make_solver(params, backend=f"cuda-{variant}").kernel_resources()
    assert all(r["local_bytes"] == 0 for r in resources.values()), resources
