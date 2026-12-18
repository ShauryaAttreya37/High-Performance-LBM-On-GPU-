"""Collision (BGK/TRT/regularized + Guo forcing): conserve mass, inject exactly F per step."""

import numpy as np
import pytest

from lbm.backends.cuda_solver import VARIANTS, build_kernel_source
from lbm.collision import collide, pre_collision_moments
from lbm.equilibrium import equilibrium
from lbm.forcing import guo_source
from lbm.params import COLLISION_MODELS, SimulationParams
from tests.helpers import (
    ALL_LATTICES,
    SHAPES,
    compile_to_ptx,
    first_moments,
    random_macroscopic,
    random_populations,
)

BGK = SimulationParams(nx=1, ny=1, tau=0.8, collision="bgk").relaxation_rates
TRT = SimulationParams(nx=1, ny=1, tau=0.6, collision="trt").relaxation_rates
RATES = pytest.mark.parametrize("rates", [BGK, TRT], ids=["bgk", "trt"])


def no_force(vs):
    return (0.0,) * vs.d


def some_force(vs):
    return (2e-4, -1e-4, 5e-5)[: vs.d]


def split(vs, f):
    """Symmetric and antisymmetric parts: f+_i = (f_i + f_opp)/2, f-_i = (f_i - f_opp)/2."""
    f_opp = f[list(vs.opposite)]
    return 0.5 * (f + f_opp), 0.5 * (f - f_opp)


@ALL_LATTICES
@RATES
def test_conserves_mass_and_momentum_without_force(vs, rates):
    f = random_populations(vs)
    out = collide(vs, f, *rates, no_force(vs))
    np.testing.assert_allclose(out.sum(axis=0), f.sum(axis=0), atol=1e-15)
    for before, after in zip(first_moments(vs, f), first_moments(vs, out), strict=True):
        np.testing.assert_allclose(after, before, atol=1e-15)


@ALL_LATTICES
@RATES
def test_equilibrium_is_a_fixed_point(vs, rates):
    f = random_populations(vs, noise=0.0)
    np.testing.assert_allclose(collide(vs, f, *rates, no_force(vs)), f, atol=1e-15)


@ALL_LATTICES
@RATES
def test_force_adds_exactly_one_force_of_momentum(vs, rates):
    force = some_force(vs)
    f = random_populations(vs)
    out = collide(vs, f, *rates, force)
    np.testing.assert_allclose(out.sum(axis=0), f.sum(axis=0), atol=1e-15)
    moments = zip(first_moments(vs, f), first_moments(vs, out), force, strict=True)
    for before, after, f_a in moments:
        np.testing.assert_allclose(after - before, f_a, atol=1e-15)


@ALL_LATTICES
@RATES
def test_symmetric_and_antisymmetric_parts_relax_at_their_own_rates(vs, rates):
    omega_plus, omega_minus = rates
    f = random_populations(vs)
    drho, u = pre_collision_moments(vs, f, no_force(vs))
    feq_plus, feq_minus = split(vs, equilibrium(vs, drho, u))
    f_plus, f_minus = split(vs, f)
    out_plus, out_minus = split(vs, collide(vs, f, omega_plus, omega_minus, no_force(vs)))
    np.testing.assert_allclose(out_plus - feq_plus, (1 - omega_plus) * (f_plus - feq_plus))
    np.testing.assert_allclose(out_minus - feq_minus, (1 - omega_minus) * (f_minus - feq_minus))


@ALL_LATTICES
def test_pre_collision_velocity_includes_half_the_force(vs):
    force = some_force(vs)
    f = random_populations(vs)
    drho, u = pre_collision_moments(vs, f, force)
    rho = 1.0 + drho
    for u_a, j_a, f_a in zip(u, first_moments(vs, f), force, strict=True):
        np.testing.assert_allclose(u_a, (j_a + 0.5 * f_a) / rho)


@ALL_LATTICES
@RATES
def test_guo_source_has_zero_mass_and_scaled_force_momentum(vs, rates):
    omega_plus, omega_minus = rates
    force = some_force(vs)
    rng = np.random.default_rng(3)
    u = tuple(0.05 * rng.standard_normal(SHAPES[vs.d]) for _ in range(vs.d))
    source = guo_source(vs, u, force, omega_plus, omega_minus)
    np.testing.assert_allclose(source.sum(axis=0), 0.0, atol=1e-18)
    for s_a, f_a in zip(first_moments(vs, source), force, strict=True):
        np.testing.assert_allclose(s_a, (1 - 0.5 * omega_minus) * f_a, atol=1e-18)


@ALL_LATTICES
def test_float32_input_stays_float32(vs):
    f = random_populations(vs, dtype=np.float32)
    assert collide(vs, f, *TRT, some_force(vs)).dtype == np.float32


# ---------------------------------------------------------------- regularized collision
#
# The tests below build their Hermite projections from the velocity set alone
# (c, w, cs^2), independently of lbm.collision, so they check the code rather
# than repeat it.


def hermite2_populations(vs, pi):
    """n_i = w_i / (2 cs^4) (c_i c_i - cs^2 I) : pi for a symmetric tensor field pi[a][b]."""
    cs2 = vs.cs2
    terms = []
    for c_i, w_i in zip(vs.c, vs.w, strict=True):
        contraction = sum(
            (c_i[a] * c_i[b] - cs2 * (a == b)) * pi[a][b] for a in range(vs.d) for b in range(vs.d)
        )
        terms.append(w_i / (2 * cs2 * cs2) * contraction)
    return np.stack(terms)


def random_stress(vs, seed=5, scale=1e-3):
    """Random symmetric second-order tensor field, as nested lists pi[a][b]."""
    rng = np.random.default_rng(seed)
    shape = SHAPES[vs.d]
    pi = [[None] * vs.d for _ in range(vs.d)]
    for a in range(vs.d):
        for b in range(a, vs.d):
            pi[a][b] = pi[b][a] = scale * rng.standard_normal(shape)
    return pi


def ghost_component(vs, seed=9, scale=1e-3):
    """Random populations with every moment up to second order removed (a pure ghost mode).

    Projection in the weighted inner product sum_i a_i b_i / w_i, where the
    Hermite populations w_i H_n(c_i) are orthogonal: subtract the order 0, 1
    and 2 parts, w_i [m0 + c_i.m1 / cs^2 + H2_i : m2 / (2 cs^4)].
    """
    rng = np.random.default_rng(seed)
    g = scale * rng.standard_normal((vs.q, *SHAPES[vs.d]))
    c = vs.c_array.astype(float)
    w = vs.w_array.reshape(-1, *([1] * vs.d))
    m0 = g.sum(axis=0)
    m1 = [np.tensordot(c[:, a], g, axes=1) for a in range(vs.d)]
    m2 = [[np.tensordot(c[:, a] * c[:, b], g, axes=1) for b in range(vs.d)] for a in range(vs.d)]
    pi = [[m2[a][b] - vs.cs2 * m0 * (a == b) for b in range(vs.d)] for a in range(vs.d)]
    first = sum(np.multiply.outer(c[:, a], m1[a]) for a in range(vs.d)) / vs.cs2
    return g - w * (m0 + first) - hermite2_populations(vs, pi)


def hydrodynamic_populations(vs, force):
    """f whose non-equilibrium part lies in the order 1 and 2 Hermite space only.

    f = feq(rho, u) + n(pi) - (3/2) w_i c_i.F: the order-1 term is exactly the
    -F/2 of momentum that Guo's half-force shift leaves in f - feq, so the
    collision sees velocity u and f - feq = n(pi) - (3/2) w_i c_i.F.
    """
    drho, u = random_macroscopic(vs)
    first = sum(
        np.multiply.outer(vs.c_array[:, a] * vs.w_array, np.ones(SHAPES[vs.d])) * force[a]
        for a in range(vs.d)
    )
    return equilibrium(vs, drho, u) + hermite2_populations(vs, random_stress(vs)) - 1.5 * first


FORCES = pytest.mark.parametrize("forced", [False, True], ids=["unforced", "forced"])


def force_for(vs, forced):
    return some_force(vs) if forced else no_force(vs)


def regularized(vs, f, force, tau=0.8):
    omega = 1.0 / tau
    return collide(vs, f, omega, omega, force, regularized=True)


def bgk(vs, f, force, tau=0.8):
    omega = 1.0 / tau
    return collide(vs, f, omega, omega, force)


@ALL_LATTICES
def test_regularized_equals_bgk_on_second_order_non_equilibrium(vs):
    f = hydrodynamic_populations(vs, no_force(vs))
    np.testing.assert_allclose(
        regularized(vs, f, no_force(vs)), bgk(vs, f, no_force(vs)), atol=1e-14
    )


@ALL_LATTICES
def test_regularized_equals_bgk_with_force_on_hydrodynamic_non_equilibrium(vs):
    """With Guo forcing the two must still agree when f - feq has no ghost part.

    This pins the force treatment: the correction of Pi^(1) by (uF + Fu)/2
    must be paired with a source of momentum F/2 (Guo's term at omega = 1),
    otherwise mass, momentum or stress after the collision differ from BGK.
    """
    force = some_force(vs)
    f = hydrodynamic_populations(vs, force)
    np.testing.assert_allclose(regularized(vs, f, force), bgk(vs, f, force), atol=1e-14)


@ALL_LATTICES
@FORCES
def test_regularized_filters_ghost_modes(vs, forced):
    force = force_for(vs, forced)
    f = random_populations(vs)
    ghost = ghost_component(vs)
    assert np.abs(bgk(vs, f + ghost, force) - bgk(vs, f, force)).max() > 1e-5
    np.testing.assert_allclose(
        regularized(vs, f + ghost, force), regularized(vs, f, force), atol=1e-15
    )


@ALL_LATTICES
@FORCES
def test_regularized_conserves_mass_and_adds_exactly_one_force(vs, forced):
    force = force_for(vs, forced)
    f = random_populations(vs)
    out = regularized(vs, f, force)
    np.testing.assert_allclose(out.sum(axis=0), f.sum(axis=0), atol=1e-15)
    moments = zip(first_moments(vs, f), first_moments(vs, out), force, strict=True)
    for before, after, f_a in moments:
        np.testing.assert_allclose(after - before, f_a, atol=1e-15)


@ALL_LATTICES
def test_regularized_keeps_equilibrium_fixed(vs):
    f = random_populations(vs, noise=0.0)
    np.testing.assert_allclose(regularized(vs, f, no_force(vs)), f, atol=1e-15)


@ALL_LATTICES
def test_regularized_float32_input_stays_float32(vs):
    f = random_populations(vs, dtype=np.float32)
    assert regularized(vs, f, some_force(vs)).dtype == np.float32


def test_params_accepts_regularized():
    params = SimulationParams(nx=4, ny=4, tau=0.6, collision="regularized")
    assert "regularized" in COLLISION_MODELS
    assert params.relaxation_rates == (1.0 / 0.6, 1.0 / 0.6)


def test_reference_solver_steps_with_the_regularized_collision():
    """One ReferenceSolver step on a periodic grid is pull-stream then collide(regularized)."""
    from lbm.backends import make_solver
    from lbm.streaming import pull_stream

    params = SimulationParams(
        nx=7, ny=5, tau=0.6, collision="regularized", force=(2e-4, -1e-4), dtype="float64"
    )
    solver = make_solver(params, backend="numpy")
    f = random_populations(params.lattice)
    solver.load_populations(f)
    solver.run(1)
    omega = 1.0 / params.tau
    expected = collide(
        params.lattice, pull_stream(params.lattice, f), omega, omega, params.force, regularized=True
    )
    np.testing.assert_allclose(solver.populations(), expected, atol=1e-16)


# ---------------------------------------------------------------- regularized kernels


@pytest.mark.parametrize("variant", VARIANTS)
def test_regularized_kernel_source_defines_the_switch(variant):
    def defines(collision):
        source = build_kernel_source(variant, "float32", collision=collision)
        return "#define COLLISION_REGULARIZED 1" in source.splitlines()

    assert defines("regularized")
    assert not defines("bgk") and not defines("trt")


def test_unknown_kernel_collision_is_rejected():
    with pytest.raises(ValueError, match="collision"):
        build_kernel_source("naive", "float32", collision="mrt")


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize(
    ("variant", "lattice_name"),
    [("naive", "D2Q9"), ("tiled", "D2Q9"), ("aa", "D2Q9"), ("naive", "D3Q19"), ("aa", "D3Q19")],
)
def test_regularized_kernels_compile_with_nvrtc(variant, lattice_name, dtype):
    source = build_kernel_source(variant, dtype, lattice=lattice_name, collision="regularized")
    assert ".entry" in compile_to_ptx(source)


def regularized_pair(dtype, d, variant, storage=None):
    """Reference and GPU solver on the mixed test geometry after 40 regularized steps."""
    from dataclasses import replace

    from tests.test_cuda_backend import mixed_params, run_pair

    params = replace(mixed_params(dtype, "regularized", d), storage=storage)
    return params, *run_pair(params, f"cuda-{variant}")


GPU_REGULARIZED = [("naive", 2), ("aa", 2), ("naive", 3), ("aa", 3)]


@pytest.mark.gpu
@pytest.mark.parametrize(("variant", "d"), GPU_REGULARIZED)
def test_cuda_regularized_matches_reference(variant, d):
    """float64: GPU and NumPy agree to round-off after 40 steps (moving wall, obstacle, force)."""
    params, reference, gpu = regularized_pair("float64", d, variant)
    fluid = params.fluid
    diff = np.abs(reference.populations()[:, fluid] - gpu.populations()[:, fluid]).max()
    assert diff < 1e-13


@pytest.mark.gpu
@pytest.mark.parametrize(("variant", "d"), [("naive", 2), ("aa", 3)])
@pytest.mark.parametrize("storage", [None, "float16c"], ids=["float32", "float16c"])
def test_cuda_regularized_runs_in_float32_and_16bit_storage(variant, d, storage):
    """The regularization lives in registers, so every storage format gets it unchanged.

    float32: the free runs agree to a few ulps (same bound as the TRT test).
    float16c: rounding noise of the 16-bit store accumulates; the bound is the
    one ``test_storage`` uses for TRT, and the GPU state must be decoded codes.
    """
    from lbm.storage import quantize

    params, reference, gpu = regularized_pair("float32", d, variant, storage)
    expected, actual = (s.populations()[:, params.fluid] for s in (reference, gpu))
    assert np.isfinite(actual).all()
    if storage is None:
        assert np.abs(actual - expected).max() < 1e-7
    else:
        np.testing.assert_array_equal(quantize(actual, storage), actual)
        assert np.abs(actual - expected).max() < 1e-3


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("variant", ["naive", "aa"])
def test_cuda_regularized_d3q19_keeps_populations_in_registers(variant, dtype):
    from lbm.backends.cuda_solver import CudaSolver

    params = SimulationParams(nx=8, ny=8, nz=8, tau=0.6, collision="regularized", dtype=dtype)
    for name, resources in CudaSolver(params, variant=variant).kernel_resources().items():
        assert resources["local_bytes"] == 0, f"{name} spills to local memory"
