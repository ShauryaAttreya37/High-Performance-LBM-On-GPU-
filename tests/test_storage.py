"""16-bit population storage: codecs, parameters, reference emulation, GPU agreement.

The CPU tests pin down the two number formats (``lbm.storage``) and the
``SimulationParams.storage`` contract. The GPU tests check that the device
codec in ``kernels/storage.cuh`` is bit-for-bit the NumPy one, and that every
CUDA variant run with 16-bit storage tracks the reference solver, which
emulates the storage by rounding its state through the same format.
"""

import numpy as np
import pytest

from lbm import SimulationParams, make_solver
from lbm.params import STORAGE_FORMATS
from lbm.storage import decode, encode, quantize

FORMATS = list(STORAGE_FORMATS)
RELATIVE_ERROR = {"float16s": 2.0**-11, "float16c": 2.0**-12}
"""Half an ulp relative to the value: 11 and 12 significant bits."""


def random_signed(n=200_000, seed=0, low=1e-4, high=0.5):
    """Log-uniform magnitudes in [low, high] with random signs, as float32."""
    rng = np.random.default_rng(seed)
    magnitude = np.exp(rng.uniform(np.log(low), np.log(high), n))
    return (magnitude * rng.choice([-1.0, 1.0], n)).astype(np.float32)


# ---------------------------------------------------------------- codecs


@pytest.mark.parametrize("fmt", FORMATS)
def test_round_trip_relative_error(fmt):
    x = random_signed()
    codes = encode(x, fmt)
    assert codes.dtype == np.uint16
    back = decode(codes, fmt)
    assert back.dtype == np.float32
    relative = np.abs(back.astype(np.float64) - x) / np.abs(x)
    assert relative.max() <= RELATIVE_ERROR[fmt]


@pytest.mark.parametrize("fmt", FORMATS)
def test_zero_and_sign_symmetry(fmt):
    assert decode(encode(np.float32(0.0), fmt), fmt) == 0.0
    x = random_signed(10_000, seed=1, low=1e-9, high=1.5)
    np.testing.assert_array_equal(decode(encode(-x, fmt), fmt), -decode(encode(x, fmt), fmt))


@pytest.mark.parametrize("fmt", FORMATS)
def test_max_shifted_population_is_finite(fmt):
    x = np.array([1.0, -1.0], dtype=np.float32)
    np.testing.assert_array_equal(decode(encode(x, fmt), fmt), x)


@pytest.mark.parametrize("fmt", FORMATS)
def test_quantize_is_idempotent(fmt):
    x = random_signed(10_000, seed=2, low=1e-12, high=1.9)
    once = quantize(x, fmt)
    np.testing.assert_array_equal(quantize(once, fmt), once)


@pytest.mark.parametrize("fmt", FORMATS)
def test_overflow_and_nan_decode_to_non_finite(fmt):
    """Out-of-range values must not wrap to a finite number: the watchdog needs to see them."""
    x = np.array([5.0, -5.0, np.inf, np.nan], dtype=np.float32)
    assert not np.isfinite(decode(encode(x, fmt), fmt)).any()


def test_float16c_rounds_ties_to_even():
    # 1 + 2^-12 lies halfway between 1 and 1 + 2^-11 (11 mantissa bits): rounds down to even.
    # 1 + 3 * 2^-12 lies halfway between 1 + 2^-11 and 1 + 2^-10: rounds up to even.
    x = np.array([1 + 2.0**-12, 1 + 3 * 2.0**-12], dtype=np.float32)
    np.testing.assert_array_equal(decode(encode(x, "float16c"), "float16c"), [1.0, 1 + 2.0**-10])


def test_unknown_format_is_rejected():
    with pytest.raises(ValueError, match="storage"):
        encode(np.zeros(3, dtype=np.float32), "bfloat16")


# ---------------------------------------------------------------- params


def test_storage_requires_float32():
    with pytest.raises(ValueError, match="float32"):
        SimulationParams(nx=4, ny=4, tau=0.8, dtype="float64", storage="float16s")


def test_unknown_storage_rejected():
    with pytest.raises(ValueError, match="storage"):
        SimulationParams(nx=4, ny=4, tau=0.8, storage="float8")


def test_storage_bytes():
    assert SimulationParams(nx=4, ny=4, tau=0.8).storage_bytes == 4
    assert SimulationParams(nx=4, ny=4, tau=0.8, dtype="float64").storage_bytes == 8
    for fmt in FORMATS:
        params = SimulationParams(nx=4, ny=4, tau=0.8, storage=fmt)
        assert params.storage == fmt and params.storage_bytes == 2
    assert SimulationParams(nx=4, ny=4, tau=0.8).storage is None


# ---------------------------------------------------------------- reference emulation


def cavity_params(n=30, storage="float16s", lid_velocity=0.1):
    """Lid-driven cavity of n x n fluid nodes (plus one wall layer)."""
    from lbm.boundaries import cavity_walls

    solid, wall = cavity_walls(n=n, lid_velocity=lid_velocity)
    return SimulationParams(
        nx=n + 2, ny=n + 2, tau=0.6, solid=solid, wall_velocity=wall, storage=storage
    )


@pytest.mark.parametrize("fmt", FORMATS)
def test_reference_state_is_representable(fmt):
    """The reference rounds its state through the format, as a GPU storing 16 bits must."""
    solver = make_solver(cavity_params(storage=fmt), backend="numpy")
    solver.run(10)
    f = solver.populations()
    assert f.dtype == np.float32
    np.testing.assert_array_equal(encode(decode(encode(f, fmt), fmt), fmt), encode(f, fmt))
    np.testing.assert_array_equal(quantize(f, fmt), f)
    assert np.any(f != 0.0), "the lid must have set the fluid in motion"


# ---------------------------------------------------------------- GPU: device codec

CODEC_KERNEL = r"""
extern "C" __global__ void codec(const float* x, store_t* codes, int n,
                                 const store_t* all, float* decoded, int m)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) store_pop(codes, i, x[i]);
    if (i < m) decoded[i] = load_pop(all, i);
}
"""


def codec_inputs(fmt):
    """float32 values that probe every rounding path of ``encode``.

    Random magnitudes over the whole range, every tie between two neighbouring
    codes (exact in float32: they need one bit more than the 16-bit format),
    the values just beside each tie, and the special values.
    """
    rng = np.random.default_rng(3)
    spread = np.exp(rng.uniform(np.log(1e-14), np.log(8.0), 200_000)) * rng.choice([-1, 1], 200_000)
    codes = np.arange(0x8000, dtype=np.uint16)
    values = decode(codes, fmt).astype(np.float64)
    values = values[np.isfinite(values)]
    ties = ((values[:-1] + values[1:]) / 2).astype(np.float32)
    beside = np.concatenate([np.nextafter(ties, np.float32(0)), np.nextafter(ties, np.float32(9))])
    tiny = np.float32(np.finfo(np.float32).smallest_subnormal)
    special = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 2.0, 1.9995, tiny, -tiny])
    parts = [spread, ties, beside, special, values]
    x = np.concatenate([np.asarray(p, dtype=np.float32) for p in parts])
    return np.concatenate([x, -x])


def assert_same_codes(device, host, x, fmt):
    """Identical codes for every non-NaN input; NaN inputs give NaN codes on both sides.

    GPU arithmetic replaces any NaN by one canonical NaN, so the sign and
    payload of a NaN code are not part of the contract.
    """
    nan = np.isnan(x)
    np.testing.assert_array_equal(device[~nan], host[~nan])
    assert np.isnan(decode(device[nan], fmt)).all() and np.isnan(decode(host[nan], fmt)).all()


@pytest.mark.gpu
@pytest.mark.parametrize("fmt", FORMATS)
def test_device_codec_matches_numpy_bit_for_bit(fmt):
    import cupy as cp

    from lbm.backends.cuda_solver import storage_source

    source = "typedef float real_t;\n" + storage_source(fmt) + CODEC_KERNEL
    kernel = cp.RawModule(code=source, options=("--std=c++17",)).get_function("codec")
    x = codec_inputs(fmt)
    every_code = np.arange(1 << 16, dtype=np.uint16)
    n, m = len(x), len(every_code)
    codes = cp.zeros(n, dtype=cp.uint16)
    decoded = cp.zeros(m, dtype=cp.float32)
    threads = 256
    blocks = (max(n, m) + threads - 1) // threads
    kernel(
        (blocks,),
        (threads,),
        (cp.asarray(x), codes, np.int32(n), cp.asarray(every_code), decoded, np.int32(m)),
    )
    assert_same_codes(codes.get(), encode(x, fmt), x, fmt)
    host = decode(every_code, fmt)
    device = decoded.get()
    np.testing.assert_array_equal(device, host)  # NaN == NaN here
    signed = ~np.isnan(host)  # signs of zeros must agree; NaN signs need not
    np.testing.assert_array_equal(np.signbit(device[signed]), np.signbit(host[signed]))


@pytest.mark.gpu
@pytest.mark.parametrize("fmt", FORMATS)
def test_cupy_codec_matches_numpy(fmt):
    """``lbm.storage`` itself on CuPy arrays (used to initialise and read back GPU state)."""
    import cupy as cp

    x = codec_inputs(fmt)
    assert_same_codes(encode(cp.asarray(x), fmt, cp).get(), encode(x, fmt), x, fmt)
    every_code = np.arange(1 << 16, dtype=np.uint16)
    np.testing.assert_array_equal(
        decode(cp.asarray(every_code), fmt, cp).get(), decode(every_code, fmt)
    )


# ---------------------------------------------------------------- GPU: solver equivalence

EQUIVALENCE_STEPS = 101
"""Odd, so a two-lattice run ends on the other buffer than it started on.
The AA variant advances in pairs (odd + even kernel) and runs 102 steps."""
ULP_TOLERANCE = 2
MATCHING_FRACTION = 0.999
MAX_DIFFERENCE = 1e-3


def lid_cavity(storage):
    """64 x 64 grid, lid at u = 0.1: moving-wall bounce-back in every variant."""
    return cavity_params(n=62, storage=storage, lid_velocity=0.1), {}


def bouzidi_cylinder(storage):
    """Channel with a Zou-He inlet and outlet and a Bouzidi cylinder: every link-rule path."""
    from lbm.geometry import circle, voxelize, wall_links
    from lbm.lattice import D2Q9
    from lbm.link_rules import LinkRules, bouzidi_rules
    from lbm.open_boundaries import open_channel

    nx, ny, u_max = 80, 34, 0.05
    solid = np.zeros((ny, nx), dtype=bool)
    solid[0, :] = solid[-1, :] = True
    body = circle(20.3, 16.6, 5.2)
    solid |= voxelize(body, solid.shape)
    y = np.arange(ny) - 0.5
    height = ny - 2
    profile = np.clip(4.0 * u_max * y * (height - y) / height**2, 0.0, None)
    solid, open_rules = open_channel(D2Q9, solid, np.stack([profile, np.zeros(ny)]))
    rules = LinkRules.concat(open_rules, bouzidi_rules(D2Q9, wall_links(D2Q9, body, solid), solid))
    params = SimulationParams(
        nx=nx, ny=ny, tau=0.56, collision="trt", solid=solid, link_rules=rules, storage=storage
    )
    ux = np.where(solid, 0.0, profile[:, None])
    return params, {"ux": ux}


def forced_duct(storage):
    """3D square duct 24 x 16 x 16, periodic in x, driven by a body force."""
    from lbm.boundaries import channel_walls

    solid = channel_walls(24, 16, 16)
    solid[0] = solid[-1] = True
    params = SimulationParams(
        nx=24,
        ny=16,
        nz=16,
        tau=0.7,
        collision="trt",
        force=(2e-5, 0.0, 0.0),
        solid=solid,
        storage=storage,
    )
    return params, {}


def immersed_cylinder(storage):
    """Periodic channel with an IBM cylinder: the IBM pre-pass must read decoded populations."""
    from lbm.boundaries import channel_walls
    from lbm.geometry import circle
    from lbm.ibm import ImmersedBoundary

    params = SimulationParams(
        nx=64,
        ny=34,
        tau=0.6,
        collision="trt",
        force=(1e-5, 0.0),
        solid=channel_walls(64, 34),
        immersed=ImmersedBoundary.from_ball(circle(20.0, 16.5, 5.0)),
        storage=storage,
    )
    return params, {}


CASES = {
    "lid_cavity": lid_cavity,
    "bouzidi_cylinder": bouzidi_cylinder,
    "forced_duct": forced_duct,
    "immersed_cylinder": immersed_cylinder,
}


def equivalence_cases():
    for case in CASES:
        d = 3 if case == "forced_duct" else 2
        for variant in ("naive", "tiled", "aa"):
            if variant == "tiled" and d == 3:
                continue
            for fmt in FORMATS:
                yield pytest.param(case, variant, fmt, id=f"{case}-{variant}-{fmt}")


def ulp_distance(a, b, fmt):
    """Distance in code steps between the 16-bit codes of ``a`` and ``b`` (sign-magnitude)."""

    def ordinal(x):
        code = encode(x, fmt).astype(np.int64)
        return np.where(code & 0x8000, -(code & 0x7FFF), code)

    return np.abs(ordinal(a) - ordinal(b))


def moving_wall_neighbours(params):
    """Fluid nodes (flat, in ``params.fluid`` order) with a moving solid neighbour."""
    from lbm.geometry import neighbour_index

    moving = np.abs(params.wall_velocity).sum(axis=0).ravel() > 0
    nodes = np.flatnonzero(params.fluid.ravel())
    near = np.zeros(len(nodes), dtype=bool)
    for c in params.lattice.c:
        near |= moving[neighbour_index(nodes, c, params.shape)]
    return near


def wall_link_bound(params, expected, fmt):
    """Largest |GPU - reference| allowed at AA nodes next to a moving wall, after one step pair.

    The AA odd step stores q(f* + t) with t = 6 w (c . u_w), where the
    reference adds t to q(f*). Each rounding is off by at most half an ulp,
    i.e. RELATIVE_ERROR times the magnitude rounded, and the largest magnitude
    in play is M = max|f*| + max|t|. So the even step starts from inputs that
    differ by <= 2 RELATIVE_ERROR M (one rounding on each side). The collision
    passes such an input error on to the outputs with a gain of order one, and
    both sides round their outputs once more (<= 2 RELATIVE_ERROR M). That
    gives 4 RELATIVE_ERROR M: ~1.4e-4 (float16s) and ~6.8e-5 (float16c) for
    the 0.1 lid (M ~ 0.07). Measured: 1.5e-5 and 7.6e-6. Twice the rounding,
    a wrong scale or a lost bit on the wall-term store would break it.
    """
    lattice = params.lattice
    wall_speed = np.abs(params.wall_velocity).max()
    term = max(
        6.0 * w * np.abs(c).sum() * wall_speed for w, c in zip(lattice.w, lattice.c, strict=True)
    )
    magnitude = np.abs(expected).max() + term
    return 4.0 * RELATIVE_ERROR[fmt] * magnitude


def run_pair(case, variant, fmt):
    """Reference and GPU solver for one case, both initialised; and the step group size."""
    params, initial = CASES[case](fmt)
    solvers = [make_solver(params, backend=b) for b in ("numpy", f"cuda-{variant}")]
    for solver in solvers:
        solver.initialize(**initial)
    return params, *solvers, (2 if variant == "aa" else 1)


@pytest.mark.gpu
@pytest.mark.parametrize(("case", "variant", "fmt"), list(equivalence_cases()))
def test_gpu_16bit_step_matches_reference(case, variant, fmt):
    """Every step of the GPU, started from the reference state, rounds like the reference.

    Lockstep: before each step (each odd + even pair for AA) the GPU gets the
    reference state, so the comparison isolates what one step does. Comparing
    two free runs instead measures how fast rounding noise accumulates (see
    the next test): any float32 difference, e.g. FMA contraction, eventually
    flips one rounding decision; from then on both runs add independent
    rounding errors of half an ulp per step, which random-walk to ~10 ulps in
    100 steps (measured: 87 % of entries within 2 ulps, lid cavity, naive).

    AA with a moving wall keeps one deliberate difference: its odd step
    stores the reflected value *with* the wall term, so 16-bit storage rounds
    f* + 6 w (c.u_w) instead of f*, an error up to an ulp of |f* + wall term|
    (~3e-5 for u_lid = 0.1). That only touches nodes next to the lid, which
    are exempt from the ulp count and held to a bound derived from the
    format instead (see ``wall_link_bound``).
    """
    params, reference, gpu, group = run_pair(case, variant, fmt)
    fluid = params.fluid
    exempt = moving_wall_neighbours(params) if variant == "aa" else np.zeros(fluid.sum(), bool)
    worst = 0.0
    for _ in range(-(-EQUIVALENCE_STEPS // group)):
        gpu.load_populations(reference.populations())
        reference.run(group)
        gpu.run(group)
        expected, actual = reference.populations()[:, fluid], gpu.populations()[:, fluid]
        worst = max(worst, float(np.abs(actual - expected).max()))
        if exempt.any():
            near_wall = np.abs(actual - expected)[:, exempt].max()
            assert near_wall <= wall_link_bound(params, expected[:, exempt], fmt), near_wall
    assert np.isfinite(actual).all()
    np.testing.assert_array_equal(quantize(actual, fmt), actual)  # decoded 16-bit codes
    within = ulp_distance(actual[:, ~exempt], expected[:, ~exempt], fmt) <= ULP_TOLERANCE
    assert within.mean() >= MATCHING_FRACTION, f"only {within.mean():.5f} within 2 ulp"
    assert worst <= MAX_DIFFERENCE


@pytest.mark.gpu
@pytest.mark.parametrize(("case", "variant", "fmt"), list(equivalence_cases()))
def test_gpu_16bit_free_run_stays_close_to_reference(case, variant, fmt):
    """101 independent steps: rounding noise accumulates but stays far below 1e-3.

    Measured max |diff| (lid cavity, naive): 3.1e-5 float16s, 1.5e-5 float16c,
    against 2.6e-8 for float32 storage.
    """
    params, reference, gpu, group = run_pair(case, variant, fmt)
    steps = EQUIVALENCE_STEPS + EQUIVALENCE_STEPS % group
    reference.run(steps)
    gpu.run(steps)
    expected, actual = (s.populations()[:, params.fluid] for s in (reference, gpu))
    assert np.abs(actual - expected).max() <= MAX_DIFFERENCE


@pytest.mark.gpu
def test_lattice_bytes_halves():
    sizes = {"nx": 16, "ny": 12, "nz": 8, "tau": 0.8}
    for backend in ("cuda-naive", "cuda-aa"):
        full = make_solver(SimulationParams(**sizes), backend=backend)
        half = make_solver(SimulationParams(**sizes, storage="float16s"), backend=backend)
        assert half.lattice_bytes * 2 == full.lattice_bytes
        assert half._f.dtype == np.uint16 and half._f.nbytes * 2 == full._f.nbytes


# ---------------------------------------------------------------- GPU: accuracy (slow)

ACCURACY_BACKEND = "cuda-aa"
"""The production variant: one lattice, so 16-bit storage gives the smallest footprint."""


def poiseuille_error(storage, backend=ACCURACY_BACKEND, height=16, tau=0.8, u_max=0.01):
    """Relative L2 error of a force-driven channel after ~25 viscous decay times.

    Same set-up as ``lbm.cases.poiseuille`` (TRT, Lambda = 3/16, exact to
    round-off in float64), so every bit of error left is storage round-off.
    A fixed run length replaces the steady-state test there: with 16-bit
    storage the change per check interval stalls at the rounding level.
    """
    from lbm.boundaries import channel_walls
    from lbm.cases.poiseuille import exact_profile

    nu = (tau - 0.5) / 3.0
    force = 8.0 * nu * u_max / height**2
    ny = height + 2
    params = SimulationParams(
        nx=4,
        ny=ny,
        tau=tau,
        collision="trt",
        force=(force, 0.0),
        solid=channel_walls(4, ny),
        dtype="float32",
        storage=storage,
    )
    solver = make_solver(params, backend=backend)
    decay_time = height**2 / (np.pi**2 * nu)
    solver.run(2 * round(12.5 * decay_time))
    u = solver.macroscopic().ux[1:-1, :].mean(axis=1)
    y = np.arange(1, ny - 1) - 0.5
    exact = exact_profile(y, height, force, nu)
    return float(np.linalg.norm(u - exact) / np.linalg.norm(exact))


def taylor_green_viscosity(storage, backend=ACCURACY_BACKEND, n=64, tau=0.8, samples=11):
    """Viscosity fitted to the kinetic-energy decay E(t) ~ exp(-4 nu k^2 t), over one decay time.

    U = 0.02 * 32 / n (the diffusive scaling of ``lbm.cases.taylor_green``).
    Returns (fitted nu, nominal nu).
    """
    from lbm.cases.taylor_green import exact_fields
    from lbm.diagnostics import kinetic_energy

    nu = (tau - 0.5) / 3.0
    k = 2.0 * np.pi / n
    interval = 2 * round(1.0 / (2.0 * nu * k * k) / (2 * (samples - 1)))
    params = SimulationParams(
        nx=n, ny=n, tau=tau, collision="trt", dtype="float32", storage=storage
    )
    solver = make_solver(params, backend=backend)
    solver.initialize(*exact_fields(n, 0.02 * 32 / n, nu, 0.0))
    times, log_energy = [], []
    for sample in range(samples):
        if sample:
            solver.run(interval)
        fields = solver.macroscopic()
        times.append(solver.time_step)
        log_energy.append(np.log(kinetic_energy(fields.rho, fields.ux, fields.uy)))
    slope = np.polyfit(times, log_energy, 1)[0]
    return -slope / (4.0 * k * k), nu


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("fmt", FORMATS)
def test_poiseuille_profile_float16(fmt):
    """16-bit storage leaves a *stagnation* error in slow steady flows.

    Near steady state each step changes a population by less than half an
    ulp of the format, so rounding returns the old value and the run stops at
    a fixed point of the rounded map instead of the true steady state. The
    remaining error is set by ulp / (viscous relaxation rate per step), i.e.
    it grows like H^2 / nu and does not depend on the velocity. Measured
    relative L2 errors (cuda-aa, TRT, ~12.5 viscous decay times from rest):

        H   tau   u_max  H^2/nu   float32   float16s  float16c
         8  1.0   0.05     384    1.5e-6    5.4e-3    3.9e-3     <- tested
         8  0.8   0.01     640    2.2e-6    1.0e-2    5.3e-3
        16  1.5   0.01     768    2.8e-6    8.1e-3    3.6e-3
        16  0.8   0.01    2560    1.7e-5    3.5e-2    2.0e-2
        16  0.8   0.05    2560    7.1e-7    3.6e-2    1.6e-2
        16  0.6   0.01    7680    1.6e-5    9.6e-2    4.3e-2
        32  0.8   0.01   10240    2.3e-5    1.2e-1    5.6e-2

    So the 1e-2 bound holds for H^2 / nu <~ 700; float16c (one more bit) is
    about twice as accurate as float16s.
    """
    assert poiseuille_error(fmt, height=8, tau=1.0, u_max=0.05) < 1e-2


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("fmt", FORMATS)
def test_taylor_green_decay_float16(fmt):
    """Unsteady flow has no stagnation problem: the decay keeps every population moving.

    Measured nu_fit / nu - 1 (cuda-aa, TRT, N = 64, tau = 0.8, U = 0.01, one
    decay time, 11 samples): float32 storage +4.1e-4, float16s -1.9e-4,
    float16c +5.1e-4 (the float32 value is the scheme's own discretisation
    error; 16-bit storage adds no measurable bias).
    """
    fitted, nominal = taylor_green_viscosity(fmt)
    assert fitted == pytest.approx(nominal, rel=1e-2)


# ---------------------------------------------------------------- solver plumbing


@pytest.mark.parametrize("fmt", [None, *FORMATS])
def test_load_populations_round_trips_through_storage(fmt):
    solver = make_solver(cavity_params(n=6, storage=fmt), backend="numpy")
    f = random_signed(solver.populations().size, seed=4, high=0.1).reshape(
        solver.populations().shape
    )
    solver.load_populations(f)
    expected = f if fmt is None else quantize(f, fmt)
    np.testing.assert_array_equal(solver.populations(), expected)
    f[:] = 0.0  # the solver keeps its own copy
    assert np.any(solver.populations() != 0.0)
    with pytest.raises(ValueError, match="shape"):
        solver.load_populations(f[:, 1:])


STORAGE_COMPILE_CASES = [
    (variant, lattice_name, fmt)
    for lattice_name in ("D2Q9", "D3Q19")
    for variant in ("naive", "tiled", "aa")
    for fmt in FORMATS
    if not (lattice_name == "D3Q19" and variant == "tiled")
]


@pytest.mark.parametrize(("variant", "lattice_name", "fmt"), STORAGE_COMPILE_CASES)
def test_16bit_kernels_compile_with_nvrtc(variant, lattice_name, fmt):
    """NVRTC needs no GPU: CI catches syntax errors in the 16-bit paths without one."""
    from lbm.backends.cuda_solver import build_kernel_source, build_rules_source
    from tests.helpers import compile_to_ptx

    source = build_kernel_source(variant, "float32", lattice=lattice_name, storage=fmt)
    assert f"#define STORAGE_{fmt.upper()}" in source
    ptx = compile_to_ptx(source)
    assert ".u16" in ptx  # populations really are loaded / stored as 16-bit words
    assert ".entry rules_write(" in compile_to_ptx(build_rules_source("float32", fmt))


def test_16bit_storage_refuses_float64_kernels():
    from lbm.backends.cuda_solver import build_kernel_source
    from tests.helpers import compile_to_ptx

    with pytest.raises(AssertionError, match="float32"):
        compile_to_ptx(build_kernel_source("naive", "float64", storage="float16s"))


@pytest.mark.gpu
@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize(
    ("variant", "d"), [("naive", 2), ("tiled", 2), ("aa", 2), ("naive", 3), ("aa", 3)]
)
def test_16bit_kernels_keep_populations_in_registers(variant, d, fmt):
    sizes = {"nx": 8, "ny": 8} | ({"nz": 8} if d == 3 else {})
    solver = make_solver(SimulationParams(**sizes, tau=0.8, storage=fmt), backend=f"cuda-{variant}")
    for name, resources in solver.kernel_resources().items():
        assert resources["local_bytes"] == 0, f"{name} spills to local memory"


# ---------------------------------------------------------------- GPU: memory footprint

TRANSIENT_FRACTION = 0.2
"""Device memory a call may allocate beyond the solver's resident arrays, as a fraction
of the population buffers (``lattice_bytes``)."""


def transient_bytes(action):
    """High-water mark of extra device memory while ``action`` runs (CuPy memory pool).

    The pool only grows when no cached free block fits a request, so its growth
    while ``action`` runs bounds the extra memory the action needed at its peak.
    Earlier tests can leave free fragments that ``free_all_blocks`` cannot
    release; measuring growth of the pool, not ``used_bytes``, ignores them.
    """
    import gc

    import cupy as cp

    gc.collect()
    pool = cp.get_default_memory_pool()
    pool.free_all_blocks()
    before = pool.total_bytes()
    action()
    return pool.total_bytes() - before


@pytest.mark.gpu
@pytest.mark.parametrize("storage", [None, *FORMATS])
@pytest.mark.parametrize("variant", ["naive", "aa"])
def test_run_and_diagnostics_need_no_lattice_sized_temporaries(variant, storage):
    """Health check, rho/u read-back and populations() must not copy the lattice.

    Before: a reordered, decoded full copy per health check cost (bytes/node,
    D3Q19 AA) 80 for float32, 228 for float16s, 608 for float16c, on top of
    a 76 / 38 / 38 byte lattice, so 16-bit storage saved no memory at all.
    Measured now: 0 for run() and populations(), ~1.3 for macroscopic().
    """
    from lbm.boundaries import channel_walls

    nx, ny, nz = 128, 64, 64
    params = SimulationParams(
        nx=nx,
        ny=ny,
        nz=nz,
        tau=0.6,
        force=(1e-6, 0.0, 0.0),
        solid=channel_walls(nx, ny, nz),
        storage=storage,
    )
    solver = make_solver(params, backend=f"cuda-{variant}")
    budget = TRANSIENT_FRACTION * solver.lattice_bytes
    assert transient_bytes(lambda: solver.run(4, check_every=2)) <= budget
    assert transient_bytes(solver.macroscopic) <= budget
    assert transient_bytes(solver.populations) <= budget


@pytest.mark.gpu
def test_reinitialize_of_a_two_buffer_solver_needs_no_extra_lattice():
    """Re-``initialize()`` must free the last block's temporaries before copying f.

    Before: they stayed alive across ``self._f.copy()``, which then could not
    reuse the freed buffer and grew the pool by one lattice (76 B/node here).
    Cases such as taylor_green and beltrami re-initialise after ``make_solver``.
    """
    params = SimulationParams(nx=128, ny=64, nz=64, tau=0.6)
    solver = make_solver(params, backend="cuda-naive")
    solver.initialize()
    budget = TRANSIENT_FRACTION * solver.lattice_bytes
    assert transient_bytes(lambda: solver.initialize(ux=0.01)) <= budget


@pytest.mark.gpu
@pytest.mark.parametrize("storage", [None, *FORMATS])
@pytest.mark.parametrize("variant", ["naive", "aa"])
def test_gpu_watchdog_reports_first_bad_node(variant, storage):
    from lbm.solver import SimulationDiverged

    params = SimulationParams(nx=12, ny=10, nz=6, tau=0.8, storage=storage)
    solver = make_solver(params, backend=f"cuda-{variant}")
    f = solver.populations()
    f[3, 4, 5, 6] = np.nan  # node (z, y, x) = (4, 5, 6) and nothing earlier in memory order
    f[:, 4, 6, 1] = -0.5  # a later node with rho <= 0
    solver.load_populations(f)
    with pytest.raises(SimulationDiverged, match="non-finite") as info:
        solver._check_health()
    assert info.value.location == (4, 5, 6)
    f[3, 4, 5, 6] = 0.0
    solver.load_populations(f)
    with pytest.raises(SimulationDiverged, match="density") as info:
        solver._check_health()
    assert info.value.location == (4, 6, 1)


@pytest.mark.gpu
@pytest.mark.parametrize("storage", [None, *FORMATS])
@pytest.mark.parametrize(
    ("case", "variant"),
    [
        ("lid_cavity", "aa"),
        ("immersed_cylinder", "naive"),
        ("forced_duct", "aa"),
        ("bouzidi_cylinder", "tiled"),
    ],
)
def test_gpu_macroscopic_kernel_matches_array_formula(case, variant, storage):
    """The rho/u kernel against lbm.diagnostics applied to the decoded populations."""
    from lbm.diagnostics import macroscopic_from_post_collision

    params, initial = CASES[case](storage)
    solver = make_solver(params, backend=f"cuda-{variant}")
    solver.initialize(**initial)
    solver.run(6)
    rho, u = macroscopic_from_post_collision(
        params.lattice,
        solver.populations(),
        [np.asarray(f) for f in _host_force(solver)],
        params.solid,
    )
    fields = solver.macroscopic()
    np.testing.assert_allclose(fields.rho, rho, rtol=0, atol=1e-6)
    for a in range(params.d):
        np.testing.assert_allclose(fields.u[a], u[a], rtol=0, atol=1e-7)


def _host_force(solver):
    """The force of the last collision on the host: uniform, plus the IBM field if any."""
    from lbm.solver import to_host

    return tuple(f if np.ndim(f) == 0 else to_host(f) for f in solver._collision_force())


@pytest.mark.parametrize("storage", [None, *FORMATS])
@pytest.mark.parametrize(
    ("lattice_name", "dtype"), [("D2Q9", "float32"), ("D3Q19", "float32"), ("D3Q19", "float64")]
)
def test_diagnostics_kernels_compile_with_nvrtc(lattice_name, dtype, storage):
    from lbm.backends.cuda_solver import build_diagnostics_source
    from tests.helpers import compile_to_ptx

    if storage is not None and dtype != "float32":
        pytest.skip("16-bit storage computes in float32")
    ptx = compile_to_ptx(build_diagnostics_source(lattice_name, dtype, storage))
    assert ".entry health_check(" in ptx and ".entry macroscopic_block(" in ptx


@pytest.mark.gpu
@pytest.mark.parametrize("storage", [None, "float16c"])
@pytest.mark.parametrize("variant", ["naive", "aa"])
def test_blocked_passes_cover_a_partial_last_block(variant, storage):
    """43200 nodes = one full block of MIN_BLOCK_NODES plus a shorter one, in every blocked pass."""
    from lbm.backends.cuda_solver import MIN_BLOCK_NODES, node_blocks
    from lbm.diagnostics import macroscopic_from_post_collision

    params = SimulationParams(
        nx=40, ny=36, nz=30, tau=0.7, force=(1e-5, 0.0, 2e-6), storage=storage
    )
    blocks = node_blocks(40 * 36 * 30)
    assert len(blocks) == 2 and blocks[1].stop - blocks[1].start < MIN_BLOCK_NODES
    rng = np.random.default_rng(5)
    rho = 1 + 0.01 * rng.standard_normal(params.shape)
    u = 0.02 * rng.standard_normal((3, *params.shape))
    gpu = make_solver(params, backend=f"cuda-{variant}")
    reference = make_solver(params, backend="numpy")
    for solver in (gpu, reference):
        solver.initialize(rho, *u)
    np.testing.assert_array_equal(gpu.populations(), reference.populations())
    gpu.run(4)
    expected_rho, expected_u = macroscopic_from_post_collision(
        params.lattice, gpu.populations(), params.force, params.solid
    )
    fields = gpu.macroscopic()
    np.testing.assert_allclose(fields.rho, expected_rho, rtol=0, atol=1e-6)
    for a in range(3):
        np.testing.assert_allclose(fields.u[a], expected_u[a], rtol=0, atol=1e-7)
