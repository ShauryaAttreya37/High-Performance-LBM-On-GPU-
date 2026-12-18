"""CUDA backends: hand-written fused kernels, compiled at runtime and driven from Python.

How a kernel gets onto the GPU:

1. ``build_kernel_source`` concatenates
   the generated lattice preamble (``lbm.lattice.cuda_preamble``, sets ``real_t``),
   the storage selection (``#define STORAGE_FLOAT16S`` / ``STORAGE_FLOAT16C``
   or nothing) with ``kernels/storage.cuh`` (``store_t``, ``load_pop``,
   ``store_pop``), ``#define TILE_X / TILE_Y``, ``kernels/common.cuh``
   (collision) and one variant file (``stream_collide_*.cu``).
2. ``cupy.RawModule`` hands that source to NVRTC, NVIDIA's runtime compiler,
   which produces machine code for the GPU in this machine. No ``nvcc`` and no
   system CUDA toolkit are needed. CuPy caches the binary on disk, so only the
   first run of a given source pays the compile time.
3. Kernels are launched on a grid of (bx, by, 1) blocks with grid
   (ceil(nx/bx), ceil(ny/by), nz); each thread owns one node. A 2D run is the
   same kernel with nz = 1 and a D2Q9 preamble, whose cz(i) = 0 lets the
   compiler drop every z term.

Variants: ``naive`` (two lattices, direct global loads), ``tiled`` (two
lattices, shared-memory staging, 2D only) and ``aa`` (one lattice, AA
pattern). All three call the same ``collide_node`` device function, so they
can only differ in memory access, which is what the benchmark measures.

Relaxation profile: with ``params.tau_profile_x`` set, the kernels are
compiled with ``#define TAU_PROFILE 1`` and take one more argument, a device
array of nx (omega_plus, omega_minus) pairs that each thread reads for its
own x column (see ``kernels/common.cuh``). Without a profile nothing changes:
same source, same arguments, same machine code.

Storage: with ``params.storage`` set, the population buffers hold 16-bit
codes (``uint16``, see ``lbm.storage``) and every kernel decodes on load and
encodes on store, computing in float32 in between. Everything else (wall
velocities, force fields, link-rule coefficients) stays in ``real_t``.
"""

from __future__ import annotations

import functools
import math
from pathlib import Path

import numpy as np

from lbm.backends import import_cupy
from lbm.diagnostics import MacroscopicFields
from lbm.equilibrium import equilibrium
from lbm.ibm import BandedBody
from lbm.lattice import D2Q9, LATTICES, cuda_preamble
from lbm.link_rules import compile_rules
from lbm.params import COLLISION_MODELS, STORAGE_FORMATS, SimulationParams
from lbm.solver import SimulationDiverged, Solver
from lbm.storage import decode, encode

KERNEL_DIR = Path(__file__).parent / "kernels"
VARIANTS = ("naive", "tiled", "aa")
DEFAULT_BLOCK = (32, 8)
"""32 threads along x = one warp per row segment, so loads and stores coalesce."""

_SOURCES = {
    "naive": "stream_collide_naive.cu",
    "tiled": "stream_collide_tiled.cu",
    "aa": "stream_collide_aa.cu",
}
_C_TYPES = {"float32": "float", "float64": "double"}
_COMPILE_OPTIONS = ("--std=c++17",)
TWO_D_ONLY = ("tiled",)


def _check_variant(variant: str) -> None:
    if variant not in VARIANTS:
        raise ValueError(f"unknown CUDA variant {variant!r}; choose from {VARIANTS}")


def _check_dimension(variant: str, d: int) -> None:
    if variant in TWO_D_ONLY and d != 2:
        raise ValueError(
            f"CUDA variant {variant!r} is 2D only; use 'naive' or 'aa' for a {d}D grid"
        )


def storage_source(storage: str | None) -> str:
    """``#define`` selecting the population format, followed by ``kernels/storage.cuh``.

    Needs ``real_t`` to be declared before it.
    """
    if storage is not None and storage not in STORAGE_FORMATS:
        raise ValueError(f"storage must be None or one of {STORAGE_FORMATS}; got {storage!r}")
    define = "" if storage is None else f"#define STORAGE_{storage.upper()}\n"
    return define + (KERNEL_DIR / "storage.cuh").read_text()


def build_kernel_source(
    variant: str,
    dtype: str,
    block: tuple[int, int] = DEFAULT_BLOCK,
    lattice: str = D2Q9.name,
    storage: str | None = None,
    collision: str = "trt",
    tau_profile: bool = False,
) -> str:
    """Complete CUDA source for one kernel variant, precision, velocity set, storage and collision.

    BGK and TRT share one kernel (BGK is TRT with omega_minus = omega_plus, a
    runtime argument); ``collision="regularized"`` adds
    ``#define COLLISION_REGULARIZED 1``, which switches ``collide_node`` to the
    regularized model at compile time. ``tau_profile=True`` adds
    ``#define TAU_PROFILE 1``: per-column relaxation rates from a trailing
    device-array argument instead of the uniform scalars.
    """
    _check_variant(variant)
    if dtype not in _C_TYPES:
        raise ValueError(f"dtype must be one of {tuple(_C_TYPES)}; got {dtype!r}")
    if lattice not in LATTICES:
        raise ValueError(f"unknown lattice {lattice!r}; choose from {tuple(LATTICES)}")
    if collision not in COLLISION_MODELS:
        raise ValueError(f"collision must be one of {COLLISION_MODELS}; got {collision!r}")
    _check_dimension(variant, LATTICES[lattice].d)
    tile_x, tile_y = block
    regularized = "#define COLLISION_REGULARIZED 1" if collision == "regularized" else ""
    profile = "#define TAU_PROFILE 1" if tau_profile else ""
    return "\n".join(
        [
            cuda_preamble(LATTICES[lattice], _C_TYPES[dtype]),
            storage_source(storage),
            regularized,
            profile,
            f"#define TILE_X {tile_x}",
            f"#define TILE_Y {tile_y}",
            (KERNEL_DIR / "common.cuh").read_text(),
            (KERNEL_DIR / _SOURCES[variant]).read_text(),
        ]
    )


@functools.cache
def compile_module(
    variant: str,
    dtype: str,
    block: tuple[int, int] = DEFAULT_BLOCK,
    lattice: str = D2Q9.name,
    storage: str | None = None,
    collision: str = "trt",
    tau_profile: bool = False,
):
    """Compile (or fetch from CuPy's cache) the module for one variant."""
    cp = import_cupy()
    source = build_kernel_source(variant, dtype, block, lattice, storage, collision, tau_profile)
    return cp.RawModule(code=source, options=_COMPILE_OPTIONS)


RULES_BLOCK = 128


def build_rules_source(dtype: str, storage: str | None = None) -> str:
    """CUDA source of the link-rule pre-pass kernels for one precision and storage."""
    return "\n".join(
        [
            f"typedef {_C_TYPES[dtype]} real_t;",
            storage_source(storage),
            (KERNEL_DIR / "link_rules.cu").read_text(),
        ]
    )


@functools.cache
def compile_rules_module(dtype: str, storage: str | None = None):
    """The link-rule pre-pass kernels for one precision and storage."""
    cp = import_cupy()
    return cp.RawModule(code=build_rules_source(dtype, storage), options=_COMPILE_OPTIONS)


class _RulePass:
    """Device copy of compiled link rules for one layout, plus the launches.

    Rules differ a lot in length (Bouzidi: 2 terms, a D3Q19 Zou-He outlet
    population: ~20), so they are grouped by their number of terms and each
    group is stored trimmed to that length, term-major (slot[t][r]), so that
    neighbouring threads load neighbouring addresses. Every group evaluates
    into its own slice of one buffer; a single launch then writes all values.
    """

    def __init__(self, params: SimulationParams, layout: str, cp):
        compiled = compile_rules(
            params.lattice, params.link_rules, layout, params.solid, params.wall_velocity
        )
        values = compiled.values
        lengths = np.count_nonzero(values.coeff, axis=1)
        order = np.argsort(lengths, kind="stable")
        self._groups = []
        start = 0
        for length in np.unique(lengths):
            rows = order[lengths[order] == length]
            # Move each row's non-zero terms to the front, then keep `length` columns.
            nonzero_first = np.argsort(values.coeff[rows] == 0, axis=1, kind="stable")
            take = nonzero_first[:, : max(int(length), 1)]
            slots = np.take_along_axis(values.slots[rows], take, axis=1)
            coeff = np.take_along_axis(values.coeff[rows], take, axis=1)
            self._groups.append(
                (
                    start,
                    len(rows),
                    cp.asarray(np.ascontiguousarray(slots.T)),
                    cp.asarray(np.ascontiguousarray(coeff.T), dtype=params.dtype),
                    cp.asarray(values.constant[rows], dtype=params.dtype),
                )
            )
            start += len(rows)
        self._target = cp.asarray(compiled.target[order])
        self._buffer = cp.empty(len(order), dtype=params.dtype)
        module = compile_rules_module(params.dtype, params.storage)
        self._evaluate = module.get_function("rules_evaluate")
        self._write = module.get_function("rules_write")
        self._n = np.int32(len(order))

    def __call__(self, populations) -> None:
        for start, count, slots, coeff, constant in self._groups:
            self._evaluate(
                (math.ceil(count / RULES_BLOCK),),
                (RULES_BLOCK,),
                (
                    populations,
                    slots,
                    coeff,
                    constant,
                    self._buffer[start:],
                    np.int32(count),
                    np.int32(slots.shape[0]),
                ),
            )
        self._write(
            (math.ceil(int(self._n) / RULES_BLOCK),),
            (RULES_BLOCK,),
            (populations, self._target, self._buffer, self._n),
        )


IBM_BLOCK = 128
"""Threads per block of the IBM kernels (one thread per band node or marker)."""

_IBM_LAYOUTS = {"pull": 0, "aa_odd": 1, "aa_even": 2}
"""Layout codes understood by ``ibm_moments`` (see ``kernels/ibm.cu``)."""


def build_ibm_source(lattice: str, dtype: str, storage: str | None = None) -> str:
    """CUDA source of the fused IBM kernels: lattice preamble, storage, ``ibm.cu``."""
    return "\n".join(
        [
            cuda_preamble(LATTICES[lattice], _C_TYPES[dtype]),
            storage_source(storage),
            (KERNEL_DIR / "ibm.cu").read_text(),
        ]
    )


@functools.cache
def compile_ibm_module(lattice: str, dtype: str, storage: str | None = None):
    """The fused IBM kernels for one velocity set, precision and storage."""
    cp = import_cupy()
    return cp.RawModule(code=build_ibm_source(lattice, dtype, storage), options=_COMPILE_OPTIONS)


class FusedImmersedForcing(BandedBody):
    """Immersed-boundary forcing in ``2 * iterations + 1`` kernel launches per step.

    Same algorithm and bookkeeping as ``lbm.ibm.ImmersedForcing`` (the band,
    its rebuilds and the body force come from ``BandedBody``), but the work is
    done by the kernels in ``kernels/ibm.cu``: stencil weights are computed on
    the fly from the t = 0 marker positions plus the rigid displacement, so a
    moving body costs no host-to-device copies per step. The IBM force is
    accumulated straight into the solver's full ``field`` (read by the
    stream-collide kernels at FORCED nodes); ``kinds`` is the solver's flat
    node-kind array, whose FORCED flags follow the band. The force on the body
    is summed on the device only when ``body_force`` is read.
    """

    def __init__(self, params: SimulationParams, kinds, field, cp):
        self._cp = cp
        self._kinds = kinds
        self._field = field
        self._slot_map = cp.full(math.prod(params.shape), -1, dtype=cp.int32)
        self._band = None
        self._dtype = params.dtype
        super().__init__(params)
        module = compile_ibm_module(params.lattice.name, params.dtype, params.storage)
        self._moments = module.get_function("ibm_moments")
        self._interpolate = module.get_function("ibm_interpolate")
        self._spread = module.get_function("ibm_spread")
        real = np.dtype(params.dtype).type
        self._real = real
        self._markers = cp.asarray(np.ascontiguousarray(self.body.markers, dtype=np.float64))
        self._areas = cp.asarray(self.body.areas, dtype=params.dtype)
        self._n_markers = np.int32(len(self.body.markers))
        self._marker_force = cp.zeros((self.d, len(self.body.markers)), dtype=params.dtype)
        self._marker_total = cp.zeros_like(self._marker_force)
        self._uniform = tuple(real(f) for f in (*self.uniform_force, 0.0)[:3])
        self._sizes = tuple(np.int32(n) for n in (params.nx, params.ny, params.nz or 1))
        self.launches_per_step = 2 * self.iterations + 1

    def _band_changed(self) -> None:
        """Move the FORCED flags and the slot map to the new band; clear the old force."""
        cp = self._cp
        if self._band is not None:
            self._slot_map[self._band] = -1
            self._kinds[self._band] = 0  # band nodes are fluid nodes clear of walls
        band = cp.asarray(self.nodes_host)
        self._slot_map[band] = cp.arange(len(band), dtype=cp.int32)
        self._kinds[band] = 2
        self._band = band
        self._rho = cp.empty(len(band), dtype=self._dtype)
        self._u = cp.empty((self.d, len(band)), dtype=self._dtype)
        self._field.fill(0)

    def _rigid_state(self) -> tuple:
        """Kernel scalars: displacement (double) and velocity (real_t) at time step + 1."""
        t = self.step + 1.0
        motion = self.body.motion
        shift = np.zeros(self.d) if motion is None else motion.displacement(t)
        velocity = self.body.velocity_at(t)
        return (
            *(np.float64(v) for v in (*shift, 0.0, 0.0)[:3]),
            *(self._real(v) for v in (*velocity, 0.0, 0.0)[:3]),
        )

    def apply(self, populations, layout: str, time_step: int) -> None:
        """Queue the IBM launches for step ``time_step`` (no host synchronisation)."""
        self.prepare(time_step)
        shift_velocity = self._rigid_state()
        n_band = np.int32(len(self.nodes_host))
        self._moments(
            (math.ceil(int(n_band) / IBM_BLOCK),),
            (IBM_BLOCK,),
            (populations, self._band, n_band, np.int32(_IBM_LAYOUTS[layout]), *self._sizes,
             *self._uniform, self._rho, self._u, self._field),
        )  # fmt: skip
        grid = (math.ceil(int(self._n_markers) / IBM_BLOCK),)
        shift = shift_velocity[:3]
        for iteration in range(self.iterations):
            self._interpolate(
                grid,
                (IBM_BLOCK,),
                (self._markers, self._areas, self._n_markers, *shift_velocity, self._slot_map,
                 self._rho, self._u, n_band, self._field, *self._sizes, self._marker_force,
                 self._marker_total, np.int32(iteration == 0)),
            )  # fmt: skip
            self._spread(
                grid,
                (IBM_BLOCK,),
                (self._markers, self._n_markers, *shift, self._marker_force, self._field,
                 *self._sizes),
            )  # fmt: skip

    @property
    def fluid_force(self):
        return self._marker_total.sum(axis=1)


DIAGNOSTICS_BLOCK = 256
BLOCK_PARTS = 256
"""Host-driven passes over the whole lattice (initialisation, rho/u read-back)
work on about 1/BLOCK_PARTS of the nodes at a time, at least MIN_BLOCK_NODES,
so their device temporaries stay a small fraction of the lattice."""
MIN_BLOCK_NODES = 1 << 15


def node_blocks(n_nodes: int) -> list[slice]:
    """Consecutive slices of the flat node index that together cover ``n_nodes``."""
    size = max(MIN_BLOCK_NODES, -(-n_nodes // BLOCK_PARTS))
    return [slice(a, min(a + size, n_nodes)) for a in range(0, n_nodes, size)]


def build_diagnostics_source(lattice: str, dtype: str, storage: str | None = None) -> str:
    """CUDA source of the copy-free health check and rho/u kernels (``kernels/diagnostics.cu``)."""
    return "\n".join(
        [
            cuda_preamble(LATTICES[lattice], _C_TYPES[dtype]),
            storage_source(storage),
            (KERNEL_DIR / "common.cuh").read_text(),
            (KERNEL_DIR / "diagnostics.cu").read_text(),
        ]
    )


@functools.cache
def compile_diagnostics_module(lattice: str, dtype: str, storage: str | None = None):
    cp = import_cupy()
    source = build_diagnostics_source(lattice, dtype, storage)
    return cp.RawModule(code=source, options=_COMPILE_OPTIONS)


def _kernel_arguments(params: SimulationParams, cp) -> tuple[tuple, tuple]:
    """Trailing stream-collide arguments: the scalars, then the profile array (if any).

    Scalars must carry exact C types: int for sizes, real_t for the rest. A
    TAU_PROFILE kernel also takes its (omega_plus, omega_minus) pairs, one per
    x column, interleaved so a thread reads its two rates side by side.
    """
    real = np.dtype(params.dtype).type
    omega_plus, omega_minus = params.relaxation_rates
    fx, fy, fz = (*params.force, 0.0)[:3]
    sizes = (np.int32(params.nx), np.int32(params.ny), np.int32(params.nz or 1))
    scalars = (*sizes, *(real(v) for v in (omega_plus, omega_minus, fx, fy, fz)))
    profile = params.relaxation_profile
    if profile is None:
        return scalars, ()
    pairs = np.ascontiguousarray(np.stack(profile, axis=1), dtype=params.dtype)
    return scalars, (cp.asarray(pairs),)


class CudaSolver(Solver):
    """Fused stream-bounce-collide on the GPU.

    Args:
        params: Simulation description.
        variant: ``"naive"``, ``"tiled"`` (2D only) or ``"aa"``.
        block: Threads per block (x, y). For ``tiled`` this is also the tile size.
    """

    def __init__(
        self,
        params: SimulationParams,
        variant: str = "naive",
        block: tuple[int, int] = DEFAULT_BLOCK,
    ):
        _check_variant(variant)
        _check_dimension(variant, params.d)
        bx, by = (int(b) for b in block)
        if bx <= 0 or by <= 0 or bx * by > 1024:
            raise ValueError(f"block must be positive with at most 1024 threads; got {block}")
        super().__init__(params)
        cp = import_cupy()
        self._cp = cp
        self.variant = variant
        self.step_multiple = 2 if variant == "aa" else 1

        module = compile_module(
            variant,
            params.dtype,
            (bx, by),
            params.lattice.name,
            params.storage,
            params.collision,
            tau_profile=params.tau_profile_x is not None,
        )
        self._scalars, self._profile_args = _kernel_arguments(params, cp)
        self._opposite = list(params.lattice.opposite)
        self._block = (bx, by, 1)
        self._grid = (math.ceil(params.nx / bx), math.ceil(params.ny / by), params.nz or 1)
        # Node kinds: 0 fluid, 1 solid, 2 fluid with a local force (IBM band, kept by _ibm).
        self._solid = cp.asarray(params.solid.astype(np.uint8))
        self._ibm = self._field = None
        self._kernel_field = cp.zeros(1, dtype=params.dtype)  # placeholder pointer when unused
        if params.immersed is not None:
            self._field = cp.zeros((params.d, *params.shape), dtype=params.dtype)
            self._kernel_field = self._field
            self._ibm = FusedImmersedForcing(params, self._solid.reshape(-1), self._field, cp)
        self._wall = cp.ascontiguousarray(cp.asarray(params.wall_velocity, dtype=params.dtype))
        if variant == "aa":
            self._odd = module.get_function("aa_odd")
            self._even = module.get_function("aa_even")
        else:
            self._kernel = module.get_function(f"stream_collide_{variant}")
        self._rule_passes = {}
        if params.link_rules is not None and len(params.link_rules):
            layouts = ("aa_odd", "aa_even") if variant == "aa" else ("pull",)
            self._rule_passes = {layout: _RulePass(params, layout, cp) for layout in layouts}
        self.initialize()

    @property
    def xp(self):
        return self._cp

    @property
    def lattice_bytes(self) -> int:
        """Device memory held by population buffers (halved by 16-bit storage)."""
        buffers = 1 if self.variant == "aa" else 2
        p = self.params
        return buffers * p.lattice.q * math.prod(p.shape) * p.storage_bytes

    def initialize(self, rho=1.0, ux=0.0, uy=0.0, uz=0.0) -> None:
        """Equilibrium state, built and encoded block by block (see ``node_blocks``).

        Building all Q equilibrium fields at once would need ~280 bytes per node
        of float32 temporaries (D3Q19), and encoding them to 16 bits several
        times more: far more than the lattice, so the grid size would be set by
        initialisation instead of by the stored state.
        """
        p = self.params
        cp = self._cp
        rho, u = self._initial_fields(rho, ux, uy, uz)
        rho = np.broadcast_to(rho, p.shape).reshape(-1)
        u = [np.broadcast_to(u_a, p.shape).reshape(-1) for u_a in u]
        q, n = p.lattice.q, math.prod(p.shape)
        self._f = self._f_next = None  # release the old state before allocating the new one
        f = cp.empty((q, n), dtype=np.uint16 if p.storage else p.dtype)
        for block in node_blocks(n):
            delta = cp.asarray(rho[block] - 1.0, dtype=p.dtype)
            feq = equilibrium(p.lattice, delta, tuple(cp.asarray(a[block], p.dtype) for a in u), cp)
            if p.storage is not None:
                feq = encode(feq, p.storage, cp)
            # AA post-even-step layout: slot opp(i) holds f*_i (opp is its own inverse).
            f[:, block] = feq[self._opposite] if self.variant == "aa" else feq
        del feq, delta  # free the last block's temporaries before the second buffer is copied
        self._f = f.reshape(q, *p.shape)
        if self.variant != "aa":
            # Both buffers start fully defined; solid nodes are never overwritten.
            self._f_next = self._f.copy()
        self.time_step = 0

    def _load_device_populations(self, f) -> None:
        if self.params.storage is not None:
            f = encode(f, self.params.storage, self._cp)
        if self.variant == "aa":
            # Post-even-step layout: slot opp(i) holds f*_i.
            self._f = self._cp.ascontiguousarray(f[self._opposite])
        else:
            self._f = self._cp.ascontiguousarray(f)
            # Both buffers start fully defined; solid nodes are never overwritten.
            self._f_next = self._f.copy()

    def _advance(self, steps: int) -> None:
        grid, block, scalars = self._grid, self._block, (*self._scalars, *self._profile_args)
        field = self._kernel_field
        if self.variant == "aa":
            for pair in range(steps // 2):
                step = self.time_step + 2 * pair
                self._pre_pass("aa_odd", step)
                self._odd(grid, block, (self._f, self._solid, self._wall, field, *scalars))
                self._pre_pass("aa_even", step + 1)
                self._even(grid, block, (self._f, self._solid, field, *scalars))
            return
        for step in range(steps):
            self._pre_pass("pull", self.time_step + step)
            self._kernel(
                grid, block, (self._f, self._f_next, self._solid, self._wall, field, *scalars)
            )
            self._f, self._f_next = self._f_next, self._f

    def _pre_pass(self, layout: str, time_step: int) -> None:
        """Sparse work before the kernel of step ``time_step``: link rules, then the IBM force."""
        if self._rule_passes:
            self._rule_passes[layout](self._f)
        if self._ibm is not None:
            self._ibm.apply(self._f, layout, time_step)

    @property
    def state_layout(self) -> str:
        # Between run() calls the AA buffer is in its post-even-step layout.
        return "aa_odd" if self.variant == "aa" else "pull"

    def _state_buffer(self):
        return self._f

    @property
    def _buffer_storage(self) -> str | None:
        return self.params.storage

    def _device_populations(self):
        """Decoded, reordered full copy: convenient, but up to ~15x the lattice in temporaries.

        Kept for callers that need device arrays; ``populations``, ``macroscopic``
        and the health check below avoid it.
        """
        f = self._f[self._opposite] if self.variant == "aa" else self._f
        if self.params.storage is None:
            return f
        return decode(f, self.params.storage, self._cp)

    def _diagnostics(self, name: str):
        p = self.params
        return compile_diagnostics_module(p.lattice.name, p.dtype, p.storage).get_function(name)

    def _check_health(self) -> None:
        """Divergence watchdog as one kernel over the stored codes: no copy, one sync."""
        cp = self._cp
        n = math.prod(self.params.shape)
        first_bad = cp.full(1, np.iinfo(np.uint64).max, dtype=cp.uint64)
        non_finite = cp.zeros(1, dtype=cp.int32)
        blocks = min(-(-n // DIAGNOSTICS_BLOCK), 4096)
        self._diagnostics("health_check")(
            (blocks,),
            (DIAGNOSTICS_BLOCK,),
            (self._f, self._solid, np.int64(n), first_bad, non_finite),
        )
        node = int(first_bad.get()[0])
        if node == np.iinfo(np.uint64).max:
            return
        location = tuple(int(i) for i in np.unravel_index(node, self.params.shape))
        reason = "non-finite populations" if int(non_finite.get()[0]) else "non-positive density"
        raise SimulationDiverged(self.time_step, location, reason)

    def populations(self) -> np.ndarray:
        """Host copy of f~*: the stored codes are copied as they are, then reordered and decoded
        on the host, so the device needs no temporary at all."""
        f = self._f.get()
        if self.variant == "aa":
            f = f[self._opposite]
        return f if self.params.storage is None else decode(f, self.params.storage)

    def macroscopic(self) -> MacroscopicFields:
        """rho and u from a kernel over blocks of nodes; device temporaries: one output block."""
        p = self.params
        cp = self._cp
        n = math.prod(p.shape)
        field = getattr(self, "_field", None)
        has_field = field is not None
        fx, fy, fz = (np.dtype(p.dtype).type(c) for c in (*p.force, 0.0)[:3])
        blocks = node_blocks(n)
        out = cp.empty((p.d + 1, blocks[0].stop), dtype=p.dtype)
        host = np.empty((p.d + 1, n), dtype=p.dtype)
        kernel = self._diagnostics("macroscopic_block")
        for block in blocks:
            count = block.stop - block.start
            kernel(
                (-(-count // DIAGNOSTICS_BLOCK),),
                (DIAGNOSTICS_BLOCK,),
                (
                    self._f,
                    self._solid,
                    field if has_field else self._kernel_field,
                    np.int32(has_field),
                    np.int32(self.variant == "aa"),
                    np.int64(n),
                    np.int64(block.start),
                    np.int64(count),
                    fx,
                    fy,
                    fz,
                    out,
                ),
            )
            # The kernel packs its d + 1 rows with stride `count` (shorter last block).
            host[:, block] = out.reshape(-1)[: (p.d + 1) * count].reshape(p.d + 1, count).get()
        fields = host.reshape(p.d + 1, *p.shape)
        return MacroscopicFields(rho=fields[0], u=tuple(fields[1:]), solid=np.array(p.solid))

    def synchronize(self) -> None:
        """Block until all queued kernels have finished (for timing)."""
        self._cp.cuda.get_current_stream().synchronize()

    def kernel_resources(self) -> dict[str, dict[str, int]]:
        """Per-thread registers, local (spilled) memory and per-block shared memory.

        ``local_bytes`` > 0 would mean the compiler spilled per-thread arrays such
        as ``f[Q]`` to slow local memory; the constexpr lattice accessors exist to
        keep it at zero.
        """
        kernels = (self._odd, self._even) if self.variant == "aa" else (self._kernel,)
        return {
            k.name: {
                "registers": k.num_regs,
                "local_bytes": k.local_size_bytes,
                "shared_bytes": k.shared_size_bytes,
            }
            for k in kernels
        }
