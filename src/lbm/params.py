"""Validated, immutable description of one simulation, in 2D or 3D.

All checks happen here, once, so every backend can trust its input.

Relaxation time and viscosity (lattice units, dx = dt = 1)::

    nu = cs^2 (tau - 1/2) = (tau - 1/2) / 3

tau <= 1/2 means zero or negative viscosity, which is unphysical, so it is
rejected. As tau approaches 1/2 from above, BGK loses its numerical damping of
non-hydrodynamic modes and blows up in shear layers; values below
``TAU_WARNING`` raise a ``StabilityWarning``.

TRT (two-relaxation-time) splits populations into symmetric and antisymmetric
parts with rates omega_plus = 1/tau (sets viscosity) and omega_minus, chosen
through the "magic" parameter::

    Lambda = (1/omega_plus - 1/2) (1/omega_minus - 1/2)

Lambda = 3/16 places the halfway bounce-back wall exactly midway between
nodes for Poiseuille flow, independent of tau. BGK is the special case
omega_minus = omega_plus.

Regularized collision (Latt & Chopard 2006, see ``lbm.collision``) relaxes
with the single rate 1/tau like BGK, but first replaces the non-equilibrium
part by its projection on the hydrodynamic (stress) moments, so the ghost
modes that make BGK blow up near tau = 1/2 are reset every step.

Storage: ``storage="float16s"`` or ``"float16c"`` keeps the populations in
16 bits in memory while all arithmetic stays in float32 (see ``lbm.storage``),
which halves the memory traffic that limits a GPU LBM step. It therefore
requires ``dtype="float32"``. ``None`` (default) stores populations in ``dtype``.
It is not free in accuracy: near-steady flows stall at a rounding fixed point
with an error ~ ulp * H^2 / nu (3.5e-2 float16s, 2.0e-2 float16c, 1.7e-5
float32 for Poiseuille at H = 16, tau = 0.8). Prefer ``"float16c"``, keep
H^2 / nu <~ 700 for steady flow, and check steady results against float32
(see "Accuracy limit" in ``lbm.storage``).

Relaxation profile (``tau_profile_x``): an optional tau per x column, for an
inflow region that needs more viscosity than the bulk. Why: in 3D, the first
fluid column behind any inflow boundary carries a growing mode when tau is
close to 1/2 and fluid flows through the boundary. It is a density
oscillation on the grid scale in y and z, fed by the mean flow and damped by
the viscosity, and it appears for every inlet closure and for BGK and TRT
alike (linearised analysis: |lambda| = 1.03 per step at tau = 0.508, gone at
tau >= 0.524). For a body of D nodes this caps Re / D at about 6. Raising
tau over the first few inlet columns removes the mode, but only if the rise
is SMOOTH (e.g. a cosine ramp from 0.6 to the bulk over ~4 columns): a sharp
jump in tau is itself a discontinuity in the scheme and creates a new
period-2 mode at the jump. Column x then relaxes exactly as a uniform run at
tau_profile_x[x] would; TRT keeps its magic parameter Lambda in every column.
``tau`` stays the bulk value and still defines ``viscosity`` (and so the
Reynolds number).

Dimension: a simulation is 2D unless ``nz`` is given. Arrays are indexed
``[y, x]`` in 2D and ``[z, y, x]`` in 3D, with x varying fastest in memory.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

from lbm.ibm import ImmersedBoundary
from lbm.lattice import LATTICES, VelocitySet, default_lattice
from lbm.link_rules import LinkRules
from lbm.storage import FORMATS

TAU_WARNING = 0.51
"""Below this relaxation time BGK is close to its stability limit."""

COLLISION_MODELS = ("bgk", "trt", "regularized")
SUPPORTED_DTYPES = ("float32", "float64")
STORAGE_FORMATS = FORMATS
"""16-bit population formats accepted as ``storage`` (defined in ``lbm.storage``)."""


class StabilityWarning(UserWarning):
    """Parameters are valid but numerically risky (tau near 1/2, high Mach number)."""


def check_tau(tau: float) -> None:
    """Raise for tau <= 1/2, warn when tau is close to the stability limit."""
    if not tau > 0.5:
        raise ValueError(f"tau must be > 0.5 (viscosity nu = (tau - 0.5)/3 > 0); got tau={tau}")
    if tau < TAU_WARNING:
        warnings.warn(
            f"tau={tau:.6f} is close to 0.5: BGK becomes unstable in shear layers; "
            "use TRT, refine the grid, or lower the lattice velocity",
            StabilityWarning,
            stacklevel=3,
        )


def trt_rates(tau, collision: str, magic: float):
    """(omega_plus, omega_minus) for a scalar tau or an array of them.

    omega_plus = 1/tau sets the viscosity. TRT derives omega_minus from the
    magic parameter, Lambda = (tau - 1/2)(tau_minus - 1/2); BGK and the
    regularized model use one rate, omega_minus = omega_plus.
    """
    omega_plus = 1.0 / tau
    if collision != "trt":
        return omega_plus, omega_plus
    tau_minus = 0.5 + magic / (tau - 0.5)
    return omega_plus, 1.0 / tau_minus


def _check_tau_profile(profile, nx: int) -> np.ndarray:
    """Validated float64 copy of a per-column tau profile (shape ``(nx,)``)."""
    profile = np.asarray(profile, dtype=np.float64)
    if profile.shape != (nx,):
        raise ValueError(
            f"tau_profile_x must have shape ({nx},) (one tau per x column); got {profile.shape}"
        )
    bad = ~(np.isfinite(profile) & (profile > 0.5))
    if bad.any():
        x = int(np.argmax(bad))
        raise ValueError(
            f"tau_profile_x entries must be finite and > 0.5 (viscosity > 0); "
            f"got {profile[x]} at x={x}"
        )
    check_tau(float(profile.min()))
    return profile


def _frozen_copy(array: np.ndarray) -> np.ndarray:
    copy = np.array(array, copy=True)
    copy.setflags(write=False)
    return copy


def _resolve_lattice(spec: str | VelocitySet | None, d: int) -> VelocitySet:
    if spec is None:
        return default_lattice(d)
    if isinstance(spec, VelocitySet):
        lattice = spec
    elif spec in LATTICES:
        lattice = LATTICES[spec]
    else:
        raise ValueError(f"unknown lattice {spec!r}; choose from {tuple(LATTICES)}")
    if lattice.d != d:
        raise ValueError(
            f"lattice {lattice.name} is {lattice.d}D but the grid is {d}D "
            "(set nz for 3D, leave it unset for 2D)"
        )
    return lattice


@dataclass(frozen=True, eq=False)
class SimulationParams:
    """Everything a solver needs to advance one simulation.

    Attributes:
        nx, ny: Grid size in nodes along x and y.
        tau: BGK relaxation time / TRT symmetric relaxation time (> 0.5).
        collision: ``"bgk"``, ``"trt"`` or ``"regularized"``.
        magic: TRT magic parameter Lambda (used by TRT only). 3/16 by default.
        force: Uniform body-force density in lattice units, one component per
            dimension: (Fx, Fy) or (Fx, Fy, Fz). Default: no force.
        solid: Boolean mask of shape ``shape``, True on solid nodes. Default:
            all fluid. Domain edges are periodic unless solid nodes close them.
        wall_velocity: Shape (d, *shape) wall velocity, read only at solid
            nodes (moving-wall bounce-back). Values on fluid nodes are zeroed.
        dtype: ``"float32"`` (performance) or ``"float64"`` (reference tests).
        nz: Nodes along z for a 3D simulation; ``None`` (default) means 2D.
        lattice: Velocity-set name (``"D2Q9"``, ``"D3Q19"``) or a
            ``VelocitySet``; default D2Q9 in 2D and D3Q19 in 3D. After
            construction this attribute always holds the ``VelocitySet``.
        link_rules: Optional ``lbm.link_rules.LinkRules`` that replace plain
            bounce-back on selected links (interpolated bounce-back on curved
            bodies, outflow). Each rule must sit on a link from a fluid node
            to a solid node at rest.
        immersed: Optional ``lbm.ibm.ImmersedBoundary``: a body represented by
            surface markers and a local force (immersed boundary method)
            instead of solid nodes. Its stencil must stay clear of solid nodes.
        storage: ``None`` (populations stored in ``dtype``) or one of
            ``STORAGE_FORMATS`` (16-bit storage, float32 arithmetic; needs
            ``dtype="float32"``).
        tau_profile_x: Optional relaxation time per x column, shape ``(nx,)``,
            every entry > 0.5; ``None`` (default) means ``tau`` everywhere.
            ``tau`` remains the bulk value used for viscosity and Reynolds
            number. Use a smooth ramp (module docstring, "Relaxation profile").
    """

    nx: int
    ny: int
    tau: float
    collision: str = "bgk"
    magic: float = 3.0 / 16.0
    force: tuple[float, ...] | None = None
    solid: np.ndarray | None = field(default=None, repr=False)
    wall_velocity: np.ndarray | None = field(default=None, repr=False)
    dtype: str = "float32"
    nz: int | None = field(default=None, kw_only=True)
    lattice: str | VelocitySet | None = field(default=None, kw_only=True)
    link_rules: LinkRules | None = field(default=None, kw_only=True, repr=False)
    immersed: ImmersedBoundary | None = field(default=None, kw_only=True, repr=False)
    storage: str | None = field(default=None, kw_only=True)
    tau_profile_x: np.ndarray | None = field(default=None, kw_only=True, repr=False)

    def __post_init__(self) -> None:
        sizes = {"nx": self.nx, "ny": self.ny} | ({} if self.nz is None else {"nz": self.nz})
        if any(n <= 0 for n in sizes.values()):
            got = ", ".join(f"{k}={v}" for k, v in sizes.items())
            raise ValueError(f"{' and '.join(sizes)} must be positive; got {got}")
        if self.collision not in COLLISION_MODELS:
            raise ValueError(f"collision must be one of {COLLISION_MODELS}; got {self.collision!r}")
        if not self.magic > 0:
            raise ValueError(f"TRT magic parameter must be > 0; got magic={self.magic}")
        if self.dtype not in SUPPORTED_DTYPES:
            raise ValueError(f"dtype must be one of {SUPPORTED_DTYPES}; got {self.dtype!r}")
        self._check_storage()
        check_tau(self.tau)
        if self.tau_profile_x is not None:
            profile = _check_tau_profile(self.tau_profile_x, self.nx)
            object.__setattr__(self, "tau_profile_x", _frozen_copy(profile))

        d = 2 if self.nz is None else 3
        lattice = _resolve_lattice(self.lattice, d)
        shape = self._shape_for(d)

        solid = np.zeros(shape, dtype=bool) if self.solid is None else np.asarray(self.solid)
        if solid.shape != shape:
            raise ValueError(f"solid mask must have shape {shape}; got {solid.shape}")
        solid = solid.astype(bool)

        if self.wall_velocity is None:
            wall = np.zeros((d, *shape))
        else:
            wall = np.asarray(self.wall_velocity, dtype=np.float64)
        if wall.shape != (d, *shape):
            raise ValueError(f"wall_velocity must have shape {(d, *shape)}; got {wall.shape}")
        wall = np.where(solid, wall, 0.0)

        force = (0.0,) * d if self.force is None else tuple(float(c) for c in self.force)
        if len(force) != d:
            raise ValueError(f"force must have {d} components for a {d}D grid; got {force}")

        if self.immersed is not None and self.immersed.d != d:
            raise ValueError(f"the immersed body is {self.immersed.d}D but the grid is {d}D")
        if self.link_rules is not None:
            self.link_rules.validate(lattice, solid, wall)

        object.__setattr__(self, "lattice", lattice)
        object.__setattr__(self, "solid", _frozen_copy(solid))
        object.__setattr__(self, "wall_velocity", _frozen_copy(wall))
        object.__setattr__(self, "force", force)
        object.__setattr__(self, "tau", float(self.tau))
        object.__setattr__(self, "magic", float(self.magic))

    def _check_storage(self) -> None:
        if self.storage is None:
            return
        if self.storage not in STORAGE_FORMATS:
            raise ValueError(
                f"storage must be None or one of {STORAGE_FORMATS}; got {self.storage!r}"
            )
        if self.dtype != "float32":
            raise ValueError(
                f"16-bit storage {self.storage!r} computes in float32; it needs dtype='float32', "
                f"got {self.dtype!r}"
            )

    def _shape_for(self, d: int) -> tuple[int, ...]:
        return (self.ny, self.nx) if d == 2 else (self.nz, self.ny, self.nx)

    @property
    def d(self) -> int:
        """Number of spatial dimensions (2 or 3)."""
        return self.lattice.d

    @property
    def shape(self) -> tuple[int, ...]:
        """Array shape of one field: (ny, nx) in 2D, (nz, ny, nx) in 3D."""
        return self._shape_for(self.d)

    @property
    def storage_bytes(self) -> int:
        """Bytes per stored population: 2 for 16-bit storage, else the dtype's size."""
        return 2 if self.storage is not None else np.dtype(self.dtype).itemsize

    @property
    def fluid(self) -> np.ndarray:
        """Boolean mask, True on fluid nodes."""
        return ~self.solid

    @property
    def viscosity(self) -> float:
        """Kinematic viscosity in lattice units, nu = cs^2 (tau - 1/2)."""
        return self.lattice.cs2 * (self.tau - 0.5)

    @property
    def relaxation_rates(self) -> tuple[float, float]:
        """Bulk (omega_plus, omega_minus) for the TRT operator; equal for BGK and regularized."""
        return trt_rates(self.tau, self.collision, self.magic)

    @property
    def relaxation_profile(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Per-column (omega_plus, omega_minus), each shape ``(nx,)``; ``None`` without a profile.

        Entry x is exactly ``relaxation_rates`` of a uniform run at
        ``tau_profile_x[x]`` (same float64 operations), so a uniform profile
        reproduces the scalar run bit for bit.
        """
        if self.tau_profile_x is None:
            return None
        omega_plus, omega_minus = trt_rates(self.tau_profile_x, self.collision, self.magic)
        return omega_plus, np.array(omega_minus, copy=True)
