"""Immersed boundary method: direct forcing with multi-direct iterations, bodies at rest or moving.

The body is not part of the grid at all. It is a set of Lagrangian markers
X_l on its surface, each carrying a patch of surface dA_l (arc length in
2D). Every time step, before the collision, a force field is added to the
fluid near the markers so that the fluid velocity interpolated at each marker
equals the body velocity U_b:

1. Predict: u*(x) from the streamed populations (moments before forcing).
2. Interpolate: U*_l = sum_x u*(x) delta(x - X_l).
3. Marker force: F_l = 2 rho_l (U_b - U*_l). With Guo forcing the velocity
   seen by the collision is u = u* + F / (2 rho), so a force density F at a
   node shifts its velocity by F / (2 rho).
4. Spread: f(x) = sum_l F_l delta(x - X_l) dA_l.

One pass leaves a residual slip because the spread forces of neighbouring
markers overlap; "multi-direct forcing" (Wang, Fan & Luo 2008) repeats steps
2-4 a few times, each time with the velocity already corrected by the force
so far.

delta is the 3-point kernel of Roma, Peskin & Berger (1999), a product of
1D weights phi(r) with support |r| <= 1.5 nodes:

    phi(r) = (1 + sqrt(1 - 3 r^2)) / 3                     |r| <= 1/2
    phi(r) = (5 - 3|r| - sqrt(1 - 3 (1 - |r|)^2)) / 6      1/2 <= |r| <= 3/2

Compared with interpolated bounce-back the wall is diffuse: it is smeared
over ~3 nodes, the no-slip condition is met only approximately, and accuracy
is first order. In exchange it needs no link geometry, works for any shape
given surface points, and extends naturally to moving bodies.

Moving bodies (``RigidMotion``). The time step n -> n + 1 forces the velocity
of time level n + 1 (the velocity the collision defines), so it places the
markers at X_l(n + 1) and asks for U_b(n + 1). Nothing else changes: no
nodes are created or destroyed, which is the whole appeal of the IBM for
moving bodies.

Force on the body. The markers force *all* fluid near the surface, including
the fluid enclosed by it, which the IBM drags along with the body. Momentum
balance of that enclosed fluid (Uhlmann 2005, eq. 23) gives the force the
outside fluid exerts on the body:

    F_body = - sum_l F_l dA_l  +  rho_f V_b dU_b/dt

with rho_f = 1 (the lattice reference density), V_b the body volume (area in
2D) and dU_b/dt = U_b(n + 1) - U_b(n), the velocity change over the step whose
force is reported. Without the second term an accelerating body would be
reported as feeling the force needed to accelerate its own content.

The forced band. The nodes that may receive a force are flagged FORCED for
the GPU kernels, and the predicted moments are evaluated only there. For a
body at rest that set is exactly the markers' stencil nodes. For a moving
body it is a band: the stencil nodes dilated by ``band_margin`` nodes
(clipped to the domain and to nodes clear of walls). While every marker's
stencil stays inside the band nothing has to be recompiled; when one leaves
it, the band is rebuilt around the current markers on the CPU (counted in
``rebuilds``). The band is bookkeeping only: the force is zero on band nodes
outside every stencil, so a rebuild cannot change the flow.

The predicted moments in step 1 are affine in the stored post-collision
populations (f_k(x) = f*_k(x - c_k)), so the reference compiles them with the
same layout machinery as link rules and reads them straight from any solver's
state. The fused CUDA kernels (``lbm.backends.cuda_solver``, ``ibm.cu``) do
the same work in 2 * iterations + 1 launches per step.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from lbm.geometry import Ball, neighbour_index
from lbm.lattice import VelocitySet
from lbm.link_rules import AffineSet, CompiledAffine, compile_affine, evaluate_affine

STENCIL = 3
"""Nodes per axis covered by the Roma kernel."""

FLUID_DENSITY = 1.0
"""rho_f of the internal-inertia term: the lattice reference density."""


def roma(r: np.ndarray) -> np.ndarray:
    """1D weight of the 3-point Roma-Peskin-Berger kernel."""
    a = np.abs(np.asarray(r, dtype=np.float64))
    inner = (1.0 + np.sqrt(np.maximum(1.0 - 3.0 * a * a, 0.0))) / 3.0
    outer = (5.0 - 3.0 * a - np.sqrt(np.maximum(1.0 - 3.0 * (1.0 - a) ** 2, 0.0))) / 6.0
    return np.where(a <= 0.5, inner, np.where(a <= 1.5, outer, 0.0))


@dataclass(frozen=True, eq=False)
class RigidMotion:
    """Prescribed rigid translation: position and velocity of a body point vs time.

    Time ``t`` is in time steps (a float); both callables return arrays of
    length d (x, y[, z]) in node units and nodes per step.
    """

    position: Callable[[float], np.ndarray]
    velocity: Callable[[float], np.ndarray]

    def displacement(self, t: float) -> np.ndarray:
        """Translation since t = 0."""
        return np.asarray(self.position(t), dtype=np.float64) - np.asarray(
            self.position(0.0), dtype=np.float64
        )

    @staticmethod
    def constant(velocity, start) -> RigidMotion:
        """Uniform translation x(t) = start + velocity t (velocity already reached at t = 0)."""
        v = np.asarray(velocity, dtype=np.float64)
        x0 = np.asarray(start, dtype=np.float64)
        if v.shape != x0.shape:
            raise ValueError("velocity and start must have the same number of components")
        return RigidMotion(lambda t: x0 + v * t, lambda t: v.copy())

    @staticmethod
    def oscillating(amplitude: float, period: float, axis: int, centre) -> RigidMotion:
        """Harmonic oscillation x(t) = centre - A sin(2 pi t / T) along one axis.

        The velocity -A (2 pi / T) cos(2 pi t / T) is largest at t = 0, as in
        the in-line oscillating cylinder of Duetsch et al. (1998).
        """
        c = np.asarray(centre, dtype=np.float64)
        if not 0 <= axis < len(c):
            raise ValueError(f"axis must be in [0, {len(c)}); got {axis}")
        if not period > 0:
            raise ValueError(f"period must be positive; got {period}")
        e = np.zeros_like(c)
        e[axis] = 1.0
        omega = 2.0 * math.pi / period
        return RigidMotion(
            lambda t: c - amplitude * math.sin(omega * t) * e,
            lambda t: -amplitude * omega * math.cos(omega * t) * e,
        )


@dataclass(frozen=True, eq=False)
class ImmersedBoundary:
    """Surface markers of one body, at rest or in prescribed rigid motion.

    Attributes:
        markers: Positions at t = 0, shape (n, d), ordered x, y[, z], in node units.
        areas: Surface element of each marker (arc length in 2D), shape (n,).
        iterations: Multi-direct forcing passes per time step.
        motion: ``None`` (at rest) or a ``RigidMotion``; the markers translate
            rigidly by ``motion.displacement(t)``.
        band_margin: Width in nodes by which the forced band of a moving body
            extends beyond the markers' stencils (larger: fewer rebuilds, more
            forced nodes). Unused for a body at rest.
        volume: Body volume (area in 2D) for the internal-inertia term. Set by
            ``from_ball``; computed from the marker polygon for a moving 2D
            body when omitted; required for a moving 3D body.
    """

    markers: np.ndarray
    areas: np.ndarray
    iterations: int = 3
    motion: RigidMotion | None = None
    band_margin: int = 4
    volume: float | None = None

    def __post_init__(self) -> None:
        if self.markers.ndim != 2 or self.markers.shape[1] not in (2, 3):
            raise ValueError("markers must have shape (n, 2) or (n, 3)")
        if self.areas.shape != (len(self.markers),):
            raise ValueError("areas must have one entry per marker")
        if self.iterations < 1:
            raise ValueError("iterations must be >= 1")
        if self.band_margin < 0:
            raise ValueError(f"band_margin must be >= 0; got {self.band_margin}")
        if self.motion is not None and self.volume is None:
            if self.d == 3:
                raise ValueError("a moving 3D body needs its volume (volume=...)")
            x, y = self.markers[:, 0], self.markers[:, 1]
            area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
            object.__setattr__(self, "volume", float(area))

    @property
    def d(self) -> int:
        return self.markers.shape[1]

    def markers_at(self, t: float) -> np.ndarray:
        """Marker positions at time ``t`` (time steps)."""
        if self.motion is None:
            return self.markers
        return self.markers + self.motion.displacement(t)

    def velocity_at(self, t: float) -> np.ndarray:
        """Body velocity at time ``t`` (zero for a body at rest)."""
        if self.motion is None:
            return np.zeros(self.d)
        return np.asarray(self.motion.velocity(t), dtype=np.float64)

    @staticmethod
    def from_ball(
        ball: Ball,
        spacing: float = 0.8,
        iterations: int = 3,
        *,
        motion: RigidMotion | None = None,
        band_margin: int = 4,
    ) -> ImmersedBoundary:
        """Markers on a circle (evenly spaced) or sphere (Fibonacci lattice)."""
        r = ball.radius
        centre = np.asarray(ball.center)
        if ball.d == 2:
            n = max(8, math.ceil(2.0 * math.pi * r / spacing))
            angle = 2.0 * math.pi * (np.arange(n) + 0.5) / n
            points = np.stack([np.cos(angle), np.sin(angle)], axis=1)
            areas = np.full(n, 2.0 * math.pi * r / n)
        else:
            n = max(32, math.ceil(4.0 * math.pi * r * r / spacing**2))
            k = np.arange(n) + 0.5
            z = 1.0 - 2.0 * k / n
            phi = math.pi * (1.0 + math.sqrt(5.0)) * k
            rho = np.sqrt(1.0 - z * z)
            points = np.stack([rho * np.cos(phi), rho * np.sin(phi), z], axis=1)
            areas = np.full(n, 4.0 * math.pi * r * r / n)
        return ImmersedBoundary(
            centre + r * points, areas, iterations, motion, band_margin, ball.measure
        )

    def stencil(self, shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
        """Flat node indices and kernel weights at t = 0, each of shape (n, 3^d)."""
        nodes = stencil_nodes(self.markers)
        return flat_indices(nodes, shape), stencil_weights(nodes, self.markers)


# ---------------------------------------------------------------- stencils and the band


def stencil_nodes(markers: np.ndarray) -> np.ndarray:
    """Integer node coordinates (x, y[, z]) of every marker's stencil, shape (n, 3^d, d)."""
    d = markers.shape[1]
    base = np.floor(markers - 0.5).astype(np.int64)  # lowest node of the stencil
    offsets = np.stack(np.meshgrid(*(np.arange(STENCIL),) * d, indexing="ij"), axis=-1)
    return base[:, None, :] + offsets.reshape(-1, d)[None, :, :]


def stencil_weights(nodes: np.ndarray, markers: np.ndarray) -> np.ndarray:
    """Roma weights phi(x - X) phi(y - Y) [phi(z - Z)] of each stencil node, shape (n, 3^d)."""
    return np.prod(roma(nodes - markers[:, None, :]), axis=-1)


def inside_domain(nodes: np.ndarray, shape: tuple[int, ...]) -> bool:
    return not (np.any(nodes < 0) or np.any(nodes >= np.asarray(shape[::-1])))


def flat_indices(nodes: np.ndarray, shape: tuple[int, ...], time_step: int | None = None):
    """Flat array indices of stencil nodes; they must not wrap around the domain edge."""
    if not inside_domain(nodes, shape):
        when = "" if time_step is None else f"at time step {time_step}: "
        raise ValueError(f"{when}every marker must sit at least 2 nodes inside the domain")
    d = nodes.shape[-1]
    return np.ravel_multi_index(tuple(nodes[..., a] for a in range(d))[::-1], shape)


def clear_of_walls(lattice: VelocitySet, solid: np.ndarray) -> np.ndarray:
    """Flat mask of fluid nodes none of whose lattice neighbours is solid.

    Only such nodes may be forced: their streamed populations never come from
    bounce-back, so the predicted moments are plain gathers in every layout.
    """
    solid = np.asarray(solid, dtype=bool)
    clear = ~solid
    for c in lattice.c:
        clear &= ~np.roll(solid, tuple(-int(s) for s in reversed(c)), axis=tuple(range(solid.ndim)))
    return clear.ravel()


def link_rule_targets(rules, n_nodes: int) -> np.ndarray:
    """Flat mask of the nodes some link rule writes (open boundaries, Bouzidi walls).

    Their populations are set by the rule, not by streaming, so moments
    predicted from a plain gather would be wrong there: the reference would
    ignore the rule values and the GPU (rule pass first) would read them.
    ``LinkRules.validate`` already places every target next to a solid node,
    which ``clear_of_walls`` excludes; this mask states the invariant
    explicitly and gives the error its own message.
    """
    mask = np.zeros(n_nodes, dtype=bool)
    if rules is not None:
        mask[np.asarray(rules.node, dtype=np.int64)] = True
    return mask


def _dilate(mask: np.ndarray, margin: int) -> np.ndarray:
    """Grow a boolean box by ``margin`` nodes along every axis (a cube structuring element).

    Separable: one 1D dilation per axis, so the cost is d (2 margin + 1) array
    operations instead of (2 margin + 1)^d.
    """
    for axis in range(mask.ndim):
        grown = mask.copy()
        for s in range(1, margin + 1):
            lead = [slice(None)] * mask.ndim
            trail = [slice(None)] * mask.ndim
            lead[axis], trail[axis] = slice(s, None), slice(None, -s)
            grown[tuple(lead)] |= mask[tuple(trail)]
            grown[tuple(trail)] |= mask[tuple(lead)]
        mask = grown
    return mask


def build_band(nodes, margin, clear, shape, time_step, targets=None) -> np.ndarray:
    """Sorted flat indices of the forced band around stencil ``nodes`` (n, 3^d, d).

    ``clear`` marks the nodes that may be forced; ``targets`` (optional) the
    link-rule target nodes among the others, for the error message. Raises
    ``ValueError`` naming ``time_step`` when a stencil leaves the domain,
    touches a link-rule target (an open-boundary column, a Bouzidi wall node)
    or touches a node next to a wall.
    """
    flat = flat_indices(nodes, shape, time_step)
    if not np.all(clear[flat]):
        if targets is not None and np.any(targets[flat]):
            raise ValueError(
                f"at time step {time_step}: immersed-boundary stencils must not touch "
                "link-rule target nodes (open-boundary inlet/outlet columns, Bouzidi wall "
                "nodes); keep every marker at least 3 nodes away from them"
            )
        raise ValueError(
            f"at time step {time_step}: immersed-boundary stencils must not touch solid nodes"
        )
    if margin == 0:
        return np.unique(flat)
    sizes = np.asarray(shape[::-1])
    points = nodes.reshape(-1, nodes.shape[-1])
    lo = np.maximum(points.min(axis=0) - margin, 0)
    hi = np.minimum(points.max(axis=0) + margin + 1, sizes)
    box = np.zeros(tuple((hi - lo)[::-1]), dtype=bool)  # array order (z,) y, x
    box[tuple((points - lo).T[::-1])] = True
    window = tuple(slice(a, b) for a, b in zip(lo[::-1], hi[::-1], strict=True))
    band = _dilate(box, margin) & clear.reshape(shape)[window]
    coords = [c + start for c, start in zip(np.nonzero(band), lo[::-1], strict=True)]
    return np.ravel_multi_index(coords, shape)  # C order of the box: already sorted


class BandedBody:
    """Host-side bookkeeping shared by the reference and the fused GPU forcing.

    Places the markers for each time step, keeps the forced band (sorted flat
    node indices ``nodes_host``) around them, and turns the force on the fluid
    into the force on the body. Subclasses compute the force field and are
    told about band changes through ``_band_changed``.
    """

    def __init__(self, params):
        body: ImmersedBoundary = params.immersed
        self.body = body
        self.shape = params.shape
        self.d = params.d
        self.iterations = body.iterations
        self.uniform_force = tuple(float(f) for f in params.force)
        self.margin = 0 if body.motion is None else body.band_margin
        self._targets = link_rule_targets(params.link_rules, math.prod(params.shape))
        self._clear = clear_of_walls(params.lattice, params.solid) & ~self._targets
        self.rebuilds = 0
        self.step: int | None = None
        self.markers = body.markers_at(0.0)
        self._rebuild(stencil_nodes(self.markers), 0)

    def _rebuild(self, nodes, time_step) -> None:
        self.nodes_host = build_band(
            nodes, self.margin, self._clear, self.shape, time_step, self._targets
        )
        self._band_changed()

    def _band_changed(self) -> None:
        """Hook: the band ``nodes_host`` has been (re)built."""

    def prepare(self, time_step: int) -> bool:
        """Place the markers for the step ``time_step`` -> ``time_step + 1``.

        Returns True when the band had to be rebuilt (callers must then clear
        any force they stored on the old band).
        """
        self.step = time_step
        if self.body.motion is None:
            return False
        self.markers = self.body.markers_at(time_step + 1.0)
        nodes = stencil_nodes(self.markers)
        if inside_domain(nodes, self.shape):
            flat = flat_indices(nodes, self.shape)
            slot = np.minimum(np.searchsorted(self.nodes_host, flat), len(self.nodes_host) - 1)
            if np.all(self.nodes_host[slot] == flat):
                return False
        self._rebuild(nodes, time_step)
        self.rebuilds += 1
        return True

    @property
    def body_velocity(self) -> np.ndarray:
        """U_b at the time level the current step forces."""
        return self.body.velocity_at(0.0 if self.step is None else self.step + 1.0)

    @property
    def fluid_force(self):
        """Total force the markers put into the fluid during the last step (all passes)."""
        raise NotImplementedError

    @property
    def body_force(self) -> np.ndarray:
        """Force of the outside fluid on the body during the last step (host, float64)."""
        if self.step is None:
            return np.zeros(self.d)
        on_fluid = self.fluid_force
        on_fluid = on_fluid.get() if hasattr(on_fluid, "get") else on_fluid
        force = -np.asarray(on_fluid, dtype=np.float64)
        if self.body.motion is not None:
            du = self.body.velocity_at(self.step + 1.0) - self.body.velocity_at(self.step)
            force = force + FLUID_DENSITY * self.body.volume * du
        return force


class ImmersedForcing(BandedBody):
    """Reference forcing with whole-array operations in any array namespace ``xp``.

    ``apply(field, state, layout, time_step)`` writes the Eulerian force for
    the coming collision into a full (d, *shape) field; ``force_field`` returns
    it at the band nodes ``self.nodes`` only.
    """

    def __init__(self, params, xp=np):
        self.xp = xp
        self._params = params
        super().__init__(params)
        self.areas = xp.asarray(self.body.areas, dtype=params.dtype)
        self._fluid_force = xp.zeros(self.d, dtype=params.dtype)
        self._static_stencil = None

    def _band_changed(self) -> None:
        p = self._params
        self.nodes = self.xp.asarray(self.nodes_host)
        self.n_nodes = len(self.nodes_host)
        self._moments = self._moment_expressions(p.lattice, self.nodes_host, p.shape)
        self._compiled = {}

    @staticmethod
    def _moment_expressions(lattice, nodes, shape) -> AffineSet:
        """rho - 1 and rho u (no force) of the streamed populations, (d + 1) rows per node."""
        q, n = lattice.q, len(nodes)
        sources = np.stack([neighbour_index(nodes, [-c for c in c_k], shape) for c_k in lattice.c])
        c = np.asarray(lattice.c, dtype=np.float64)  # (q, d)
        weights = np.concatenate([np.ones((1, q)), c.T])  # (d + 1, q): 1, c_x, c_y[, c_z]
        blocks = []
        for row in weights:
            # Only the directions that contribute, in order, padded at the end with zero
            # terms: the floating-point sum is then the same as a hand-written moment.
            k = np.flatnonzero(row)
            pad = q - len(k)
            blocks.append(
                AffineSet(
                    direction=np.pad(np.broadcast_to(k, (n, len(k))), ((0, 0), (0, pad))),
                    node=np.pad(sources[k].T, ((0, 0), (0, pad))),
                    coeff=np.pad(np.broadcast_to(row[k], (n, len(k))), ((0, 0), (0, pad))),
                    constant=np.zeros(n),
                )
            )
        return AffineSet.concat(*blocks)

    def _expressions(self, layout: str) -> CompiledAffine:
        if layout not in self._compiled:
            p, xp = self._params, self.xp
            compiled = compile_affine(p.lattice, self._moments, layout, p.solid, p.wall_velocity)
            self._compiled[layout] = CompiledAffine(
                slots=xp.asarray(compiled.slots),
                coeff=xp.asarray(compiled.coeff, dtype=p.dtype),
                constant=xp.asarray(compiled.constant, dtype=p.dtype),
            )
        return self._compiled[layout]

    def _stencil(self):
        """Band slots and weights of every marker's stencil, each (n, 3^d), on the device."""
        if self._static_stencil is not None:
            return self._static_stencil
        nodes = stencil_nodes(self.markers)
        slots = np.searchsorted(self.nodes_host, flat_indices(nodes, self.shape))
        weights = stencil_weights(nodes, self.markers)
        xp = self.xp
        stencil = (xp.asarray(slots), xp.asarray(weights, dtype=self._params.dtype))
        if self.body.motion is None:
            self._static_stencil = stencil
        return stencil

    @property
    def fluid_force(self):
        return self._fluid_force

    def apply(self, field, state_flat, layout: str, time_step: int, storage=None) -> None:
        """Advance the markers to ``time_step`` + 1 and write the IBM force into ``field``."""
        rebuilt = self.prepare(time_step)
        local = self.force_field(state_flat, layout, storage)
        flat = field.reshape(self.d, -1)
        if rebuilt:
            flat[...] = 0
        flat[:, self.nodes] = local

    def force_field(self, state_flat, layout: str, storage: str | None = None):
        """Force density at ``self.nodes``, shape (d, n_nodes), for the next collision.

        ``storage`` names the 16-bit format when ``state_flat`` holds codes
        (``lbm.storage``); only the populations the moments need are decoded.
        """
        xp = self.xp
        moments = evaluate_affine(self._expressions(layout), state_flat, xp, storage=storage)
        moments = moments.reshape(self.d + 1, self.n_nodes)
        rho = 1.0 + moments[0]
        u_star = xp.stack(
            [(moments[1 + a] + 0.5 * self.uniform_force[a]) / rho for a in range(self.d)]
        )
        inverse, weights = self._stencil()
        u_body = xp.asarray(self.body_velocity, dtype=u_star.dtype)[:, None]
        rho_marker = (weights * rho[inverse]).sum(axis=1)
        force = xp.zeros((self.d, self.n_nodes), dtype=u_star.dtype)
        total = xp.zeros(self.d, dtype=u_star.dtype)
        flat_inverse = inverse.reshape(-1)
        for _ in range(self.iterations):
            u = u_star + force / (2.0 * rho)
            u_marker = (weights[None] * u[:, inverse]).sum(axis=2)  # (d, n_markers)
            f_marker = 2.0 * rho_marker * (u_body - u_marker) * self.areas
            total = total + f_marker.sum(axis=1)
            spread = (weights[None] * f_marker[:, :, None]).reshape(self.d, -1)
            for a in range(self.d):
                force[a] = force[a] + xp.bincount(
                    flat_inverse, weights=spread[a], minlength=self.n_nodes
                )
        self._fluid_force = total
        return force
