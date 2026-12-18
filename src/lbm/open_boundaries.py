"""Open boundaries for flow along +x: Zou-He velocity inlet and pressure outlet.

Layout: the x = 0 layer and the x = nx - 1 layer are solid nodes at rest; the
populations that would stream out of them into the first / last fluid column
are set by link rules (``lbm.link_rules``). The kernels need nothing new.

Zou & He (1997), in the general form of Hecht & Harting (2010) that covers
D2Q9 and D3Q19 alike. At a boundary node with inward unit normal n, the
populations with c.n = +1 are unknown, the rest have streamed in. Mass and
normal momentum give::

    rho (1 - u_n) = S_0 + 2 S_-      S_0 = sum over c.n = 0,  S_- = sum over c.n = -1

so prescribing u (inlet) fixes rho, and prescribing rho (outlet, with zero
tangential velocity) fixes u_n. Then every unknown population is the
bounce-back of its opposite plus the equilibrium difference, plus a
transverse correction that makes the tangential momentum come out right::

    f_j = f_opp(j) + 6 w_j rho (c_j . u) - sum_t (c_j . t) N_t
    N_t = 1/2 sum_{c.n = 0} f_k (c_k . t) - 1/3 rho u_t        (t: tangential axes)

The node then has exactly the prescribed velocity (inlet) or density
(outlet). Once u or rho is fixed, every right-hand side above is linear in the
streamed populations, and those are post-collision populations of the
previous step, so each Zou-He population is an affine link rule.

Corner nodes (next to both the open layer and a channel wall) get the full
Zou-He treatment too: every unknown population is set by the rule, also the
one that streams in from the wall corner. Both alternatives were tried and
are unstable in long runs (2D channel, u_max = 0.05, tau = 0.65):

* Zou-He only for the populations coming from the open layer, bounce-back
  for the one from the wall: density and momentum at the node no longer match
  the prescribed values, and mass grows until the run blows up (~150k steps).
* plain bounce-back on the whole corner node: mass still grows, by a factor
  ~2 every 40k steps.

With full Zou-He at the corners the same channel reaches a steady state
whose mass changes by 6e-12 per 40k steps.

Non-reflecting outlet (``outlet="nonreflecting"``). A fixed-density outlet
is, for sound, a pressure-release end: an arriving pressure wave goes back
inverted (reflection coefficient -1). In a box without walls (the sphere
cases) nothing damps that wave, and it rings between inlet and outlet for
hundreds of convective times (on the Re 100 sphere: 3.5 % r.m.s. on the drag). In linear
acoustics with mean flow U along +x, a plane wave travelling downstream
carries delta p = rho0 cs delta u, one travelling upstream delta p =
-rho0 cs delta u. An outlet lets the first leave without creating the
second if it imposes the first relation at the node (the characteristic, or
"impedance-matched", condition of Thompson / Poinsot-Lele, with the
upstream-wave amplitude set to zero)::

    rho - rho0 = (rho0 / cs) (u_x - U)                     (cs^2 delta rho = delta p)

Combined with the Zou-He balance rho (1 + u_x) = K (K = S_0 + 2 S_-, known),
this is a quadratic in u_x; linearised about (rho0, U) it gives::

    rho = rho0^2 / (rho0 + a (1 + U)) + a K / (rho0 + a (1 + U)),    a = rho0 / cs

which is again affine in the streamed populations, so the rule stays a link
rule (no kernel change), and rho u_x = K - rho follows as before. In general,
for a condition rho - rho0 = b (rho0 / cs)(u_x - U), the plane-wave reflection
coefficient is (b - 1) / (b + 1): b = 0 is the pressure outlet (-1), b = inf a
velocity outlet (+1), b = 1 this one (0). U is the inflow x velocity at the
same cross-section node, so a fully developed channel profile leaves through
the outlet undisturbed. Only this normal acoustic characteristic is
absorbed: the outlet still sets the tangential velocity to zero, a
Dirichlet condition that reflects vortical and obliquely incident content
of a wake. The price: in a wake, where u_x < U, the outlet
density drops by (rho0 / cs)(U - u_x), a pressure of cs rho0 (U - u_x).
That can exceed the dynamic pressure of the deficit, so the outlet must sit
where the wake deficit is small (and the effect on the body measured).
Inlet instability (``INLET_CELL_REYNOLDS_LIMIT``). In 3D, at low viscosity,
the first fluid column behind any inflow boundary carries a growing mode:
linearised one-step operator of a 4 x 4 x 12 periodic-sided box at tau =
0.508, U = 0.05 has |lambda| = 1.030 (lambda ~ 0.23 + 1.00i, a ~4.7-step
oscillation), 97 % of the mode on x = 1, mostly the rest population, a
density fluctuation with no momentum, varying in both y and z. It is the
same for every way of closing the inlet tried: Zou-He (1.030), Zou-He with
fixed density (1.012), constant equilibrium populations (1.025), velocity
bounce-back (1.021), and for BGK (1.036) or any TRT Lambda. It vanishes at
U = 0 (0.9997) and for tau >= 0.524 at U = 0.05 (0.9937). What removes it is
a lower relaxation rate on the inlet columns: a viscosity raised smoothly
(cosine ramp, tau 0.6 -> bulk) over the first 4 columns gives |lambda| =
0.9987 at tau = 0.508 with the non-reflecting outlet. An abrupt change of
tau, or one node only, leaves a period-2 mode at the jump. Inlet rules can
only set the populations that arrive from the closed layer, so the ramp is a
relaxation-time profile (``inlet_ramp`` -> ``SimulationParams.tau_profile_x``).
In uniform inflow, 4 D or more ahead of a body, the extra viscosity acts on
a flow without shear, so it costs nothing measurable (checked on Re 100).

Measured on a right-going density pulse in a 2D channel (U = 0.05,
tau = 0.55): the pressure outlet sends back 0.91 of the amplitude, this one
0.001 (at U = 0, 0.05 and 0.1 alike). On the 3D sphere wake (Re 100, D = 16,
``lbm.cases.sphere_wake``) it cuts the drag ripple from 3.5 % to 0.03 % r.m.s.
and leaves the mean drag unchanged to 0.02 %. It absorbs waves that arrive
head-on; waves running sideways in a periodic box (grazing incidence) are
only absorbed slowly, which is the residual 0.03 %.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from lbm.geometry import neighbour_index
from lbm.lattice import VelocitySet
from lbm.link_rules import AffineSet, LinkRules

RAMP_TAU = 0.6
RAMP_WIDTH = 4
OUTLETS = ("pressure", "nonreflecting")
INLET_CELL_REYNOLDS_LIMIT = 6.25
"""Largest cell Reynolds number U dx / nu at which the 3D inlet was found stable.

Measured in an empty box with 1e-3 density noise (TRT, D3Q19): 6.25 stable at
U = 0.025, 0.05 and 0.1; 7.5 and above diverge. For a body of D nodes,
Re_cell = Re / D, so without the inlet ramp Re 300 needs D >= 48. The cause
is the relaxation of the inlet column itself (see "Inlet instability" in the
module docstring), so no link rule can lift it; the viscosity ramp on the
first ``RAMP_WIDTH`` columns (``inlet_ramp``, tau ``RAMP_TAU`` -> bulk) does,
and Re 300 runs at D = 16 and 24 with it.
"""
CS = 1.0 / np.sqrt(3.0)
"""Lattice speed of sound (D2Q9 and D3Q19)."""


class _Expr:
    """Affine expression in *full* populations f*_k(y): const + sum coeff * f*."""

    def __init__(self, terms=None, const: float = 0.0):
        self.terms: dict[tuple[int, int], float] = defaultdict(float, terms or {})
        self.const = const

    def __add__(self, other: _Expr) -> _Expr:
        out = _Expr(dict(self.terms), self.const + other.const)
        for key, a in other.terms.items():
            out.terms[key] += a
        return out

    def scaled(self, factor: float) -> _Expr:
        return _Expr({k: a * factor for k, a in self.terms.items()}, self.const * factor)

    def shifted_row(self, lattice: VelocitySet, target_direction: int):
        """(terms, constant) of the same rule written for shifted storage f~ = f - w."""
        const = self.const - lattice.w[target_direction]
        row = []
        for (k, y), a in self.terms.items():
            if a != 0.0:
                row.append((k, y, a))
                const += a * lattice.w[k]
        return row, const


def _streamed(lattice: VelocitySet, k: int, x: int, solid_flat, shape) -> _Expr:
    """Full streamed population f_k(x, t+1) at a node next to resting walls."""
    source = int(neighbour_index([x], [-c for c in lattice.c[k]], shape)[0])
    if solid_flat[source]:
        return _Expr({(int(lattice.opposite[k]), x): 1.0})
    return _Expr({(k, source): 1.0})


def _boundary_column(solid: np.ndarray, column: int) -> np.ndarray:
    """Flat indices of the fluid nodes in x column ``column``."""
    shape = solid.shape
    cross = np.flatnonzero(~solid[..., column].ravel())
    coords = np.unravel_index(cross, solid[..., column].shape)
    return np.ravel_multi_index((*coords, np.full(cross.size, column)), shape)


def _outlet_density(known: _Expr, rho_out: float, u_ref: float | None) -> _Expr:
    """Density at an outlet node: fixed, or the linearised characteristic condition.

    ``known`` is K = S_0 + 2 S_- with rho (1 + u_x) = K. With ``u_ref`` None
    the density is ``rho_out`` (Zou-He pressure outlet); otherwise it obeys
    rho - rho0 = (rho0 / cs)(u_x - u_ref), linearised (see the module docstring).
    """
    if u_ref is None:
        return _Expr(const=rho_out)
    a = rho_out / CS
    denominator = rho_out + a * (1.0 + u_ref)
    return known.scaled(a / denominator) + _Expr(const=rho_out**2 / denominator)


def _zou_he(
    lattice, solid, layer_mask, column, normal_sign, velocity=None, rho_out=None, u_ref=None
):
    """Zou-He rules for the fluid column next to ``layer_mask`` (inlet or outlet layer).

    ``u_ref`` (outlet only, shape of ``solid``): reference outflow velocity of
    the non-reflecting outlet at each node; None for a fixed-density outlet.
    """
    shape = solid.shape
    solid_flat = solid.ravel()
    layer_flat = layer_mask.ravel()
    c = np.asarray(lattice.c)
    c_n = normal_sign * c[:, 0]
    tangential = range(1, lattice.d)
    nodes, directions, rows, constants = [], [], [], []
    for x in _boundary_column(solid, column).tolist():
        streamed = {k: _streamed(lattice, k, x, solid_flat, shape) for k in range(lattice.q)}
        s0 = _Expr()
        for k in np.flatnonzero(c_n == 0):
            s0 = s0 + streamed[k]
        s_minus = _Expr()
        for k in np.flatnonzero(c_n == -1):
            s_minus = s_minus + streamed[k]
        known = s0 + s_minus.scaled(2.0)
        if velocity is not None:
            u = velocity[(slice(None), *np.unravel_index(x, shape))]
            u_n = normal_sign * u[0]
            rho = known.scaled(1.0 / (1.0 - u_n))
            rho_u = [rho.scaled(float(u_a)) for u_a in u]
        else:
            reference = None if u_ref is None else float(u_ref.ravel()[x])
            rho = _outlet_density(known, rho_out, reference)
            rho_u_n = rho + known.scaled(-1.0)
            rho_u = [rho_u_n.scaled(float(normal_sign))] + [_Expr() for _ in tangential]
        transverse = {}
        for t in tangential:
            half_sum = _Expr()
            for k in np.flatnonzero(c_n == 0):
                if c[k, t]:
                    half_sum = half_sum + streamed[k].scaled(0.5 * c[k, t])
            transverse[t] = half_sum + rho_u[t].scaled(-1.0 / 3.0)
        unknown = np.flatnonzero(c_n == 1)
        sources = [
            int(neighbour_index([x], [-cc for cc in lattice.c[j]], shape)[0]) for j in unknown
        ]
        if not any(layer_flat[s] for s in sources):
            continue
        for j in unknown:
            value = streamed[int(lattice.opposite[j])]
            for a in range(lattice.d):
                if c[j, a]:
                    value = value + rho_u[a].scaled(6.0 * lattice.w[j] * c[j, a])
            for t in tangential:
                if c[j, t]:
                    value = value + transverse[t].scaled(-float(c[j, t]))
            row, const = value.shifted_row(lattice, int(j))
            nodes.append(x)
            directions.append(int(j))
            rows.append(row)
            constants.append(const)
    return LinkRules(
        np.asarray(nodes, dtype=np.int64),
        np.asarray(directions, dtype=np.int64),
        AffineSet.from_lists(rows, constants),
    )


def open_channel(
    lattice: VelocitySet,
    solid: np.ndarray,
    inflow,
    rho_out: float = 1.0,
    outlet: str = "pressure",
):
    """Close the x = 0 and x = nx - 1 layers and return Zou-He inlet + outlet rules.

    Args:
        lattice: Velocity set.
        solid: Solid mask (walls, bodies) of shape (ny, nx) or (nz, ny, nx).
            The first and last x layers are overwritten.
        inflow: Inlet velocity, broadcastable to (d, *cross_section), applied
            at the first fluid column x = 1.
        rho_out: Density imposed at the last fluid column x = nx - 2 (the
            reference density rho0 of the non-reflecting outlet).
        outlet: ``"pressure"`` (Zou-He, fixed density; reflects sound) or
            ``"nonreflecting"`` (characteristic condition relative to the
            inflow x velocity of the same cross-section node).

    Returns:
        ``(solid, rules)``: the new solid mask and the ``LinkRules``.
    """
    if outlet not in OUTLETS:
        raise ValueError(f"outlet must be one of {OUTLETS}; got {outlet!r}")
    solid = np.array(solid, dtype=bool)
    if solid.shape[-1] < 4:
        raise ValueError("an open channel needs at least 4 nodes along x")
    inlet_layer = np.zeros_like(solid)
    outlet_layer = np.zeros_like(solid)
    inlet_layer[..., 0] = ~solid[..., 0]
    outlet_layer[..., -1] = ~solid[..., -1]
    solid[..., 0] = True
    solid[..., -1] = True
    shape = solid.shape
    velocity = np.zeros((lattice.d, *shape))
    velocity[..., 1] = np.broadcast_to(np.asarray(inflow, dtype=np.float64), velocity[..., 1].shape)
    u_ref = None
    if outlet == "nonreflecting":
        u_ref = np.zeros(shape)
        u_ref[..., -2] = velocity[0][..., 1]
    rules = LinkRules.concat(
        _zou_he(lattice, solid, inlet_layer, 1, +1, velocity=velocity),
        _zou_he(lattice, solid, outlet_layer, shape[-1] - 2, -1, rho_out=rho_out, u_ref=u_ref),
    )
    return solid, rules


def inlet_ramp(
    nx: int, bulk_tau: float, ramp_tau: float = RAMP_TAU, width: int = RAMP_WIDTH
) -> np.ndarray:
    """Relaxation time per x column (``SimulationParams.tau_profile_x``) that calms the inlet.

    The first ``width`` fluid columns (x = 1 .. width) follow a raised cosine
    from ``ramp_tau`` down towards ``bulk_tau``; x = width + 1 onwards is the
    bulk. The closed layer x = 0 never collides and gets ``ramp_tau``. Values
    never drop below ``bulk_tau``. Why and why smooth: module docstring,
    "Inlet instability" (|lambda| 1.030 -> 0.9987 at tau 0.508, U 0.05).
    """
    if width < 1:
        raise ValueError(f"width must be >= 1 column; got {width}")
    if not ramp_tau > 0.5:
        raise ValueError(f"ramp_tau must be > 0.5; got {ramp_tau}")
    if nx < width + 2:
        raise ValueError(f"nx = {nx} leaves no room for a {width}-column ramp")
    tau = np.full(nx, float(bulk_tau))
    columns = np.arange(width)
    tau[1 : width + 1] = bulk_tau + (ramp_tau - bulk_tau) * 0.5 * (
        1 + np.cos(np.pi * columns / width)
    )
    tau[0] = ramp_tau
    return np.maximum(tau, bulk_tau)
