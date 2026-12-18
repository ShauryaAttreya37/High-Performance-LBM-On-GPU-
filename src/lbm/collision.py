"""Node-local collision: TRT relaxation plus Guo forcing (BGK is a special case).

Every population is split into a part that is symmetric and a part that is
antisymmetric under velocity reversal (opp(i) is the direction with
c_opp(i) = -c_i)::

    f_i^+ = (f_i + f_opp(i)) / 2        f_i^- = (f_i - f_opp(i)) / 2

The symmetric part carries the even moments (density, momentum flux) and its
relaxation rate omega_plus = 1/tau sets the viscosity. The antisymmetric part
carries the odd moments (momentum, heat flux) and omega_minus is free; it
controls numerical properties such as where a bounce-back wall effectively
sits. The TRT update is::

    f*_i = f_i - omega_plus (f_i^+ - f_i^eq+) - omega_minus (f_i^- - f_i^eq-) + S_i

Writing n_i = f_i - f_i^eq for the non-equilibrium part, this is::

    f*_i = f_i - omega_plus (n_i + n_opp(i)) / 2 - omega_minus (n_i - n_opp(i)) / 2 + S_i

which is the form used here and, line for line, in the CUDA kernels.
BGK is the case omega_minus = omega_plus, where it collapses to
f*_i = f_i - omega (f_i - f_i^eq) + S_i. Nothing in it depends on the
dimension: D2Q9 and D3Q19 differ only in their velocity sets.

Regularized collision (Latt & Chopard 2006). Of the q moments of f, only the
density, momentum and momentum flux (stress) are hydrodynamic; the rest are
"ghost" moments with no physical meaning. BGK relaxes them all by (1 - omega)
per step, so as tau -> 1/2 the ghosts are barely damped and can grow in
under-resolved shear layers. Regularization keeps only the hydrodynamic part
of the non-equilibrium populations: it projects f - f^eq onto the
second-order Hermite polynomial H_i = c_i c_i - cs^2 I and discards the rest::

    Pi^(1) = sum_i c_i c_i (f_i - f_i^eq) + (u F + F u) / 2
    n_i    = w_i / (2 cs^4) H_i : Pi^(1)
    f*_i   = f_i^eq + (1 - omega) n_i + S_i(omega = 1)

The (u F + F u)/2 term is the Guo correction: with a force, the stress the
Chapman-Enskog expansion predicts is Pi^neq + (uF + Fu)/2 (viscous stress
with Guo forcing, Krueger et al. 2017: sigma = -(1 - omega/2) [Pi^neq +
(uF + Fu)/2]). Relaxing
that corrected tensor with (1 - omega) already supplies (1 - omega)/2 of the
source's second moment, and dropping the order-1 part of f - f^eq (which
holds -F/2 of momentum, see ``lbm.forcing``) removes the -(1 - omega) F/2 of
momentum BGK keeps. Both are balanced by adding Guo's source evaluated at
omega = 1, S_i(1) = (1/2) w_i [3 (c_i - u).F + 9 (c_i.u)(c_i.F)], whose
momentum is F/2 and second moment (uF + Fu)/2. The outcome is identical to
BGK + Guo whenever f - f^eq has no ghost part (checked in the tests), so the
regularized model has BGK's viscosity and forcing and differs from it only
in resetting the ghost moments every step. Equivalently, it is MRT with
every ghost moment relaxed at rate 1, which Guo's source does not excite.

What it buys, measured (``tests/validation/test_regularized.py``): the 3D
Taylor-Green vortex at Re = 1600 on 32^3 or 64^3 (tau ~ 0.501), where BGK
and TRT diverge, runs to completion. At walls it behaves like TRT with
Lambda = (tau - 1/2)/2 (halfway bounce-back exact at tau = 7/8). It is not a
general cure: in the 2D lid-driven cavity below tau ~ 0.54 its corner nodes
misbehave and the flow is wrong or never settles, where TRT converges.

The momentum flux of the second-order equilibrium is exact on D2Q9 and
D3Q19, sum_i c_i c_i f~_i^eq = cs^2 drho I + rho u u in shifted storage, so
Pi^neq = sum_i c_i c_i f~_i - cs^2 drho I - rho u u is computed from the
populations directly, the same way as in the CUDA kernel.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from lbm.equilibrium import equilibrium
from lbm.forcing import guo_source
from lbm.lattice import VelocitySet


def momentum(lattice: VelocitySet, f) -> tuple:
    """First moments (sum_i c_ia f_i for each axis a) of a population array."""
    return tuple(
        sum(c_a * f[i] for i, c_a in enumerate(lattice.component(axis)) if c_a)
        for axis in range(lattice.d)
    )


def pre_collision_moments(lattice: VelocitySet, f, force: Sequence[float]):
    """Density deviation and Guo-corrected velocity from streamed populations.

    Returns:
        ``(delta_rho, u)`` with rho = 1 + delta_rho, ``u`` a tuple of d
        components, and rho u = sum_i c_i f_i + F/2.
    """
    delta_rho = f.sum(axis=0)
    rho = 1.0 + delta_rho
    u = tuple((j_a + 0.5 * f_a) / rho for j_a, f_a in zip(momentum(lattice, f), force, strict=True))
    return delta_rho, u


def collide(
    lattice: VelocitySet,
    f,
    omega_plus,
    omega_minus,
    force: Sequence[float],
    xp=np,
    regularized: bool = False,
):
    """Apply one TRT (or regularized) + Guo collision to every node of ``f`` (shape ``(q, ...)``).

    Args:
        lattice: Velocity set.
        f: Shifted populations after streaming and boundary handling.
        omega_plus: Symmetric relaxation rate, 1/tau. A scalar, or an array
            that broadcasts against one field, e.g. shape ``(nx,)`` for a rate
            per x column (``SimulationParams.relaxation_profile``); the Guo
            source then uses each node's own rates.
        omega_minus: Antisymmetric relaxation rate (equal to omega_plus for BGK),
            scalar or array like ``omega_plus``.
            Ignored when ``regularized``: that model has the single rate omega_plus.
        force: Body-force density, d components, each a scalar or a field-shaped array.
        xp: Array namespace.
        regularized: Use the regularized model (module docstring) instead of TRT.

    Returns:
        New array of post-collision shifted populations; ``f`` is not modified.
    """
    delta_rho, u = pre_collision_moments(lattice, f, force)
    feq = equilibrium(lattice, delta_rho, u, xp)
    if regularized:
        stress = non_equilibrium_stress(lattice, f, delta_rho, u, force)
        post = feq + (1.0 - omega_plus) * hermite2_populations(lattice, stress, xp)
        if any(not _is_zero(f_a) for f_a in force):
            post = post + guo_source(lattice, u, force, 1.0, 1.0, xp)
        return post
    non_eq = f - feq
    non_eq_opp = non_eq[list(lattice.opposite)]
    post = (
        f - (0.5 * omega_plus) * (non_eq + non_eq_opp) - (0.5 * omega_minus) * (non_eq - non_eq_opp)
    )
    if any(not _is_zero(f_a) for f_a in force):
        post = post + guo_source(lattice, u, force, omega_plus, omega_minus, xp)
    return post


def non_equilibrium_stress(lattice: VelocitySet, f, delta_rho, u, force) -> dict:
    """Force-corrected non-equilibrium momentum flux Pi^(1), the a <= b components.

    Pi^(1)_ab = sum_i c_ia c_ib f~_i - cs^2 drho delta_ab - rho u_a u_b + (u_a F_b + F_a u_b) / 2

    Returns:
        ``{(a, b): field}`` for every a <= b (d (d + 1) / 2 components).
    """
    rho = 1.0 + delta_rho
    stress = {}
    for a in range(lattice.d):
        for b in range(a, lattice.d):
            flux = sum(c_i[a] * c_i[b] * f[i] for i, c_i in enumerate(lattice.c) if c_i[a] * c_i[b])
            pi = flux - rho * u[a] * u[b] + 0.5 * (u[a] * force[b] + force[a] * u[b])
            stress[a, b] = pi - lattice.cs2 * delta_rho if a == b else pi
    return stress


def hermite2_populations(lattice: VelocitySet, stress: dict, xp=np):
    """Populations n_i = w_i / (2 cs^4) (c_i c_i - cs^2 I) : Pi of a symmetric tensor Pi.

    ``stress`` holds the a <= b components; off-diagonal ones count twice in
    the double contraction. The result has zero mass and momentum and
    momentum flux Pi, and nothing else: no ghost moment.
    """
    cs2 = lattice.cs2
    trace = sum(stress[a, a] for a in range(lattice.d))
    terms = []
    for c_i, w_i in zip(lattice.c, lattice.w, strict=True):
        contraction = sum(
            (1 if a == b else 2) * c_i[a] * c_i[b] * pi
            for (a, b), pi in stress.items()
            if c_i[a] * c_i[b]
        )
        terms.append(w_i / (2.0 * cs2 * cs2) * (contraction - cs2 * trace))
    return xp.stack(terms)


def _is_zero(value) -> bool:
    """True for a scalar zero force component; arrays always count as a force."""
    return isinstance(value, int | float) and value == 0.0
