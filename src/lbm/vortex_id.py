"""Vortex identification: Q-criterion, streamwise vorticity and speed, slab by slab.

A vortex is a region where rotation beats strain. With the velocity gradient
g_ij = du_i / dx_j split into its strain rate S = (g + g^T) / 2 and rotation
rate Omega = (g - g^T) / 2, Hunt, Wray & Moin (1988) define::

    Q = (|Omega|^2 - |S|^2) / 2 = -1/2 sum_ij g_ij g_ji

(the second form needs no S or Omega arrays). Q > 0 marks vortex cores:
solid-body rotation at rate w gives Q = w^2, a pure shear Q = 0. An
iso-surface of Q is the standard picture of the hairpin vortices behind a
sphere at Re 300. The streamwise vorticity w_x = du_z/dy - du_y/dz colours
those surfaces by their sense of rotation.

Gradients are central differences (one-sided at the array ends), the same as
``numpy.gradient``; a periodic axis is not wrapped. The field is processed in
slabs of ``slab`` z-layers plus one halo layer on each side, so central
differences across slab boundaries are exact. Device memory peaks at ~16
arrays of (slab + 2) x ny x nx nodes (3 inputs, 9 gradients, Q temporaries,
w_x and |u|): bounded along z, but growing with the cross-section.
Arrays are indexed (z, y, x); results are in lattice units (1 / step^2 for Q,
1 / step for w_x) and the caller scales them.

Solid nodes report u = 0, so a difference that reads one sees a staircase
wall with u = 0 on the solid node itself, not the Bouzidi wall position, and
gives spurious Q and w_x (of order (U / step)^2 at the closed end layers).
``near_solid`` marks those nodes (the solid ones and their 6 neighbours) so the
caller can mask them.
"""

from __future__ import annotations

import numpy as np

AXIS = {0: 2, 1: 1, 2: 0}
"""Array axis of coordinate x_j (j = 0, 1, 2 for x, y, z) in (z, y, x) storage."""


def _gradient(components, xp) -> list[list]:
    """g[i][j] = du_i / dx_j on one block (central, one-sided at the block ends)."""
    return [[xp.gradient(u, axis=AXIS[j]) for j in range(3)] for u in components]


def _block_quantities(block, xp) -> dict:
    g = _gradient(block, xp)
    q = -0.5 * sum(g[i][j] * g[j][i] for i in range(3) for j in range(3))
    omega_x = g[2][1] - g[1][2]
    speed = xp.sqrt(sum(u * u for u in block))
    return {"q": q, "omega_x": omega_x, "speed": speed}


def _slab_ranges(nz: int, slab: int, stride: int):
    """(z0, z1) chunks whose starts are multiples of ``stride`` (keeps subsampling global)."""
    step = max(stride, (slab // stride) * stride)
    return [(z0, min(z0 + step, nz)) for z0 in range(0, nz, step)]


def vortex_fields(ux, uy, uz, *, stride: int = 1, slab: int = 32, xp=np) -> dict:
    """Q, w_x and |u| on every ``stride``-th node, as host arrays.

    Args:
        ux, uy, uz: Velocity components, host arrays of shape (nz, ny, nx).
        stride: Keep every stride-th node along each axis (computed at full
            resolution first).
        slab: z-layers per chunk sent to ``xp`` (numpy keeps the input dtype;
            on the GPU each slab is computed in float32).
    """
    if stride < 1:
        raise ValueError(f"stride must be >= 1; got {stride}")
    shape = np.shape(ux)
    if np.shape(uy) != shape or np.shape(uz) != shape or len(shape) != 3:
        raise ValueError(f"velocity components must share one 3D shape; got {shape}")
    dtype = None if xp is np else np.float32
    out = {key: [] for key in ("q", "omega_x", "speed")}
    for z0, z1 in _slab_ranges(shape[0], slab, stride):
        lo, hi = max(z0 - 1, 0), min(z1 + 1, shape[0])
        block = [xp.asarray(u[lo:hi], dtype=dtype) for u in (ux, uy, uz)]
        keep = slice(z0 - lo, z1 - lo, stride)
        for key, v in _block_quantities(block, xp).items():
            part = v[keep, ::stride, ::stride]
            out[key].append(part.get() if hasattr(part, "get") else np.asarray(part))
    return {key: np.concatenate(parts) for key, parts in out.items()}


def near_solid(solid) -> np.ndarray:
    """Solid nodes plus the nodes one step from a solid node along x, y or z.

    These are the nodes whose central-difference stencil reads a solid node, so
    their Q and w_x see the staircase u = 0 wall. The array ends are not wrapped.
    Returns a new boolean array; ``solid`` is left alone.
    """
    solid = np.asarray(solid, dtype=bool)
    near = solid.copy()
    for axis in range(solid.ndim):
        lower = [slice(None)] * solid.ndim
        upper = [slice(None)] * solid.ndim
        lower[axis], upper[axis] = slice(None, -1), slice(1, None)
        near[tuple(lower)] |= solid[tuple(upper)]
        near[tuple(upper)] |= solid[tuple(lower)]
    return near
