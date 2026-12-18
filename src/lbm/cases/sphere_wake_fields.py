"""Flow-field output of the sphere-wake case: mid-plane slices and 3D vortex snapshots.

Pure functions of a grid (shape, sphere centre, diameter) and host fields, so the
case module (``lbm.cases.sphere_wake``) stays about running and bookkeeping.

* Slices: rho, u, the solid flag and the normal vorticity on the two mid-planes
  through the sphere centre (xy at z = centre, xz at y = centre) and on the
  cross-stream plane ``CROSS_PLANE_D`` diameters behind it. Full resolution
  unless asked otherwise or the file would pass ``SLICE_BUDGET_BYTES``.
* Volumes: Q (``lbm.vortex_id``), streamwise vorticity and speed, in units of
  D and U, float16, with the geometry the renderer needs in every file. The crop
  never reaches the closed inlet and outlet layers (x = 0 and nx - 1). Q and w_x
  are 0 on solid nodes and on fluid nodes next to one, whose differences would
  read the staircase u = 0 wall (``vortex_id.near_solid``); |u| is not masked.
  Every file also holds ``fluid`` (uint8, same grid, ``FLUID_CODES``) so the
  renderer can see what was masked.

Coordinates are in diameters from the sphere centre; arrays are (z, y, x).
"""

from __future__ import annotations

import numpy as np

from lbm.vortex_id import near_solid, vortex_fields

CROSS_PLANE_D = 2.0
"""Distance (in D) of the saved cross-stream plane behind the sphere centre."""
SLICE_BUDGET_BYTES = 128_000_000
"""Largest uncompressed size of one slices file (~100 MB once compressed; the planes
compress only ~1.3x). Full-resolution slices that would exceed it are sub-sampled."""
SLICE_BYTES_PER_NODE = 5 * 4 + 1
"""rho, three velocity components, the normal vorticity (float32) and the solid flag."""
VOLUME_UNITS = {"q": "(U / D)^2", "omega_x": "U / D", "speed": "U", "time": "D / U"}
FLUID_CODES = {
    0: "solid node: q and omega_x set to 0, speed 0",
    1: "fluid node with a solid 6-neighbour: q and omega_x set to 0 (staircase wall)",
    2: "fluid node: q and omega_x from fluid-only differences",
}
"""Values of the uint8 ``fluid`` array stored with every 3D snapshot (``fluid > 0`` is fluid)."""


def slice_stride(shape, diameter: int, snapshots: int, nodes_per_d: int | None):
    """(stride, capped): the requested sub-sampling, raised until the file fits the budget."""
    nz, ny, nx = shape
    requested = 1 if nodes_per_d is None else max(1, diameter // nodes_per_d)

    def size(stride: int) -> int:
        planes = [(ny, nx), (nz, nx), (nz, ny)]
        nodes = sum(len(range(0, a, stride)) * len(range(0, b, stride)) for a, b in planes)
        return snapshots * nodes * SLICE_BYTES_PER_NODE

    stride = requested
    while size(stride) > SLICE_BUDGET_BYTES:
        stride += 1
    return stride, stride != requested


def _plane(values: np.ndarray, axis: int, index: int) -> np.ndarray:
    """2D float32 slice of a (z, y, x) field at ``index`` along ``axis``."""
    return np.asarray(np.take(values, index, axis=axis), dtype=np.float32)


def _d(values: np.ndarray, axis: int) -> np.ndarray:
    """Central difference along a plane axis (0: rows, 1: columns), one-sided at edges."""
    return np.gradient(values, axis=axis)


def _cross_plane(centre, diameter: int, nx: int) -> int:
    return min(round(centre[0] + CROSS_PLANE_D * diameter), nx - 2)


def wake_slices(fields, centre, diameter: int, stride: int) -> dict:
    """Planes at full resolution (rows, columns): xy (y, x), xz (z, x), yz (z, y);
    the vorticity is computed there, then everything is sub-sampled."""
    _, cy, cz = (round(c) for c in centre)
    x_cross = _cross_plane(centre, diameter, fields.rho.shape[-1])
    named = {"rho": fields.rho, "ux": fields.u[0], "uy": fields.u[1], "uz": fields.u[2]}
    out = {}
    for plane, axis, index in (("xy", 0, cz), ("xz", 1, cy), ("yz", 2, x_cross)):
        for label, values in named.items():
            out[f"{plane}_{label}"] = _plane(values, axis, index)
        out[f"{plane}_solid"] = np.take(fields.solid, index, axis=axis)
    # Normal vorticity in lattice units (1 / step); rows and columns as listed above.
    out["xy_vorticity_z"] = _d(out["xy_uy"], 1) - _d(out["xy_ux"], 0)  # dv/dx - du/dy
    out["xz_vorticity_y"] = _d(out["xz_ux"], 0) - _d(out["xz_uz"], 1)  # du/dz - dw/dx
    out["yz_vorticity_x"] = _d(out["yz_uz"], 1) - _d(out["yz_uy"], 0)  # dw/dy - dv/dz
    return {k: np.ascontiguousarray(v[::stride, ::stride]) for k, v in out.items()}


def slice_coordinates(shape, centre, diameter: int, stride: int) -> dict:
    """Node coordinates (in D, from the sphere centre) of the saved slices."""
    nz, ny, nx = shape
    cx, cy, cz = centre
    n = diameter
    return {
        "x_d": (np.arange(nx)[::stride] - cx) / n,
        "y_d": (np.arange(ny)[::stride] - cy) / n,
        "z_d": (np.arange(nz)[::stride] - cz) / n,
        "cross_plane_x_d": (_cross_plane(centre, n, nx) - cx) / n,
        "slice_spacing_d": stride / n,
        "slice_stride": stride,
    }


VOLUME_FIELDS = ("q", "omega_x", "speed")
MASKED_FIELDS = ("q", "omega_x")
"""Volume fields set to 0 on solid nodes and their neighbours (``FLUID_CODES`` 0 and 1)."""


def crop_box(shape, centre, diameter: int, crop) -> tuple[slice, slice, slice]:
    """(z, y, x) index slices of the nodes with x in [x0, x1] D and |y|, |z| <= r D
    around the sphere centre, clipped to the grid and, along x, to the fluid columns
    1 .. nx - 2 (x = 0 and nx - 1 are the closed inlet and outlet layers)."""
    x0, x1, r = crop
    bounds = [(centre[2] - r * diameter, centre[2] + r * diameter),
              (centre[1] - r * diameter, centre[1] + r * diameter),
              (centre[0] + x0 * diameter, centre[0] + x1 * diameter)]  # fmt: skip
    limits = [(0, shape[0] - 1), (0, shape[1] - 1), (1, shape[2] - 2)]
    return tuple(
        slice(max(first, int(np.ceil(lo))), min(last, int(np.floor(hi))) + 1)
        for (lo, hi), (first, last) in zip(bounds, limits, strict=True)
    )


def volume_geometry(shape, centre, diameter: int, stride: int, crop, fields) -> dict:
    """Grid of the 3D snapshots: shape after crop and stride, spacing and the origin
    (x, y, z of the first kept node) in D from the sphere centre."""
    box = crop_box(shape, centre, diameter, crop)
    first = [b.start for b in box]  # (z, y, x)
    return {
        "array_order": "(z, y, x)",
        "shape": [len(range(b.start, b.stop, stride)) for b in box],
        "spacing_d": stride / diameter,
        "origin_d": [
            (first[2] - centre[0]) / diameter,
            (first[1] - centre[1]) / diameter,
            (first[0] - centre[2]) / diameter,
        ],  # fmt: skip
        "crop_d": [float(c) for c in crop],
        "fields": list(fields),
        "fluid_codes": {str(k): v for k, v in FLUID_CODES.items()},
        "sphere_centre_d": [0.0, 0.0, 0.0],
        "sphere_radius_d": 0.5,
        "stride": stride,
        "units": VOLUME_UNITS,
    }


def volume_metadata(geometry: dict, t: float, identity: dict) -> dict:
    """Keys stored in every 3D snapshot (the renderer's data contract): time, grid
    geometry and the run's identity (stamp, snapshot index, Re, D, storage)."""
    return {
        "time": np.float64(t),
        "spacing_d": np.float64(geometry["spacing_d"]),
        "origin_d": np.asarray(geometry["origin_d"]),
        "sphere_centre_d": np.asarray(geometry["sphere_centre_d"]),
        "sphere_radius_d": np.float64(geometry["sphere_radius_d"]),
        "stride": np.int64(geometry["stride"]),
        "stamp": np.str_(identity["stamp"]),
        "snapshot": np.int64(identity["snapshot"]),
        "reynolds": np.float64(identity["reynolds"]),
        "diameter": np.int64(identity["diameter"]),
        "storage": np.str_(identity["storage"]),
    }


def fluid_codes(solid) -> np.ndarray:
    """uint8 ``FLUID_CODES`` of every node: 0 solid, 1 next to a solid node, 2 fluid."""
    solid = np.asarray(solid, dtype=bool)
    codes = np.full(solid.shape, 2, dtype=np.uint8)
    codes[near_solid(solid)] = 1
    codes[solid] = 0
    return codes


def volume_arrays(fields, centre, diameter, u_inlet, stride, crop, names=VOLUME_FIELDS, xp=np):
    """float16 Q (U / D)^-2, w_x D / U and |u| / U (those in ``names``) over the crop,
    plus the uint8 ``fluid`` codes of the same nodes.

    The crop is cut with a one-node halo, so the central differences at its faces
    use the true neighbours, and the result equals the whole-field values there.
    The codes come from ``fields.solid`` at full resolution (before the stride);
    Q and w_x are set to 0 wherever the code is below 2.
    """
    box = crop_box(fields.u[0].shape, centre, diameter, crop)
    halo = tuple(slice(max(0, b.start - 1), min(n, b.stop + 1))
                 for b, n in zip(box, fields.u[0].shape, strict=True))  # fmt: skip
    raw = vortex_fields(*(u[halo] for u in fields.u), xp=xp)
    keep = tuple(slice(b.start - h.start, b.stop - h.start, stride)
                 for b, h in zip(box, halo, strict=True))  # fmt: skip
    codes = fluid_codes(fields.solid[halo])[keep]
    rate = u_inlet / diameter
    scale = {"q": 1 / rate**2, "omega_x": 1 / rate, "speed": 1 / u_inlet}
    wall = codes < 2
    out = {}
    for k in names:
        values = raw[k][keep] * scale[k]
        if k in MASKED_FIELDS:
            values = np.where(wall, 0.0, values)
        out[k] = values.astype(np.float16)
    return out | {"fluid": codes}
