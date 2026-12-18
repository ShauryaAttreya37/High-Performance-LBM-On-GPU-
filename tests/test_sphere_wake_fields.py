"""3D volume snapshots of the sphere wake: crop clipping and the solid-wall mask (CPU)."""

from types import SimpleNamespace

import numpy as np
import pytest

from lbm.cases.sphere_wake_fields import FLUID_CODES, crop_box, volume_arrays

SHAPE = (24, 24, 50)  # (z, y, x); x = 0 and x = 49 are the closed inlet and outlet layers
CENTRE = (19.0, 11.5, 11.5)  # (x, y, z)
DIAMETER = 6
U = 0.05
SPIN = 0.005  # solid-body rotation about x on top of the uniform stream
WHOLE = (-9.0, 99.0, 9.0)  # a crop larger than the box


def sphere_in_a_stream():
    """Uniform flow U plus a rotation about x through a sphere; u = 0 on solid nodes."""
    z, y, x = np.indices(SHAPE, dtype=np.float64)
    cx, cy, cz = CENTRE
    solid = (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2 <= (DIAMETER / 2) ** 2
    solid[..., 0] = solid[..., -1] = True
    u = [np.full(SHAPE, U), -SPIN * (z - cz), SPIN * (y - cy)]
    u = [np.where(solid, 0.0, c) for c in u]
    return SimpleNamespace(u=tuple(u), solid=solid)


def expected_codes(solid):
    """0 solid, 1 fluid with a solid 6-neighbour, 2 fluid elsewhere."""
    padded = np.pad(solid, 1)
    near = solid.copy()
    for axis in range(3):
        for shift in (-1, 1):
            near |= np.roll(padded, shift, axis=axis)[1:-1, 1:-1, 1:-1]
    return np.where(solid, 0, np.where(near, 1, 2)).astype(np.uint8)


def test_the_crop_stops_short_of_the_closed_end_layers():
    z, y, x = crop_box(SHAPE, CENTRE, DIAMETER, WHOLE)
    assert (z.start, z.stop, y.start, y.stop) == (0, 24, 0, 24)
    assert (x.start, x.stop) == (1, 49)  # x = 1 .. nx - 2
    inside = crop_box(SHAPE, CENTRE, DIAMETER, (-0.5, 1.0, 0.5))[2]
    assert (inside.start, inside.stop) == (16, 26)  # unchanged away from the ends


def test_q_and_omega_x_are_zero_on_and_next_to_solid_nodes():
    fields = sphere_in_a_stream()
    out = volume_arrays(fields, CENTRE, DIAMETER, U, 1, WHOLE)
    codes = expected_codes(fields.solid)[:, :, 1:-1]
    np.testing.assert_array_equal(out["fluid"], codes)
    assert out["fluid"].dtype == np.uint8 and out["q"].shape == (24, 24, 48)
    rate = U / DIAMETER
    masked, valid = out["fluid"] < 2, out["fluid"] == 2
    for key, exact in (("q", (SPIN / rate) ** 2), ("omega_x", 2 * SPIN / rate)):
        assert np.all(out[key][masked] == 0)
        np.testing.assert_allclose(out[key][valid].astype(np.float64), exact, rtol=1e-3)
    q = out["q"].astype(np.float64)
    assert np.abs(q).max() == pytest.approx((SPIN / rate) ** 2, rel=1e-3)  # no wall spike
    for plane in (q[..., 0], q[..., -1]):  # the first and last kept x planes
        assert np.abs(plane).max() <= (SPIN / rate) ** 2 * (1 + 1e-3)
    assert out["speed"].astype(np.float64).max() > 0.9  # |u| itself is not masked


def test_the_mask_is_taken_at_full_resolution_before_striding():
    fields = sphere_in_a_stream()
    fine = volume_arrays(fields, CENTRE, DIAMETER, U, 1, WHOLE)
    coarse = volume_arrays(fields, CENTRE, DIAMETER, U, 2, WHOLE)
    for key in ("q", "omega_x", "speed", "fluid"):
        np.testing.assert_array_equal(coarse[key], fine[key][::2, ::2, ::2])


def test_the_fluid_codes_are_stored_whatever_fields_are_asked_for():
    out = volume_arrays(sphere_in_a_stream(), CENTRE, DIAMETER, U, 2, WHOLE, ("q",))
    assert set(out) == {"q", "fluid"}
    assert set(FLUID_CODES) == {0, 1, 2}
