"""Q-criterion, streamwise vorticity and speed from a velocity field, computed in z-slabs."""

import numpy as np
import pytest

from lbm.vortex_id import near_solid, vortex_fields

SHAPE = (20, 12, 16)  # (z, y, x)


def grid():
    z, y, x = np.indices(SHAPE, dtype=np.float64)
    return x - 7.5, y - 5.5, z - 9.5


def test_solid_body_rotation_about_x_is_pure_rotation():
    omega = 0.01
    x, y, z = grid()
    out = vortex_fields(np.zeros(SHAPE), -omega * z, omega * y)
    np.testing.assert_allclose(out["q"], omega**2, rtol=1e-12)  # Q = |Omega|^2 / 2 - 0
    np.testing.assert_allclose(out["omega_x"], 2 * omega, rtol=1e-12)
    np.testing.assert_allclose(out["speed"], omega * np.hypot(y, z), rtol=1e-12)


def test_pure_shear_has_no_q():
    x, y, z = grid()
    out = vortex_fields(0.02 * y, np.zeros(SHAPE), np.zeros(SHAPE))
    np.testing.assert_allclose(out["q"], 0.0, atol=1e-15)
    np.testing.assert_allclose(out["omega_x"], 0.0, atol=1e-15)


def test_slabs_and_stride_do_not_change_the_result():
    rng = np.random.default_rng(2)
    u = [rng.standard_normal(SHAPE) for _ in range(3)]
    whole = vortex_fields(*u, slab=SHAPE[0])
    sliced = vortex_fields(*u, stride=2, slab=3)
    for key in ("q", "omega_x", "speed"):
        np.testing.assert_allclose(sliced[key], whole[key][::2, ::2, ::2], rtol=1e-12)
        assert sliced[key].shape == (10, 6, 8)


def test_bad_arguments():
    with pytest.raises(ValueError, match="stride"):
        vortex_fields(*(np.zeros(SHAPE),) * 3, stride=0)
    with pytest.raises(ValueError, match="shape"):
        vortex_fields(np.zeros(SHAPE), np.zeros(SHAPE), np.zeros((2, 2, 2)))


def test_near_solid_adds_the_six_neighbours_without_wrapping():
    solid = np.zeros((5, 5, 5), dtype=bool)
    solid[2, 2, 2] = True
    solid[0, 0, 4] = True  # a corner: its neighbours must not wrap to the far faces
    near = near_solid(solid)
    assert near.sum() == 7 + 4
    for z, y, x in ((1, 2, 2), (3, 2, 2), (2, 1, 2), (2, 3, 2), (2, 2, 1), (2, 2, 3)):
        assert near[z, y, x]
    assert near[1, 0, 4] and near[0, 1, 4] and near[0, 0, 3]
    assert not near[4, 0, 4] and not near[0, 4, 4] and not near[0, 0, 0]
    assert not solid[1, 2, 2]  # the input is left alone


def _cupy():
    from lbm.backends import import_cupy

    return import_cupy()


@pytest.mark.gpu
def test_vortex_fields_on_the_gpu_matches_numpy():
    rng = np.random.default_rng(7)
    u = [rng.standard_normal(SHAPE).astype(np.float32) for _ in range(3)]
    reference = vortex_fields(*(c.astype(np.float64) for c in u), stride=2, slab=3)
    gpu = vortex_fields(*u, stride=2, slab=3, xp=_cupy())
    for key in ("q", "omega_x", "speed"):
        assert gpu[key].shape == reference[key].shape == (10, 6, 8)
        scale = np.abs(reference[key]).max()
        np.testing.assert_allclose(gpu[key], reference[key], rtol=1e-5, atol=1e-6 * scale)


@pytest.mark.gpu
def test_volume_of_a_gpu_solver_state_matches_the_numpy_path():
    """The production path: a CUDA solver's float32 host fields (non-contiguous crop
    views) through CuPy in float32, against NumPy on float64 copies, before and after
    the float16 cast."""
    from types import SimpleNamespace

    from lbm.cases import sphere_wake as sw
    from lbm.cases import sphere_wake_fields as fields_out

    config = sw.SphereWakeConfig(
        reynolds=30.0, u_inlet=0.05, diameter=6, length_d=8.0, width_d=4.0, upstream_d=3.0,
        backend="cuda-aa",  # the default production backend
    )  # fmt: skip
    run = sw._start(config)
    run.solver.run(40)
    fields = run.solver.macroscopic()
    u = [c[2:20, 3:21, 10:40] for c in fields.u]  # strided, non-contiguous host views
    assert u[0].dtype == np.float32 and not u[0].flags.c_contiguous
    reference = vortex_fields(*(c.astype(np.float64) for c in u), stride=2, slab=3)
    gpu = vortex_fields(*u, stride=2, slab=3, xp=_cupy())
    for key in ("q", "omega_x", "speed"):
        scale = np.abs(reference[key]).max()
        np.testing.assert_allclose(gpu[key], reference[key], rtol=1e-5, atol=1e-6 * scale)
    exact = SimpleNamespace(u=[c.astype(np.float64) for c in fields.u], solid=fields.solid)
    crop = (run.centre, 6, 0.05, 2, (-1.0, 12.0, 2.0))
    host = fields_out.volume_arrays(exact, *crop)
    device = fields_out.volume_arrays(fields, *crop, xp=_cupy())
    assert host.keys() == device.keys()
    for key, values in host.items():
        scale = float(np.abs(values.astype(np.float32)).max())
        np.testing.assert_allclose(device[key].astype(np.float32), values.astype(np.float32),
                                   rtol=2e-3, atol=2e-3 * scale)  # fmt: skip
