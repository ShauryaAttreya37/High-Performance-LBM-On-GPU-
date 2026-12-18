"""Fast smoke tests of the validation case drivers on tiny grids.

The real validation (tight tolerances, reference sizes) lives in
``tests/validation`` and is slow. These runs only check that each driver executes
end to end on the NumPy backend and returns finite, sane output, so the CPU CI
gate covers the case code without minutes of stepping.
"""

import numpy as np
import pytest

from lbm.cases.beltrami import run_beltrami
from lbm.cases.duct_flow import run_duct_flow
from lbm.cases.ghia1982 import REYNOLDS_NUMBERS, ghia_centerlines
from lbm.cases.lid_driven_cavity import run_cavity
from lbm.cases.pipe_flow import run_pipe_flow
from lbm.cases.poiseuille import run_poiseuille
from lbm.cases.stokes_array import run_stokes_array
from lbm.cases.taylor_green import convergence_order, run_taylor_green


def test_poiseuille_2d_and_3d_converge_toward_parabola():
    for nz in (None, 4):
        result = run_poiseuille(height=8, tol=1e-6, nz=nz)
        assert np.all(np.isfinite(result.u))
        assert np.abs(result.u - result.u_exact).max() < 0.05 * result.u_exact.max()


def test_duct_flow_matches_series_roughly():
    result = run_duct_flow(height=8, tol=1e-6)
    assert np.all(np.isfinite(result.u))
    assert result.u.max() > 0 and np.isfinite(result.l2_error)


def test_cavity_runs_and_is_finite():
    result = run_cavity(reynolds=100, n=16, tol=1e-4)
    assert np.all(np.isfinite(result.u)) and np.all(np.isfinite(result.vorticity))
    u_error, v_error = result.errors_vs_ghia()
    assert np.all(np.isfinite(u_error)) and result.max_error < 0.5


def test_taylor_green_decays_and_orders():
    results = [run_taylor_green(n=n, decay_times=0.2) for n in (8, 16)]
    assert all(np.isfinite(r.l2_error) and r.decay_rate > 0 for r in results)
    assert len(convergence_order(results)) == 1


def test_beltrami_runs():
    result = run_beltrami(n=8, decay_times=0.2)
    assert np.isfinite(result.l2_error) and result.decay_rate > 0


@pytest.mark.parametrize("method", ["staircase", "bouzidi"])
def test_pipe_flow_runs(method):
    result = run_pipe_flow(radius=4.3, method=method, tol=1e-5)
    assert np.isfinite(result.l2_error) and result.l2_error < 1.0


@pytest.mark.parametrize("method", ["staircase", "bouzidi", "ibm"])
def test_stokes_array_2d_runs(method):
    result = run_stokes_array(d=2, size=12, solid_fraction=0.1, method=method, tol=1e-4)
    assert np.isfinite(result.drag) and result.drag > 0 and np.isfinite(result.error)


def test_ghia_tables_are_available():
    for re in REYNOLDS_NUMBERS:
        data = ghia_centerlines(re)
        assert len(data.y) == len(data.u) and len(data.x) == len(data.v)


def test_command_line_drivers_print_tables(capsys):
    """Each case's ``main`` runs on a tiny grid and prints its table."""
    from lbm.cases import (
        beltrami,
        duct_flow,
        lid_driven_cavity,
        pipe_flow,
        poiseuille,
        taylor_green,
    )

    poiseuille.main(["--height", "6", "--taus", "1.0"])
    duct_flow.main(["--heights", "6"])
    lid_driven_cavity.main(["--n", "12"])
    taylor_green.main(["--sizes", "8", "12"])
    beltrami.main(["--sizes", "8", "12"])
    pipe_flow.main(["--radii", "4.3", "5.3"])
    out = capsys.readouterr().out
    assert out.count("\n") > 10 and "inf" not in out.lower()


def test_run_until_steady_raises_when_not_converging():
    result_error = None
    try:
        run_poiseuille(height=6, tol=1e-30, max_steps=50)
    except RuntimeError as exc:
        result_error = str(exc)
    assert result_error and "no steady state" in result_error


def test_backend_arguments_offer_every_collision_model():
    """The case CLIs expose every collision model the solver has (incl. regularized)."""
    import argparse

    from lbm.cases.common import add_backend_arguments
    from lbm.params import COLLISION_MODELS

    parser = argparse.ArgumentParser()
    add_backend_arguments(parser)
    for model in COLLISION_MODELS:
        assert parser.parse_args(["--collision", model]).collision == model
