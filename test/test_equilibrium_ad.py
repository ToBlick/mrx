"""The shape sensitivity of an equilibrium and its adjoint (:mod:`mrx.optimization.equilibrium_ad`).

On the Solov'ev tokamak of the suite with the production targets, the shells of its pressure and the slips of its
current on the label of ``b0``, the derivative of an objective along a random shape direction is the same by the
forward route, one sensitivity solve for the field change with the field carried with the map
(:func:`~mrx.optimization.equilibrium_ad.shape_response`) plus the objective's explicit change with the map, and by the
adjoint route, one adjoint solve and one reverse-mode derivative in the shape variables
(:func:`~mrx.optimization.equilibrium_ad.shape_gradient`). The two are one bilinear form evaluated in two orders, so
they agree to the accuracy of the solves at any field, an equilibrium or not. The objective is the L2 product of the
field with a fixed random 2-form ``w``, which depends on the shape through the metric.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mrx
from mrx.flux_label import ANISOTROPY
from mrx.optimization.equilibrium_ad import shape_gradient, shape_response
from mrx.optimization.shape_ad import BoundaryShape, frame_geometry
from mrx.relaxation.loop import TimeStepper
from mrx.relaxation.shells import build_shells, label, profile_cells
from mrx.relaxation.twist import build_slips, current_on_label

# derivatives through the solves are taken in float64
pytestmark = pytest.mark.skipif(mrx.DTYPE != jnp.float64, reason="needs MRX_DTYPE=float64")

#: The relative tolerance of both solves and of the mass solves inside the Newton operator, and the bound on the
#: relative difference of the two routes. Measured 8.3e-5 at 1e-6, with both solves stopped by MINRES short of the
#: tolerance (counts -349 and -341) and their values settled, 7.3e-4 at 1e-5, 5.7e-2 at 1e-4 and 2e-2 at 1e-3 and
#: 1e-2, where the adjoint has not settled. The objective's change splits into 266 by the field change and -130 by the
#: metric (float64, 2026-12-18).
SOLVE_TOL, MASS_TOL, ROUTES = 1e-6, 1e-10, 1e-3


def test_forward_and_adjoint_shape_derivatives_agree(eq, seq, b0):
    s_q, T, _ = label(seq, b0, ANISOTROPY)
    ts = TimeStepper(seq=seq, newton_mass_solve_tol=MASS_TOL)
    p_star = jnp.asarray(eq.mu0_p_of_s(np.asarray(s_q)))
    shells, _ = build_shells(seq, b0, s_q, p_star, ts.newton_penalty, MASS_TOL, profile_cells(seq))
    slips, _ = build_slips(seq, b0, T, jnp.asarray(current_on_label(seq, b0, T, profile_cells(seq))))
    ts = ts.with_shells(shells).with_slips(slips)
    shape = BoundaryShape.from_map(seq, seq.map)
    beta = jnp.zeros((2,) + seq.map.raw_X1.shape)
    q = jnp.asarray(np.random.default_rng(0).standard_normal(beta.shape))
    w = jnp.asarray(np.random.default_rng(1).standard_normal(b0.shape))

    def objective(sq, B):
        return w @ (sq.odd.M[2] @ B)
    g = seq.odd.M[2] @ w

    def explicit(b):
        return objective(seq.with_geometry(frame_geometry(seq, shape.map_at(seq, b))), b0)
    dB, info_f = shape_response(ts, shape, beta, b0, q[None], SOLVE_TOL, 2000)
    forward = float(g @ dB[0] + jax.jvp(explicit, (beta,), (q,))[1])
    grad, info_a = shape_gradient(ts, shape, beta, b0, g, objective, SOLVE_TOL, 2000)
    adjoint = float(jnp.sum(grad * q))
    print(f"\n  forward {forward:+.10e} (MINRES {int(info_f[0])}), adjoint {adjoint:+.10e} (MINRES {int(info_a)}), "
          f"relative difference {abs(forward - adjoint) / abs(adjoint):.2e}")
    assert abs(forward - adjoint) <= ROUTES * abs(adjoint)
