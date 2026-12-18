"""Greene's residue and its derivative in the field (:mod:`mrx.diagnostics.residue`).

The field is a smooth closed-form logical field with a 3/1 island chain, reversible under ``(theta, zeta) -> (-theta,
-zeta)``, whose six coefficients play the role of the DoFs. The continuous sensitivity of the residue of its O- and
X-line is the central difference of the residue of the discrete trace, with the periodic line found anew. The
sensitivity assumes a field that is C^1 along the lines (spline degree 3 or more for a 2-form), which this field is.
The residue does not change when the field is scaled, so the derivative along the coefficients themselves vanishes.
"""
import jax.numpy as jnp
import numpy as np
import pytest

import mrx
from mrx.diagnostics.residue import residue, residue_gradient, symmetric_fixed_point

# the central differences of step 1e-6 resolve the derivative in float64 only
pytestmark = pytest.mark.skipif(mrx.DTYPE != jnp.float64, reason="needs MRX_DTYPE=float64")

#: max over both lines and the six coefficients of |dR - dR_fd| / max |dR_fd|, 96 steps per period: 2.4e-7 measured
#: (float64, 2026-12-09).
TAYLOR_BAND = 1e-6
#: |dR . c| / (|dR| |c|): round-off.
SCALE_BAND = 1e-12
COEF = jnp.array([0.3, 0.1, 0.02, 0.005, 0.01, 1.0])


def island_field(x, c):
    """``B^r = r (1 - r^2) (c2 sin a + c3 sin 2a)``, ``B^theta = c0 + c1 r^2 + c4 r^2 cos a``, ``B^zeta = c5``, with
    ``a = 2 pi (3 theta - zeta)``: B^r odd and B^theta, B^zeta even under the reflection."""
    r, a = x[0], 2.0 * jnp.pi * (3.0 * x[1] - x[2])
    return jnp.stack([r * (1 - r ** 2) * (c[2] * jnp.sin(a) + c[3] * jnp.sin(2 * a)),
                      c[0] + c[1] * r ** 2 + c[4] * r ** 2 * jnp.cos(a), c[5]])


def test_residue_derivative_is_the_finite_difference():
    worst, scale = 0.0, 0.0
    for u0 in (0.58, -0.58):                    # theta = 0 and theta = 1/2 at r near the resonance c0 + c1 r^2 = 1/3
        u, _ = symmetric_fixed_point(island_field, COEF, u0, 3)
        R, g, defect = residue_gradient(island_field, lambda c: c, COEF, jnp.stack([u, 0.0 * u]), 3)
        fd = []
        for k in range(COEF.size):
            e = jnp.zeros(COEF.size).at[k].set(1e-6)
            Rk = [residue(island_field, COEF + s * e, jnp.stack([v, 0.0 * v]), 3)
                  for s in (1, -1) for v in [symmetric_fixed_point(island_field, COEF + s * e, u, 3)[0]]]
            fd.append(float(Rk[0] - Rk[1]) / 2e-6)
        fd = np.array(fd)
        err = float(np.abs(np.asarray(g) - fd).max() / np.abs(fd).max())
        worst = max(worst, err)
        scale = max(scale, abs(float(g @ COEF)) / float(jnp.linalg.norm(g) * jnp.linalg.norm(COEF)))
        print(f"\n  u {float(u):+.4f}: R {float(R):+.4e}, defect {float(defect):.1e}, dR {np.asarray(g)}, "
              f"fd {fd}, error {err:.1e}")
    assert worst < TAYLOR_BAND
    assert scale < SCALE_BAND
