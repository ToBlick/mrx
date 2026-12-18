r"""Greene's residue of the periodic field lines of a discrete 2-form and its derivative in the field.

A field line that closes after ``m`` field periods is a fixed point ``y*`` of the ``m``-period return map ``P`` of the
plane ``zeta = 0``. Its monodromy is ``M = DP(y*)`` and Greene's residue is ``R = (2 - tr M) / 4``: ``0 < R < 1`` at an
O-point, ``R < 0`` at an X-point, and ``R = 0`` on an intact rational surface. The residue does not depend on the
coordinates or on the section, so it is computed in the logical coordinates of the sequence, where the field lines see
only the logical components of the 2-form and not the map.

:func:`symmetric_fixed_point` finds a periodic line of a stellarator-symmetric field that starts on one of the symmetry
lines ``theta = 0`` or ``theta = 1/2`` of the plane ``zeta = 0``. :func:`orbit` traces it with its tangent map,
:func:`residue` returns ``R``, and :func:`residue_gradient` returns ``R`` and its derivative with respect to the
coefficients of the 2-form from the continuous sensitivity below, without differentiating the integrator.

A field is a pair ``(field, coef)`` as in :mod:`mrx.diagnostics.poincare`: ``field(x, coef)`` the logical
contravariant components at the logical point ``x`` and ``coef`` its arrays, ``logical_field(seq, dof)`` for a 2-form
of a sequence or a closed-form function with its parameters.

The sensitivity. Write ``y' = f(y, zeta; B)`` for the field-line equation in the chart ``(u, v)`` of
:func:`mrx.diagnostics.poincare.to_uv`, ``Y(s)`` for the periodic line, ``A(s) = D_y f(Y(s), s)``, ``Phi(s)`` for the
tangent map from ``0`` to ``s`` (``Phi' = A Phi``, ``Phi(0) = I``, ``Phi(m) = M``) and ``M_s = Phi(s) M Phi(s)^-1`` for
the monodromy of the same line started at ``Y(s)``. A change ``delta B`` of the field changes ``f`` by ``delta f``
and moves the line by the periodic solution ``delta Y`` of ``delta Y' = A delta Y + delta f`` (the implicit-function
theorem on ``P(y*) = y*``). Then

    delta tr M = int_0^m tr(M_s delta A(s)) ds,   delta A = D_y delta f + D_y^2 f [delta Y],

and with ``g_j(s) = tr(M_s d_j A(s))`` the term in ``delta Y`` is ``int g . delta Y = int lambda . delta f`` for the
periodic solution ``lambda`` of the adjoint equation ``-lambda' = A^T lambda + g``. In terms of the forward data it is
``lambda(s) = Phi(s)^-T (M^T lambda(0) + G - K(s))`` with ``K(s) = int_0^s Phi^T g``, ``G = K(m)`` and
``(I - M^T) lambda(0) = G``. Hence

    delta R = -1/4 int_0^m [ tr(M_s D_y delta f(Y(s), s)) + lambda(s) . delta f(Y(s), s) ] ds,

a linear functional of ``delta B`` and its gradient on the closed line. The derivative in the coefficients of the
2-form is this integral of the basis functions, evaluated by the trapezoidal rule on the steps of the trace (exact for
a periodic integrand up to the smoothness of the splines) and assembled by differentiating the integrand in the
coefficients with the line, ``M_s`` and ``lambda`` held. The second derivatives of ``f`` must be integrable along the
line, so the field must be C^1: a 2-form of spline degree 3 or more. At degree 2 the field is only continuous across the
knots, ``A`` jumps there and the term in ``D_y^2 f`` misses the jumps.
"""
from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp

from mrx.diagnostics.poincare import _tsit5_step, cross_section_rhs

#: Steps per field period of the tangent map. The calibration of the residue on li383 needed 96
#: (docs/research/poincare_islands.md, section 3).
STEPS_PER_PERIOD = 96


def _step(field, coef, y, zeta, h):
    return _tsit5_step(cross_section_rhs(field), zeta, y, h, coef)


def _v_half(field, coef, u, periods, steps_per_period):
    """``v`` at ``zeta = periods / 2`` of the line from ``(u, 0)`` at ``zeta = 0``."""
    h = 1.0 / steps_per_period

    def body(k, y):
        return _step(field, coef, y, k * h, h)
    return jax.lax.fori_loop(0, periods * steps_per_period // 2, body, jnp.stack([u, jnp.zeros_like(u)]))[1]


@partial(jax.jit, static_argnames=("field", "periods", "steps_per_period"))
def symmetric_scan(field, coef, u, periods, steps_per_period=STEPS_PER_PERIOD):
    """``v(periods / 2)`` of the lines of the field ``(field, coef)`` from the points ``(u, 0)`` (an array of ``u``) of
    the plane ``zeta = 0``: its sign changes bracket the starts of :func:`symmetric_fixed_point`."""
    return jax.vmap(lambda uu: _v_half(field, coef, uu, periods, steps_per_period))(jnp.asarray(u))


@partial(jax.jit, static_argnames=("field", "periods", "steps_per_period", "iters"))
def symmetric_fixed_point(field, coef, u0, periods, steps_per_period=STEPS_PER_PERIOD, iters=20):
    """The periodic line of ``periods`` field periods of the field ``(field, coef)`` that starts at ``(u, v) = (u, 0)``
    in the plane ``zeta = 0``, found by Newton's method on ``u`` from ``u0``: ``u > 0`` is the symmetry line
    ``theta = 0`` at ``r = u`` and ``u < 0`` the line ``theta = 1/2`` at ``r = -u``. A line of a stellarator-symmetric
    field that starts on a symmetry line and is on a symmetry line of the plane ``zeta = periods / 2`` (``v = 0``
    there) closes after ``periods`` periods, so the condition is the one equation ``v(periods / 2) = 0``.
    ``periods * steps_per_period`` must be even.
    Returns ``(u, v(periods / 2))``."""
    def v_half(u):
        return _v_half(field, coef, u, periods, steps_per_period)

    def newton(_, u):
        v, dv = jax.jvp(v_half, (u,), (jnp.ones_like(u),))
        return u - v / dv

    u = jax.lax.fori_loop(0, iters, newton, jnp.asarray(u0, dtype=float))
    return u, v_half(u)


@partial(jax.jit, static_argnames=("field", "periods", "steps_per_period"))
def orbit(field, coef, y0, periods, steps_per_period=STEPS_PER_PERIOD):
    """The line of the field ``(field, coef)`` from the ``(u, v)`` point ``y0`` at ``zeta = 0`` over ``periods`` field
    periods with its tangent map: ``(Y, Phi)``, the states ``(n + 1, 2)`` and the tangent maps ``(n + 1, 2, 2)`` from
    ``zeta = 0`` at the ends of the ``n = periods * steps_per_period`` steps. ``Phi`` is the derivative of the discrete
    trace, so ``Phi[-1]`` is the monodromy of the discrete return map."""
    h = 1.0 / steps_per_period

    def body(carry, k):
        y, T = carry
        step = partial(_step, field, coef, zeta=k * h, h=h)
        J = jax.jacfwd(step)(y)
        return (step(y), J @ T), (y, T)

    (yN, TN), (Y, T) = jax.lax.scan(body, (jnp.asarray(y0), jnp.eye(2, dtype=float)),
                                    jnp.arange(periods * steps_per_period))
    return jnp.concatenate([Y, yN[None]]), jnp.concatenate([T, TN[None]])


def residue(field, coef, y0, periods, steps_per_period=STEPS_PER_PERIOD):
    """Greene's residue ``(2 - tr M) / 4`` of the line of the field ``(field, coef)`` from ``y0`` (a fixed point of the
    ``periods``-period map)."""
    _, T = orbit(field, coef, y0, periods, steps_per_period)
    return 0.5 - jnp.trace(T[-1]) / 4.0


def residue_gradient(field, coefficients, dof, y0, periods, steps_per_period=STEPS_PER_PERIOD):
    """``(R, dR/d dof, defect)`` at the fixed point ``y0`` of the ``periods``-period map of the field
    ``(field, coefficients(dof))``: the residue, its derivative with respect to the degrees of freedom ``dof`` by the
    continuous sensitivity of the module docstring, and ``|P(y0) - y0|``. ``coefficients`` maps the degrees of freedom
    to the field's arrays: ``lambda d: logical_field(seq, d)[1]`` for a 2-form of a sequence, a linear map, or the
    identity for a closed-form field of its parameters. Only the forward trace with its tangent map is computed. The
    derivative holds for any change of ``dof``, in particular for one that is not divergence free."""
    coef, pullback = jax.vjp(coefficients, dof)
    R, grad, defect = _residue_gradient(field, coef, y0, periods, steps_per_period)
    return R, pullback(grad)[0], defect


@partial(jax.jit, static_argnames=("field", "periods", "steps_per_period"))
def _residue_gradient(field, coef, y0, periods, steps_per_period):
    """:func:`residue_gradient` with the derivative in the field's arrays ``coef``."""
    Y, T = orbit(field, coef, y0, periods, steps_per_period)
    M = T[-1]
    n = periods * steps_per_period
    h = 1.0 / steps_per_period
    zeta = jnp.arange(n + 1) * h
    rhs = cross_section_rhs(field)

    Tinv = jnp.linalg.inv(T)
    Ms = jnp.einsum("kab,bc,kcd->kad", T, M, Tinv)                       # M_s at every step end
    hess = jax.vmap(jax.jacfwd(jax.jacfwd(lambda y, z: rhs(z, y, coef))))(Y, zeta)    # (k, i, a, j) = d_j A_ia
    g = jnp.einsum("kab,kbaj->kj", Ms, hess)
    # K(s) = int_0^s Phi^T g by the cumulative trapezoidal rule, G = K(m)
    q = jnp.einsum("kab,ka->kb", T, g)
    K = jnp.concatenate([jnp.zeros((1, 2)), jnp.cumsum(0.5 * h * (q[1:] + q[:-1]), axis=0)])
    G = K[-1]
    lam0 = jnp.linalg.solve(jnp.eye(2) - M.T, G)
    lam = jnp.einsum("kba,kb->ka", Tinv, (M.T @ lam0 + G)[None] - K)    # Phi(s)^-T (M^T lambda(0) + G - K(s))

    # the integrand held at the line, M_s and lambda: a function of the field alone, periodic, so the trapezoidal
    # rule over the steps 0 .. n - 1 has equal weights h
    Ms_, lam_, Y_, z_ = (jax.lax.stop_gradient(a[:-1]) for a in (Ms, lam, Y, zeta))

    def functional(c):
        def point(y, z, Mk, lk):
            A = jax.jacfwd(lambda yy: rhs(z, yy, c))(y)
            return jnp.trace(Mk @ A) + lk @ rhs(z, y, c)
        return -0.25 * h * jnp.sum(jax.vmap(point)(Y_, z_, Ms_, lam_))

    grad = jax.grad(functional)(coef)
    return 0.5 - jnp.trace(M) / 4.0, grad, jnp.linalg.norm(Y[-1] - Y[0])

