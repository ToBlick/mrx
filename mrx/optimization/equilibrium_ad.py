"""The change of a fixed-boundary equilibrium with the shape of its boundary, and the derivative of an objective of it.

An equilibrium of the relaxation is a field ``B`` at which the right-hand side ``r(B, Phi)`` of the Newton system
vanishes: the rows of the first variation along the ideal flows, the harmonic flows, the shells and the slips
(:func:`mrx.relaxation.newton.target_direction`), on the map ``Phi``, with the flux label, the shell velocities and the
slip field changes held. The boundary moves with the map. Every degree of freedom of ``B`` is held while the map moves,
so the field is carried with the map: its field lines keep their logical paths and its fluxes through every logical
surface. Such a move is no admissible variation of the fixed boundary, since it moves the wall. The equilibrium
answers it with the Newton unknowns ``z``. ``r`` depends on the shape through the metric at fixed ``B``.

Let ``D z`` be the field change of the unknowns ``z`` and ``A`` the Gauss-Newton matrix of the Newton step
(symmetric), so that ``r(B + D z) = r(B) - A z`` to first order. Along a change ``q`` of the shape variables ``r``
changes by ``rho_q`` at fixed ``B``, and the equilibrium by the field change ``dB = D A^-1 rho_q``, one sensitivity
solve (:func:`shape_response`, :func:`mrx.relaxation.newton.sensitivities`). For an objective ``Q(B, Phi)`` with the
derivative ``g`` in the degrees of freedom of ``B`` (a dual 2-form) the derivative along ``q`` is

    dQ = q . grad_beta [ Q(B, Phi(beta)) + lambda . r(B, Phi(beta)) ],    A lambda = D^T g:

one solve of the Newton system for the adjoint ``lambda`` (:func:`adjoint`) with the Newton step's solver and
preconditioner, and one reverse-mode derivative of a scalar in the shape variables (:func:`shape_gradient`). The two
mass solves inside ``r`` are differentiated by their adjoints (``jax.lax.custom_linear_solve``). The shapes are those
of a :class:`~mrx.optimization.shape_ad.BoundaryShape`. The derivatives through the solves are taken in float64.
"""
import jax
import jax.numpy as jnp

from mrx.operators import _mass, _mass_solve
from mrx.optimization.shape_ad import frame_geometry
from mrx.relaxation.newton import NEWTON_MAXITER, SENSITIVITY_TOL, _target_system, newton_mr, sensitivities


def _solve(view, k, b):
    """``M_k^-1 b`` on ``view``, differentiable in the geometry: the matrix enters by its products, the solve by its
    adjoint, the same solve (``M_k`` is symmetric)."""
    return jax.lax.custom_linear_solve(lambda x: _mass(view, x, k), b, lambda _, r: _mass_solve(view, r, k),
                                       symmetric=True)


def rows(seq, B, harmonic=None, shells=None, slips=None):
    """The right-hand side ``r`` of the Newton system of :func:`mrx.relaxation.newton.target_direction` at the field
    ``B``, in the layout of its unknowns: the potential rows ``curl^T (J x H)``, the rows of the harmonic flows, the
    shell rows and the slip rows, with ``harmonic``, ``shells`` and ``slips`` held. Differentiable in ``B`` and in the
    geometry of ``seq`` (a :meth:`~mrx.derham_sequence.DeRhamSequence.with_geometry` copy). The weak current ``J`` and
    ``H = Pi_1 B`` are mass solves, differentiated by their adjoints. The shells' target work
    ``int p* div xi dxi`` needs no metric."""
    odd, even = seq.odd, seq.even
    free = odd.free
    J = _solve(odd, 1, odd.D[1].T @ B)
    H = _solve(free, 1, free.vector_load_values(odd.evaluate_at_quadrature(B, 2), 2, 1))
    load = even.cross_product_load_values(odd.evaluate_at_quadrature(J, 1), free.evaluate_at_quadrature(H, 1), 2, 1, 1)
    out = [even.G[1].T @ load]
    if harmonic is not None:
        out.append(harmonic @ load)
    if shells is not None:
        out.append(shells.velocity_t(load) + shells.g_p)
    if slips is not None:
        out.append(slips.g - slips.maps()[1](odd.M[2] @ B))
    return jnp.concatenate(out)


def _shape_rows(beta, seq, shape, B, harmonic, shells, slips):
    """:func:`rows` on the map ``shape.map_at(seq, beta)`` with the degrees of freedom of ``B`` held."""
    return rows(seq.with_geometry(frame_geometry(seq, shape.map_at(seq, beta))), B, harmonic, shells, slips)


def shape_response(ts, shape, beta, B, Q, tol=SENSITIVITY_TOL, maxiter=NEWTON_MAXITER):
    """``(dB, info)``: the change of the equilibrium ``B`` of the stepper ``ts`` (its sequence on the map
    ``shape.map_at(ts.seq, beta)``, its harmonic flows, shells, slips and Newton settings) along the changes of the
    shape variables in the rows of ``Q``, with the field carried with the map. ``rho_q``, the change of :func:`rows`
    along ``q`` at fixed ``B``, is one forward-mode derivative, and ``dB = D A^-1 rho_q`` one sensitivity solve to the
    relative tolerance ``tol`` (:func:`mrx.relaxation.newton.sensitivities`): the field change of the Newton unknowns,
    2-forms of ``seq.odd``. The change of the field in space is that of the map at the held ``B`` plus ``dB``.
    ``info`` are the signed MINRES counts."""
    seq = ts.seq
    rho = jax.vmap(lambda q: jax.jvp(lambda b: _shape_rows(b, seq, shape, B, ts.harmonic_flows, ts.shells, ts.slips),
                                     (beta,), (q,))[1])(Q)
    _, dB, _, info = sensitivities(seq, B, rho, ts.harmonic_flows, ts.shells, ts.slips, ts.newton_penalty, tol,
                                   maxiter, ts.newton_mass_solve_tol)
    return dB, info


def adjoint(ts, B, g, tol=SENSITIVITY_TOL, maxiter=NEWTON_MAXITER):
    """``(lam, info)``: the solution of ``A lam = D^T g`` with ``A`` the Gauss-Newton matrix of the Newton step of the
    stepper ``ts`` at ``B`` (its harmonic flows, shells, slips and Newton settings), by the step's own solver and
    preconditioner to the relative tolerance ``tol`` in the preconditioner's norm. ``D z`` is the field change of the
    Newton unknowns ``z``, and ``g`` the derivative of an objective in the degrees of freedom of ``B`` (a dual 2-form of
    ``seq.odd``). ``info`` is the signed MINRES count."""
    seq = ts.seq
    a0 = jnp.zeros(seq.even.n(1), B.dtype)
    sy = _target_system(seq, B, jnp.zeros(seq.even.n(2), B.dtype), a0, ts.harmonic_flows, ts.shells, ts.slips,
                        ts.newton_penalty, ts.newton_mass_solve_tol)
    P, b = sy["P"], sy["field_t"](g)
    return newton_mr(sy["A"], P, b, jnp.zeros_like(b), tol, maxiter, lambda r: jnp.sqrt(r @ P(r)))


def _lagrangian(beta, seq, shape, B, g, lam, harmonic, shells, slips, objective):
    """``Q(B, Phi(beta)) + lam . r(B, Phi(beta))`` with ``Phi(beta)`` the map of ``shape`` and ``Q`` the objective
    ``objective(sq, B)`` on the sequence ``sq`` of that map, or ``g . B`` without one."""
    sq = seq.with_geometry(frame_geometry(seq, shape.map_at(seq, beta)))
    Q = g @ B if objective is None else objective(sq, B)
    return Q + lam @ rows(sq, B, harmonic, shells, slips)


def shape_gradient(ts, shape, beta, B, g, objective=None, tol=SENSITIVITY_TOL, maxiter=NEWTON_MAXITER):
    """``(grad, info)``: the derivative in the shape variables ``beta`` of an objective of the equilibrium ``B`` of the
    stepper ``ts`` (its sequence on the map ``shape.map_at(ts.seq, beta)``, its harmonic flows, shells, slips and
    Newton settings), with the field carried with the map, given the objective's derivative ``g`` in the degrees of
    freedom of ``B`` (a dual 2-form of ``seq.odd``, at the fixed shape). With ``objective(sq, B)``, the objective on the
    sequence ``sq`` of a map, its explicit dependence on the shape is included, otherwise it is taken to be zero. One
    adjoint solve (:func:`adjoint`, its signed count in ``info``) and one reverse-mode derivative of the Lagrangian of
    the module docstring."""
    lam, info = adjoint(ts, B, g, tol, maxiter)
    grad = jax.grad(_lagrangian)(beta, ts.seq, shape, B, g, lam, ts.harmonic_flows, ts.shells, ts.slips, objective)
    return grad, info
