"""Twist moves as Newton unknowns: poloidal flux slips between the flux surfaces, which set the net toroidal current
inside every surface, and the outer loop that sets that current from a target rotational transform.

The move is ``dB = curl(f grad zeta) = grad f x grad zeta`` with ``f = F(s)`` a function of the flux label ``s``
(:mod:`mrx.flux_label`, the normalised toroidal flux inside a level set of the label's temperature ``T``) and
``zeta`` the logical toroidal angle, one field period per unit. The sections ``zeta = const`` need not be planes.
``dB`` is divergence-free, tangent to the level sets of ``T`` and has no ``zeta`` component, so every flux surface
stays a flux surface and keeps its toroidal flux. It adds ``-F(s)`` to the poloidal flux per unit ``zeta`` inside the
surface ``s``, so the rotational transform changes by ``-nfp dF/dPhi``. Where ``T`` is flat (an island chain or a
chaotic band) ``f`` is flat and nothing is added. The net toroidal current inside each surface changes with
``dF/ds``.

As unknowns of every Newton step (:class:`Slips`) the moves set the current: the relaxation minimises

    W = int B^2/2 dV - sum_j d_j g_j

over the ideal moves and the twists ``F = sum_j d_j F_j``, ``j = 0 .. K - 2``, with ``F_j = sum_{k > j} phi_k`` a
smoothed step across the spline ``j`` of the profile space (``phi_k`` its ``K`` cubic splines in ``s``,
:func:`mrx.relaxation.shells.profile_basis`, the same space as the shells'). The derivative of ``F_j`` in ``s`` is
``M_j``, the unit-integral derivative spline, so the energy's derivative along the twist ``j`` is ``-Z mu_j`` with
``mu_j = int M_j(s) mu0 I(s) ds`` the local mean of the enclosed current, ``Z`` the ``zeta`` extent of the integrals.
With ``g_j = -Z mu*_j``, the target's mean ``mu*_j``, a stationary point has the target's current in every moment.
``W`` is quadratic in the ``d_j`` with the Hessian ``(T_i, T_j)_M``, ``T_j`` the field change of ``F_j``, so it is
convex along the slips. A constant ``F`` is no move: ``F(0) = 0`` is the gauge. Every ``F_j`` is a spline in ``s``, so
next to the magnetic axis, where ``s`` goes as the squared distance, it is a smooth potential: the first step goes as
``s`` there, and the current next to the axis is a target like any other. (Steps of splines in ``sqrt(s)`` would be
cones at the axis.) ``F(1)`` is free, so the total current is a target. The current itself has no gauge, it vanishes
on the axis.

A target transform is not a control of ``W``. It sets the current target in an outer loop: :func:`iota_newton`
measures the transform's weak residual on the profile space (:func:`iota_residual`) and takes a Newton step on the
current target's moments, with the derivative of the equilibrium along the target from the implicit function theorem
and the slips the only part of a step that changes the transform at fixed toroidal flux (:func:`slip_transform`).
The step is taken at a chunk boundary of the Newton steps when :class:`OuterForcing` says it is due. The chunks then
run with the slips of that target (:func:`build_slips`), as with any other.

- :func:`build_slips` and :func:`slip_changes` are the move as Newton
  unknowns, :func:`current_on_label` the moments of a field, :func:`current_target` those of a target and
  :func:`current_error` the current's error against them, in A.
- :func:`iota_residual` is the weak residual of a target transform on the profile space, :func:`slip_transform`
  its change along the slips, :func:`iota_update` the outer Newton step from them and the equilibrium's response to
  the target, :func:`iota_newton` that step for a relaxation and :func:`outer_step_merit` the size of the step.
  :class:`OuterForcing` says when the step is due.
- :func:`iota_fit` is the transform as a spline in ``s``, the L2 projection of the ratios of its weighted poloidal
  and toroidal fluxes (:func:`transform_moments`),
  :func:`project_iota_target` a target transform projected onto the same splines, and
  :func:`enclosed_current` the current inside the label's level sets.
- :func:`current_start` adds the current of a target to the start field along the field, a start with the target's
  current and the start field's surfaces to first order.
- :func:`load_iota_target` reads a transform from a wout or a VMEC input namelist with ``NCURR = 0``,
  :func:`load_current_target` a current from a namelist with ``NCURR = 1``.

The potential is ``F(1) dzeta + a``, ``a`` the L2 projection of ``(F(s) - F(1)) dzeta`` onto the 1-forms ``a dzeta``
with zero tangential trace (:func:`slip_changes`). ``dzeta`` is closed, so the field change is ``curl a``, that of ``F dzeta``,
with no flux through the wall. ``F(1) != 0`` changes the poloidal flux inside the wall and with it the net toroidal
current.
"""
from __future__ import annotations


import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from mrx.equilibria.indata import MU0
from mrx.flux_label import ANISOTROPY, derivative_gram_inverse, enclosed_flux
from mrx.operators import _mass, _mass_model
from mrx.precision import DTYPE, to_working
from mrx.relaxation.initial_conditions import toroidal_flux
from mrx.relaxation.merit import stalled
from mrx.relaxation.physics import current as weak_current
from mrx.relaxation.shells import LABEL_TOL, PROFILE_DEGREE, label, profile_basis, profile_cells
from mrx.solvers import solve_singular_cg
from mrx.spline_bases import DerivativeSpline, basis_table
from mrx.timings import timed

#: Gauss-Legendre points per profile cell of the projection of a target transform given as a function
#: (:func:`project_iota_target`): exact for a polynomial target of degree up to 13.
TARGET_POINTS = 8
#: The transform is at its target when every local mean of its miss, the weak residual of :func:`iota_residual`, is
#: below this fraction of the target's largest magnitude: ``relax.py --seed`` waits for it with ``--iota.target``.
AT_TARGET = 1e-2


def _axis_angle_gradient(seq, B):
    """``(d_r, d_t, d_z)`` at the quadrature points: the logical components of ``grad theta_a``, ``theta_a`` the
    angle about the magnetic axis of ``B`` (:func:`mrx.relaxation.mesh_motion.magnetic_axis`, a curve from a weak
    residual) over 2 pi, so that ``J B . grad theta_a`` is ``B^r d_r + B^theta d_t + B^zeta d_z`` in the 2-form's
    components. Summed over the region inside a level set of the label, ``J B . grad theta_a`` is the poloidal flux
    enclosed by that surface, for any position of the logical axis. The logical ``theta`` would not do: its cut ends
    on the logical axis, so it counts no flux inside a surface that does not enclose the logical axis and misses the
    flux between the two axes in every other. The axis and its ``zeta`` derivative come from its splines at the
    quadrature planes."""
    from mrx.relaxation.mesh_motion import axis_curve, magnetic_axis
    c, _ = magnetic_axis(seq, B)
    y, dy = axis_curve(seq, c, np.asarray(seq.quad.x_z, dtype=np.float64))
    (xa, ya), (dxa, dya) = y.T, dy.T
    xq = np.asarray(seq.quad.x)
    r, th = xq[:, 0], 2 * np.pi * xq[:, 1]
    k = np.broadcast_to(np.arange(xa.size), seq.quad.shape).ravel()
    u, v = r * np.cos(th) - xa[k], r * np.sin(th) - ya[k]
    rho2 = u * u + v * v
    # d theta_a = (u dv - v du) / (2 pi rho^2), dx = cos dr - 2 pi r sin d theta, dy = sin dr + 2 pi r cos d theta
    d_r = (u * np.sin(th) - v * np.cos(th)) / (2 * np.pi * rho2)
    d_t = r * (u * np.cos(th) + v * np.sin(th)) / rho2
    d_z = (-u * dya[k] + v * dxa[k]) / (2 * np.pi * rho2)
    return d_r, d_t, d_z


def _spline_space(n_mu, points):
    """``(x, w, M)``: a Gauss-Legendre rule of ``points`` points on every cell of the knots of the ``n_mu`` derivative
    splines ``M_j`` of the profile space (:func:`_derivatives`), nodes ``x`` and weights ``w``, and the table ``M``
    ``(n_mu, len(x))`` of the ``M_j`` there."""
    d = _derivatives(n_mu)
    knots = np.unique(np.asarray(d.T, dtype=np.float64))
    g, wg = np.polynomial.legendre.leggauss(points)
    h = np.diff(knots)
    x = (knots[:-1, None] + 0.5 * h[:, None] * (g[None, :] + 1.0)).ravel()
    w = (0.5 * h[:, None] * wg[None, :]).ravel()
    return x, w, np.asarray(basis_table(d, jnp.asarray(x)), dtype=np.float64)


def _spline(d, c):
    """The function ``sum_j c_j M_j(s)`` as a ``scipy.interpolate.BSpline`` (``M_j`` is the B-spline ``N_j`` of
    degree ``d.p`` times its unit-integral scale), whose ``derivative()`` is its derivative in ``s``."""
    from scipy.interpolate import BSpline
    T = np.asarray(d.T, dtype=np.float64)
    return BSpline(T, np.asarray(c) * (d.p + 1) / (T[d.p + 1:d.p + 1 + d.n] - T[:d.n]), d.p)


def _l2_projection(n_mu, moments):
    """The L2 projection in ``s`` onto the span of the ``n_mu`` splines ``M_j`` of the function with the moments
    ``int M_j f ds`` (:func:`_spline`), by the inverse of their Gram matrix
    (:func:`mrx.flux_label.derivative_gram_inverse`, the profile space has ``n_mu - 2`` cells)."""
    return _spline(_derivatives(n_mu), derivative_gram_inverse(n_mu - 2) @ np.asarray(moments, dtype=np.float64))


def iota_fit(seq, B, s_q):
    """The transform per full turn of ``B`` as a spline in the label ``s`` (``s_q`` at the quadrature points), with the
    sign of the field's transform: the L2 projection in ``s`` onto the ``n_mu`` derivative splines ``M_j`` of the
    profile space (of :func:`~mrx.relaxation.shells.profile_cells` of ``seq``), the space the iota loop
    controls, of the samples ``iota_j = m_j / w_j``. ``m_j`` and ``w_j`` are the poloidal and the toroidal flux of
    ``B`` weighted by ``M_j(s)`` (:func:`transform_moments`), so ``iota_j`` is ``d Psi_pol / d Psi_tor`` over the
    support of ``M_j``. That needs no exact flux label: ``m_j`` alone is a mean of the transform only where ``s`` is
    exactly the normalised toroidal flux, and ``w_j`` is the measure of how far it is not (on W7-X 0.987 and 1.004 for
    the first two splines, the rest within 2e-4 of 1). The iota loop's residual has the same form. The moments are
    moments of the field against functions of the label: no sorting of points, no differentiation of sampled fluxes,
    and one coefficient per spline, no free degree. A ``scipy.interpolate.BSpline`` of degree
    :data:`~mrx.relaxation.shells.PROFILE_DEGREE` ``- 1``, whose ``derivative()`` is ``d iota / ds``."""
    n_mu = profile_cells(seq) + PROFILE_DEGREE - 1
    m, w = (np.asarray(v, dtype=np.float64) for v in transform_moments(seq, B, s_q, n_mu)(B))
    return _l2_projection(n_mu, m / w)


def project_iota_target(target, n_mu):
    """The target transform ``target`` (:func:`load_iota_target`) projected once in L2(ds) onto the span of the
    ``n_mu`` splines ``M_j`` the iota loop controls (:func:`_spline`): a function of ``s`` is integrated against
    them by Gauss-Legendre with :data:`TARGET_POINTS` points per cell, exact for a polynomial of degree up to
    ``2 TARGET_POINTS - 1 - (PROFILE_DEGREE - 1)``, and point data ``(s_k, iota_k)`` are fitted by least squares in the
    discrete L2 norm of the points, with no interpolant between them. The loop's residual then has the target in the
    space of the measured transform, so it can vanish wherever the slips reach it."""
    if callable(target):
        x, w, M = _spline_space(n_mu, TARGET_POINTS)
        return _l2_projection(n_mu, M @ (w * np.asarray(target(x), dtype=np.float64)))
    s, iota = (np.asarray(v, dtype=np.float64) for v in target)
    d = _derivatives(n_mu)
    A = np.asarray(basis_table(d, jnp.asarray(s)), dtype=np.float64).T
    return _spline(d, np.linalg.lstsq(A, iota, rcond=None)[0])


def enclosed_current(seq, B, s_q, edges):
    """``mu0 I`` (T m) through the sections ``zeta = const`` inside the level sets ``s < edges``, the weak current's
    flux averaged over ``zeta``, positive along ``+zeta``."""
    J = seq.odd.evaluate_at_quadrature(weak_current(B, seq), 1)
    Jz = np.asarray(seq.jacobian_j * jnp.einsum("qj,qj->q", seq.metric_inv_jkl[:, 2, :], J))
    w, s = np.asarray(seq.quad.w), np.asarray(s_q)
    return np.array([np.sum((s < e) * w * Jz) for e in edges]) / np.sum(np.asarray(seq.quad.w_z))


def load_iota_target(path):
    """The target transform in a file: the points ``(s, iota)`` of a wout (``.nc``, its ``iotaf`` on its full mesh
    ``s_j = j / (ns - 1)``), or the function of ``s`` of a VMEC input namelist with ``NCURR = 0``. A namelist with
    ``NCURR = 1`` prescribes the current, a target of the relaxation (:func:`load_current_target`). The loop takes it
    projected onto its profile space (:func:`project_iota_target`)."""
    if path.endswith(".nc"):
        from scipy.io import netcdf_file
        with netcdf_file(path, "r", mmap=False) as f:
            iota = np.array(f.variables["iotaf"].data, dtype=np.float64)
        return np.arange(iota.size) / (iota.size - 1), iota
    from mrx.equilibria.indata import read_indata
    nl = read_indata(path)
    if nl.ncurr == 1:
        raise ValueError(f"{path}: NCURR = 1 prescribes the current, a target of the relaxation (--current.target), "
                         "not a transform")
    return nl.iota


def current_start(seq, B, s_q, mu_star):
    """``(B_J, info)``: the field ``B_J`` of the current ``J = sigma(s) B`` along the start field ``B`` (the geometry
    file's field, the vacuum field of a namelist) on the label ``s_q`` (at the quadrature points), with
    ``sigma = (mu0 I*)'(s) / Phi`` so that the toroidal current inside every surface is ``I*(s)``, ``Phi`` the
    toroidal flux per unit ``zeta``. ``mu0 I*`` is the target with the moments
    ``mu_star`` (:func:`current_target`) projected onto the profile space (:func:`_l2_projection`), its derivative
    taken in ``s``.

    ``B_J = curl a`` with ``a`` the Dirichlet 1-form of ``L_1 a = (mu0 J, .)``, the 1-form Hodge Laplacian, one
    Hodge split. ``curl a`` sees only the co-exact part of the load, so the current of ``B_J``
    (:func:`mrx.relaxation.physics.current`) is the divergence-free part of ``J`` in the 1-forms: the gradient part,
    from ``B . grad sigma``, of a label that is not exactly a flux function, drops out. ``a`` has no tangential trace,
    so ``B_J`` has no flux through the wall, no harmonic part and no toroidal flux through a section. ``J`` adds the
    force ``sigma B x B_J``, second order in the current: on a vacuum field ``B + B_J`` is force free to first order.
    It has the topology of ``B`` to first order. ``info`` is the signed count of the solve."""
    odd = seq.odd
    Bq = odd.evaluate_at_quadrature(B, 2)
    phi = toroidal_flux(seq, B)
    slope = _l2_projection(int(mu_star.size), np.asarray(mu_star, dtype=np.float64)).derivative()
    sigma = jnp.asarray(slope(np.asarray(s_q, dtype=np.float64)), dtype=Bq.dtype) / phi
    a, info = odd.L[1].solve(odd.vector_load_values(sigma[:, None] * Bq, 2, 1), return_info=True)
    return odd.G[1] @ a, info


class Slips(eqx.Module):
    """The frozen part of the slip Newton step: the field changes ``T`` ``(K - 1, n_2)`` of the twists ``F_j`` on the
    label of one field (:func:`slip_changes`, 2-forms of ``seq.odd``, one row per slip, as the shells hold their
    velocities), the target's part ``g`` of the right-hand side and ``D_inv``, the inverse of the slip block
    ``(T_i, T_j)_M``. Arrays only, so a rebuild does not recompile the step."""
    T: jnp.ndarray
    g: jnp.ndarray
    D_inv: jnp.ndarray

    def maps(self):
        """``(move, move_t)``: the map ``d -> T d`` to the field change of the twist ``F = sum_j d_j F_j`` and its
        transpose. MINRES calls the step's operator in float32, the products are taken in the dtype of ``T``."""
        return (lambda d: d.astype(self.T.dtype) @ self.T), (lambda y: self.T @ y.astype(self.T.dtype))


def _label_of(seq, B, T):
    """The label ``s`` at the quadrature points of the field ``B`` with the label temperature ``T``."""
    return enclosed_flux(seq, T, seq.odd.evaluate_at_quadrature(B, 2))


def _zeta_dofs(odd):
    """The 1-form DoFs of ``odd`` whose tensor-product coefficients are all in the ``zeta`` component, a 0/1 vector:
    the space of ``a_zeta dzeta``. The polar extraction keeps that component apart (its axis rows combine rings of the
    ``zeta`` component alone), so a DoF with any ``r`` or ``theta`` coefficient is found by one product of ``E`` with
    a vector that is generic on those components and zero on ``zeta``."""
    sizes = [int(np.prod(sh)) for sh in odd.basis_1.shape]
    generic = np.random.default_rng(0).uniform(1.0, 2.0, sizes[0] + sizes[1])
    probe = jnp.asarray(np.concatenate([generic, np.zeros(sizes[2])]), dtype=DTYPE)
    return (odd.E(1) @ probe == 0.0).astype(DTYPE)


@eqx.filter_jit
def slip_changes(seq, s_q, n):
    """``T`` ``(n - 1, n_2)``: the field changes of the ``n - 1`` twists ``F_j = sum_{k > j} phi_k(s)`` (:func:`_steps`)
    on the label ``s_q`` at the quadrature points, 2-forms of ``seq.odd``. The twist is ``curl(F_j dzeta)``. ``dzeta``
    is a closed 1-form of the space, so ``F_j(1) dzeta`` adds no field and the move is ``curl a_j``, ``a_j`` the L2
    projection of ``(F_j(s) - F_j(1)) dzeta`` onto the 1-forms ``a dzeta`` with zero tangential trace
    (:func:`_zeta_dofs`): one mass solve of that block with the load of its quadrature values, no point value off the
    quadrature and no interpolation of the label. ``curl(a dzeta)`` has no ``zeta`` component, so the twist keeps the
    toroidal flux of every flux surface exactly. The projection onto all the 1-forms would not: the mass couples the
    components, and its ``r`` and ``theta`` parts give the curl a ``zeta`` component (1e-3 of the largest on W7-X,
    2026-11-21). ``F_j(1) = 1`` for every ``j``. The field change has no flux through the wall."""
    odd = seq.odd
    values, indices = jax.vmap(profile_basis(n).evaluate_local)(s_q)
    S = _steps(n, values.dtype)
    zeros = jnp.zeros((s_q.size, 2), values.dtype)
    m = _zeta_dofs(odd)
    model = _mass_model(odd, 1)

    def one(column):
        f = jnp.sum(values * column[indices], axis=1) - 1.0
        load = odd.vector_load_values(jnp.concatenate([zeros, f[:, None]], axis=1), 1, 1)
        a, _ = solve_singular_cg(lambda x: _mass(odd, x * m, 1) * m, load * m, jnp.zeros((0, load.size)),
                                 precond_matvec=lambda r: model.apply(r * m) * m, tol=odd.tol, maxiter=odd.maxiter)
        return odd.G[1] @ to_working(a)
    return jax.lax.map(one, S.T)


def _steps(K, dtype):
    """``S`` ``(K, K - 1)``, ``S_kj = 1`` for ``k > j``, ``j = 0 .. K - 2``: the steps ``F_j = sum_{k > j} phi_k`` of
    the ``K`` splines of the profile space, whose derivatives in ``s`` are the unit-integral derivative splines
    ``M_j``. They vanish on the axis and go as ``s`` there."""
    return jnp.asarray(np.tril(np.ones((K, K - 1)), -1), dtype=dtype)


@eqx.filter_jit
def _slip_parts(seq, B, T_slip):
    M2T = jax.lax.map(lambda t: seq.odd.M[2] @ t, T_slip)
    D = T_slip @ M2T.T
    return -(T_slip @ (seq.odd.M[2] @ B)) / jnp.sum(seq.quad.w_z), 0.5 * (D + D.T)


def build_slips(seq, B, T, mu_star):
    """``(slips, mu)``: the :class:`Slips` at the field ``B`` with the label temperature ``T`` and the target moments
    ``mu_star`` (:func:`current_target`, one per slip, on the profile space of ``mu_star.size - 2`` cells), and the
    moments ``mu`` of ``B`` (:func:`current_on_label`). The field changes cost
    one mass solve per slip (:func:`slip_changes`). The target's part is ``g = -Z mu_star``."""
    T_slip = slip_changes(seq, _label_of(seq, B, T), int(mu_star.size) + 1)
    mu, D = _slip_parts(seq, B, T_slip)
    g = -jnp.sum(seq.quad.w_z) * mu_star
    # inverted on the host in float64, as the shell block is
    return Slips(T_slip, g, jnp.asarray(np.linalg.inv(np.asarray(D, dtype=np.float64)))), mu


def _flux_densities(seq, B0, s_q, n_mu):
    """``(M, densities)``: the table ``M`` ``(n_mu, n_q)`` of the ``n_mu`` splines ``M_j`` on the label ``s_q`` of
    ``B0`` and the function ``B -> (dpsi, dphi, Phi)``, the poloidal and the toroidal flux densities of the 2-form
    ``B`` at the quadrature points, ``J B . grad theta_a`` and ``J B . grad zeta`` times the quadrature weights over
    the ``zeta`` extent ``Z``, with their toroidal flux ``Phi`` per unit ``zeta``. ``theta_a`` is the angle about the
    magnetic axis of ``B0`` (:func:`_axis_angle_gradient`)."""
    M = jnp.asarray(basis_table(_derivatives(n_mu), jnp.asarray(s_q)))
    d_r, d_t, d_z = (jnp.asarray(c) for c in _axis_angle_gradient(seq, B0))
    w = jnp.asarray(np.asarray(seq.quad.w) / np.sum(np.asarray(seq.quad.w_z)))

    def densities(B):
        Bq = seq.odd.evaluate_at_quadrature(B, 2)
        dphi = w * Bq[:, 2]
        return w * (Bq[:, 0] * d_r + Bq[:, 1] * d_t + Bq[:, 2] * d_z), dphi, jnp.sum(dphi)
    return M, densities


def transform_moments(seq, B0, s_q, n_mu):
    """The function ``B -> (m, w)`` of a 2-form ``B``: ``m_j = int M_j(s) nfp B . grad theta_a dV / (Z Phi)`` and
    ``w_j = int M_j(s) B . grad zeta dV / (Z Phi)``, the poloidal flux (times ``nfp``) and the toroidal flux weighted by
    the ``n_mu`` splines ``M_j`` on the label ``s_q`` of ``B0``, in units of the toroidal flux ``Phi`` per unit
    ``zeta`` (:func:`iota_residual`). ``m_j / w_j`` is the transform over the support of ``M_j``."""
    M, densities = _flux_densities(seq, B0, s_q, n_mu)

    def moments(B):
        dpsi, dphi, phi = densities(B)
        return M @ (seq.nfp * dpsi) / phi, M @ dphi / phi
    return moments


def iota_residual(seq, B0, s_q, iota, n_mu):
    """The weak residual of the target transform ``iota(s)`` (per full turn, its magnitude taken with the sign of the
    field's transform) on the flux label ``s_q`` (at the quadrature points) of the field ``B0``: the function
    ``B -> (r, Phi)`` of a 2-form ``B`` with

        r_j = int_0^1 (iota_B - iota*) M_j ds = int M_j(s) (nfp B . grad theta_a - iota*(s) B . grad zeta) dV / (Z Phi),

    ``M_j`` the ``n_mu`` unit-integral derivative splines of the profile space, ``theta_a`` the angle about the
    magnetic axis of ``B0`` (:func:`_axis_angle_gradient`), ``Phi`` the toroidal flux per unit ``zeta`` inside the label's
    outermost level set and ``Z`` the ``zeta`` extent of the integrals.

    ``r_j`` is the local mean of the transform's miss over the support of ``M_j``. The ``M_j`` span the changes of
    the transform that the slips make (a twist ``F`` changes it by ``-nfp F'(s) / Phi``, :func:`slip_transform`), so
    ``r = 0`` is the Galerkin condition: the target's transform projected in L2 in ``s`` onto what the slips reach.
    By the coarea formula the volume integral is the integral of ``M_j`` against ``nfp dpsi - iota* dPhi`` over the
    level sets of the label: it needs neither the points sorted by ``s`` nor a derivative of the sampled flux nor a
    division by ``s``. ``B`` enters linearly through the fluxes, ``1 / Phi`` aside, and the label and the axis are
    those of ``B0``, held, so a derivative in ``B`` is the change of the fluxes through the label's level sets. In an
    island band those level sets cross the islands: the residual there is that of the flux through them."""
    M, densities = _flux_densities(seq, B0, s_q, n_mu)
    i_star = jnp.asarray(np.abs(np.asarray(iota(np.asarray(s_q)), dtype=float)))

    def residual(B):
        dpsi, dphi, phi = densities(B)
        sign = jax.lax.stop_gradient(jnp.sign(jnp.sum(dpsi) / phi))
        return M @ (seq.nfp * dpsi - sign * i_star * dphi) / phi, phi
    return residual


def slip_transform(residual, B, change, n):
    """``R`` ``(n, n)``: the change of the weak residual along the slips with the rest of the field frozen, the
    derivatives of ``residual`` (the function of :func:`iota_residual`, label held) at the field ``B`` along the field
    changes ``change(e_j)`` of the ``n`` slips. An ideal move and a move of the mesh at fixed DoFs keep the poloidal
    flux of every flux surface as a function of its toroidal flux, so in an equilibrium's response the slips alone
    change the residual.

    An exact twist ``F = sum_k d_k F_k`` changes the transform by ``-nfp F'(s) / Phi``, so ``R`` would be
    ``-nfp / Phi int M_j M_k ds``. The discrete twist is the projection of ``F`` on the mesh, which resolves the
    innermost steps poorly: on W7-X 25 kA (33, 64, 36) the derivative of the first two slips of the histopolated twist
    was 48 % and 51 % off the exact one, of the others 1.3 to 3 %. So ``R`` is taken from the discrete twists, ``n`` derivatives in ``B``."""
    eye = jnp.eye(n, dtype=B.dtype)
    return np.stack([np.asarray(jax.jvp(residual, (B,), (change(eye[j]),))[1][0], dtype=np.float64)
                     for j in range(n)], 1)


@eqx.filter_jit
def _direction_slips(ts, B, slips):
    """``(d, info)``: the slips ``d`` of the Gauss-Newton direction of the stepper ``ts`` (its shells too) with the
    ``slips`` at the field ``B``, and the signed MINRES count."""
    from mrx.relaxation.newton import target_direction
    out = target_direction(ts.seq, B, ts._lorentz(B, None)[1], jnp.zeros(ts.seq.even.n(1), B.dtype),
                           ts.harmonic_flows, ts.shells, slips, ts.newton_penalty, ts.newton_tol, ts.newton_maxiter,
                           ts.newton_mass_solve_tol)
    return out[5], out[2]


def _target_columns(ts, B, slips, Q):
    """The sensitivity solves of the stepper ``ts`` (its harmonic flows, shells and Newton settings) at the field ``B``
    with the ``slips`` along the changes of the current target's moments in the rows of ``Q``: the slip rows' right-hand
    side ``-Z q`` and zero elsewhere (:func:`mrx.relaxation.newton.sensitivities`)."""
    from mrx.relaxation.newton import SENSITIVITY_TOL, sensitivities
    seq = ts.seq
    n = seq.even.n(1)                       # the rows of the potential, the harmonic flows and the shells
    if ts.harmonic_flows is not None:
        n += ts.harmonic_flows.shape[0]
    if ts.shells is not None:
        n += ts.shells.g_p.size
    r = jnp.concatenate([jnp.zeros((Q.shape[0], n), B.dtype), -jnp.sum(seq.quad.w_z) * Q.astype(B.dtype)], axis=1)
    return sensitivities(seq, B, r, ts.harmonic_flows, ts.shells, slips, ts.newton_penalty, SENSITIVITY_TOL,
                         ts.newton_maxiter, ts.newton_mass_solve_tol)


@eqx.filter_jit
def _slip_columns(ts, B, slips):
    """``(C, info)``: ``C`` ``(L, L)``, the slips of the derivatives of the Gauss-Newton direction of the stepper
    ``ts`` at the field ``B`` along the target's moments, and the signed MINRES counts. The target enters only the slip
    rows' right-hand side ``g - T_t M B``, ``g = -Z mu*``, so the column ``j`` is the solution for the right-hand side
    ``-Z e_j`` in the slip rows and zero elsewhere, solved to the sensitivity tolerance
    (:data:`mrx.relaxation.newton.SENSITIVITY_TOL`)."""
    L = slips.g.size
    z, _, _, infos = _target_columns(ts, B, slips, jnp.eye(L))
    return z[:, -L:].T, infos


@eqx.filter_jit
def _outer_step(ts, B, slips, q):
    from mrx.relaxation.merit import merit
    _, _, rows, info = _target_columns(ts, B, slips, q[None])
    m, shares = merit({k: v[0] for k, v in rows.items()}, 0.5 * ts.seq.odd.l2_norm_sq(B, 2))
    return m, shares, info[0]


def outer_step_merit(ts, B, slips, q):
    """``(m_out, shares, info)``: the size of the outer step ``q`` of the current target's moments in the merit's
    norm, ``m_out^2 = (delta_q y)^T D (delta_q y) / E`` (:func:`mrx.relaxation.newton.sensitivities`): ``delta_q y``
    the change of the equilibrium the step makes, from one sensitivity solve of the Newton system with the slips'
    right-hand side ``-Z q`` alone, ``D`` the inverse of the Newton step's preconditioner and ``E`` the field energy, as in the merit of
    the residual (:mod:`mrx.relaxation.merit`). ``shares`` are the blocks' parts of ``m_out^2``, ``info`` the signed
    MINRES count. ``ts`` holds the shells of the step, ``slips`` the slips on the field's label."""
    m, shares, info = _outer_step(ts, B, slips, jnp.asarray(q))
    return float(m), {k: float(v) for k, v in shares.items()}, int(info)


def iota_update(r, R, C, mu_star, d_N=None):
    """``(lam, delta, record)``: the outer loop's Newton step on the current target's moments ``mu_star`` for the
    weak residual ``r`` of the target transform (:func:`iota_residual`, less a continuation's shift), with ``R`` its
    change along the slips (:func:`slip_transform`) and ``C`` the slips of the equilibrium's change along the target's
    moments, one column per moment (the sensitivity system ``delta^2 W delta_q y = -(q . d_p) delta_y W`` solved for
    ``q = e_j``). Ideal moves keep the transform on the label's surfaces, so ``R C`` is the derivative of ``r`` along
    the target and the step solves ``R C delta = -r_eq``, ``r_eq = r + R d_N`` with ``d_N`` the slips of the Newton
    direction at ``mu_star`` (none for a field at its equilibrium): a square system on the profile space
    (solved by least squares). ``lam = mu_star + delta`` is the new target. ``record`` holds ``r``, its largest
    magnitude and rms in ``s``, ``lam``, ``delta`` and ``r_eq``. :func:`iota_newton` takes it."""
    r = np.asarray(r, dtype=np.float64)
    r_eq = r if d_N is None else r + R @ np.asarray(d_N, dtype=np.float64)
    delta = np.linalg.lstsq(R @ np.asarray(C, dtype=np.float64), -r_eq, rcond=None)[0]
    lam = np.asarray(mu_star, dtype=np.float64) + delta
    w = moment_widths(r.size)
    return lam, delta, dict(r=r.tolist(), r_max=float(np.abs(r).max()),
                            r_rms=float(np.sqrt(np.sum(w * r ** 2) / np.sum(w))), lam=lam.tolist(),
                            delta=delta.tolist(), r_eq=r_eq.tolist())


class OuterForcing:
    """When an outer loop (the iota loop) takes its step inside a Newton loop whose state has the merit ``m``
    (:mod:`mrx.relaxation.merit`): the forcing of Eisenstat and Walker one level up, with a constant forcing term
    ``eta``. The first outer step is taken at the first state. After an outer step whose residual has the merit
    ``m_out`` the Newton loop runs until ``m <= max(eta m_out, tol)``, then the next outer step is taken. ``eta = 0``
    is the exact coupling, every later outer step at an equilibrium of the current target.

    The forcing term is constant. Their update (choice 2, ``eta_k = 0.9 (m_out_k / m_out_{k-1})^2``) is made for an
    outer loop that converges quadratically. The iota loop converges linearly, by 0.07 to 0.3 per step, with its
    columns held from its first step.

    The step is due whenever ``m <= tol`` too: the run tests its stop only at a boundary at which the outer loop takes
    its step, on ``max(m, m_out)``, so below ``tol`` the step is taken at every boundary. It is also due when the
    merits since the last outer step have stalled above ``max(eta m_out, tol)`` (:func:`mrx.relaxation.merit.stalled`
    with the window ``stall`` and the factor ``factor``, the test of the stop): the Newton loop has then done what it
    can for this target, and without the step the outer loop would hold its target for the rest of the run. :meth:`due`
    asks, :meth:`taken` records an applied step and returns the merit the Newton loop runs to before the next."""

    def __init__(self, eta, tol, stall, factor):
        self.eta, self.tol, self.stall, self.factor = eta, tol, stall, factor
        self.inner_stop, self.since = None, []

    def due(self, m):
        """Whether the outer step is due at a state with the merit ``m``, asked once per chunk boundary: at or below
        the merit the Newton loop runs to, or with the merits since the last outer step stalled above it."""
        if self.inner_stop is None or m <= self.inner_stop:
            return True
        self.since.append(m)
        return stalled(self.since, self.stall, self.factor)

    def taken(self, m_out):
        """Record an applied outer step whose residual has the merit ``m_out``: the merit the Newton loop runs to."""
        self.inner_stop, self.since = max(self.tol, self.eta * m_out), []
        return self.inner_stop


def iota_newton(seq, B, T, s_q, iota, ts, mu_star, shift=None, C=None):
    """``(slips, mu_new, record, C)``: the outer loop's Newton step on the current target's moments ``mu_star`` for the
    target transform ``iota(s)`` at the field ``B`` (label temperature ``T``, label ``s_q`` at the quadrature points),
    for the stepper ``ts`` (its Newton settings and shells), and the slips of the new target for the next chunk
    (:func:`build_slips`).

    The miss is the weak residual ``r`` on the profile space (:func:`iota_residual`). The target enters only the slip
    rows, so the derivative of the state along the target is ``-A^-1`` times the slip rows' derivative ``Z e_j``,
    ``A`` the Gauss-Newton matrix of the step (:func:`_slip_columns`, one MINRES solve per moment to the sensitivity
    tolerance :data:`~mrx.relaxation.newton.SENSITIVITY_TOL`, ``C`` their slips). Given ``C``, the columns of an earlier step, they are held and not solved: a chord step on the miss of
    this field, for a loop that solves for a root and whose columns change little from step to step. ``C`` is
    returned for the next step. Ideal moves keep the poloidal flux of every flux surface as a function of its toroidal flux, so only the
    slips change ``r``, by ``R d`` (:func:`slip_transform`). Before every chunk the field is still on its way to the
    equilibrium of the old target, hence the Newton direction's slips in the step. The step is the joint Newton step
    on the field and the target, ``R C delta = -(r + R d_N)``, ``d_N`` the slips of the Newton direction at
    ``mu_star`` (:func:`iota_update`): a square system on the profile space, solved by least squares, with nothing
    carried from one chunk to the next but the target. The Gauss-Newton matrix leaves out the second variation's terms in the current, so near a
    current-carrying equilibrium the step is a quasi-Newton step.

    ``shift`` (moments, optional) is subtracted from ``r``: the loop then aims at the transform whose weak residual
    is ``shift``, the target of a continuation from the start field's transform.

    ``record`` holds ``r`` (local means of ``iota - iota*`` with the field's sign, less ``shift``), its largest magnitude and rms in
    ``s``, ``mu`` (the moments of ``B``), ``lam`` (the new target), ``delta``, ``r_eq = r + R d_N``, the MINRES
    counts (the direction's, then the columns' if solved), ``columns`` (``"solved"`` or ``"held"``) and ``m_out``
    with ``m_out_shares`` and ``m_out_minres``, the size of the step ``delta`` of the target in the merit's norm
    (:func:`outer_step_merit`): the change of the equilibrium the step makes, from its own sensitivity solve at this
    field, so with held columns too it measures the step that is taken. ``timings`` holds the wall times of the
    columns, the direction and ``m_out`` (:func:`mrx.timings.timed`)."""
    mu_star = jnp.asarray(mu_star, dtype=T.dtype)
    L = int(mu_star.size)
    slips, mu = build_slips(seq, B, T, mu_star)
    residual = iota_residual(seq, B, s_q, iota, L)
    r = np.asarray(residual(B)[0], dtype=np.float64)
    if shift is not None:
        # a continuation's target: the transform whose weak residual is ``shift``
        r = r - np.asarray(shift, dtype=np.float64)
    R = slip_transform(residual, B, slips.maps()[0], L)
    tm, held = {}, C is not None
    infos = []
    if not held:
        with timed(tm, "columns"):
            C, infos = (np.asarray(v) for v in _slip_columns(ts, B, slips))
    with timed(tm, "direction"):
        d_N, info = (np.asarray(v) for v in _direction_slips(ts, B, slips))
    lam, delta, rec = iota_update(r, R, C, mu_star, d_N)
    rec.update(mu=np.asarray(mu).tolist(), minres=[int(info)] + [int(v) for v in infos],
               columns="held" if held else "solved")
    with timed(tm, "m_out"):
        rec["m_out"], rec["m_out_shares"], rec["m_out_minres"] = outer_step_merit(ts, B, slips, delta)
    rec["timings"] = tm
    # the field changes hold the label alone: the new target changes only the right-hand side g = -Z mu*
    g = -jnp.sum(seq.quad.w_z) * jnp.asarray(lam, dtype=slips.g.dtype)
    return eqx.tree_at(lambda x: x.g, slips, g), lam, rec, C


@eqx.filter_jit
def current_on_label(seq, B, T, cells):
    """The moments ``mu_j = -(B, T_j)_M / Z`` of the field ``B`` on the label of the temperature ``T``, the local means
    ``int M_j(s) mu0 I(s) ds`` of the net toroidal current inside the label's surfaces (T m, along ``+zeta``), on the
    profile space of ``cells`` cells. ``T_j`` are the field changes of the slips (:func:`slip_changes`) and ``Z`` the
    ``zeta`` extent of the integrals."""
    return _slip_parts(seq, B, slip_changes(seq, _label_of(seq, B, T), cells + PROFILE_DEGREE))[0]


def _derivatives(n_mu):
    """The ``n_mu`` unit-integral derivative splines ``M_j`` of the profile space with ``n_mu + 1`` splines."""
    return DerivativeSpline(profile_basis(n_mu + 1))


def current_target(current, cells, samples=20001):
    """The moments ``mu*_j = int M_j(s) mu0 I*(s) ds`` of the target ``current`` (``mu0 I*(s)`` in T m along
    ``+zeta``, a function of ``s``) on the profile space of ``cells`` cells, by the trapezoidal rule on ``samples``
    points of ``sqrt(s)``. They do not depend on the field: a rebuild on a new label keeps them."""
    x = np.linspace(0.0, 1.0, samples)
    M = np.asarray(basis_table(_derivatives(cells + PROFILE_DEGREE - 1), jnp.asarray(x ** 2)))
    w = np.full(samples, x[1]) * 2.0 * x                       # ds = 2 x dx
    w[[0, -1]] *= 0.5
    return jnp.asarray(M @ (w * np.asarray(current(x ** 2), dtype=float)))


def moment_widths(n_mu):
    """The widths in ``s`` of the supports of the ``n_mu`` splines ``M_j``: the weights of the L2 norm in ``s`` of the
    moments, which are local means of ``mu0 I(s)``."""
    d = _derivatives(n_mu)
    knots = np.asarray(d.T)
    return knots[d.p + 1:d.p + 1 + d.n] - knots[:d.n]


def current_error(mu, mu_star):
    """``e_I = |Ibar - Ibar*|_{L2[0,1]}`` in A: ``Ibar`` and ``Ibar*`` the L2 projections in ``s`` onto the span of the
    splines ``M_j`` (:func:`_l2_projection`) of the currents with the moments ``mu / mu0`` and ``mu_star / mu0``
    (:func:`current_on_label`, :func:`current_target`). With the Gram matrix ``G = int M_i M_j ds`` it is
    ``e_I^2 = (mu - mu*)^T G^-1 (mu - mu*) / mu0^2``. Absolute, since the target is zero in several runs. The current
    vanishes on the axis, so there is no constant to fix."""
    e = np.asarray(mu, dtype=np.float64) - np.asarray(mu_star, dtype=np.float64)
    return float(np.sqrt(e @ derivative_gram_inverse(e.size - 2) @ e)) / MU0


def spline_centres(n_mu):
    """The centres ``sqrt(int s M_j(s) ds)`` of the ``n_mu`` splines ``M_j``, where the moments sit, in
    ``sqrt(s)``."""
    d = _derivatives(n_mu)
    knots = np.asarray(d.T)
    return np.sqrt(np.array([knots[j:j + d.p + 2].mean() for j in range(d.n)]))


def load_current_target(seq, spec, B_file, scale=1.0, T=None, anisotropy=ANISOTROPY, label_tol=LABEL_TOL, *,
                        cells):
    """The moments ``mu*`` (:func:`current_target`) on the profile space of ``cells`` cells of the current target
    ``spec``, times ``scale``: ``"file"``, the
    current of the geometry file's field ``B_file`` on its flux label (temperature ``T``, solved if not given with
    ``anisotropy`` to ``label_tol``), or a VMEC input namelist with ``NCURR = 1`` (its ``mu0 I(s)`` along ``phi``,
    :meth:`mrx.equilibria.indata.Indata.current`). The namelist's current is turned along the field with the sign of
    ``PHIEDGE``, then along ``+zeta`` with the sign of the toroidal flux of ``B_file``."""
    if spec == "file":
        if T is None:
            T = label(seq, B_file, anisotropy, tol=label_tol)[1]
        return scale * current_on_label(seq, B_file, T, cells)
    from mrx.equilibria.indata import read_indata
    nl = read_indata(spec)
    if nl.ncurr == 0:
        raise ValueError(f"{spec}: NCURR = 0 prescribes iota, a target of the twist (--iota.target), not a current")
    sign = float(np.sign(nl.phiedge) * np.sign(toroidal_flux(seq, B_file)))
    return current_target(lambda s: scale * sign * nl.current(s), cells)
