"""Turning a given function into a discrete ``k``-form by commuting projections. Users call this through
``seq.interpolate``. (``seq.load`` gives the right-hand side of an L2 projection instead.)

:func:`interpolate` returns the coefficients of a form directly, by interpolation at the Greville points
(k = 0) or by matching integrals over Greville cells (histopolation, k = 1, 2, 3). On the tensor-product
spline spaces these projections commute with the exterior derivative. The result is then restricted to the
polar (axis-regular) subspace the sequence works in. The function is evaluated at logical points and returns
the logical components of the form.

At the axis of a space of axis order 1 the restriction is the conforming projection onto the C^1 polar splines of
Güçlü, Patrizi and Campos Pinto (arXiv:2505.15996). The three axis functions of a 0-form take the mean of the innermost
ring and the first Fourier modes of the next one. Ring 1 of a component with radial derivative splines takes what the
axis functions leave of ring 0 (:func:`_axis_projections`). At a higher axis order the axis functions and the first
ring of radial derivative splines beyond them take a cochain projection of the inner rings onto the polynomial forms
(:func:`_axis_commuting`). Both commute with the derivative for every form with the regularity of a smooth form at
the axis.

On a graded space the restriction onto a ring with fewer theta cells is the coarse ring's own projection in
theta: interpolation at its Greville points of the tensor-product splines, or histopolation over its Greville
cells of the derivative splines. Where the theta count grows between two primal rings, the ring of radial
derivative splines between them also takes a term from the theta derivative of the inner ring. With these, the
restriction commutes with the derivative on every ring, axis included. The sequence builds the matrices once as
``seq.ring_projections`` (:func:`ring_projections`).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from scipy.linalg import block_diag


import mrx
from mrx.differential_forms import DERIV_AXES
from mrx.extraction_operators import _CORE_BLOCKS, _SURGERY, _core_vectors, get_xi, prolongation, ring_layout
from mrx.spline_bases import DerivativeSpline, SplineBasis, basis_table

if TYPE_CHECKING:
    from mrx.derham_sequence import DeRhamSequence


def _as_single_component(values: Array) -> Array:
    """A scalar or length-1 array reshaped to ``(1,)``."""
    return jnp.reshape(jnp.asarray(values), (1,))


def _solve_tensor_collocation_axis(matrix: Array, values: Array, axis: int) -> Array:
    """Solve with the 1D matrix ``matrix`` along axis ``axis`` of the tensor ``values``."""
    moved = jnp.moveaxis(values, axis, 0)
    solved = jnp.linalg.solve(matrix, moved.reshape(matrix.shape[0], -1))
    return jnp.moveaxis(solved.reshape(moved.shape), 0, axis)


def _span_quadrature(basis, spans: Array, knots=None) -> tuple[Array, Array]:
    """Gauss points and weights ``(xs, ws)``, ``(n_spans, n_pts)``, that integrate the splines of ``basis`` exactly
    over every span. The pieces of a span end at the ``knots`` inside it, by default those of ``basis``."""
    # split at the knots inside a span (at even p a span straddles a knot), padded to the widest span with
    # zero-width pieces
    xi_ref, w_ref = np.polynomial.legendre.leggauss(basis.p + 2)
    spans = np.asarray(spans)
    knots = np.unique(np.asarray(basis.T)) if knots is None else np.asarray(knots)
    cuts = [np.concatenate([[a], knots[(knots > a) & (knots < b)], [b]])
            for a, b in spans]
    width = max(len(c) for c in cuts)
    cuts = np.stack([np.concatenate([c, np.full(width - len(c), c[-1])])
                     for c in cuts])
    lo, hi = cuts[:, :-1], cuts[:, 1:]
    centers = 0.5 * (lo + hi)
    halfwidths = 0.5 * (hi - lo)
    xs = (centers[:, :, None] + halfwidths[:, :, None] * xi_ref).reshape(len(spans), -1)
    ws = (halfwidths[:, :, None] * w_ref).reshape(len(spans), -1)
    return jnp.asarray(xs), jnp.asarray(ws)


def _histopolation(basis, span_rule) -> Array:
    """The ``(n_spans, n)`` integrals of every function of ``basis`` over every span of ``span_rule``."""
    xs, ws = span_rule
    values = basis_table(basis, xs.reshape(-1)).reshape((basis.n,) + xs.shape)
    return jnp.einsum('sq,isq->si', ws, values)


class _GrevilleAxis(NamedTuple):
    """What Greville interpolation needs about one logical axis."""
    coll: Array          # (n, n)   parent-basis collocation matrix at the Greville points
    hist: Array          # (nd, nd) derivative-basis histopolation matrix on the Greville spans
    point_rule: tuple    # (pts[:, None], ones): one point per cell, unit weight
    span_rule: tuple     # (xs, ws) of _span_quadrature: one Gauss rule per cell


def greville_axes(seq) -> tuple[_GrevilleAxis, _GrevilleAxis, _GrevilleAxis]:
    """The per-axis data of :func:`interpolate` for ``seq``. The sequence builds it once and keeps it as
    ``seq.greville``."""
    axes = []
    for lam, d in zip(seq.basis_0.Lambda, seq.basis_0.dLambda):
        pts = lam.greville_points()
        span_rule = _span_quadrature(d, d.greville_spans())
        axes.append(_GrevilleAxis(
            coll=lam.collocation_matrix(pts),
            hist=_histopolation(d, span_rule),
            point_rule=(pts[:, None], jnp.ones((pts.shape[0], 1), dtype=pts.dtype)),
            span_rule=span_rule))
    return tuple(axes)


def _wrap_periodic_point(seq, xi):
    """The logical point ``xi`` with its periodic coordinates wrapped into ``[0, 1)``."""
    # periodic Greville spans run past x = 1 (at even p the last one is [1 - h/2, 1 + h/2])
    wrapped = []
    for axis, basis in enumerate(seq.basis_0.Lambda):
        coord = xi[axis]
        if basis.type == 'periodic':
            coord = jnp.mod(coord, 1.0)
        wrapped.append(coord)
    return jnp.asarray(wrapped)


def _wrapped(seq, v, k):
    """``v`` with its periodic coordinates wrapped into ``[0, 1)`` first, as a vector (of length one at k = 3)."""
    if k == 3:
        return lambda x: _as_single_component(v(_wrap_periodic_point(seq, x)))
    return lambda x: v(_wrap_periodic_point(seq, x))


def _greville_moments(fn, rules) -> Array:
    """The integrals of the scalar ``fn`` over every cell of the tensor-product rule ``rules``,
    ``(n_r, n_t, n_z)``."""
    sizes = [xs.shape[0] for xs, _ in rules]
    idx = [i.ravel() for i in jnp.meshgrid(
        *[jnp.arange(n) for n in sizes], indexing='ij')]
    cells = tuple((xs[i], ws[i]) for (xs, ws), i in zip(rules, idx))

    def integrate(cell):
        (xr, wr), (xt, wt), (xz, wz) = cell
        rr, tt, zz = jnp.meshgrid(xr, xt, xz, indexing='ij')
        x = jnp.stack([rr.ravel(), tt.ravel(), zz.ravel()], axis=-1)
        w = (wr[:, None, None] * wt[None, :, None] * wz[None, None, :]).ravel()
        return jnp.sum(jax.vmap(fn)(x) * w)

    return jax.lax.map(
        integrate, cells, batch_size=mrx.MAP_BATCH_SIZE_INNER).reshape(sizes)


#: Per form degree, the component with radial derivative splines and primal theta splines, its partner with primal
#: radial splines and theta derivative splines, and the sign of the partner's theta difference in the derivative
#: of the next lower degree: the r-component of a 1-form is ``c_{a+1} - c_a`` beside the theta-component
#: ``+D_theta c_a`` of a gradient, and the ``dzeta dr``-component of a 2-form is ``d_zeta a - d_r c`` beside the
#: ``dtheta dzeta``-component ``d_theta c - d_zeta b`` of a curl.
_JUMP_PARTNER = {1: (0, 1, 1.0), 2: (1, 0, -1.0)}


def _theta_projection(theta, m, derivative):
    """The ``(m, n)`` matrix that projects the periodic theta splines ``theta`` (``n`` cells) onto those with ``m``
    cells, ``n = m 2^l``: interpolation at the coarse Greville points, or with ``derivative`` histopolation of the
    derivative splines over the coarse Greville cells. The two commute with the coefficient difference."""
    n, p = theta.n, theta.p
    if m == n:
        return np.eye(n)
    coarse = SplineBasis(m, p, "periodic")
    if not derivative:
        points = coarse.greville_points()
        return np.linalg.solve(np.asarray(coarse.collocation_matrix(points)),
                               np.asarray(theta.collocation_matrix(points)))
    fine_d, coarse_d = DerivativeSpline(theta), DerivativeSpline(coarse)
    # the last coarse span ends up to half a coarse cell past 1, beyond the knot vector of the raw splines
    rule = _span_quadrature(fine_d, coarse_d.greville_spans(), knots=np.arange(-n, 2 * n + 1) / n)
    return np.linalg.solve(np.asarray(_histopolation(coarse_d, rule)), np.asarray(_histopolation(fine_d, rule)))


def _jump_correction(theta, m_in, m_out):
    """The ``(m_out, n)`` matrix ``K = (rho^{m_out} - R rho^{m_in}) D^+`` for primal rings of ``m_in`` and ``m_out``
    theta cells: ``rho`` are the interpolations of :func:`_theta_projection`, ``R`` the knot insertion from ``m_in``
    to ``m_out`` cells and ``D^+`` the inverse of the periodic coefficient difference on the ``n`` raw cells. ``D^+``
    takes the mean out of the differences and sums them up, so ``D^+ D c`` is ``c`` up to a constant and ``D^+``
    vanishes on constants. Both projections keep constants, so ``K D = rho^{m_out} - R rho^{m_in}``. ``K`` vanishes
    on the knot insertion of the derivative splines of ``m_in`` cells, so the projection onto the graded space keeps
    its forms."""
    n = theta.n
    # an explicit D^+: the SVD of D leaves its zero singular value at 1e-15 and np.linalg.pinv inverts it
    inverse_difference = np.tri(n, k=-1) @ (np.eye(n) - 1.0 / n)
    gap = (_theta_projection(theta, m_out, False)
           - prolongation(m_in, m_out, theta.p, False) @ _theta_projection(theta, m_in, False))
    return gap @ inverse_difference


def _axis_projections(form, xi, theta, counts):
    """The restriction of :func:`interpolate` onto the polar axis functions of the k-form space ``form`` and onto the
    ring of radial derivative splines next to them, as groups ``(rows, cols, matrix)`` like
    :func:`ring_projections`, for the free and the Dirichlet space alike. ``xi`` are the polar weights of
    :func:`~mrx.extraction_operators.get_xi` on the coarsest theta count ``m``, the count of the three
    innermost rings, and ``counts`` the theta counts of :func:`~mrx.extraction_operators.ring_layout`.

    It is the conforming projection onto the C^1 polar splines of Güçlü, Patrizi and Campos Pinto
    (arXiv:2505.15996, eq. 66-71), written per zeta layer for each axis block of the space and taken after the
    theta projection of the two innermost rings onto ``m`` cells:

    - Three axis functions (a 0-form, or the zeta part of a 1-form) take the mean of ring 0 and the part of ring 1
      in the span of ``cos theta_j`` and ``sin theta_j``, the angles of the axis functions.
    - Two axis functions (the gradients of the 0-form ones, or their curls in a 2-form) take the part of ring 0 of the
      radial component in that span.
    - Ring 1 of a component with radial derivative splines takes ring 0 on top of its own, except the part the axis
      functions carry. With derivative splines in theta that is all of ring 0.

    Applied to the tensor-product interpolation this commutes with the derivative when the tensor coefficients meet
    the conditions of a smooth form at the axis: ring 0 of a 0-form (and of the zeta part of a 1-form) does not depend
    on theta, and the theta part of a 1-form (and the ``dtheta dzeta`` part of a 2-form) vanishes on ring 0. On the
    axis functions themselves it is the identity, so the restriction stays a projection."""
    xi = np.asarray(xi)
    m = xi.shape[2]
    offsets = np.cumsum([0] + [math.prod(s) for s in form.shape])
    project = (_theta_projection(theta, m, False), _theta_projection(theta, m, True))
    rings = xi[:, 1, :]                                       # (3, m) ring 1 of the three axis functions
    radial = xi[1:, 1, :] - xi[1:, 0, :]                      # (2, m) their radial differences: span{cos, sin}
    span = radial.T @ np.linalg.solve(radial @ radial.T, radial)
    mean = np.full((m, m), 1.0 / m)

    def raw(c, a):
        nt, nz = form.shape[c][1], form.shape[c][2]
        return offsets[c] + np.ravel_multi_index((a, np.arange(nt)[:, None], np.arange(nz)[None, :]), form.shape[c])

    axis, row0 = [], 0
    for block in _SURGERY[form.k]:
        nz = form.shape[block[1]][2]
        if block[0] == "rings":
            c = block[1]
            matrix = np.linalg.solve(rings @ rings.T, rings) @ np.hstack([mean @ project[0], span @ project[0]])
            axis.append((row0 + np.arange(3)[:, None] * nz + np.arange(nz)[None, :],
                         np.concatenate([raw(c, 0), raw(c, 1)]), matrix))
            row0 += 3 * nz
        else:
            _, _, c_r, sign = block
            matrix = sign * np.linalg.solve(radial @ radial.T, radial) @ project[0]
            axis.append((row0 + np.arange(2)[:, None] * nz + np.arange(nz)[None, :], raw(c_r, 0), matrix))
            row0 += 2 * nz

    built = {}
    for dirichlet in (False, True):
        groups = list(axis)
        for c, a, _, derivative, first, nz in ring_layout(form, dirichlet, counts, 1):
            if a != 1 or 0 not in form.derivative_axes(c):
                continue
            # the part of ring 0 the axis functions carry: none with derivative splines in theta
            kept = np.zeros((m, m)) if derivative else span
            matrix = np.hstack([(np.eye(m) - kept) @ project[derivative], project[derivative]])
            groups.append((first + np.arange(m)[:, None] * nz + np.arange(nz)[None, :],
                           np.concatenate([raw(c, 0), raw(c, 1)]), matrix))
        built[dirichlet] = groups
    return built


def _polar_cochain(T_r, p, order, m):
    """The commuting restriction onto the 2-D polar axis functions of axis order ``order >= 2``
    (:func:`~mrx.extraction_operators._core_vectors`) on ``m`` theta cells, as ``(Pi, L)``: Remmerswaal's polar
    projections (arXiv:2611.09292, sec. 4.4) on the rings next to the axis.

    The inner coefficients of a 2-D form are those of the rings the axis functions take: a 0-form's primal rings ``0 ..
    order``, a 1-form's radial component on the derivative rings ``0 .. order - 1`` followed by its theta component on
    the primal rings ``0 .. order``, a 2-form's derivative rings ``0 .. order - 1``, each ring with ``m`` theta
    coefficients. ``Pi[d]`` maps the inner coefficients of a d-form to the coefficients of its axis functions.
    ``L[d]`` (d = 1, 2) is what the ring of radial derivative splines next to them (ring ``order``, the first of the
    bulk) takes from the inner coefficients on top of its own. The raw coefficients are kept on all other rings.

    ``Pi[0]`` and ``Pi[2]`` are the least squares fits of the axis functions. The 2-form's ring ``order`` takes the
    rest of each theta column's radial sum, so the restriction keeps the integral of a 2-form over every wedge between
    two theta breakpoints. The 1-form restriction is fixed by the radial homotopy ``A = G G^+ A + C^+ C A``, ``G^+``
    and ``C^+`` the cumulative radial sums at fixed theta index: ``Pi^1 = G Pi^0 G^+ + C^+ Pi^2 C``. The maps form a
    cochain projection. They are the identity on the axis functions, and they commute with the coefficient
    differences from 0-forms to 1-forms for every 0-form constant in theta on ring 0, and from 1-forms to 2-forms
    for every 1-form whose theta component vanishes on ring 0: the conditions of a smooth form at the axis. A closed
    1-form with a circulation around the axis (``dtheta``) is not such a form, and no restriction that keeps the outer
    rings can commute on it, since the polar space has no circulation."""
    K = order
    vectors = _core_vectors(T_r, p, K, m)

    def stacked(groups, parts):
        # the inner coefficients of the axis functions: of each component the rings in parts
        return np.concatenate([np.concatenate([g[:, i, rings].reshape(len(g), -1) for i, rings in parts], axis=1)
                               for g in groups])
    V0 = stacked(vectors[0], [(0, slice(None))])
    V1 = stacked(vectors[1], [(0, slice(0, K)), (1, slice(None))])
    V2 = stacked(vectors[2], [(0, slice(0, K))])
    Dt = np.roll(np.eye(m), 1, axis=1) - np.eye(m)              # c_{j+1} - c_j
    Dr = np.eye(K, K + 1, 1) - np.eye(K, K + 1)
    D0 = np.vstack([np.kron(Dr, np.eye(m)), np.kron(np.eye(K + 1), Dt)])
    D1 = np.hstack([-np.kron(np.eye(K), Dt), np.kron(Dr, np.eye(m))])
    below = np.kron(np.tri(K + 1, K, -1), np.eye(m))         # ring a takes the sum over the rings b < a
    G_plus = np.hstack([below, np.zeros((len(below), (K + 1) * m))])    # a 1-form's radial component, summed
    C_plus = np.vstack([np.zeros((K * m, K * m)), below])               # a 2-form, summed into a theta component
    column_sum = np.kron(np.ones((1, K)), np.eye(m))         # the radial sum of each theta column

    def coefficients(V, X):
        return np.linalg.solve(V @ V.T, V @ X)
    P0, P2 = coefficients(V0, np.eye(len(V0.T))), coefficients(V2, np.eye(len(V2.T)))
    P1 = coefficients(V1, D0 @ V0.T @ P0 @ G_plus + C_plus @ V2.T @ P2 @ D1)
    L1 = column_sum @ np.eye(K * m, len(V1.T)) - (V0.T @ P0 @ G_plus)[K * m:]
    L2 = column_sum @ (np.eye(len(V2.T)) - V2.T @ P2)
    return (P0, P1, P2), (None, L1, L2)


def _axis_commuting(form, order, theta, counts):
    """The restriction of :func:`interpolate` onto the polar axis functions of axis order ``order >= 2`` of the k-form
    space ``form`` and onto the ring of radial derivative splines next to them, as groups ``(rows, cols, matrix)`` like
    :func:`ring_projections`, per ``dirichlet``.

    Per block of axis functions (:data:`~mrx.extraction_operators._CORE_BLOCKS`) and zeta layer it is the 2-D cochain
    projection of :func:`_polar_cochain`, taken after the theta projection of the inner rings onto the theta count of
    the axis functions (:func:`_theta_projection`), which commutes with the theta difference. The same on every zeta
    layer, it commutes with the zeta difference too. So it commutes with the derivative for every form whose tensor
    coefficients meet the conditions of a smooth form at the axis of :func:`_axis_projections`, and it is the identity
    on the axis functions."""
    K = order
    m = theta.n if counts is None else int(counts[K + 1])
    Pi, L = _polar_cochain(np.asarray(form.Lambda[0].T), theta.p, K, m)
    offsets = np.cumsum([0] + [math.prod(s) for s in form.shape])

    def raw(c, a):
        nt, nz = form.shape[c][1], form.shape[c][2]
        return offsets[c] + np.ravel_multi_index((a, np.arange(nt)[:, None], np.arange(nz)[None, :]), form.shape[c])

    core, coupling, row0 = [], [], 0
    for degree, comps in _CORE_BLOCKS[form.k]:
        nz = form.shape[comps[0][0]][2]
        cols, blocks = [], []
        for c, sign in comps:
            rho = sign * _theta_projection(theta, m, 1 in form.derivative_axes(c))
            for a in range(K) if 0 in form.derivative_axes(c) else range(K + 1):
                cols.append(raw(c, a))
                blocks.append(rho)
        cols, rho_in = np.concatenate(cols), block_diag(*blocks)
        n = len(Pi[degree])
        core.append((row0 + np.arange(n)[:, None] * nz + np.arange(nz)[None, :], cols, Pi[degree] @ rho_in))
        row0 += n * nz
        if degree > 0:
            # the block's first component has radial derivative splines, its ring K is the first of the bulk
            c, sign = comps[0]
            rho = _theta_projection(theta, m, 1 in form.derivative_axes(c))
            coupling.append((c, np.concatenate([raw(c, K), cols]), np.hstack([rho, sign * L[degree] @ rho_in])))

    built = {}
    for dirichlet in (False, True):
        first = {c: (f, nz) for c, a, _, _, f, nz in ring_layout(form, dirichlet, counts, K) if a == K}
        built[dirichlet] = core + [(first[c][0] + np.arange(m)[:, None] * first[c][1] + np.arange(first[c][1])[None, :],
                                    cols, matrix) for c, cols, matrix in coupling]
    return built


def ring_projections(seq):
    """The restriction of :func:`interpolate` away from the coefficients it keeps, per ``(k, dirichlet)``, as groups
    ``(rows, cols, matrix)``. The DoFs ``rows`` (shape ``(g, m, n_z)``) of ``g`` rings with ``m`` basis functions per
    zeta layer take ``matrix @ c[cols]`` of the raw coefficients ``c``, ``cols`` of shape ``(g, n_cols, n_z)``.

    The axis functions and the ring of radial derivative splines next to them take :func:`_axis_projections` (axis
    order 1) or :func:`_axis_commuting`. On a graded space every other ring with fewer theta cells than the wall takes
    the coarse theta projection of its raw coefficients (:func:`_theta_projection`). A ring of radial derivative splines and primal theta splines between
    primal rings of ``m_in < m_out`` cells (k = 1, 2) also takes the correction :func:`_jump_correction` of the theta
    derivative on its inner primal ring, so that the restriction commutes with the radial difference. All other
    rings keep their raw coefficients and are left out. The restriction commutes with the reflection
    ``theta -> -theta``, so a parity view reduces its result like the coefficient fit of ``seq.conforming``."""
    counts = seq.theta_counts
    theta = seq.basis_0.Lambda[1]
    built = {}
    for k, form in enumerate((seq.basis_0, seq.basis_1, seq.basis_2, seq.basis_3)):
        offsets = np.cumsum([0] + [math.prod(s) for s in form.shape])
        c_jump, c_partner, sign = _JUMP_PARTNER.get(k, (None, None, 0.0))
        K = seq.axis_order
        m0 = theta.n if counts is None else counts[K + 1]
        axis = (_axis_projections(form, get_xi(m0, seq.p), theta, counts) if K == 1 else
                _axis_commuting(form, K, theta, counts))

        def raw(c, a):
            nt, nz = form.shape[c][1], form.shape[c][2]
            return offsets[c] + np.ravel_multi_index((a, np.arange(nt)[:, None], np.arange(nz)[None, :]), form.shape[c])

        for dirichlet in (False, True):
            groups = {}
            records = () if counts is None else ring_layout(form, dirichlet, counts, K)
            for c, a, m, derivative, first, nz in records:
                m_in = counts[a] if c == c_jump else m
                if (m == theta.n and m_in == m) or (a == K and 0 in form.derivative_axes(c)):
                    continue
                rows = first + np.arange(m)[:, None] * nz + np.arange(nz)[None, :]
                cols = raw(c, a) if m_in == m else np.concatenate([raw(c, a), raw(c_partner, a)])
                groups.setdefault((c, m, m_in, derivative), []).append((rows, cols))
            built[(k, dirichlet)] = tuple(
                (jnp.asarray(rows[None]), jnp.asarray(cols[None]), jnp.asarray(matrix))
                for rows, cols, matrix in axis[dirichlet]) + tuple(
                (jnp.asarray(np.stack([r for r, _ in rings])), jnp.asarray(np.stack([q for _, q in rings])),
                 jnp.asarray(_theta_projection(theta, m, derivative) if m_in == m else
                             np.hstack([_theta_projection(theta, m, False), sign * _jump_correction(theta, m_in, m)])))
                for (c, m, m_in, derivative), rings in groups.items())
    return built


def interpolate(seq: "DeRhamSequence", f, k: int):
    """The coefficients of the ``k``-form that interpolates ``f`` (k = 0) or matches its integrals over the
    Greville cells (k = 1, 2, 3), in the ``k``-form space of ``seq`` (the Dirichlet space, or the free one
    on ``seq.free``). ``f`` returns the logical components of the form at a logical point (for k = 3 the
    density times ``det DPhi``).

    The tensor-product coefficients are restricted to the polar space by :func:`ring_projections`. ``G_k`` of the
    result is the result for ``df``, on uniform and graded spaces alike and at the axis too, when ``f`` has the
    regularity of a smooth form at the axis: a 0-form and the zeta part of a 1-form do not depend on theta at
    ``r = 0``, and the theta part of a 1-form and the ``dtheta dzeta`` part of a 2-form vanish there. The pullback
    of a smooth field in space has these properties."""
    axes = seq.greville
    logical = _wrapped(seq, f, k) if k else None
    coeffs = []
    for c in range(3 if k in (1, 2) else 1):
        # per axis: histopolated (span rule, histopolation matrix) or collocated (point, collocation matrix)
        hist = [j in DERIV_AXES[k][c] for j in range(3)]
        if k == 0:
            x_r, x_t, x_z = (ax.point_rule[0][:, 0] for ax in axes)
            r, t, z = jnp.meshgrid(x_r, x_t, x_z, indexing='ij')
            pts = jnp.stack([r.ravel(), t.ravel(), z.ravel()], axis=-1)
            m = jax.lax.map(lambda xi: _as_single_component(f(xi)), pts,
                            batch_size=mrx.MAP_BATCH_SIZE_INNER).reshape(len(x_r), len(x_t), len(x_z))
        else:
            rules = tuple(ax.span_rule if h else ax.point_rule for ax, h in zip(axes, hist))
            m = _greville_moments(lambda x, c=c: logical(x)[c], rules)
        for j, ax in enumerate(axes):
            m = _solve_tensor_collocation_axis(ax.hist if hist[j] else ax.coll, m, axis=j)
        coeffs.append(m.reshape(-1))
    return _restrict(seq, jnp.concatenate(coeffs), k)


def _restrict(seq, raw, k):
    """The ``k``-form DoFs of ``seq`` from the tensor-product coefficients ``raw``: :func:`ring_projections` on the
    axis functions, the ring next to them and the graded rings, the raw coefficients on all other rings. On a parity
    view it is ``X^T`` of the full space's."""
    key = (int(k), seq.dirichlet)
    base = seq if seq.parity is None else seq._base
    v = base.extraction[key] @ raw
    for rows, cols, matrix in base.ring_projections[key]:
        v = v.at[rows].set(jnp.einsum('ij,gjl->gil', matrix, raw[cols]))
    return v if seq.parity is None else seq.reduction[key].T @ v
