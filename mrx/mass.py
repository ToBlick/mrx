"""Matrix-free mass matrices of the k-forms and their diagonals.

The mass matrix of the k-forms is ``M_k = int Lambda^k . W_k . Lambda^k`` over the logical domain,
with the geometric weight ``W_0 = J``, ``W_1 = J G^{-1}``, ``W_2 = G / J`` and ``W_3 = 1 / J``
(``G = DPhi^T DPhi`` the metric tensor and ``J = det DPhi`` the Jacobian determinant of the
logical-to-physical map ``Phi``). No matrix is stored.
Every product ``M_k x`` is computed from the basis values at the quadrature points. The projection
masses ``int Lambda^{k_row} . Lambda^{k_col}`` between different forms work the same way with the
weight 1. All of these act on the full tensor-product spline coefficients, before the boundary and
polar constraints are applied. The callers in :mod:`mrx.operators` add those constraints.

The product is a global sum factorisation: the coefficients of each component are taken to the quadrature grid
by one contraction per axis with the 1-D basis tables, multiplied by the weights there, and tested back the same
way. The components are zero-padded to one grid shape and handled as one batch, so a product costs a handful of
large contractions instead of a few small ones per component, which matters on a GPU where every launched kernel
costs a few microseconds whatever its size.

The work is split into a static part and a geometry part. :func:`mass_plan` and
:func:`projection_plan` hold the basis tables and are built once with the de Rham sequence.
:func:`attach_weights` computes the weights from a geometry and stores them on it, so a new map
``Phi`` only recomputes the weights and reuses the compiled code. :func:`sumfact_apply` applies a plan with its
weights, and :func:`build_mass_diagonal` returns ``diag(M_k)`` by :func:`diagonal_contraction`.
"""

from typing import Optional

import equinox as eqx
import jax.numpy as jnp
import numpy as np

import mrx.double_single as ds
from mrx.precision import PAIRS


class SumfactPlan(eqx.Module):
    """The geometry-independent part of a mass or projection apply: the 1-D basis tables of the row and the
    column form at the quadrature points, one ``(n_comp, N_a, Q_a)`` array per axis ``a`` with every component
    zero-padded to the largest coefficient count ``N_a``. The sequence builds one per mass matrix
    (:func:`mass_plan`) and one per projection (:func:`projection_plan`). The geometric weights are stored on
    the geometry instead (:func:`attach_weights`). In float32 the plan also holds the tables in the gather form
    of the double-single apply (:class:`mrx.double_single.Tables`)."""

    tables_r: tuple
    tables_c: tuple
    shapes_r: tuple = eqx.field(static=True)
    shapes_c: tuple = eqx.field(static=True)
    #: whether the weight is the quadrature weight alone, ``(Q_r, Q_theta, Q_zeta)``, times the identity
    scalar_weight: bool = eqx.field(static=True, default=False)
    gather_r: Optional[tuple] = None
    gather_c: Optional[tuple] = None


def _plan(tables_r, tables_c, shapes_r, shapes_c, scalar_weight=False):
    gather_r = gather_c = None
    if PAIRS:
        gather_r = tuple(ds.Tables.from_dense(t) for t in tables_r)
        gather_c = gather_r if tables_c is tables_r else tuple(ds.Tables.from_dense(t) for t in tables_c)
    return SumfactPlan(tables_r, tables_c, shapes_r, shapes_c, scalar_weight, gather_r, gather_c)


def _padded_tables(seq, k):
    """The zero-padded 1-D tables of the k-forms and the coefficient grid shape of each component."""
    info = seq._form_comp_info(k)
    shapes = tuple(tuple(int(n) for n in s) for s in getattr(seq, f"basis_{k}").shape)
    tables = []
    for a in range(3):
        n_max = max(s[a] for s in shapes)
        t = np.zeros((len(shapes), n_max, int(info[0][1 + a].shape[1])))
        for c, (_, *axes) in enumerate(info):
            t[c, :shapes[c][a]] = np.asarray(axes[a], dtype=np.float64)
        tables.append(jnp.asarray(t))
    return tuple(tables), shapes


def mass_plan(seq, k):
    """The :class:`SumfactPlan` of ``M_k``."""
    tables, shapes = _padded_tables(seq, k)
    return _plan(tables, tables, shapes, shapes)


def projection_plan(seq, k_row, k_col):
    """The :class:`SumfactPlan` of the projection mass ``int Lambda^{k_row} . Lambda^{k_col}`` (weight 1).

    It maps ``k_col``-form coefficients to ``k_row``-form moments. Its weight is the quadrature weight alone.
    """
    tables_r, shapes_r = _padded_tables(seq, k_row)
    tables_c, shapes_c = _padded_tables(seq, k_col)
    return _plan(tables_r, tables_c, shapes_r, shapes_c, scalar_weight=True)


def mass_weight(k, metric, metric_inv, jac):
    """The pointwise weight of ``M_k``: ``J`` for k=0, ``J G^{-1}`` for k=1, ``G / J`` for k=2 and ``1 / J`` for
    k=3. ``jac`` broadcasts against ``metric`` and ``metric_inv``, which may also be single entries of the
    metric and its inverse."""
    if k == 0:
        return jac
    if k == 3:
        return 1.0 / jac
    return metric_inv * jac if k == 1 else metric / jac


def attach_weights(seq, geometry):
    """Return ``geometry`` with the weights of the mass matrices attached.

    ``mass_weights[k]`` holds the weight of ``M_k`` times the quadrature weights, of shape ``(Q_r, Q_theta,
    Q_zeta, n, n)`` for a form of ``n`` components. The projection masses need no geometry. The sequence calls
    this when a map is installed. Code that installs a geometry by hand, such as the shape-derivative code, must
    call it too.
    """
    metric, metric_inv, jac = geometry.metric_jkl, geometry.metric_inv_jkl, geometry.jacobian_j
    q = tuple(int(n) for n in seq.quad.shape)
    w = seq.quad.w[:, None, None]

    def grid(W):
        return (W * w).reshape(q + W.shape[1:])

    mass_weights = {k: grid(mass_weight(k, metric, metric_inv, jac[:, None, None])) for k in range(4)}
    return eqx.tree_at(lambda g: g.mass_weights, geometry, mass_weights, is_leaf=lambda x: x is None)


@eqx.filter_jit
def sumfact_apply(plan, weights, x):
    """Apply ``x -> int Lambda_row . W . Lambda_col x`` given a :class:`SumfactPlan` and its weights.

    ``x`` holds the full tensor-product coefficients. Boundary and polar constraints are left to
    the caller. On a half-period sequence the result is twice the integral over the half period.
    A :class:`~mrx.double_single.DS` ``x`` gives a double-single result from the same tables and weights.
    """
    if isinstance(x, ds.DS):
        return ds.sumfact(plan.gather_r, plan.gather_c, plan.shapes_r, plan.shapes_c, weights, x,
                         plan.scalar_weight)
    R, T, Z = plan.tables_c
    n_max = tuple(t.shape[1] for t in plan.tables_c)
    parts, offset = [], 0
    for s in plan.shapes_c:
        n = s[0] * s[1] * s[2]
        parts.append(jnp.pad(x[offset:offset + n].reshape(s), [(0, n_max[a] - s[a]) for a in range(3)]))
        offset += n
    u = jnp.einsum('cijk,cia,cjb,ckd->abdc', jnp.stack(parts), R, T, Z)
    if plan.scalar_weight:
        v = jnp.einsum('abd,abdc->cabd', weights, u)
    else:
        v = jnp.einsum('abdrc,abdc->rabd', weights, u)
    R, T, Z = plan.tables_r
    y = jnp.einsum('ria,rjb,rkd,rabd->rijk', R, T, Z, v)
    return jnp.concatenate([y[c, :s[0], :s[1], :s[2]].reshape(-1) for c, s in enumerate(plan.shapes_r)])


def diagonal_contraction(tables, weight):
    """The diagonal ``d[i, j, l] = sum_q t_r[i, q_r] t_theta[j, q_theta] t_zeta[l, q_zeta] w[q]`` of a sum-factorised
    form on a tensor-product block of coefficients, from ``tables``, the products of the row and the column tables
    of each axis, and the weight ``w`` on the quadrature grid, quadrature weights included."""
    return jnp.einsum('ia,jb,kd,abd->ijk', *tables, weight)


def build_mass_diagonal(seq, k, c, theta=None, weight=None):
    """Return the diagonal of component ``c`` of ``M_k`` on the installed geometry, shape ``(n_r, n_theta, n_zeta)``
    of the component's tensor-product coefficients.

    With ``theta`` (a knot insertion ``R``, :func:`mrx.extraction_operators.prolongation`) the theta functions are
    the coarse ones ``R^T B``, the basis of a ring of a graded space, and the theta axis has their count. With
    ``weight`` (on the quadrature grid, quadrature weights included) the diagonal is that of the component's mass
    with this weight in place of the one of ``M_k``. The diagonal is computed directly, without applying ``M_k``.
    """
    from mrx.differential_forms import DERIV_AXES  # noqa: PLC0415
    from mrx.symmetry import mirror_component  # noqa: PLC0415
    plan = seq.mass_plan[k]
    W = seq.geometry.mass_weights[k][..., c, c] if weight is None else weight
    R, T, Z = plan.tables_c
    s = plan.shapes_c[c]
    T_c = T[c][:s[1]] if theta is None else jnp.asarray(theta).T @ T[c][:s[1]]
    # squared basis tables: the row and column bases coincide on the diagonal
    d = diagonal_contraction((R[c][:s[0]] ** 2, T_c ** 2, Z[c][:s[2]] ** 2), W)
    # on a half-period sequence d holds twice the half-period integrals. An entry and its mirror
    # image each hold one half of the full integral, so their unsigned mean is the full diagonal.
    return mirror_component(seq, d, DERIV_AXES[k][c])
