"""The harmonic forms of a solid torus, the null spaces of the discrete Hodge Laplacians ``L_k``.

The Laplacian and Leray solves on a sequence use these forms to remove the null space of ``L_k``.
Run :func:`compute_nullspaces` once the preconditioners are built. The forms depend on the geometry, so
installing a new map drops them together with the preconditioners, and both must be built again.
:func:`harmonic_rayleigh` checks how harmonic a given form is. :func:`harmonic_one_form` is the free harmonic 1-form
with the circulation of ``d zeta``, and :func:`zeta_harmonic_distance` measures how far the mesh's ``grad zeta`` is from
it, a diagnostic of the mesh.

In float32 the forms are computed and stored as :class:`~mrx.double_single.DS`. A form rounded to float32 is
1e-7 from the kernel, and a solve that removes it does not get below that.
"""

import jax
import jax.numpy as jnp

import mrx
import mrx.double_single as ds
import mrx.operators as op
from mrx.differential_forms import DERIV_AXES
from mrx.precision import PAIRS, inner, lift, to_working


#: The co-closed solve of the harmonic 2-form stops this factor below the tolerance of the sequence. The Rayleigh
#: quotient of the form is quadratic in the error of that solve times an eigenvalue of the stiffness, which grows
#: with the mesh.
HARMONIC_TOL = 0.1


def _commit(seq, operators):
    """Install ``operators`` on ``seq`` and return it. The next solve then removes the forms stored so far."""
    seq.operators = operators
    return operators


def harmonic_rayleigh(seq, v, k):
    """The Rayleigh quotient ``v^T L_k v / v^T M_k v`` (``M_k`` the mass matrix) of a ``k``-form ``v``
    in the space of ``seq``. It is zero for a harmonic form and of the order of the smallest nonzero
    eigenvalue otherwise. It takes a mass solve, so it is meant as a diagnostic.
    """
    v = lift(v)
    return inner(v, seq.L[k] @ v) / inner(v, seq.M[k] @ v)


def _normalised(space, v, k):
    """``v`` scaled to unit norm in ``M_k``. The projections that remove a form assume that norm to the
    accuracy of the form."""
    if PAIRS:
        return v * ds.rsqrt(ds.dot(v, space.M[k] @ v))
    return v / space.l2_norm(v, k)


def _constant_seed(space, k):
    """The 1-form ``d zeta`` (k = 1) or the 2-form ``dr ^ dtheta`` (k = 2) in ``space``, checked to be closed up
    to round-off.

    Its third component is the constant 1 and the others vanish. The coefficients of a constant are 1 along an
    axis with the spline basis and the cell integrals of the unit-integral splines along an axis with the
    derivative basis. They are written down rather than interpolated, so that along the spline axes they are
    exactly equal and the form is closed to the round-off of the derivative, in float32 as well. On a parity
    view the restriction keeps the part of the view's parity, which is closed as well, since the reflection
    commutes with the derivative.
    """
    form = (space.basis_0, space.basis_1, space.basis_2, space.basis_3)[k]
    shapes = [tuple(int(n) for n in s) for s in form.shape]
    factors = []
    for a in range(3):
        if a in DERIV_AXES[k][2]:
            d = space.basis_0.dLambda[a]
            factors.append(1.0 / jax.vmap(d._scale)(jnp.arange(d.n)))
        else:
            factors.append(jnp.ones(shapes[2][a]))
    third = jnp.einsum('i,j,k->ijk', *factors).ravel()
    raw = jnp.concatenate([jnp.zeros(shapes[0][0] * shapes[0][1] * shapes[0][2]),
                           jnp.zeros(shapes[1][0] * shapes[1][1] * shapes[1][2]), third])
    seed = space.conforming(lift(raw), k)
    closed = float(space.l2_norm(to_working(space.G[k] @ seed), k + 1) / space.l2_norm(to_working(seed), k))
    if closed > mrx.sqrt_eps():
        raise RuntimeError(
            f"compute_nullspaces: the k={k} seed is not closed (|G seed| / |seed| = {closed:.2e})")
    return seed


def _constant(space, k):
    """The constant ``k``-form (k = 0, 3) of ``space``: for k = 0 the DoFs of the function 1, for k = 3 the integrals
    of the basis functions, the load of the logical density 1, on a parity view reduced by ``X^T``. Every raw spline
    has the coefficient 1 in the function 1 and the integral 1 (the derivative splines have unit integrals). So the
    0-form is the least squares fit of the raw ones, exact since the constant is in the space, and the 3-form vector
    is ``E`` applied to them. Both are the vector of ones on a space of axis order 1, whose axis functions are a
    partition of unity."""
    form = (space.basis_0, space.basis_1, space.basis_2, space.basis_3)[k]
    ones = lift(jnp.ones(form.n))
    if k == 0:
        return space.conforming(ones, 0)
    key = (int(k), space.dirichlet)
    base = space if space.parity is None else space._base
    v = base.extraction[key] @ ones
    return v if space.parity is None else space.reduction[key].T @ v


def compute_nullspaces(seq, *, verbose=True):
    """Compute the harmonic forms of ``seq``, install them on its operators and return ``seq.operators``.

    Call it after :meth:`~mrx.derham_sequence.DeRhamSequence.build_preconditioners`. The domain is a solid
    torus (Betti numbers ``(1, 1, 0, 0)``). On a half-period sequence the forms are computed on the parity
    views, which hold the fields: the odd view the 1- and 2-forms, the even view the constants. The full
    half-period sequence is not solved on and keeps zero forms. The forms are:

    - k = 3 with Dirichlet conditions: ``M_3^{-1}`` applied to the constant.
    - k = 2 with Dirichlet conditions: the toroidal flux form ``dr ^ dtheta`` minus its exact part, found
      with one curl-curl solve.
    - k = 0 without boundary conditions: the constant.
    - k = 1 without boundary conditions: the Leray projection of ``d zeta``, found with one ``L_0`` solve.

    With ``verbose`` the :func:`harmonic_rayleigh` of each form is printed.
    """
    for space in ((seq.odd, seq.even) if seq.half_period and seq.parity is None else (seq,)):
        _compute(space, verbose)
    return seq.operators


def _compute(space, verbose):
    """The harmonic forms of ``space``, a full-period sequence or a parity view, installed on its operators."""
    _commit(space, op.init_nullspaces(space, space._require_operators()))

    def store(sp, k, v):
        # sp.free is taken anew after every store: a view copies the operators it sees
        v = _normalised(sp, lift(v), k)
        _commit(space, op.set_nullspace(space.operators, k, sp.dirichlet, v[None, :]))
        if verbose:
            name = "" if space.parity is None else ("odd " if space.parity == -1 else "even ")
            print(f"[nullspace] {name}k={k} {'dbc' if sp.dirichlet else 'free'}: v^T L v / v^T M v = "
                  f"{harmonic_rayleigh(sp, v, k):.2e}", flush=True)

    betti = space.betti_numbers
    if op.n_vectors(betti, 3, True):
        store(space, 3, space.M[3].solve(_constant(space, 3), accurate=True))
    if op.n_vectors(betti, 2, True):
        # the closed seed has no coexact part, so removing its exact part (the image of curl, one
        # curl-curl solve) leaves the harmonic form
        seed2 = _constant_seed(space, 2)
        a = space.S[1].solve(space.G[1].T @ (space.M[2] @ seed2), tol=HARMONIC_TOL * space.tol, accurate=True)
        store(space, 2, seed2 - space.G[1] @ a)
    if op.n_vectors(betti, 0, False):
        store(space.free, 0, _constant(space.free, 0))
    if op.n_vectors(betti, 1, False):
        store(space.free, 1, harmonic_one_form(space.free))


def harmonic_angle(free):
    """The 0-form ``q`` of the free 0-forms ``free`` (a sequence's or a parity view's ``free``) for which ``zeta + q``
    is the harmonic toroidal angle: ``L_0 q = -D_0^T d zeta``, one ``L_0`` Neumann solve. The level sets of
    ``zeta + q`` are the level sets of the potential of the vacuum field, one period per unit."""
    return free.L[0].solve(-(free.D[0].T @ _constant_seed(free, 1)), accurate=True)


def harmonic_one_form(free):
    """The harmonic 1-form ``h = d zeta + grad q`` of the free 1-forms ``free`` (a sequence's or a parity view's
    ``free``), not normalised: closed to round-off since ``d zeta`` is (:func:`_constant_seed`) and the gradient is
    exact, weakly divergence-free with ``h . n = 0`` on the wall by the Leray projection, one ``L_0`` solve for the
    single-valued ``q`` (:func:`harmonic_angle`). Its circulation along a toroidal loop is that of ``d zeta``, one per
    unit of ``zeta``. As a vector field it is the direction of the vacuum field, fixed by the domain alone. It changes
    with the map."""
    return _constant_seed(free, 1) + free.G[0] @ harmonic_angle(free)


def zeta_harmonic_distance(seq, q=None):
    """How far the mesh's toroidal angle is from the harmonic angle of the domain: ``(rel, worst, where)``.

    ``h`` is the harmonic 1-form of the free 1-forms (:func:`harmonic_one_form`) on the view that holds the fields,
    with the circulation of ``d zeta``. It is the 1-form of the vacuum field: closed, co-closed and tangent to the wall.
    ``d zeta - h = -grad q`` is exact. ``rel`` is ``||d zeta - h||_M / ||h||_M``, ``worst`` the largest pointwise
    ``|d zeta - h| / |h|`` over the quadrature points and ``where`` the logical point of it. Both are zero when the
    surfaces ``zeta = const`` are the level sets of the vacuum field's potential, as on an axisymmetric torus with
    ``zeta`` the cylindrical angle. ``grad phi`` of a cylindrical map is closed and co-closed but not tangent to a wall
    that is not axisymmetric, so on a stellarator's file mesh the distance is not zero. It takes one ``L_0`` solve, so
    it is a diagnostic: call it after every change of the map. ``q``, the solution of :func:`harmonic_angle` on
    ``seq.odd.free`` if it is at hand, saves that solve."""
    free = seq.odd.free
    seed = to_working(_constant_seed(free, 1))
    e = -(free.G[0] @ (to_working(harmonic_angle(free)) if q is None else q))
    h = seed - e
    rel = float(free.l2_norm(e, 1) / free.l2_norm(h, 1))
    G = seq.metric_inv_jkl

    def size(v):
        q = free.evaluate_at_quadrature(v, 1)
        return jnp.sqrt(jnp.einsum("qi,qij,qj->q", q, G, q))
    ratio = size(e) / size(h)
    k = int(jnp.argmax(ratio))
    return rel, float(ratio[k]), tuple(float(v) for v in seq.quad.x[k])
