"""Matrix-free Krylov solvers used by all linear solves in MRX.

The solvers take the operator and the preconditioner as functions ``x -> A x``, so they work
inside ``jit`` and never form a matrix. :func:`preconditioned_cg` solves SPD systems, and
:func:`minres` solves symmetric indefinite ones. :func:`minres` can also stop at a direction of
nonpositive curvature and reorthogonalise its Lanczos vectors, which the Newton solve uses.
:func:`solve_singular_cg` solves a semidefinite system with a known kernel. :func:`lanczos_bounds`
estimates the spectral interval of a preconditioned operator. :func:`refine` is the outer loop of a solve
whose residual is not that of one Krylov solve (the Hodge split): it recomputes the true residual after each
pass and corrects the solution until that residual meets the tolerance.

The conjugate gradients carry their iterate and residual in the accurate precision of :mod:`mrx.precision`
(float64, or double-single in float32), and everything else in :data:`~mrx.precision.LOW_DTYPE`, float32: so the
two configurations run the same iterations. MINRES runs in float32 throughout.

Every Krylov solver returns a signed iteration count ``info``. A value ``+k`` means converged after ``k``
iterations, and ``-k`` means not converged after ``k`` iterations.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

import mrx.double_single as ds
from mrx.precision import DTYPE, LOW_DTYPE, MAX_PASSES, PAIRS, eps, lift, low, to_working


def preconditioned_cg(A_matvec, b, M, tol, maxiter, x0=None, norm=None):
    """Solve the SPD system ``A x = b`` by preconditioned CG and return ``(x, info)``.

    ``M`` is an SPD approximation of ``A^{-1}``. The solve stops when ``norm(r) < tol norm(b)``
    or after ``maxiter`` iterations. ``norm`` is the norm of the residual's space
    (:func:`mrx.operators.dual_norm`, the ``M_k^{-1}`` norm), the one every solve is judged in.
    Without it the residual is measured in the norm of the preconditioner, ``sqrt(r^T M r)``, which
    is the same number when ``M`` is the mass preconditioner. If ``A`` or ``M`` is not SPD the
    result becomes NaN.

    The iterate ``x``, the residual ``r`` and ``A p`` are in the accurate precision (:func:`~mrx.precision.lift`:
    float64, or double-single in float32), the search direction ``p``, ``z = M r``, the coefficients and the norm in
    :data:`~mrx.precision.LOW_DTYPE`. ``x += alpha p`` and ``r -= alpha A p`` take the same ``alpha`` and ``p``, so
    ``r`` stays ``b - A x`` to the accurate precision whatever their rounding, which costs conjugacy, not attainable
    accuracy (li383 graded (16,32,12): the iteration counts of float64 to one or two). The recurrence is the true
    residual, and one pass reaches tolerances below the round-off of float32. ``A_matvec`` takes and returns the
    accurate precision, ``M`` and ``norm`` see float32. ``x`` is returned in the accurate precision.

    The solve runs on ``b`` scaled by a power of two to unit size, which is exact in either precision. Squared
    residual norms in float32 otherwise leave its range: a right-hand side of size 1e-9 asked for 3e-9 relative
    reaches ``r^T M r`` of 1e-35, where XLA flushes to zero and the coefficients become 0 / 0 (the lower solve of the
    shifted Hodge split, 2026-10-21).
    """
    b = lift(b)
    size_b = jnp.max(jnp.abs(low(b)))
    # an exact power of two from the exponent bits: exp2 of a rounded log2 is not exact under jit, and a scale
    # that does not cancel leaves an error of float32 in x
    scale = jnp.ldexp(jnp.ones((), LOW_DTYPE), -jnp.frexp(jnp.where(size_b > 0, size_b, 1.0).astype(LOW_DTYPE))[1])
    b = b * scale
    x = lift(jnp.zeros(b.shape, dtype=DTYPE)) if x0 is None else lift(x0) * scale
    r = b if x0 is None else b - A_matvec(x)

    def precondition(v):
        return low(M(v))

    def size(r_low, rz):
        return jnp.sqrt(rz) if norm is None else norm(r_low)

    b_low, r_low = low(b), low(r)
    z = precondition(r_low)
    rz = jnp.dot(r_low, z)
    bnorm = jnp.sqrt(jnp.dot(b_low, precondition(b_low))) if norm is None else norm(b_low)
    bnorm_safe = jnp.where(bnorm > 0, bnorm, 1.0)

    def cond_fn(state):
        *_, k, converged = state
        return jnp.logical_and(k < maxiter, ~converged)

    def body_fn(state):
        x, r, p, rz, k, _ = state
        Ap = A_matvec(lift(p))
        alpha = rz / jnp.dot(p, low(Ap))
        x = x + lift(p) * alpha
        r = r - Ap * alpha
        r_low = low(r)
        z = precondition(r_low)
        rz_new = jnp.dot(r_low, z)
        return x, r, z + (rz_new / rz) * p, rz_new, k + 1, size(r_low, rz_new) < tol * bnorm_safe

    init = (x, r, z, rz, 0, size(r_low, rz) < tol * bnorm_safe)
    x, _, _, _, k, converged = jax.lax.while_loop(cond_fn, body_fn, init)
    x = x * (1.0 / scale)
    return x, jnp.where(converged, k, -k)


#: The preconditioned residual, relative to the first, at which :func:`lanczos_bounds` takes PCG as converged to
#: round-off: a few epsilons of the working precision.
LANCZOS_TOL = eps(10)


def lanczos_bounds(A_matvec, b, M, steps):
    """The extreme Ritz values ``(lmin, lmax)`` of ``M A`` after at most ``steps`` iterations of PCG on ``A x = b``.

    The Lanczos matrix is read off the PCG coefficients. Both values lie inside the spectrum of ``M A``,
    ``lmax`` close to the top already after a few iterations and ``lmin`` approaching the bottom more
    slowly. The tridiagonal is cut at the first iteration whose preconditioned residual ``sqrt(r M r)`` is below
    :data:`LANCZOS_TOL` of the first: past PCG's convergence to round-off the coefficients are noise, and on a
    well-conditioned operator they read as spurious extreme values (a slab-preconditioned 1-form mass converged in
    10 iterations read kappa 264 at 40, against 1.31 measured densely, 2026-11-22).
    """
    z = M(b)
    rz = jnp.dot(b, z)

    def body(carry, _):
        r, z, p, rz = carry
        Ap = A_matvec(p)
        alpha = rz / jnp.dot(p, Ap)
        r = r - alpha * Ap
        z_new = M(r)
        rz_new = jnp.dot(r, z_new)
        beta = rz_new / rz
        return (r, z_new, z_new + beta * p, rz_new), (alpha, beta, rz_new)

    _, (alpha, beta, rzs) = jax.lax.scan(body, (b, z, z, rz), None, length=steps)
    alpha, beta, rzs = (np.asarray(v, dtype=np.float64) for v in (alpha, beta, rzs))
    done = np.flatnonzero(np.sqrt(np.abs(rzs / float(rz))) < LANCZOS_TOL)
    n = int(done[0]) + 1 if done.size else steps
    alpha, beta = alpha[:n], beta[:n]
    beta_prev = np.concatenate([np.zeros(1), beta[:-1]])
    alpha_prev = np.concatenate([np.ones(1), alpha[:-1]])
    diag = 1 / alpha + beta_prev / alpha_prev
    off = np.sqrt(beta[:-1]) / alpha[:-1]
    ritz = np.linalg.eigvalsh(np.diag(diag) + np.diag(off, 1) + np.diag(off, -1))
    return ritz[0], ritz[-1]


def deflation_projectors(vs, mass_matvec):
    """Return the projections ``(project_primal, project_dual)`` that remove a kernel.

    The rows of ``vs`` (shape ``(m, n)``) are the kernel vectors, orthonormal in the mass
    inner product ``M``. ``project_primal(x) = x - (vs M x) vs`` acts on coefficient vectors and
    ``project_dual(f) = f - (vs f) (M vs)`` on right-hand sides and residuals. With ``m = 0``
    both are the identity. ``M`` is symmetric, so ``vs M x`` is the product of the stored ``M vs``
    with ``x``, and neither projection applies the mass matrix. Double-single ``vs`` give double-single
    projections.
    """
    if vs.shape[0] == 0:
        return (lambda x: x), (lambda f: f)
    if isinstance(vs, ds.DS):
        rows = [vs[i] for i in range(vs.shape[0])]
        mass_rows = [mass_matvec(v) for v in rows]

        def remove(x, along, against):
            x = ds.lift(x)
            for v, w in zip(along, against):
                x = x - v * ds.dot(w, x)
            return x
        return (lambda x: remove(x, rows, mass_rows)), (lambda f: remove(f, mass_rows, rows))
    vs = jnp.asarray(vs)
    mass_vs = jax.vmap(mass_matvec)(vs)

    def project_primal(x):
        return x - (mass_vs @ x) @ vs

    def project_dual(f):
        return f - (vs @ f) @ mass_vs

    return project_primal, project_dual


#: The weakest reduction of the residual that a pass of :func:`refine` asks for.
PASS_CAP = 1e-2


def refine(solve, b, *, tol, norm, x0, residual, project):
    """Solve ``A x = b`` by repeated corrections from ``x0`` and return ``(x, info)``.

    Each pass computes the residual ``r = residual(x)``, solves ``A d = r`` approximately with
    ``solve(r, rtol) -> (d, info)`` and adds ``d`` to ``x``. It stops when ``norm(r) <= tol norm(b)`` or after
    :data:`~mrx.precision.MAX_PASSES` passes. ``info`` counts the inner iterations of all passes, negative when
    the stopping test fails. A residual that is not finite fails it before the first pass: ``info`` is then -1.
    ``b`` enters only through its norm, so the residual need not be of the form ``b - A x``: that of
    :func:`mrx.operators._pair_loop` is the residual of a block system.

    ``rtol`` aims at half the target: it is ``tol norm(b) / (2 norm(r))``, between
    ``tol`` and :data:`PASS_CAP`. So a pass does not ask for much more than the
    stopping test needs, however good the starting guess: an iteration pushed far past that runs into its
    round-off, where conjugate gradients on a singular system diverge. The cap keeps a pass from asking for
    almost nothing: the composite solves deliver several times less than ``rtol`` in ``norm``, and a pass that
    asks for a factor 10 then hardly moves.

    ``x`` and the residual are in the accurate precision (a :class:`~mrx.double_single.DS` in float32): the
    cancellation of ``b`` against ``A x`` loses nothing, and ``solve`` and ``project`` get the residual as
    it is. Rounded, it would be consistent with a singular ``A`` only to the round-off of float32, and a solve that
    asks for less diverges. ``norm`` rounds it. ``b`` may be a float array or a :class:`~mrx.double_single.DS`.

    ``norm`` measures residuals. The callers pass the norm given by the mass preconditioner of the
    residual's space. ``project`` is applied to every residual, to keep it in the range of ``A``. It acts on
    the rounded residual, so a part of ``b`` outside that range has to be removed from ``b`` beforehand, to the
    accuracy of ``b``.
    """
    x = lift(x0)

    def current(x):
        return project(residual(x))
    bnorm = norm(project(to_working(b)))
    bnorm_safe = jnp.where(bnorm > 0, bnorm, 1.0)

    def cond(carry):
        _, r, k, _ = carry
        return jnp.logical_and(norm(r) > tol * bnorm_safe, k < MAX_PASSES)

    def body(carry):
        x, r, k, its = carry
        # The inner solve gets the residual scaled to unit norm, so the range of float32 never limits the
        # tolerance. s > 0 inside the loop.
        s = norm(r)
        d, info = solve(r * (1.0 / s), jnp.clip(0.5 * tol * bnorm_safe / s, tol, PASS_CAP))
        x = x + s * d
        return x, current(x), k + 1, its + jnp.abs(info)

    x, r, _, its = jax.lax.while_loop(cond, body, (x, current(x), 0, 0))
    converged = norm(r) <= tol * bnorm_safe
    return x, jnp.where(converged, its, -jnp.maximum(its, 1))


def solve_singular_cg(A_matvec, b, vs, *, precond_matvec, tol, maxiter, mass_matvec=None, x0=None, norm=None):
    """Solve the symmetric semidefinite system ``A x = b`` by PCG and return ``(x, info)``.

    The rows of ``vs`` (shape ``(m, n)``, ``m`` may be 0) span the kernel of ``A`` and are
    orthonormal in the mass inner product ``mass_matvec``. The kernel is removed from the
    iterates and the residuals, so ``x`` is the solution orthogonal to it.

    The residual is measured in ``norm`` (:func:`mrx.operators.dual_norm`), by the PCG as well.
    Without ``norm`` it is measured in the norm of the preconditioner, ``sqrt(r^T P r)``, which the
    PCG has at no cost: pass no ``norm`` when it would be that norm anyway (a mass solve). The PCG's residual is
    the true one (:func:`preconditioned_cg`). ``A_matvec`` and ``mass_matvec`` follow their argument: a
    :class:`~mrx.double_single.DS` in, a :class:`~mrx.double_single.DS` out. ``x`` is returned in the accurate
    precision.
    """
    # The kernel leaves b and the solution once each, to their own accuracy. p comes out of P in the projected
    # space, so A p needs no projection, and r stays b - A x. Only double-single kernel vectors have a second,
    # working-precision pair of projections.
    exact_primal, exact_dual = deflation_projectors(vs, mass_matvec)
    project_primal, project_dual = (deflation_projectors(to_working(vs), mass_matvec) if PAIRS
                                    else (exact_primal, exact_dual))

    def P(x):
        return project_primal(precond_matvec(project_dual(x)))

    x, info = preconditioned_cg(A_matvec, exact_dual(lift(b)), P, tol, maxiter,
                                x0=None if x0 is None else project_primal(to_working(x0)), norm=norm)
    return exact_primal(x), info


class _MinresState(NamedTuple):
    x: jnp.ndarray
    y: jnp.ndarray
    r1: jnp.ndarray
    r2: jnp.ndarray
    beta: float
    oldbeta: float
    cs: float
    sn: float
    dbar: float
    epsln: float
    phibar: float
    w_prev: jnp.ndarray
    w_pp: jnp.ndarray
    res: jnp.ndarray
    k: int
    converged: bool
    npc: bool
    U: jnp.ndarray
    V: jnp.ndarray


def minres(A_matvec, b, *, M, tol, maxiter, norm, npc_exit=False, reorthogonalize=False):
    """Solve the symmetric (possibly indefinite) system ``A x = b`` by preconditioned MINRES from zero.

    Returns ``(x, info)``. ``M`` is an SPD approximation of ``A^{-1}``. The solve stops when
    ``norm(r) < tol norm(b)`` for the residual ``r = b - A x``, which is carried by its recurrence
    ``r_k = s_k^2 r_{k-1} - c_k phibar_k z_{k+1} / beta_{k+1}`` (``z`` the Lanczos vectors before
    the preconditioner, Choi, Paige & Saunders 2011). ``norm`` is the norm of the residual's space
    (:func:`mrx.operators.dual_norm`), the one every solve is judged in.

    With ``npc_exit=True`` the solve also stops at the first residual ``r`` with
    ``<r, A r> <= 0`` and returns ``M r`` in place of the iterate. This is the
    nonpositive-curvature exit of Newton-MR (Liu & Roosta 2022, Algorithm 1), and ``M r`` is a
    descent direction of nonpositive curvature. The return is then ``(x, info, npc)`` with
    ``npc`` true if the exit was taken.

    With ``reorthogonalize=True`` every Lanczos vector is kept, together with its preconditioned
    version, and each new one is made orthogonal to all earlier ones, twice. That costs
    ``2 maxiter`` stored vectors and two products with them per iteration, and ``maxiter`` must be a
    Python int. Without it the three-term recurrence keeps orthogonality only in exact arithmetic.
    Once the extreme Ritz values have converged, the basis drifts, those values are found again and
    the solve repeats work. In the Newton solve of li383 (48,64,24) this happens after about 20
    iterations, and the top Ritz value was found 22 times in 400 (2026-10-14).

    It runs in float32 (:data:`~mrx.precision.LOW_DTYPE`) in both configurations, the stored basis included, and
    returns ``x`` in the precision of ``b``: the Newton solve asks for one digit (``NEWTON_TOL = 0.1``). Its
    residual recurrence follows the true residual only to about the condition number times the round-off of float32,
    so it is not a solver for tight tolerances.
    """
    # float32 throughout (LOW_DTYPE): the Newton solve stops at NEWTON_TOL = 0.1. A_matvec, M and norm see float32,
    # and x is returned in the precision of b
    dtype = b.dtype
    A_low, M_low = A_matvec, M

    def A_matvec(v):
        return low(A_low(v))

    def M(v):
        return low(M_low(v))
    b = low(b)
    x0 = jnp.zeros_like(b)
    # A negative r^T M r means M is not SPD. The result then becomes NaN.
    r0 = b
    y0 = M(r0)
    beta1 = jnp.sqrt(jnp.dot(r0, y0))
    bnorm = norm(b)
    bnorm_safe = jnp.where(bnorm > 0, bnorm, 1.0)
    # the Lanczos vectors (rows of U) and their preconditioned versions (rows of V): u_i . v_j = delta_ij
    store = (maxiter if reorthogonalize else 0, b.shape[0])
    zero, one = jnp.zeros((), LOW_DTYPE), jnp.ones((), LOW_DTYPE)

    # The state follows SOL MINRES. y is the preconditioned residual (v = y / beta), r1 and r2
    # are the previous and current Lanczos residuals, (cs, sn) is the last Givens rotation,
    # dbar and epsln are the QR state, phibar is the residual estimate, and w_prev and w_pp
    # are the search directions one and two steps back.
    init_state = _MinresState(
        x=x0, y=y0, r1=jnp.zeros_like(b), r2=r0, beta=beta1, oldbeta=zero,
        cs=-one, sn=zero, dbar=zero, epsln=zero, phibar=beta1,
        w_prev=jnp.zeros_like(b), w_pp=jnp.zeros_like(b), res=r0, k=0, converged=False, npc=False,
        U=jnp.zeros(store, dtype=LOW_DTYPE), V=jnp.zeros(store, dtype=LOW_DTYPE),
    )

    def cond_fn(state):
        return jnp.logical_and(state.k < maxiter, ~(state.converged | state.npc))

    def body_fn(state):
        (x, y, r1, r2, beta, oldbeta, cs, sn, dbar, epsln, phibar,
         w_prev, w_pp, res, k, converged, _, U, V) = state

        safe_beta = jnp.where(beta > 0, beta, 1.0)
        v = y / safe_beta
        y_new = A_matvec(v)
        # alpha = v^T A v before the subtractions (drift-free at high iteration counts)
        alpha = jnp.dot(v, y_new)
        old_beta = jnp.where(oldbeta > 0, oldbeta, 1.0)
        y_new = y_new - jnp.where(k >= 1, beta / old_beta, 0.0) * r1
        y_new = y_new - (alpha / safe_beta) * r2
        if reorthogonalize:
            U, V = U.at[k].set(r2 / safe_beta), V.at[k].set(v)
            for _ in range(2):
                y_new = y_new - (V @ y_new) @ U

        y_prec = M(y_new)
        beta_new = jnp.sqrt(jnp.dot(y_new, y_prec))

        # previous Givens rotation
        oldeps = epsln
        delta = cs * dbar + sn * alpha
        gbar = sn * dbar - cs * alpha
        epsln_new = sn * beta_new
        dbar_new = -cs * beta_new
        # The NPC test on the previous residual, <r, A r> <= 0 read off as c_{t-1} gamma_t >= 0.
        # gamma_t is gbar and c_{t-1} is the rotation before this one (cs = -1 at t = 1, so
        # the test is alpha_1 <= 0).
        npc_new = npc_exit & (cs * gbar >= 0.0)

        # new Givens rotation
        gamma = jnp.sqrt(gbar**2 + beta_new**2)
        safe_gamma = jnp.where(gamma > 0, gamma, 1.0)
        cs_new = gbar / safe_gamma
        sn_new = beta_new / safe_gamma
        phi = cs_new * phibar
        phibar_new = sn_new * phibar

        # The iterate is frozen at the NPC exit, because the tested residual belongs to the previous iterate.
        w_new = (v - oldeps * w_pp - delta * w_prev) / safe_gamma
        x_new = jnp.where(npc_new, x, x + phi * w_new)
        # the residual of the new iterate (frozen with it at the NPC exit)
        safe_beta_new = jnp.where(beta_new > 0, beta_new, 1.0)
        res_new = jnp.where(npc_new, res, sn_new**2 * res - (cs_new * phibar_new / safe_beta_new) * y_new)
        converged_new = norm(res_new) < tol * bnorm_safe

        return _MinresState(
            x=x_new, y=y_prec, r1=r2, r2=y_new, beta=beta_new, oldbeta=beta,
            cs=cs_new, sn=sn_new, dbar=dbar_new, epsln=epsln_new, phibar=phibar_new,
            w_prev=w_new, w_pp=w_prev, res=res_new, k=k + 1,
            converged=converged_new & ~npc_new, npc=npc_new, U=U, V=V,
        )

    final_state = jax.lax.while_loop(cond_fn, body_fn, init_state)
    info = jnp.where(final_state.converged, final_state.k, -final_state.k)
    if npc_exit:
        # The NPC direction is the preconditioned residual of the frozen iterate, formed only when the exit is taken
        x_out = jax.lax.cond(final_state.npc, lambda x: M(b - A_matvec(x)).astype(dtype), lambda x: x.astype(dtype),
                             final_state.x)
        return x_out, info, final_state.npc
    return final_state.x.astype(dtype), info
