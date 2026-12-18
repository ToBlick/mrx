"""MRX against the exact Solov'ev tokamak on the shared sequence.

- the projections: the field ``b0`` of the wout against the exact ``B``, its weak current against the projection of
  the exact ``mu0 J`` onto the Dirichlet 1-forms, its pressure (the 3-form of the Leray split) against the exact ``p``,
- the observation error of the transform: the weak residual ``r_j = int (iota - iota*) M_j ds`` of ``b0`` against
  the exact transform,
- Newton steps from a perturbed exact state return to the discrete equilibrium next to the exact one,
- with the exact pressure as the target of the shells and the exact transform as the target of the iota loop, the
  relaxation from ``b0`` stays next to the exact equilibrium and meets both targets,
- the sensitivity of the equilibrium to a spline of the pressure target is the change of the relaxed field.

The errors are relative to the exact norms over the plasma, at the quadrature points. The relaxation runs are in
float64 only: a float32 Newton step costs three times a float64 one on the CPU.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mrx.flux_label import ANISOTROPY
from mrx.precision import DTYPE, eps
from mrx.relaxation.loop import TimeStepper, initial_state, relax
from mrx.relaxation.merit import MERIT_TOL
from mrx.relaxation.newton import sensitivities
from mrx.relaxation.physics import compute_force, current
from mrx.relaxation.shells import (PROFILE_DEGREE, build_shells, label, pressure_error, pressure_rows, profile_cells,
                                   shell_table)
from mrx.relaxation.twist import current_on_label, iota_fit, iota_newton, iota_residual, project_iota_target
from test.conftest import field_error

#: The projections: the field, the weak current against the projected exact current, the pressure against the exact
#: pressure, the largest local mean of the transform's miss over the largest transform and the projection of the flux
#: ratios: 5.09e-3, 6.52e-2, 1.03e-2, 4.7e-5 and 5.9e-5 measured on the tokamak (12,16,8), 5 profile cells, float64,
#: at the fixture's axis order K = p = 2 (2026-12-04). At K = 1 the first three were 2.3e-3, 1.95e-2, 4.5e-3
#: (2026-11-23, the 3-form pressure 2026-11-24). The field's loss at K = 2 is the space's: the L2 best approximation of
#: the exact field in the 2-forms is 4.5e-3 against 1.9e-3 at K = 1 (1.7e-3 against 0.67e-3 on (18,24,8), the same
#: order), 88 % of it in the two radial cells the axis functions' derivative rings take. At p = 3 the best
#: approximation is 8.7e-4 at K = 3 against 7.4e-4 at K = 1.
BANDS = dict(B=7e-3, J=8e-2, p=1.4e-2, iota=7e-5, iota_fit=8e-5)
#: The end of the run with the exact targets, stopped by the stop merit after 15 steps: the pressure against the
#: projected target 4.4e-3 and the transform's weak residual 2.3e-6 (boundaries at 5, 10 and 15: merit 8.0e-5, 4.5e-6
#: and 4.0e-7, the slips' part of m^2 1.00, 0.98 and 0.75, iota r_max 5.7e-4, 1.9e-5 and 1.9e-6, the loop's step m_out
#: 9.4e-5, 6.0e-6 and 4.1e-7, float64, 2026-12-18). 64 s on 16 CPU cores.
TARGET_BANDS = dict(p=4.5e-3, iota=2.5e-5)
#: The size of the smooth perturbation of the Newton run, relative to the field.
PERTURBATION = 1e-3
#: Newton steps of the runs: the perturbed field is below the bar after 3 (9.3e-9), the exact targets after 3 with one
#: more rebuild of the loop.
STEPS = 5
#: The cap on the chunks of the run with the exact targets, which ends on its merit.
CHUNKS = 8
#: The squared force residual an equilibrium is below (the production bar of the mesh moves).
BAR = 1e-8
#: The pressure column: the change of the target by this fraction of its largest value times a middle spline of the
#: profile space, and the bound on the relative error of the column's field change against the change of the relaxed
#: field. Measured 7.5e-2 at 3e-2 with the column solved to 1e-2, 7.2e-2 solved to 1e-6 and 1.3e-1 to 0.1, the cosine
#: 0.998: the Gauss-Newton matrix leaves out the second variation's terms in the current, and the column holds the
#: label. At 1e-1 and 1e-2 the error is the same, below 3e-3 the relaxations' merit floor (2e-7) takes over (float64,
#: 2026-12-18).
PRESSURE_STEP, COLUMN_BAND = 3e-2, 1e-1


def _float64_only():
    if DTYPE != np.float64:
        pytest.skip("the relaxation runs in float64 only: a float32 Newton step costs three times as much on the CPU")


def _points(seq):
    return np.asarray(jax.vmap(seq.map)(seq.quad.x)), np.asarray(seq.quad.w * seq.jacobian_j)


def _mu0_p(eq, X):
    """The exact ``mu0 p`` at the Cartesian points ``X``."""
    return eq.mu0_p(np.hypot(X[:, 0], X[:, 1]), X[:, 2])


def _p_star(eq):
    """The exact ``mu0 p`` as a function of the label ``s``."""
    return lambda s: jnp.asarray(eq.mu0_p_of_s(np.asarray(s)))


def test_projections(eq, seq, b0):
    """The field ``b0`` against the exact field, its weak current ``M_1 J = D_1^T B`` against the L2 projection of
    the exact ``mu0 J`` onto the Dirichlet 1-forms (the weak current has no tangential part on the wall), and its
    pressure (the 3-form of :func:`mrx.relaxation.physics.compute_force`), gauged by its mean (:func:`mrx.relaxation.shells.pressure_error`), against the exact ``mu0 p`` at the
    quadrature points, within :data:`BANDS`."""
    odd = seq.odd

    def J_exact(x):
        X = seq.map(x)
        R, Z = jnp.hypot(X[0], X[1]), X[2]
        cos, sin = X[0] / R, X[1] / R
        psi_R = 2.0 * eq.a * R * Z ** 2 + 4.0 * eq.b * R * (R ** 2 - 1.0)
        psi_Z = 2.0 * eq.a * R ** 2 * Z + 2.0 * eq.d * Z
        psi = eq.a * R ** 2 * Z ** 2 + eq.b * (R ** 2 - 1.0) ** 2 + eq.d * Z ** 2
        dF = -2.0 * eq.d / jnp.sqrt(eq.F0 ** 2 - 4.0 * eq.d * psi)
        J_R, J_phi, J_Z = -dF * psi_Z / R, -(eq.c * R + 2.0 * eq.d / R), dF * psi_R / R
        return jnp.array([J_R * cos - J_phi * sin, J_R * sin + J_phi * cos, J_Z])
    J_proj = odd.M[1].solve(odd.load(J_exact, 1))
    J_h = current(b0, seq)
    e_B = field_error(eq, seq, b0)
    e_J = float(odd.l2_norm(J_h - J_proj, 1) / odd.l2_norm(J_proj, 1))
    X, _ = _points(seq)
    s_q, _, _ = label(seq, b0, ANISOTROPY)
    e_p, _ = pressure_error(seq, compute_force(b0, seq)[1], s_q, jnp.asarray(_mu0_p(eq, X)))
    print(f"\n  B {e_B:.3e}, J {e_J:.3e}, p {e_p:.3e}")
    assert e_B < BANDS["B"] and e_J < BANDS["J"] and e_p < BANDS["p"]


def test_observation_error_of_the_transform(eq, seq, b0):
    """The weak residual of ``b0`` against the exact transform on its label (:func:`mrx.relaxation.twist
    .iota_residual` on the profile space, :func:`~mrx.relaxation.shells.profile_cells`): every local mean of the miss
    is within :data:`BANDS` of the largest transform, the error with which the iota loop sees the exact transform on
    this mesh, and the projection of the flux ratios (:func:`mrx.relaxation.twist.iota_fit`) is the exact
    transform on ``s`` in 0.05 .. 0.95 within ``BANDS["iota_fit"]``."""
    s_q, _, _ = label(seq, b0, ANISOTROPY)
    r = np.asarray(iota_residual(seq, b0, s_q, eq.iota, profile_cells(seq) + 2)(b0)[0])
    miss = float(np.abs(r).max() / eq.iota(0.0))
    S = np.linspace(0.05, 0.95, 19)
    fit = float(np.abs(np.abs(iota_fit(seq, b0, s_q)(S)) - eq.iota(S)).max() / eq.iota(0.0))
    print(f"\n  weak residual {' '.join(f'{v:+.1e}' for v in r)}, largest {miss:.3e} of iota, the projection of the flux ratios "
          f"{fit:.3e}")
    assert miss < BANDS["iota"] and fit < BANDS["iota_fit"]


def _descends(res, floor):
    """Every step taken above the squared residual ``floor`` moves along its descent direction (a step with
    ``dt* <= 0`` is clipped to no step), and ``W`` (the energy less the targets' work) never rises by more than its
    round-off. Returns the residuals."""
    resid = np.asarray(res.trace["resid"], dtype=float)
    dt_star = np.asarray(res.trace["dt_star"], dtype=float)
    dW = np.asarray(res.trace["dW" if "dW" in res.trace else "dE"], dtype=float)
    print(f"\n  resid {' '.join(f'{r:.1e}' for r in resid)}\n  dt* {' '.join(f'{d:.2f}' for d in dt_star)}"
          f"\n  max dW / E0 {dW.max() / res.E0:+.1e}")
    assert np.all(dW < eps() * res.E0)
    assert np.all(dt_star[resid > floor] > 0.0)
    return resid


def test_newton_returns_to_the_discrete_equilibrium(eq, seq, b0):
    """Newton steps from ``b0`` plus a smooth curl of :data:`PERTURBATION` of its norm descend, take the squared
    force residual below :data:`BAR` and end as close to the exact field as the projection: within 1.1 times the
    error of ``b0``. Measured (tokamak (12,16,6), float64, 2026-11-22): the residual 1.1e-5 -> 6.9e-10 after 5 steps, the error 2.3e-3 -> 1.9e-3."""
    _float64_only()
    odd = seq.odd

    def A(x):
        t = 2 * jnp.pi * x[1]
        return jnp.array([0.0, 0.0, x[0] * (1.0 - x[0] ** 2) * jnp.cos(t - 2 * jnp.pi * x[2])])
    curl = odd.G[1] @ odd.interpolate(jax.jit(A), 1)
    B = b0 + PERTURBATION * curl * odd.l2_norm(b0, 2) / odd.l2_norm(curl, 2)
    ts = TimeStepper(seq=seq)
    res = relax(initial_state(B, ts), ts, steps=STEPS, chunk=STEPS, verbose=False)
    resid = _descends(res, 1e3 * eps() ** 2)
    start, perturbed, end = field_error(eq, seq, b0), field_error(eq, seq, B), field_error(eq, seq, res.state.B_n)
    print(f"  error against the exact field: projection {start:.3e}, perturbed {perturbed:.3e}, end {end:.3e}")
    assert resid[-1] < BAR
    assert end < 1.1 * start


def test_the_exact_targets_are_a_fixed_point(eq, seq, b0):
    """Newton steps from ``b0`` in chunks with the exact pressure as the shells' target and the exact transform, projected
    onto the profile space as production does (:func:`mrx.relaxation.twist.project_iota_target`), as the target of the
    iota loop (:func:`mrx.relaxation.twist.iota_newton` before each chunk, from the current ``b0`` carries), both on the
    field's label rebuilt before each chunk, until the stop merit, the larger of the merit of the field with the rebuilt
    targets (:func:`mrx.relaxation.loop.state_merit`) and the size of the loop's step in the merit's norm
    (:func:`mrx.relaxation.twist.outer_step_merit`), falls below production's :data:`~mrx.relaxation.merit.MERIT_TOL`
    before the cap of :data:`CHUNKS` chunks: they descend, stop on the merit, end below :data:`BAR`, at the pressure and
    the projected transform within :data:`TARGET_BANDS` and as close to the exact field as the projection, within 1.1
    times the error of ``b0``. Every step's merit is in the trace with its blocks."""
    _float64_only()
    ts = TimeStepper(seq=seq)
    p_star = _p_star(eq)
    _, T0, _ = label(seq, b0, ANISOTROPY)
    target = [np.asarray(current_on_label(seq, b0, T0, profile_cells(seq)), dtype=np.float64)]
    iota_star = project_iota_target(eq.iota, profile_cells(seq) + 2)
    loop = []               # the loop's weak residual and the size of its step at every rebuild
    columns = [None]        # the loop's columns, solved at its first step and held, as production does

    def rebuild(state, it):
        s_q, T, _ = label(seq, state.B_n, ANISOTROPY)
        shells, _ = build_shells(seq, state.B_n, s_q, p_star(s_q), ts.newton_penalty, ts.newton_mass_solve_tol,
                                 profile_cells(seq))
        ts_k = ts.with_shells(shells)
        slips, target[0], rec, columns[0] = iota_newton(seq, state.B_n, T, s_q, iota_star, ts_k, target[0],
                                                        C=columns[0])
        loop.append((rec["r_max"], rec["m_out"]))
        return state, ts_k.with_slips(slips)

    def outer(it):
        return loop[-1][1]
    res = relax(initial_state(b0, ts), ts, steps=CHUNKS * STEPS, chunk=STEPS, tol=MERIT_TOL, rebuild=rebuild,
                outer=outer, verbose=False)
    print("\n  merit per step " + " ".join(f"{m:.1e}" for m in res.trace["merit"])
          + "\n  boundaries (step, merit, F S Y parts of m^2, iota r_max, m_out): "
          + ", ".join(f"({c['step']}, {c['merit']:.1e}, {c['F'] / c['merit'] ** 2:.2f} {c['S'] / c['merit'] ** 2:.2f} "
                      f"{c['Y'] / c['merit'] ** 2:.2f}, {r:.1e}, {mo:.1e})" for c, (r, mo) in zip(res.checks, loop[1:]))
          + f", stop {res.stop} at {res.steps}")
    assert res.stop == "converged" and res.steps < CHUNKS * STEPS
    resid = _descends(res, 1e3 * eps() ** 2)
    B = res.state.B_n
    s_q, _, _ = label(seq, B, ANISOTROPY)
    X, _ = _points(seq)
    e_p, _ = pressure_error(seq, compute_force(B, seq)[1], s_q, jnp.asarray(_mu0_p(eq, X)))
    r = np.asarray(iota_residual(seq, B, s_q, iota_star, profile_cells(seq) + 2)(B)[0])
    miss = float(np.abs(r).max() / eq.iota(0.0))
    start, end = field_error(eq, seq, b0), field_error(eq, seq, B)
    print(f"  pressure {e_p:.3e}, transform's weak residual {miss:.3e}, field {start:.3e} -> {end:.3e}")
    assert resid[-1] < BAR
    assert e_p < TARGET_BANDS["p"] and miss < TARGET_BANDS["iota"]
    assert end < 1.1 * start


def test_the_pressure_column_is_the_response(eq, seq, b0):
    """The relaxation from ``b0`` with the exact pressure as the shells' target, rebuilt before each chunk, ends at an
    equilibrium ``B``. The sensitivity column of a middle spline ``phi_k`` of the profile space at ``B``
    (:func:`mrx.relaxation.newton.sensitivities` with the shell rows of :func:`mrx.relaxation.shells.pressure_rows`, at
    the production tolerance) is the field change of the equilibrium along the target ``p* + eps phi_k``: against the
    change of the field relaxed from ``B`` with that target, divided by ``eps``, within :data:`COLUMN_BAND`."""
    _float64_only()
    ts = TimeStepper(seq=seq)
    p_star = _p_star(eq)
    cells = profile_cells(seq)
    K, k = cells + PROFILE_DEGREE, (cells + PROFILE_DEGREE) // 2

    def phi_k(s):
        values, indices = shell_table(K, s)
        return jnp.sum(values * (indices == k), axis=1)

    def relaxed(B, change):
        def rebuild(state, it):
            s_q, _, _ = label(seq, state.B_n, ANISOTROPY)
            shells, _ = build_shells(seq, state.B_n, s_q, p_star(s_q) + change * phi_k(s_q), ts.newton_penalty,
                                     ts.newton_mass_solve_tol, cells)
            return state, ts.with_shells(shells)
        return relax(initial_state(B, ts), ts, steps=3 * STEPS, chunk=STEPS, rebuild=rebuild, verbose=False).state.B_n

    B = relaxed(b0, 0.0)
    s_q, _, _ = label(seq, B, ANISOTROPY)
    shells, _ = build_shells(seq, B, s_q, p_star(s_q), ts.newton_penalty, ts.newton_mass_solve_tol, cells)
    n_a = seq.even.n(1)
    r = jnp.zeros((1, n_a + shells.g_p.size)).at[0, n_a:].set(pressure_rows(seq, shells, s_q)[k])
    _, dB, _, info = sensitivities(seq, B, r, None, shells, None, ts.newton_penalty, maxiter=ts.newton_maxiter,
                                   mass_tol=ts.newton_mass_solve_tol)
    step = PRESSURE_STEP * float(jnp.max(jnp.abs(p_star(s_q))))
    fd = (relaxed(B, step) - B) / step
    err = float(seq.odd.l2_norm(fd - dB[0], 2) / seq.odd.l2_norm(fd, 2))
    print(f"\n  column of spline {k} of {K}: MINRES {int(info[0])}, |dB| / |B| "
          f"{float(seq.odd.l2_norm(dB[0], 2) / seq.odd.l2_norm(B, 2)):.3e}, against the relaxed change {err:.3e}")
    assert info[0] > 0
    assert err < COLUMN_BAND
