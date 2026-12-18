"""The relaxation loop, which lowers the magnetic energy of ``B`` towards an MHD equilibrium.

Each step carries the field along a velocity ``u`` for a time ``dt``, ``dB / ds = curl E``, ``E = Pi_1(u x H)`` with
``H = Pi_1 B`` (:func:`mrx.relaxation.physics.induction_field`), in forward Euler substeps of at most :data:`CFL`
logical cells. This keeps ``div B = 0`` and the helicity fixed, so only the energy
changes. The velocity ``u`` is either a Newton direction or a smoothed Lorentz force.

A typical run builds a :class:`TimeStepper` for a sequence, makes the start state with :func:`initial_state`
and calls :func:`relax`, which runs the steps in compiled chunks and prints diagnostics after every chunk.
:func:`write_checkpoint` and :func:`read_checkpoint` save and restore the state for a restart.

The sequence and the stepper's switches (Newton or not, resistive or not) are compiled in. Changing them
recompiles. A new geometry or a new field on the same sequence does not.

An outer loop acts between the chunks: :func:`relax` calls its ``rebuild`` before every chunk with the state and the
step, and runs the chunk with the state and the stepper it returns. There the loop reads the field on its flux label
and sets the prescribed pressure and current of the next chunk (:meth:`TimeStepper.with_shells`,
:meth:`TimeStepper.with_slips`). ``scripts/relax.py`` runs its own loops this way, the transform's among them, and
``scripts/pressure_fit.py`` adds one written outside the library.
"""
import json
import os
import time
from typing import Callable, NamedTuple, Optional

import equinox as eqx
import h5py
import jax
import jax.numpy as jnp
import numpy as np

from mrx.derham_sequence import DeRhamSequence
from mrx.precision import DTYPE, inner, lift
from mrx.relaxation.merit import STALL_FACTOR, merit, stalled
from mrx.relaxation.newton import (NEWTON_MASS_SOLVE_TOL, NEWTON_MAXITER, NEWTON_PENALTY, NEWTON_TOL,
                                   target_direction, target_rows)
from mrx.relaxation.physics import (compute_divergence_norm, compute_helicity, current, electric_field,
                                   induction_field, resistive_step)
from mrx.relaxation.shells import Shells
from mrx.relaxation.twist import Slips
from mrx.spline_bases import breakpoints
from mrx.timings import compile_seconds


def knot_spacing(seq: DeRhamSequence) -> np.ndarray:
    """The smallest knot spacing of each logical direction, shape ``(3,)``."""
    h = []
    for b in seq.basis_0.bases[0].bases:
        h.append(np.diff(np.asarray(b.T)[b.p:-b.p]).min())
    return np.array(h)


def radial_cell_sq(seq: DeRhamSequence) -> jnp.ndarray:
    """Return the squared physical size of a radial cell, ``h_r^2 = <g_rr>_V dr^2``.

    ``dr`` is the smallest radial knot spacing and ``<g_rr>_V`` the volume average of the radial metric
    coefficient. It is the length unit of the velocity smoothing and of the resistive doses.
    """
    wJ = seq.quad.w * seq.jacobian_j
    return knot_spacing(seq)[0] ** 2 * jnp.sum(wJ * seq.metric_jkl[:, 0, 0]) / jnp.sum(wJ)


def logical_cfl_weights(seq: DeRhamSequence) -> jnp.ndarray:
    """Return the weights ``1 / (J h_i)``, shape ``(n_q, 3)``, with ``J`` the Jacobian determinant and ``h_i``
    the knot spacing of direction ``i``.

    Multiplied with the components of a 2-form velocity at the quadrature points they give the number of
    logical cells crossed per unit time, the CFL number of each direction. On a graded space the theta spacing
    at a point is that of the finest ring whose radial basis functions are nonzero there, not the wall's.
    """
    h = knot_spacing(seq)
    weights = 1.0 / (seq.jacobian_j[:, None] * jnp.asarray(h)[None, :])
    # the theta cell degenerates in the first radial span
    weights = weights.at[:, 1].multiply(seq.quad.x[:, 0] >= h[0])
    if seq.theta_counts is None:
        return weights
    b = seq.basis_0.bases[0].bases[0]
    T_r, counts = np.asarray(b.T), np.asarray(seq.theta_counts)
    # the radial span of each point carries the basis functions span - p .. span
    span = np.clip(np.searchsorted(T_r, np.asarray(seq.quad.x[:, 0]), side="right") - 1, b.p, T_r.size - b.p - 2)
    finest = np.max([counts[span - j] for j in range(b.p + 1)], axis=0)
    return weights.at[:, 1].multiply(jnp.asarray(finest * h[1]))


class WarmStarts(eqx.Module):
    """The solutions of the last step's linear solves, kept as starting guesses for the next step.

    ``J`` is the current, ``E = Pi_1(u x H)`` the electric field, ``a`` the vector potential of the step's direction,
    ``a_F`` the vector potential of the force (the same as ``a`` for gradient descent), ``A`` the vector potential
    of the helicity (updated only when diagnostics are sampled) and ``resistive_a`` the 1-form whose curl was the
    last resistive increment.
    """
    J: jnp.ndarray
    E: jnp.ndarray
    a: jnp.ndarray
    a_F: jnp.ndarray
    A: jnp.ndarray
    resistive_a: jnp.ndarray


class BestState(eqx.Module):
    """The field with the lowest force residual seen so far, that residual and the step it was reached at."""
    B: jnp.ndarray
    resid: jnp.ndarray
    step: jnp.ndarray


class State(eqx.Module):
    """Everything the relaxation carries from one step to the next: the current field ``B_n``, the warm starts of
    its solves and the best field so far. Make one with :func:`initial_state`. All leaves are arrays, so the
    state can be passed through compiled code. What a step measures goes into the trace of :func:`relax`.
    """
    B_n: jnp.ndarray
    warm: WarmStarts
    best: BestState


class Direction(NamedTuple):
    """The velocity ``u`` of a step at one field, its values ``u_jk`` at the quadrature points, and the intermediate
    results. ``slope`` is ``<F, u>``, the energy decrease per unit ``dt`` at ``dt = 0``. With shells or slips ``work``
    is the work of the targets per unit ``dt``, ``int p* div u dV`` and the slips' ``d . g``, which ``slope`` then
    includes, ``dB_slip`` the slips' field change per unit ``dt`` (zero without slips) and ``slip`` the slips' ``d``
    (None without slips). Where the flows hold the harmonic field ``h``, ``F_h`` is the norm of the force's harmonic
    part and ``c_h`` that of the harmonic part ``c h`` of ``u``. ``rows`` are the blocks of the Newton system's
    right-hand side's squared norm in its preconditioner (:func:`mrx.relaxation.newton.target_rows`), ``None`` for
    gradient descent."""
    u: jnp.ndarray
    u_jk: jnp.ndarray
    Mu: jnp.ndarray
    F: jnp.ndarray
    MF: jnp.ndarray
    J: jnp.ndarray
    cfl_max: jnp.ndarray
    a: jnp.ndarray
    a_F: jnp.ndarray
    newton_it: jnp.ndarray
    slope: jnp.ndarray
    dB_slip: jnp.ndarray
    work: jnp.ndarray = 0.0
    slip: jnp.ndarray = None
    F_h: jnp.ndarray = 0.0
    c_h: jnp.ndarray = 0.0
    rows: dict = None


#: The largest number of logical cells a substep of a step crosses.
CFL = 0.5
#: The velocity smoothing scale in squared radial cells, ``mu = SMOOTHING_C h_r^2`` (:func:`radial_cell_sq`).
#: It damps the shortest radial mode (two cells) by ``1 / (1 + SMOOTHING_C pi^2)`` on any mesh.
SMOOTHING_C = 0.075


class TimeStepper(eqx.Module):
    """One step of the energy descent: ``B`` carried along the velocity ``u`` for the time ``dt``.

    The force is ``F = curl a + c h``, the divergence-free part of ``J x H`` (``H = Pi_1 B``,
    :func:`mrx.relaxation.physics.induction_field`) computed from a vector potential
    ``a`` (one 1-form stiffness solve, ``S_1 a = curl^T (J x H)``) and the harmonic 2-forms ``h``, with no pressure
    solve.
    With ``newton=True`` the velocity ``u`` is the Gauss-Newton direction ``curl a + c h``
    (:func:`mrx.relaxation.newton.target_direction`), with ``c`` the amplitude of the harmonic flow, controlled by
    ``newton_penalty``, ``newton_tol``, ``newton_maxiter`` and ``newton_mass_solve_tol``, the tolerance of the mass
    solves inside its operator. With stellarator symmetry the flows hold no ``h`` and the direction is ``curl a``
    alone.
    Otherwise ``u`` is the smoothed force ``(M_2 + mu L_2)^-1 M_2 F`` with ``mu = SMOOTHING_C h_r^2``, where ``M_2`` is the
    2-form mass matrix and ``L_2`` the 2-form Laplacian. The step length ``dt`` minimises the energy along the increment
    ``curl Pi_1(u x H_n)``, for Newton at most 1, the full Newton step. The field is carried for that time by
    ``dB / ds = curl Pi_1(u x H)`` with ``u`` held, in the fewest forward Euler substeps of equal length that cross at most
    :data:`CFL` logical cells each, one mass solve per substep. The step is a descent that the next Newton step
    corrects, so the first-order substeps suffice, while the cap of a single step on the CFL limit held back many
    early steps (25 of 33 on W7-X, 47 of 68 on li383, 2026-11-19).
    The step ``dt u`` does not depend on the scale of ``B``. The Newton direction is a displacement and its ``dt``
    a number. The smoothed force scales as ``|B|^2``, so the ``dt`` of gradient descent scales as ``|B|^-2``
    (m^2 / T^2 for a field in tesla).

    A nonzero ``resistivity`` (the dose ``eta dt`` per step, a length squared) adds a
    :func:`~mrx.relaxation.physics.resistive_step` towards ``resistive_reference`` after every ideal step.

    With ``shells`` (a :class:`~mrx.relaxation.shells.Shells`, :meth:`with_shells`) the Newton step also changes the
    volumes of the flux shells towards a prescribed pressure, with ``slips`` (a :class:`~mrx.relaxation.twist.Slips`,
    :meth:`with_slips`) it slips poloidal flux between the flux surfaces towards a prescribed current
    (:func:`~mrx.relaxation.newton.target_direction`), and ``dt`` minimises the energy less the targets' work. Both
    hold the flux label of one field, so the caller rebuilds them every chunk
    (:func:`mrx.relaxation.shells.build_shells`, :func:`mrx.relaxation.twist.build_slips`).
    The remaining fields are computed from the sequence at construction and should not be passed.
    """
    seq: DeRhamSequence
    newton: bool = False
    newton_penalty: float = NEWTON_PENALTY
    newton_tol: float = NEWTON_TOL
    newton_maxiter: int = NEWTON_MAXITER
    newton_mass_solve_tol: float = eqx.field(static=True, default=NEWTON_MASS_SOLVE_TOL)
    resistivity: float = 0.0
    resistive_reference: Optional[jnp.ndarray] = None
    velocity_smoothing_scale: jnp.ndarray = None
    cfl_weights: jnp.ndarray = None
    harmonic: jnp.ndarray = None
    harmonic_norm_sq: jnp.ndarray = None
    resistive: bool = eqx.field(static=True, default=False)
    shells: Optional[Shells] = None
    slips: Optional[Slips] = None

    def __post_init__(self):
        if (self.shells is not None or self.slips is not None) and not self.newton:
            raise ValueError("the shell volumes and the slips are unknowns of the Newton step (newton=True)")
        # with stellarator symmetry the harmonic form is odd and the force even, so this is empty
        even = self.seq.even
        hs = even.nullspace(2)
        self.harmonic = hs
        self.harmonic_norm_sq = jnp.asarray([h @ (even.M[2] @ h) for h in hs], dtype=float)
        if bool((self.harmonic_norm_sq <= 0).any()):
            raise ValueError("the harmonic 2-forms of the sequence are zero: run mrx.nullspace.compute_nullspaces "
                             "before building the TimeStepper")
        # device scalars, not Python floats: a new geometry's h_r must not recompile the chunk
        self.velocity_smoothing_scale = SMOOTHING_C * radial_cell_sq(self.seq)
        self.resistive = bool(self.resistivity != 0)
        self.resistivity = jnp.asarray(self.resistivity, dtype=float)
        self.cfl_weights = logical_cfl_weights(self.seq)

    @property
    def harmonic_flows(self):
        """The harmonic 2-forms as unknowns of the Newton step, ``None`` where the flows hold none (the even view of a
        stellarator-symmetric sequence). The shape decides it, which is static, so no tolerance does."""
        return self.harmonic if self.harmonic.shape[0] else None

    def with_shells(self, shells) -> "TimeStepper":
        """This stepper with the shell volumes of ``shells`` (:class:`~mrx.relaxation.shells.Shells`) as unknowns of
        its Newton step. The same shapes do not recompile the chunk."""
        return eqx.tree_at(lambda t: t.shells, self, shells, is_leaf=lambda x: x is None)

    def with_slips(self, slips) -> "TimeStepper":
        """This stepper with the poloidal flux slips of ``slips`` (:class:`~mrx.relaxation.twist.Slips`) as unknowns
        of its Newton step. The same shapes do not recompile the chunk."""
        return eqx.tree_at(lambda t: t.slips, self, slips, is_leaf=lambda x: x is None)

    def with_reference(self, B_ref: jnp.ndarray) -> "TimeStepper":
        """This stepper with ``B_ref`` as the reference field of the resistive drive."""
        return eqx.tree_at(lambda t: t.resistive_reference, self, B_ref, is_leaf=lambda x: x is None)

    def _lorentz(self, B: jnp.ndarray, J_guess: jnp.ndarray):
        """Return ``(J, (J x H)_dual)``: the current and the Lorentz force as a dual 2-form (tested against the
        2-form basis), not projected."""
        odd, even = self.seq.odd, self.seq.even
        J = current(B, self.seq, J_guess)
        return J, even.cross_product_load_values(odd.evaluate_at_quadrature(J, 1), induction_field(B, self.seq),
                                                 2, 1, 1)

    def _force(self, JxB_dual: jnp.ndarray, a_guess: jnp.ndarray):
        """Return ``(F, M F, a)``: the divergence-free force ``F = curl a + c h`` of the Lorentz force
        ``JxB_dual``, with ``a`` a vector potential of the force and ``c h`` its harmonic part. ``F`` holds the
        harmonic part, so the force residual counts it."""
        seq = self.seq.even
        # only curl a enters, so a keeps a gradient that nothing controls
        a = seq.S[1].solve(seq.G[1].T @ lift(JxB_dual), guess=a_guess)
        ch = self.harmonic.T @ ((self.harmonic @ JxB_dual) / self.harmonic_norm_sq)   # zero on the even view
        F = seq.G[1] @ a + ch
        return F, seq.M[2] @ F, a

    def _smooth(self, F: jnp.ndarray, a: jnp.ndarray) -> jnp.ndarray:
        """The smoothed force ``(M_2 + mu L_2)^-1 M_2 F`` of the force ``F = curl a + c h`` of :meth:`_force`.

        Smoothing ``a`` with ``(M_1 + mu L_1)^-1 M_1`` and taking the curl equals smoothing ``curl a``, the
        harmonic part is unchanged, and ``(M + mu L)^-1`` and ``(M + mu S)^-1`` differ by an exact form, which the
        curl removes: one solve.
        """
        seq = self.seq.even
        a_s = seq.shifted_stiffness(1, self.velocity_smoothing_scale).solve(seq.M[1] @ a, guess=a)
        return F + seq.G[1] @ (a_s - a)

    def _direction(self, B: jnp.ndarray, w: WarmStarts) -> Direction:
        """The direction of the step at ``B``, every Krylov solve warm-started from ``w``."""
        seq = self.seq
        odd, even = seq.odd, seq.even
        work, dB_slip, d, c_h, rows = 0.0, None, None, None, None
        harmonic = self.harmonic_flows
        J, JxB_dual = self._lorentz(B, w.J)
        F, MF, a_F = self._force(JxB_dual, w.a_F)
        if self.newton:
            # the Newton system sees the force through curl^T, which annihilates its gradient part exactly, and
            # through the harmonic rows, so it takes the unprojected load
            u, a, newton_it, c_h, c, d, dB_slip, rows = target_direction(
                seq, B, JxB_dual, w.a, harmonic, self.shells, self.slips, self.newton_penalty, self.newton_tol,
                self.newton_maxiter, self.newton_mass_solve_tol)
        else:
            u, a, newton_it = self._smooth(F, a_F), a_F, jnp.int32(0)    # u the smoothed force
        Mu = even.M[2] @ u
        if self.shells is None and self.slips is None:
            slope = F @ Mu
        else:
            # along the shells the gradient part of the load counts: the slope is <J x H, u> plus the targets' work
            # c . g_p and d . g, less the energy's own rate (B, T d) along the slips, not <F, u>
            if self.shells is not None:
                work = c @ self.shells.g_p
            if self.slips is not None:
                work = work + d @ self.slips.g
            slope = u @ JxB_dual + work
            if self.slips is not None:
                slope = slope - dB_slip @ (odd.M[2] @ B)
        u_jk = even.evaluate_at_quadrature(u, 2)
        cfl_max = jnp.max(jnp.abs(u_jk) * self.cfl_weights)
        F_h = c_h_norm = 0.0
        if self.newton and harmonic is not None:
            # the M-norms of the harmonic parts, the forms being M-orthogonal
            F_h = jnp.linalg.norm((harmonic @ JxB_dual) / jnp.sqrt(self.harmonic_norm_sq))
            c_h_norm = jnp.linalg.norm(c_h * jnp.sqrt(self.harmonic_norm_sq))
        return Direction(u, u_jk, Mu, F, MF, J, cfl_max, a, a_F, newton_it, slope,
                         jnp.zeros_like(B) if dB_slip is None else dB_slip, work, d, F_h, c_h_norm, rows)

    def relaxation_step(self, state: State) -> tuple[jnp.ndarray, WarmStarts, dict]:
        """One step from ``state.B_n``. Returns ``(B_{n+1}, warm starts, scalars)``, where ``scalars`` holds what
        the step measured at ``B_n``: ``F`` and ``v`` (the norms of force and velocity), ``Fu`` (``<F, u>``),
        ``dt``, ``dt_star``, ``cfl`` (the largest CFL number of the velocity, so ``dt cfl`` cells are crossed),
        ``substeps``, ``newton_it``, ``res_it`` and ``res_moved`` (see :func:`relax`), and with shells or slips
        ``work`` (the targets' work over the step, ``dt int p* div u dV`` and ``dt d . g``), and with slips ``slip``,
        the slips ``dt d`` the step took. Where the Newton step has the harmonic flow as an unknown, ``F_h`` is the
        norm of the harmonic part of the force, a part of ``F``, and ``c_h`` the norm of the harmonic displacement
        ``dt c h`` the step took. A Newton step also gives ``merit``, the merit of ``B_n``
        (:mod:`mrx.relaxation.merit`), and ``merit_<block>`` for each block of the Newton system (``F`` the force,
        ``H`` the harmonic amplitudes, ``S`` the shells, ``Y`` the slips), its part of ``merit^2``.

        The substeps run in one loop whose first pass also sets the step: its increment ``curl Pi_1(u x H_n)`` gives
        ``dt`` and the number of substeps. So the mass solves of ``H`` and ``u x H`` are compiled once."""
        w = state.warm
        d = self._direction(state.B_n, w)
        odd = self.seq.odd

        def substep(c):
            k, B, E, E0, dt, dt_star, n = c
            E = electric_field(d.u_jk, B, self.seq, guess=E)
            # the topological curl: div B is conserved exactly, no mass solve
            dB = odd.G[1] @ E
            first = k == 0
            star = d.slope / odd.l2_norm_sq(dB + d.dB_slip, 2)
            # a non-positive dt* is no step: a negative one would climb the energy
            length = jnp.maximum(star, 0.0)
            if self.newton:
                length = jnp.minimum(length, 1.0)          # the full Newton step
            dt = jnp.where(first, length, dt)
            n = jnp.where(first, jnp.maximum(jnp.ceil(length * d.cfl_max / CFL), 1.0), n)
            return (k + 1, B + (dt / n) * dB, E, jnp.where(first, E, E0), dt, jnp.where(first, star, dt_star), n)
        zero = jnp.zeros((), dtype=d.slope.dtype)
        _, B_new, _, E0, dt, dt_star, n = jax.lax.while_loop(
            lambda c: c[0] < c[6], substep, (jnp.int32(0), state.B_n, w.E, w.E, zero, zero, zero + 1.0))
        B_new = B_new + dt * d.dB_slip
        res_a, res_it, res_moved = w.resistive_a, jnp.int32(0), jnp.zeros(())
        if self.resistive:
            B_new, res_it, res_moved, res_a = resistive_step(B_new, self.seq, self.resistivity,
                                                             self.resistive_reference, guess=res_a)
        warm = WarmStarts(J=d.J, E=E0, a=d.a, a_F=d.a_F, A=w.A, resistive_a=res_a)
        scalars = dict(F=jnp.sqrt(d.F @ d.MF), v=jnp.sqrt(d.u @ d.Mu), Fu=d.slope, dt=dt, dt_star=dt_star,
                       cfl=d.cfl_max, substeps=n.astype(jnp.int32), newton_it=d.newton_it, res_it=res_it,
                       res_moved=res_moved)
        if self.shells is not None or self.slips is not None:
            scalars["work"] = dt * d.work
        if self.slips is not None:
            scalars["slip"] = dt * d.slip
        if self.newton and self.harmonic_flows is not None:
            scalars.update(F_h=d.F_h, c_h=dt * d.c_h)
        if d.rows is not None:
            m, shares = merit(d.rows, 0.5 * odd.l2_norm_sq(state.B_n, 2))
            scalars.update(merit=m, **{f"merit_{k}": v for k, v in shares.items()})
        return B_new, warm, scalars


def initial_state(B_dof: jnp.ndarray, ts: TimeStepper, step: int = 0) -> State:
    """Return the start state for the field ``B_dof``. ``step`` is the step number the field is at (nonzero for
    a restart). This evaluates the force once."""
    seq = ts.seq
    odd, even = seq.odd, seq.even
    J0, JxB_dual = ts._lorentz(B_dof, None)
    F0, MF0, a_F0 = ts._force(JxB_dual, jnp.zeros(even.n(1)))
    resid0 = (jnp.sqrt(F0 @ MF0) / force_scale_jit(seq, B_dof)) ** 2
    zeros1_odd = jnp.zeros(odd.n(1))
    return State(
        B_n=B_dof,
        warm=WarmStarts(J=J0, E=zeros1_odd, a=jnp.zeros(even.n(1)), a_F=a_F0, A=zeros1_odd,
                        resistive_a=zeros1_odd),
        best=BestState(B=B_dof, resid=jnp.asarray(resid0, dtype=float), step=jnp.int32(step)),
    )


def _chunk_body(ts, state, it):
    seq = ts.seq
    B_n = state.B_n
    B_new, warm, scalars = ts.relaxation_step(state)
    dE = 0.5 * ((B_new - B_n) @ (seq.odd.M[2] @ (B_new + B_n)))
    # the force of this step is that of B_n, so the scale is too: best.resid is the residual of best.B
    resid = (scalars["F"] / force_scale(seq, B_n)) ** 2
    better = resid < state.best.resid
    best = BestState(B=jnp.where(better, B_n, state.best.B),
                     resid=jnp.where(better, resid, state.best.resid).astype(state.best.resid.dtype),
                     step=jnp.where(better, it - 1, state.best.step).astype(state.best.step.dtype))
    trace = dict(scalars, dE=dE, div=compute_divergence_norm(B_new, seq), resid=resid)
    if ts.shells is not None or ts.slips is not None:
        # the step lowers the energy less the targets' work, to first order in the shells' move
        trace["dW"] = dE - trace.pop("work")
    return State(B_n=B_new, warm=warm, best=best), trace


# At module level with ts as an argument, so all chunks on the same sequence share one compiled program. The
# step index is passed as an array because a Python int would be static and recompile every chunk.
@eqx.filter_jit
def _run_chunk(ts, state, it0, n_chunk):
    """Take ``n_chunk`` steps from ``state`` in one compiled loop and return ``(state, trace)``.

    ``it0`` is the step number before the chunk. ``trace[name]`` is an array with one value per step: the
    scalars of :meth:`TimeStepper.relaxation_step` and ``dE`` (the energy change), ``div`` (``||div B||``) and
    ``resid``, the squared normalised force residual ``||F||^2 / ||grad(B^2/2)||^2``. With shells or slips ``dW``
    replaces ``work``: the change of ``W``, the energy less the targets' work, with the pressure's work to first order
    in the step (``dE - dt int p* div u dV - dt d . g``). A field with a lower ``resid`` than
    ``state.best`` replaces it. Only a new ``n_chunk`` compiles again.
    """
    return jax.lax.scan(lambda st, it: _chunk_body(ts, st, it), state, it0 + jnp.arange(1, n_chunk + 1))


def force_scale(seq: DeRhamSequence, B: jnp.ndarray) -> jnp.ndarray:
    """Return ``||grad(B^2/2)||``, the scale the force residual is divided by. It keeps the residual of order
    one at any beta."""
    B_jk = seq.odd.evaluate_at_quadrature(B, 2)
    even = seq.even.free                                   # |B|^2 is even and free on the wall
    q = 0.5 * even.dot_product_load_values(B_jk, B_jk, 0, 2, 2)
    return even.l2_norm(even.G[0] @ even.M[0].solve(q), 1)


#: :func:`force_scale`, jit-compiled once per sequence.
force_scale_jit = eqx.filter_jit(force_scale)


def sample(ts: TimeStepper, state: State) -> tuple[State, dict]:
    """Return ``(state, scalars)``, the diagnostics of the current field ``state.B_n``.

    ``scalars`` is a dict of Python floats: the energy ``E``, the force norm ``F`` and residual ``resid`` (as in
    the trace of :func:`relax`), the ``helicity``, ``JoverB`` (``||J|| / ||B||``) and ``JB`` (``int J . B``). The
    returned state has refreshed warm starts. There is no beta: the pressure of a fixed boundary is defined up to a
    constant, which only a target fixes (:func:`mrx.relaxation.shells.target_beta`).

    The field is in the units of the equilibrium file and the norms integrate over one field period. For a field in
    tesla on a map in metres ``E`` is in T^2 m^3 (``mu_0`` times the energy in joules), ``F`` in T^2 m^1/2 and the
    helicity in T^2 m^4. ``resid`` and the ratios printed by :func:`relax` do not depend on the
    field's scale.
    """
    state, scalars, MB = _sample(ts, state)
    # E in the arithmetic of the solves: in float32 its changes over a run are below the float32 round-off
    return state, {"E": 0.5 * inner(lift(state.B_n), MB), **{k: float(v) for k, v in scalars.items()}}


@eqx.filter_jit
def _sample(ts, state):
    seq = ts.seq
    odd = seq.odd
    B, w = state.B_n, state.warm
    J, JxB_dual = ts._lorentz(B, w.J)
    F, MF, a_F = ts._force(JxB_dual, w.a_F)
    h, A = compute_helicity(B, seq, w.A)
    F_norm = jnp.sqrt(F @ MF)
    scalars = dict(F=F_norm, resid=(F_norm / force_scale(seq, B)) ** 2, helicity=h,
                   JoverB=odd.l2_norm(J, 1) / odd.l2_norm(B, 2), JB=J @ (odd.P[2, 1] @ B))
    state = eqx.tree_at(lambda s: (s.warm.J, s.warm.a_F, s.warm.A), state, (J, a_F, A))
    return state, scalars, odd.M[2] @ lift(B)


def write_checkpoint(path: str, state: State, step: int, seq: DeRhamSequence) -> None:
    """Write the state to one HDF5 file, with every array stored under its name (``B_n``, ``warm.J``, ...).

    The step number and the discretisation (resolution, degree, ``nfp``, symmetry, precision, knots, the theta
    count of every ring and the theta cells of the map) are stored as attributes, so :func:`checkpoint_attrs` can
    rebuild the matching sequence.
    """
    leaves = jax.tree_util.tree_flatten_with_path(state)[0]
    with h5py.File(path, "w") as fh:
        fh.attrs["step"] = int(step)
        fh.attrs["resolution"] = np.asarray(seq.ns, dtype=np.int64)
        fh.attrs["degree"] = int(seq.p)
        fh.attrs["nfp"] = int(seq.nfp)
        fh.attrs["symmetry"] = str(seq.symmetry)
        fh.attrs["precision"] = DTYPE.name
        fh.attrs["graded"] = seq.theta_counts is not None
        fh.attrs["theta_counts"] = _theta_counts(seq)
        fh.attrs["map_theta"] = int(seq.map_theta)
        fh.attrs["axis_order"] = int(seq.axis_order)
        for name, b in zip(_AXES, seq.basis_0.bases[0].bases):
            fh.attrs[f"knots_{name}"] = breakpoints(b)
        for keypath, leaf in leaves:
            fh.create_dataset(jax.tree_util.keystr(keypath).lstrip("."), data=np.asarray(leaf))


_AXES = ("r", "theta", "zeta")


def _theta_counts(seq):
    """The theta count of every primal radial basis function of ``seq``, ``n_theta`` on each ring of a uniform space."""
    return np.asarray(seq.theta_counts or (seq.ns[1],) * seq.ns[0], dtype=np.int64)


def _discretisation(a):
    """``(ns, p, nfp, symmetry, graded, map_theta, axis_order)`` of the checkpoint attributes ``a``. A checkpoint
    written before the graded flag was stored is on a uniform space, one written before ``map_theta`` was stored has
    the map on ``n_theta`` cells, one written before ``axis_order`` was stored has axis order 1."""
    return (tuple(int(v) for v in a["resolution"]), int(a["degree"]), int(a["nfp"]), str(a["symmetry"]),
            bool(a.get("graded", False)), int(a.get("map_theta", a["resolution"][1])), int(a.get("axis_order", 1)))


def checkpoint_attrs(path: str) -> dict:
    """Return the discretisation stored in a checkpoint as :func:`mrx.geometry.build_sequence` keywords (``ns``,
    ``p``, ``knots``, ``symmetry``, ``graded``, ``map_theta``, ``axis_order``), together with ``nfp`` and ``step``."""
    with h5py.File(path, "r") as fh:
        a = dict(fh.attrs)

    def knots(name):
        # a uniform axis returns None, because explicit angular knots would switch the half-period reduction off
        bp = np.asarray(a[f"knots_{name}"], dtype=np.float64)
        return None if np.allclose(bp, np.linspace(0.0, 1.0, bp.size)) else [float(v) for v in bp]

    ns, p, nfp, symmetry, graded, map_theta, axis_order = _discretisation(a)
    return dict(ns=ns, p=p, knots=[knots(name) for name in _AXES], symmetry=symmetry, graded=graded,
                map_theta=map_theta, axis_order=axis_order, nfp=nfp, step=int(a["step"]))


def check_checkpoint(path: str, seq: DeRhamSequence) -> None:
    """Raise if the checkpoint ``path`` was written on another discretisation than that of ``seq``: another
    resolution, degree, number of field periods, symmetry, knots, theta count of a ring or theta cells of the map.
    The ring counts of a checkpoint written before they were stored are not checked, only its graded flag. The
    precision it was written in is not checked: a checkpoint of either precision belongs to the sequence of the
    other."""
    with h5py.File(path, "r") as fh:
        a = dict(fh.attrs)
    stored = _discretisation(a)
    # a float32 sequence holds its breakpoints rounded to float32, so the two precisions agree to that spacing
    same_knots = all(np.allclose(a[f"knots_{name}"], bp, rtol=0.0, atol=np.finfo(np.float32).eps)
                     if a[f"knots_{name}"].shape == bp.shape else False
                     for name, bp in zip(_AXES, map(breakpoints, seq.basis_0.bases[0].bases)))
    counts, stored_counts = _theta_counts(seq), a.get("theta_counts")
    same_counts = stored_counts is None or np.array_equal(stored_counts, counts)
    graded = seq.theta_counts is not None
    if stored != (tuple(seq.ns), seq.p, seq.nfp, seq.symmetry, graded, seq.map_theta, seq.axis_order) or not same_knots \
            or not same_counts:
        mismatch = (("" if same_knots else " with other knots")
                    + ("" if same_counts else f" with ring counts {stored_counts.tolist()} against {counts.tolist()}"))
        raise ValueError(f"{path}: written on {stored[0]} p={stored[1]} nfp={stored[2]} {stored[3]} graded={stored[4]}"
                         f" map_theta={stored[5]} axis_order={stored[6]}{mismatch}, the sequence is {tuple(seq.ns)} "
                         f"p={seq.p} nfp={seq.nfp} {seq.symmetry} graded={graded} map_theta={seq.map_theta} "
                         f"axis_order={seq.axis_order}")


def read_field(path: str, seq: DeRhamSequence) -> tuple[jnp.ndarray, int]:
    """``(B, step)``: the field ``B_n`` and the step of the checkpoint ``path``, which must belong to ``seq``
    (:func:`check_checkpoint`)."""
    check_checkpoint(path, seq)
    with h5py.File(path, "r") as fh:
        return jnp.asarray(np.asarray(fh["B_n"]), dtype=float), int(fh.attrs["step"])


def read_checkpoint(path: str, ts: TimeStepper) -> tuple[State, int]:
    """Return the ``(state, step)`` saved by :func:`write_checkpoint`. ``ts`` must be built on a sequence with
    the same discretisation. Arrays missing from the file are taken from :func:`initial_state` of the stored
    field. The arrays are read in the precision of ``ts``: a float64 checkpoint read in float32 is rounded once, a
    float32 one read in float64 is exact."""
    check_checkpoint(path, ts.seq)
    with h5py.File(path, "r") as fh:
        step = int(fh.attrs["step"])
        data = {k: np.asarray(v) for k, v in fh.items()}
    skeleton = initial_state(jnp.asarray(data["B_n"], dtype=float), ts, step=step)
    leaves, treedef = jax.tree_util.tree_flatten_with_path(skeleton)
    new = []
    for keypath, leaf in leaves:
        v = data.get(jax.tree_util.keystr(keypath).lstrip("."))
        new.append(leaf if v is None else
                   jnp.asarray(v, dtype=float if np.issubdtype(v.dtype, np.floating) else v.dtype))
    return jax.tree_util.tree_unflatten(treedef, new), step


class RelaxResult(NamedTuple):
    """What :func:`relax` returns and hands to ``on_chunk``.

    ``steps`` is the number of steps done in this run, so ``it0 + steps`` is the current step number. ``stop``
    is ``"converged"``, ``"stalled"``, ``"steps"`` or ``"running"``. ``wall`` is the time in seconds spent in the steps themselves.
    ``trace`` holds the per-step values of :func:`_run_chunk` except ``v`` and ``Fu``, plus ``dE_ls`` (the
    energy change the line search predicts, ``-dt <F, u> (1 - dt / 2 dt_star)``) and ``cos`` (the cosine between
    force and velocity). With shells or slips the line search predicts ``dW``, not ``dE``: the magnetic energy alone may
    rise on a step that lowers ``W``. ``qoi`` holds the diagnostics of :func:`sample` once per chunk, the first
    entry being the start of the run. ``E0`` is the energy at the start. ``timing`` holds one entry per chunk:
    ``steps``, its first and last step, ``wall``, the seconds of its compiled steps (the first chunk's include their
    compilation), ``compile``, the part of ``wall`` that JAX spent compiling (:func:`mrx.timings.compile_seconds`),
    and ``other``, the seconds spent outside the steps since the previous chunk's steps ended (or since
    the call, for the first chunk): the samples, ``on_chunk`` and ``rebuild``. A chunk runs as one compiled loop, so
    no step has a time of its own. ``checks`` holds the merit (:func:`state_merit`) and its blocks at every chunk
    boundary after the rebuild there, when ``tol`` is set, with ``m_out`` where an ``outer`` gave one, and on a steps
    stop with a ``rebuild`` the end state's with ``end``.
    """
    state: State
    steps: int
    stop: str
    wall: float
    trace: dict
    qoi: dict
    chunk: int
    E0: float
    timing: list
    checks: list


@eqx.filter_jit
def _state_merit(ts, B):
    _, load = ts._lorentz(B, None)
    rows = target_rows(ts.seq, B, load, ts.harmonic_flows, ts.shells, ts.slips, ts.newton_penalty,
                       ts.newton_mass_solve_tol)
    return merit(rows, 0.5 * ts.seq.odd.l2_norm_sq(B, 2))


def state_merit(ts: TimeStepper, B: jnp.ndarray) -> tuple[float, dict]:
    """``(m, shares)``: the merit of the field ``B`` of a fixed boundary with the targets of the stepper ``ts`` (its
    shells and slips), ``m^2 = r^T D^-1 r / E`` with ``r`` the right-hand side of the Newton system at ``B``, ``D^-1``
    its preconditioner and ``E`` the field energy (:func:`mrx.relaxation.newton.target_rows`,
    :mod:`mrx.relaxation.merit`), and each block's part of ``m^2``. Nothing is solved."""
    m, shares = _state_merit(ts, B)
    return float(m), {k: float(v) for k, v in shares.items()}


def relax(state: State, ts: TimeStepper, steps: int, chunk: int = 500, it0: int = 0,
          tol: float = 0.0,
          stall: int = 0,
          stall_factor: float = STALL_FACTOR,
          on_chunk: Optional[Callable[[RelaxResult], None]] = None,
          rebuild: Optional[Callable[[State, int], tuple[State, TimeStepper]]] = None,
          outer: Optional[Callable[[int], Optional[float]]] = None,
          verbose: bool = True) -> RelaxResult:
    """Run up to ``steps`` relaxation steps in compiled chunks of ``chunk`` steps and return a :class:`RelaxResult`.

    Diagnostics are computed and printed after every chunk, the energy and helicity as changes relative to the
    start of the run. ``on_chunk`` (for example a checkpoint writer) is called after every chunk, the last included,
    with the run so far: it observes, ``rebuild`` acts. ``it0`` is the step number of ``state``, nonzero for a
    restart. ``steps`` must be a multiple of ``chunk``.

    ``rebuild(state, it)`` is called before every chunk, the first one before the start's diagnostics, with the
    state at the step ``it``. It returns the state and the stepper the chunk runs with: an outer loop sets the targets
    of the stepper there (the shells and the slips hold the flux label of one field, so they are rebuilt every chunk),
    a move of the mesh or a seed changes the state. A stepper with arrays of the same shapes does not recompile the
    chunk. The time of ``rebuild`` is not in the result's ``wall``.

    The run tests its stop at the chunk boundaries, after the rebuild there, on the stop merit ``max(m, m_out)``: ``m``
    the merit of the field (:func:`state_merit`), taken with the targets the next chunk would run with, and
    ``m_out = outer(it)`` the merit of the caller's outer loops at the boundary ``it``, the size of their step there (0
    without ``outer``). The merit holds every row of the Newton system, the force's and the targets', so an outer loop
    that still moves its target keeps ``m`` up too. ``outer(it)`` returns ``None`` at a boundary at which the run tests
    no stop: a stage of a continuation, a seed still pending, or an outer loop that took no step there. A rebuild that
    changes the field (a move of the mesh, a seed) starts the tests anew: no test at that boundary, and the stop merits
    before it are not compared with those after. The run stops (``"converged"``) at the first test with a stop merit
    below ``tol``, or (``"stalled"``) at the first test at which the stop merits of the tests since the start or the
    last change of the field have stalled (:func:`mrx.relaxation.merit.stalled` with the window ``stall`` and the factor
    ``stall_factor``). Otherwise the run stops after ``steps`` (``"steps"``), with the end state's merit as the last
    check (``end``), taken with a ``rebuild`` with the targets the last chunk ran with. ``tol = 0`` runs all ``steps``.
    A run that stops at a rebuild has handed that boundary to ``on_chunk`` already, with ``stop`` still ``"running"``.
    """
    if chunk < 1 or steps % chunk:
        raise ValueError("steps must be a positive multiple of chunk")
    t_arm = time.perf_counter()
    t_out = 0.0     # time spent in samples, callbacks and rebuilds, which wall excludes
    if rebuild is not None:
        state, ts = rebuild(state, it0)
    trace: dict = {k: [] for k in ("dE_ls", "cos")}    # the per-step scalars are added at the first chunk
    qoi: dict = {}
    timing: list = []
    checks: list = []
    wall = 0.0      # the seconds of the compiled steps
    history: list = []      # the stop merits of the tests since the start or the last change of the field

    def result(n_done, stop):
        return RelaxResult(state, n_done, stop, wall, trace, qoi, chunk, E0, timing, checks)

    def converged(it, outer, changed):
        """``"converged"`` if the stop merit ``max(m, m_out)`` at the boundary ``it`` is below ``tol``, ``"stalled"`` if
        the stop merits of the tests since the start or the last change of the field have stalled there, ``None``
        otherwise, where ``outer`` gives no ``m_out`` or where the rebuild ``changed`` the field."""
        if not tol:
            return None
        m, shares = state_merit(ts, state.B_n)
        m_out = None if changed else 0.0 if outer is None else outer(it)
        checks.append(dict(step=it, merit=m, **shares))
        if outer is not None and m_out is not None:
            checks[-1]["m_out"] = m_out
        if verbose:
            print(f"  [merit] it {it}: {m:.3e} (" + ", ".join(f"{k} {v / m ** 2:.3f}" for k, v in shares.items())
                  + " of its square)" + (", the field changed, no stop test" if changed else ", no stop test"
                                           if m_out is None else f", m_out {m_out:.3e}" if m_out else ""),
                  flush=True)
        if changed:
            history.clear()
        if m_out is None:
            return None
        m_stop = max(m, m_out)
        if m_stop < tol:
            return "converged"
        history.append(m_stop)
        return "stalled" if stalled(history, stall, stall_factor) else None

    def record(it, scalars):
        for k, v in dict(it=it, wall=wall, **scalars).items():
            qoi.setdefault(k, []).append(v)

    state, scalars = sample(ts, state)   # the start of THIS run
    E0, h0 = scalars["E"], scalars["helicity"]
    record(it0, scalars)
    if verbose:
        print(f"[start] it {it0}  E={E0:.8e} T^2m^3  |F|={scalars['F']:.4e} T^2m^1/2  "
              f"resid={scalars['resid']:.4e}  H={h0:+.6e} T^2m^4  J/B={scalars['JoverB']:.4f}", flush=True)
    t_end = t_arm   # the end of the last chunk's steps

    n_done, stop = 0, "running"
    for _ in range(steps // chunk):
        if n_done:
            changed = False
            if rebuild is not None:
                B = state.B_n
                state, ts = rebuild(state, it0 + n_done)
                changed = not bool(jnp.array_equal(B, state.B_n))
            stop = converged(it0 + n_done, outer, changed) or "running"
            if stop != "running":
                break
        t_steps, e_steps = time.perf_counter(), time.time()
        state, ch = _run_chunk(ts, state, jnp.asarray(it0 + n_done), chunk)
        ch = {k: np.asarray(v) for k, v in ch.items()}
        t_done = time.perf_counter()
        wall += t_done - t_steps
        timing.append(dict(steps=[it0 + n_done + 1, it0 + n_done + chunk], wall=t_done - t_steps,
                           other=t_steps - t_end, compile=compile_seconds(e_steps, time.time())))
        t_out += t_steps - t_end
        t_end = t_done
        n_done += chunk
        it = it0 + n_done
        with np.errstate(invalid="ignore", divide="ignore"):   # a zero velocity has no cosine
            cos = ch["Fu"] / (ch["F"] * ch["v"])
            trace["cos"].extend(cos.tolist())
            trace["dE_ls"].extend((-ch["dt"] * ch["Fu"] * (1.0 - 0.5 * ch["dt"] / ch["dt_star"])).tolist())
        for k, v in ch.items():
            if k not in ("v", "Fu"):        # those only feed cos and dE_ls
                trace.setdefault(k, []).extend(v.tolist())
        resid_mean = float(ch["resid"].mean())

        state, scalars = sample(ts, state)
        record(it, scalars)
        if verbose:
            print(f"  it {it:>5d}  (E_0-E)/E_0={(E0 - scalars['E']) / E0:.4e}  |F|={ch['F'][-1]:.4e}  "
                  f"resid={scalars['resid']:.3e} (chunk mean {resid_mean:.3e})  H={scalars['helicity']:+.6e}  "
                  f"dH/|H_0|={(scalars['helicity'] - h0) / abs(h0):+.3e}  dt={ch['dt'].mean():+.3e}  "
                  f"cos min={np.nanmin(cos):+.4f}  divB={ch['div'].max():.2e}  "
                  f"[{wall:.0f}s steps +{t_out:.0f}s other]"
                  + (f"\n           newton: MINRES it mean {np.abs(ch['newton_it']).mean():.0f} max "
                     f"{np.abs(ch['newton_it']).max()}, unconverged {int((ch['newton_it'] < 0).sum())}, "
                     f"dt* mean {ch['dt_star'].mean():.3e}" if ts.newton else "")
                  + (f"\n           resistive: eps {ts.resistivity:.3e} per step, CG it mean "
                     f"{np.abs(ch['res_it']).mean():.0f} max {np.abs(ch['res_it']).max()}, "
                     f"||delta||/||B|| mean {ch['res_moved'].mean():.2e}" if ts.resistive else ""),
                  flush=True)
        if n_done == steps:
            # no rebuild follows the last chunk, so only a run without outer loops can converge here. With them the
            # end state's merit is taken with the targets the last chunk ran with, so that the last check is the end
            # state's
            stop = (converged(it, None, False) if rebuild is None else None) or "steps"
            if rebuild is not None and tol:
                m, shares = state_merit(ts, state.B_n)
                checks.append(dict(step=it, merit=m, end=True, **shares))
        if on_chunk is not None:
            on_chunk(result(n_done, stop))
        if stop != "running":
            break
    if verbose and stop in ("converged", "stalled"):
        c = checks[-1]
        what = f"max(m, m_out) {max(c['merit'], c['m_out']):.3e}" if "m_out" in c else f"merit {c['merit']:.3e}"
        print(f"  [converged] {what} below {tol:.1e} at it={it0 + n_done}" if stop == "converged" else
              f"  [stalled] {what}, best of the last {stall} stop tests not below {stall_factor:g} times the best "
              f"before, at it={it0 + n_done}", flush=True)

    res = result(n_done, stop)
    if verbose:
        print_summary(res, ts)
    return res


def print_summary(res: RelaxResult, ts: TimeStepper) -> None:
    """The end-of-run summary of :func:`relax`."""
    tr, q = res.trace, res.qoi
    n = res.steps
    E0 = res.E0
    # with shells or slips the line search predicts, and the step lowers, W: the energy less the targets' work
    name = "dW" if "dW" in tr else "dE"
    dE, dE_ls = np.array(tr[name]), np.array(tr["dE_ls"])
    removed = E0 - q["E"][-1]
    ident = np.abs(dE - dE_ls) / E0
    resid = np.array(tr["resid"])
    print(f"\n--- {n} steps in {res.wall:.1f}s ({res.wall / max(n, 1):.2f} s/step), stopped on: {res.stop}")
    print(f"    E_0 {E0:.8e} T^2 m^3, E_0 - E {removed:.4e}  ({removed / E0:.4%} of the initial energy removed)")
    print(f"    residual {resid[0]:.4e} -> {resid[-1]:.4e}  (mean over the last chunk of "
          f"{res.chunk} steps {resid[-res.chunk:].mean():.4e}, min {resid.min():.4e})")
    print(f"    best state: step {int(res.state.best.step)}, residual {float(res.state.best.resid):.4e}")
    print(f"    |{name} - dE_ls| / E0 (the line search's model error and the substeps' error): "
          f"median {np.median(ident):.3e}  max {ident.max():.3e}")
    print(f"    {'W' if name == 'dW' else 'energy'} increases on {int((dE > 0).sum())}/{n} steps,  "
          f"||div B|| max {max(tr['div']):.3e},  "
          f"||J||/||B|| {q['JoverB'][0]:.4e} -> {q['JoverB'][-1]:.4e}")
    h = np.array(q["helicity"])
    print(f"    helicity {h[0]:+.6e} -> {h[-1]:+.6e}  drift {h[-1] - h[0]:+.3e}"
          f"  relative {(h[-1] - h[0]) / abs(h[0]):+.3e}")
    dts, dt_star = np.array(tr["dt"]), np.array(tr["dt_star"])
    taken = dts * np.array(tr["cfl"])
    sub = np.array(tr["substeps"])
    # the only cap of a step is the full Newton step
    newton_bound = f"Newton length bound on {int((dts < dt_star).sum())}/{n},  " if ts.newton else ""
    print(f"    {newton_bound}dt/dt* min {(dts / dt_star).min():.3f} mean {(dts / dt_star).mean():.3f},  "
          f"cells crossed per step max {taken.max():.2f},  substeps of at most {CFL} cells mean {sub.mean():.1f} "
          f"max {sub.max()}")
    if ts.newton:
        nit = np.abs(np.array(tr["newton_it"]))
        print(f"    newton: MINRES iterations mean {nit.mean():.1f}  max {nit.max()}  "
              f"unconverged on {int((np.array(tr['newton_it']) < 0).sum())}/{n} steps,  "
              f"dt* mean {dt_star.mean():.3e}", flush=True)
    if "F_h" in tr:
        F_h = np.array(tr["F_h"])
        print(f"    harmonic part of the force {F_h[0]:.3e} -> {F_h[-1]:.3e} ({F_h[-1] / tr['F'][-1]:.2e} of the "
              f"force), harmonic displacement per step max {max(tr['c_h']):.3e}", flush=True)


def save_run(out: str, cfg, seq: DeRhamSequence, start: State, res: RelaxResult, start_kind: str, **record) -> None:
    """Write a run in the layout of ``scripts/relax.py``: the checkpoints of ``start`` and of the end of ``res``
    under ``out/checkpoints``, and ``relax.json`` with the configuration ``cfg`` (a
    :class:`~mrx.relaxation.config.RelaxConfig`) and the facts of the run under ``params``, then the entries of
    ``record``, the trace, the samples and the chunks' times (``timing``). ``start_kind`` names the start field (``params['ic']``)."""
    checkpoints = os.path.join(out, "checkpoints")
    os.makedirs(checkpoints, exist_ok=True)
    write_checkpoint(os.path.join(checkpoints, "state_000000.h5"), start, 0, seq)
    write_checkpoint(os.path.join(checkpoints, f"state_{res.steps:06d}.h5"), res.state, res.steps, seq)
    g = cfg.geometry
    params = dict(cfg.params, geometry_path=os.path.abspath(g.path), knots=g.knots, ic=start_kind,
                  h_r_sq=float(radial_cell_sq(seq)), start_step=0)
    with open(os.path.join(out, "relax.json"), "w") as fh:
        json.dump(dict(params=params, **record, trace=res.trace, qoi=res.qoi, timing=res.timing), fh, indent=1)
    print(f"  -> {out}/relax.json and {checkpoints}/", flush=True)
