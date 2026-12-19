"""The merit of a state: the norm of the Newton step's residual in the inverse of the step's preconditioner, relative
to the field energy,

    m^2 = r^T D^-1 r / E,

with ``r`` the right-hand side of the Newton system (the force's potential row, the harmonic amplitudes, the shell
rows of a pressure target, the slip rows of a current target) and ``D^-1`` its block-diagonal preconditioner: the
spline atom of the Gauss-Newton operator on the potential (:func:`mrx.relaxation.newton.spline_preconditioner`) and
the inverses of the scalar blocks. ``E = int |B|^2 / 2`` over the domain. Every row is a derivative of the energy
less the targets' work along one kind of move, measured in the step's own metric, so ``m`` is about the length of
the Newton step relative to the field and one tolerance judges every block.

:func:`potential_d` is the force block of ``D`` on a step's potential (the norm of an outer loop's step, ``m_out``),
:func:`merit` the merit of the blocks' squared norms. ``relax.py`` takes the blocks from
:func:`mrx.relaxation.newton.target_rows`.
"""
import jax.numpy as jnp
from jax.scipy.sparse.linalg import cg

#: The stop of a run, on the stop merit ``max(m, m_out)`` with the outer loops' ``m_out``: the default of
#: ``relax.py --tol``.
MERIT_TOL = 1e-6
#: A run has stalled when the best stop merit of its last tests is above this times the best before them
#: (:func:`stalled`): the default of ``relax.py --stall-factor``. At 1 the last tests have set no new best.
STALL_FACTOR = 1.0
#: The relative tolerance and the iteration cap of the conjugate gradients that apply the inverse of the force block of
#: ``D^-1`` to the potential of a step (:func:`potential_d`): the step's norm in ``D`` only needs a few digits.
STEP_NORM_TOL, STEP_NORM_MAXITER = 1e-3, 1000


def potential_d(seq, atom, a):
    """``a^T D a`` for the potential ``a`` of a step, the force block of the merit's ``D``: the inverse of the spline atom
    ``atom`` of the Gauss-Newton operator, applied by conjugate gradients on it to :data:`STEP_NORM_TOL`. The atom is
    SPD. The size of a step ``z`` in the merit's norm is ``z^T D z / E``, the norm of an outer loop's step
    (:func:`mrx.relaxation.newton.sensitivities`)."""
    w, _ = cg(lambda x: atom(seq.even, x), a, tol=STEP_NORM_TOL, maxiter=STEP_NORM_MAXITER)
    return a @ w


def merit(rows, energy):
    """``(m, shares)``: the merit ``sqrt(sum(rows) / energy)`` of the blocks' squared norms ``rows`` (a dict, ``r_i^T
    D_i^-1 r_i`` per block) and each block's part of ``m^2``, ``rows / energy``."""
    shares = {k: v / energy for k, v in rows.items()}
    return jnp.sqrt(sum(shares.values())), shares


def stalled(history, window, factor):
    """Whether the merits ``history`` have stalled: the best of the last ``window`` is above ``factor`` times the best
    before them, so the last ``window`` have lowered the best by less than the fraction ``1 - factor``. A run passes
    the stop merits of its tests since its start or the last change of its field (:func:`mrx.relaxation.loop.relax`)
    and stops there instead of spending steps that no longer lower them. ``window`` 0 never stalls."""
    return 0 < window < len(history) and min(history[-window:]) > factor * min(history[:-window])
