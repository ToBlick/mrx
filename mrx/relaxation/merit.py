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
import equinox as eqx
import jax.numpy as jnp
from jax.scipy.sparse.linalg import cg

#: The merit below which a run stops: the default of ``relax.py --tol``.
MERIT_TOL = 1e-5
#: A run below ``MERIT_TOL`` has stalled when the best merit of its last checks is above this times the best before
#: them (:func:`stalled`).
STALL_FACTOR = 0.9
#: The relative tolerance and the iteration cap of the conjugate gradients that apply the inverse of the force block of
#: ``D^-1`` to the potential of a step (:func:`potential_d`): the step's norm in ``D`` only needs a few digits.
STEP_NORM_TOL, STEP_NORM_MAXITER = 1e-3, 1000


@eqx.filter_jit
def potential_d(seq, atom, a):
    """``a^T D a`` for the potential ``a`` of a step, the force block of the merit's ``D``: the inverse of the spline atom
    ``atom`` of the Gauss-Newton operator, applied by conjugate gradients on it to :data:`STEP_NORM_TOL`. The atom is
    SPD. The size of a step ``z`` in the merit's norm is ``z^T D z / E``, the norm of an outer loop's step
    (:func:`mrx.relaxation.newton.target_step`)."""
    w, _ = cg(lambda x: atom(seq.even, x), a, tol=STEP_NORM_TOL, maxiter=STEP_NORM_MAXITER)
    return a @ w


def merit(rows, energy):
    """``(m, shares)``: the merit ``sqrt(sum(rows) / energy)`` of the blocks' squared norms ``rows`` (a dict, ``r_i^T
    D_i^-1 r_i`` per block) and each block's part of ``m^2``, ``rows / energy``."""
    shares = {k: v / energy for k, v in rows.items()}
    return jnp.sqrt(sum(shares.values())), shares


def stalled(history, window):
    """Whether a run whose merits at its checks are ``history`` has stalled: of the checks since the first one below
    ``MERIT_TOL``, the best of the last ``window`` is above ``STALL_FACTOR`` times the best before them. A run that
    goes on to a tighter tolerance stops there instead of spending steps that no longer lower the merit. ``window`` 0
    never stalls."""
    below = [i for i, m in enumerate(history) if m < MERIT_TOL]
    h = history[below[0]:] if below else []
    return 0 < window < len(h) and min(h[-window:]) > STALL_FACTOR * min(h[:-window])
