"""The motion of the mesh's pole onto the magnetic axis changes the map, and the field is carried onto it.

On the fixture the field is the projected exact Solov'ev equilibrium, whose magnetic axis is the mesh axis: the axis
finder finds it on the pole and on the exact axis, and a move hardly moves that mesh. The field carried by the relaxation's induction
(:func:`~mrx.relaxation.mesh_motion.transfer`) onto the map with its pole displaced by :data:`SHIFT` and back keeps
``div B`` and the toroidal flux at round-off and returns to the time error of its substeps. On the displaced map the
carried field's axis is off the pole, and one move (:func:`~mrx.relaxation.mesh_motion.axis_move`) puts the pole back
on it. On the shearedE sequence the cut by the planes normal to its non-planar axis keeps the file's surfaces and
field. Every map is installed on the
fixture with its preconditioners (:func:`test.conftest.map_installed`).
"""
import jax
import jax.numpy as jnp
import numpy as np

from mrx.equilibria import build_map
from mrx.precision import eps
from mrx.relaxation import mesh_motion as mm
from mrx.relaxation.initial_conditions import _clebsch_potential, toroidal_flux
from mrx.relaxation.physics import compute_divergence_norm
from test.conftest import LENGTH, axis_error, map_installed

#: The displacement of the pole of the test map along X1, a fraction of the minor radius, about one first radial cell.
SHIFT = 0.12
#: The field after a transfer there and back against the start: 9.02e-6 measured at the axis order K = p = 2 of the
#: fixture, 1.02e-6 at K = 1 (tokamak (12,16,8), float64, 7 substeps, 2026-12-04). It is the time error of SSP-RK3: at
#: both orders it falls 8x per halved substep (to 2.5e-9 and 2.3e-8 at 1/8 of the substep), so the two ways run the same
#: flow and only the time steps differ. At K = 2 it sits in the radial cells next to the axis functions (cells 2 to 4
#: hold 84 %, at K = 1 cells 0 to 2 hold 70 %), with the same share on 12, 18 and 24 radial cells (9.0e-6, 2.2e-6,
#: 4.2e-6 against 1.0e-6, 0.9e-6, 1.2e-6). At p = 3 the orders 1, 2, 3 give 2.7e-6, 0.7e-6, 2.6e-6.
ROUND_TRIP = 2e-5
#: The axis-normal cut of the shearedE map: the largest tilt of the sections against the axis before (at least) and
#: after (at most), in degrees, the largest move of a point off its surface ``r = const`` of the file's map (in ``r``,
#: the first radial cell is 0.07) and the relative rms over random points of the file's field on the cut map against
#: that on the file's map, carried (at most) and dragged with the points (at least, the contrast): 20.7, 8.5e-2,
#: 8.0e-3, 5.1e-3 and 2.5e-2 measured in float64 (2026-11-24). The map cut here is a spline, whose axis is only C1 at
#: its zeta knots, and the frame's splines follow those kinks: on 480 planes the tilt after reaches 0.27 deg at those
#: knots (0.08 to 0.28 on the other axis spaces), and the wall leaves the file's by up to 1.2e-2 in ``r`` there. The
#: file's exact map cut by build_sequence leaves 8e-3 deg.
CUT_TILT_BEFORE, CUT_TILT_AFTER, CUT_SURFACE, CUT_CARRIED, CUT_DRAGGED = 10.0, 0.4, 1.5e-2, 9e-3, 1.5e-2
#: The distance of the file's axis from its pole in first radial cells.
AXIS_ON_POLE = 2e-2
#: The distance of the magnetic axis from the pole after one move from :data:`SHIFT`, in first radial cells: 2.1e-3
#: measured (tokamak (12,16,6), float64, 2026-11-22), from 1.14 before. The move is one linear step.
AXIS_AFTER_MOVE = 4e-3


def _chart(p, z):
    """The logical point of the chart point ``p = (r cos 2 pi theta, r sin 2 pi theta)`` on the surface ``zeta = z``."""
    return jnp.stack([jnp.hypot(p[0], p[1]), jnp.arctan2(p[1], p[0]) / (2.0 * jnp.pi) % 1.0, z])


def _locate(Phi, X, x, steps=10):
    """``(x', miss)``: the logical points ``x'`` with ``Phi(x') = X`` (Cartesian, ``(n, 3)``) and ``|Phi(x') - X|``,
    by Newton from the logical points ``x`` in the chart ``(r cos 2 pi theta, r sin 2 pi theta, zeta)``, which is
    smooth at the axis. ``zeta`` of ``x'`` may leave ``[0, 1)`` by the move of a point out of its section."""
    def one(xq, Xq):
        F = lambda p: mm.extended(Phi, Phi.nfp, _chart(p[:2], p[2])) - Xq   # noqa: E731
        t = 2.0 * jnp.pi * xq[1]
        p = jnp.stack([xq[0] * jnp.cos(t), xq[0] * jnp.sin(t), xq[2]])
        for _ in range(steps):
            p = p - jnp.linalg.solve(jax.jacfwd(F)(p), F(p))
        return _chart(p[:2], p[2]), jnp.linalg.norm(F(p))
    return jax.jit(jax.vmap(one))(x, X)


def _shifted(seq, a):
    """The fixture's map with its pole displaced by :data:`SHIFT` times the minor radius ``a`` along ``X1`` (a
    constant offset, so its ``zeta`` spline coefficients are that offset)."""
    d = np.zeros((seq.basis_0.Lambda[2].n, 2))
    d[:, 0] = SHIFT * a
    return mm.moved(seq.map, mm.tangent(seq, mm.axis_step(seq, d)))


def _axis_cells(seq, B):
    """The largest distance of the magnetic axis of ``B`` from the pole, in first radial cells."""
    d, h1 = mm.axis_offset(seq, mm.magnetic_axis(seq, B)[0])
    return float(np.max(np.linalg.norm(d, axis=1))) / h1


def test_the_axis_is_the_exact_axis_on_the_pole(eq, seq, b0, minor):
    """The projected exact field on the fixture: the axis finder (:func:`~mrx.relaxation.mesh_motion.magnetic_axis`)
    puts the magnetic axis within :data:`AXIS_ON_POLE` first radial cells of the pole, a move moves the mesh by less
    than that, and the axis curve is the exact axis ``k = 0`` within :data:`~test.conftest.LENGTH` of the minor
    radius."""
    _, rec = mm.axis_displacement(seq, b0)
    off = axis_error(eq, seq, b0, minor)
    print(f"\n  axis {rec['axis_cells']:.2e} first cells off the pole ({rec['axis']['newton']} Newton steps), largest "
          f"move {rec['move_m']:.2e} m, first cell {rec['h1_m']:.2e} m, {off:.2e} of the minor radius off the exact axis")
    assert rec["axis_cells"] < AXIS_ON_POLE
    assert rec["move_m"] < AXIS_ON_POLE * rec["h1_m"]
    assert off < LENGTH


def test_transfer_there_and_back_and_a_move_onto_the_axis(seq, b0, minor):
    """The file's field carried by :func:`~mrx.relaxation.mesh_motion.transfer` onto the map with the pole displaced
    by :data:`SHIFT` times the minor radius: ``||div B|| / ||B||`` and the toroidal flux hold to round-off, and carried
    back the field returns to its coefficients within :data:`ROUND_TRIP`, the time error of the transport (the two ways
    run along the same maps in opposite directions). On the displaced map the carried field's axis is off the pole by
    about the shift, and one move (:func:`~mrx.relaxation.mesh_motion.axis_move`) puts the pole within
    :data:`AXIS_AFTER_MOVE` first radial cells of the axis of the field it carries, with ``div B`` at round-off."""
    Phi = seq.map
    flux = float(toroidal_flux(seq, b0))
    new = _shifted(seq, minor)
    B1, rec = mm.transfer(seq, b0, new)
    with map_installed(seq, new, harmonic=True):
        div1 = float(compute_divergence_norm(B1, seq) / seq.odd.l2_norm(B1, 2))
        flux1 = float(toroidal_flux(seq, B1)) / flux - 1.0
        B2, _ = mm.transfer(seq, B1, Phi)
        before = _axis_cells(seq, B1)
        B3, moved = mm.axis_move(seq, B1)
        after = _axis_cells(seq, B3)
        div3 = float(compute_divergence_norm(B3, seq) / seq.odd.l2_norm(B3, 2))
    back = float(seq.odd.l2_norm(B2 - b0, 2) / seq.odd.l2_norm(b0, 2))
    print(f"\n  {rec['substeps']} substeps ({rec['cells']:.2f} cells), div {div1:.1e}, flux {flux1:+.1e}, there and "
          f"back {back:.2e}\n  axis {before:.3e} first cells off the pole on the displaced map, {after:.3e} after the "
          f"move (x{moved['lam']:g}, {moved['substeps']} substeps), div {div3:.1e}")
    assert div1 < 1e2 * eps() and abs(flux1) < 1e2 * eps()
    assert back < ROUND_TRIP
    assert after < AXIS_AFTER_MOVE < before
    assert div3 < 1e2 * eps()


def _file_field(st, Phi):
    """The file's field ``B = DPhi curl A' / det DPhi`` of the state ``st`` on the map ``Phi``, the curl of its
    potential (:func:`mrx.relaxation.initial_conditions._clebsch_potential`) taken exactly, at logical points."""
    A = _clebsch_potential(st, Phi.nfp, Phi.basis)

    def B(y):
        D = jax.jacfwd(A)(y)
        DP = jax.jacfwd(Phi)(y)
        return DP @ jnp.array([D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]]) / jnp.linalg.det(DP)
    return jax.vmap(B)


def test_axis_normal_sections(sheared):
    """The fixture's map cut by the planes normal to its axis (:func:`~mrx.relaxation.mesh_motion.axis_normal_map`):
    the tilt of the sections at the axis falls from :data:`CUT_TILT_BEFORE` or more to :data:`CUT_TILT_AFTER`, every
    point stays on its surface ``r = const`` of the file's map to :data:`CUT_SURFACE` in ``r`` (the error of the
    splines of the cut), ``det DPhi > 0`` at the quadrature points, and the file's field on the cut map with the
    shift of ``zeta`` is the field on the file's map at the same points to :data:`CUT_CARRIED`. Without the shift it is
    off by :data:`CUT_DRAGGED` or more: the points slide, the field must not. The points lie within ``r <= 1 -``
    :data:`CUT_SURFACE`, so their points on the file's map stay inside its domain, where the file's field is defined."""
    seq = sheared[3]
    Phi = build_map(seq.equilibrium, seq, stellarator_symmetric=seq.half_period)[0]
    new, shift, info = mm.axis_normal_map(seq, Phi)
    rng = np.random.default_rng(0)
    x = jnp.asarray(np.column_stack([rng.uniform(0.05, 1.0 - CUT_SURFACE, 256), rng.uniform(0.0, 1.0, 256),
                                     rng.uniform(0.0, 1.0, 256)]))
    f = jax.vmap(lambda y: new.basis.contract(shift, y))(x)
    x_old, _ = _locate(Phi, jax.vmap(new)(x), x.at[:, 2].add(f))
    surface = float(jnp.max(jnp.abs(x_old[:, 0] - x[:, 0])))
    st = {k: v for k, v in seq.equilibrium.items() if k != "zeta_shift"}
    B = _file_field(st, Phi)(x_old)

    def rms(C):
        return float(jnp.sqrt(jnp.mean(jnp.sum((C - B) ** 2, axis=1)) / jnp.mean(jnp.sum(B ** 2, axis=1))))
    carried = rms(_file_field(dict(st, zeta_shift=shift), new)(x))
    dragged = rms(_file_field(st, new)(x))
    print(f"\n  tilt {info['tilt_before']:.2f} -> {info['tilt_after']:.1e} deg, off the surfaces {surface:.1e} in r, "
          f"det DPhi >= {info['det_range'][0]:.2e}, field carried {carried:.1e}, dragged {dragged:.1e}")
    assert info["tilt_before"] > CUT_TILT_BEFORE and info["tilt_after"] < CUT_TILT_AFTER
    assert surface < CUT_SURFACE
    assert info["det_range"][0] > 0
    assert carried < CUT_CARRIED and dragged > CUT_DRAGGED
