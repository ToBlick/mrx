"""Island seeds (:mod:`mrx.relaxation.seeding`) on the exact Solov'ev tokamak.

The transform falls from 0.8 to 0.65, so the surface ``iota = 3/4`` carries the resonance ``(m, n) = (4, 3)`` and
the surface ``iota = 2/3``, close to the wall, the resonance ``(3, 2)``. The straight-field-line angle of the field is
known: the wout's ``theta + lambda``. The tokamak's field has no part of toroidal mode 3, so the seed that lowers the
energy the most vanishes there. A resonant perturbation of the field gives the energy criterion something to remove.
"""
import jax
import jax.numpy as jnp
import numpy as np

from mrx.equilibria import StateField
from mrx.flux_label import enclosed_flux, flux_label
from mrx.precision import eps
from mrx.relaxation.physics import compute_divergence_norm
from mrx.relaxation.seeding import energy_seed, parallel_seed, straight_field_line_angle
from mrx.relaxation.twist import iota_fit

#: The resonance of the seed and the resonant amplitude ``dBr`` of the seed at a given amplitude.
IOTA, AMPLITUDE = 3.0 / 4.0, 5e-3
#: The resonance closer to the wall than the half-width ``1 / (2 m)`` of the amplitude's weight, and the resonant
#: amplitude of the seed that perturbs the field there.
WALL_IOTA, WALL_AMPLITUDE = 2.0 / 3.0, 1e-2
#: The factor ``scale`` of :func:`energy_seed` with which a small seed is read off the seeded field.
SCALE = 1e8
#: The bound of the angle shift's L2 error relative to the exact one: 8.3e-3 on the fixture in float64 and float32
#: (2026-12-17).
ANGLE_ERROR = 1.5e-2


def test_the_seed_at_an_amplitude_and_the_optimal_seed(seq, b0):
    """At :data:`AMPLITUDE` the energy seed finds the (4, 3) chain, its resonant amplitude is the given one, and the
    seeded field has ``||div B|| / ||B||`` at round-off (the seed is a curl). On the field with a resonant (4, 3)
    perturbation the optimal seed is minus the L2 projection of the field onto the span of the seeds: the seeded field
    is orthogonal to the seed at round-off, so the seed lowers the energy by half its squared norm. The seed is about
    1e-8 of the field, so it is read off a field seeded :data:`SCALE` times, without the cancellation in ``seeded - B``.
    """
    odd = seq.odd
    seeded, rows = energy_seed(seq, b0, iotas=[IOTA], amplitudes=[AMPLITUDE], verbose=False)
    div = float(compute_divergence_norm(seeded, seq) / odd.l2_norm(seeded, 2))
    print(f"\n  at {AMPLITUDE}: rows {rows}, div {div:.1e}")
    assert [(r["m"], r["n"]) for r in rows] == [(4, 3)]
    assert abs(rows[0]["dBr"] - AMPLITUDE) < 1e3 * eps() * AMPLITUDE
    assert div < 1e3 * eps()

    r, x = seq.quad.x[:, 0], seq.quad.x
    B = b0 + 1e-3 * parallel_seed(seq, b0, 2 * jnp.pi * (4 * x[:, 1] - 3 * x[:, 2]), r ** 2 * (1.0 - r) ** 2)
    seeded, rows = energy_seed(seq, B, scale=SCALE, verbose=False)
    dB = (seeded - B) / SCALE
    MdB = odd.M[2] @ dB
    ortho = float((B @ MdB + dB @ MdB) / (odd.l2_norm(B + dB, 2) * odd.l2_norm(dB, 2)))
    print(f"  perturbed: chains {[(r['m'], r['n']) for r in rows]}, cosine {ortho:.1e}")
    assert abs(ortho) < 1e4 * eps()


def test_the_straight_field_line_angle(seq, b0):
    """The angle shift solved from the field (:func:`straight_field_line_angle`) against the exact one of the wout, in
    L2 at the quadrature points relative to its size, within :data:`ANGLE_ERROR`."""
    odd = seq.odd
    Bq = odd.evaluate_at_quadrature(b0, 2)
    T, _ = flux_label(seq, Bq)
    s_q = enclosed_flux(seq, T, Bq)
    lam, info = straight_field_line_angle(seq, Bq, jnp.asarray(iota_fit(seq, b0, s_q)(np.asarray(s_q))))
    lam_q = odd.free.evaluate_at_quadrature(lam, 0)[:, 0]
    exact = jax.vmap(StateField(seq.equilibrium["LA"], seq.nfp))(seq.quad.x) / (2.0 * jnp.pi)
    w = seq.quad.w * seq.jacobian_j
    error = float(jnp.sqrt(jnp.sum(w * (lam_q - exact) ** 2) / jnp.sum(w * exact ** 2)))
    print(f"\n  CG {int(info)}, ||lam - lam*|| / ||lam*|| {error:.2e}")
    assert int(info) > 0 and error < ANGLE_ERROR


def test_a_chain_at_the_wall(seq, b0):
    """The (3, 2) chain sits closer to the wall than ``1 / (2 m)`` and is seeded. Its seed at
    :data:`WALL_AMPLITUDE` has no flux through the wall: with ``div dB = 0`` the flux weighted by a 0-form ``phi`` is
    ``int_wall phi dB . n dA = int dB . grad phi dV``, zero at round-off relative to ``||dB|| ||grad phi||`` for free
    0-forms ``phi``, which need not vanish on the wall. On the field perturbed by that seed the optimal seed of the
    chain lowers the energy, by 0.59 of the perturbation's energy (float64 and float32, 2026-12-18): the seeds are built
    on the perturbed field, so they do not span the perturbation exactly."""
    odd = seq.odd
    seeded, rows = energy_seed(seq, b0, iotas=[WALL_IOTA], amplitudes=[WALL_AMPLITUDE], scale=SCALE, verbose=False)
    P = (seeded - b0) / SCALE
    flux = odd.free.G[0].T @ odd.free.vector_load_values(odd.evaluate_at_quadrature(P, 2), 2, 1)
    phi = jax.random.normal(jax.random.PRNGKey(0), (4, flux.shape[0]), dtype=P.dtype)
    cosine = max(abs(float(p @ flux)) / float(odd.l2_norm(P, 2) * odd.free.l2_norm(odd.free.G[0] @ p, 1))
                 for p in phi)
    B = b0 + P
    seeded, _ = energy_seed(seq, B, iotas=[WALL_IOTA], scale=SCALE, verbose=False)
    dB = (seeded - B) / SCALE
    MdB = odd.M[2] @ dB
    drop = float(-(B @ MdB) - 0.5 * (dB @ MdB)) / (0.5 * float(odd.l2_norm(P, 2)) ** 2)
    print(f"\n  rows {rows}, wall flux {cosine:.1e}, energy drop / perturbation energy {drop:.4f}")
    assert [(r["m"], r["n"]) for r in rows] == [(3, 2)] and rows[0]["x"] + 0.5 / 3 > 1.0
    assert cosine < 1e3 * eps()
    assert drop > 0.5
