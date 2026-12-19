"""Island seeds (:mod:`mrx.relaxation.seeding`) run on the exact Solov'ev tokamak.

The transform falls from 0.8 to 0.65, so the surface ``iota = 3/4`` carries the resonance ``(m, n) = (4, 3)``. The
energy seed there, energy-optimal and at a fixed resonant amplitude, finds that chain and returns a 2-form whose
divergence stays at round-off (the seed is a curl). The seed's optimality and the opening of the chain need a 3D
sequence and are not tested here.
"""
from mrx.precision import eps
from mrx.relaxation.physics import compute_divergence_norm
from mrx.relaxation.seeding import energy_seed

#: The resonance of the seed and the fixed resonant amplitude ``|dB^r| / |B^zeta|``.
IOTA, AMPLITUDE = 3.0 / 4.0, 5e-3


def test_the_seed_runs(seq, b0):
    """The energy seed at :data:`IOTA`, energy-optimal and at :data:`AMPLITUDE`: the (4, 3) chain is found, and the
    seeded field has ``||div B|| / ||B||`` at round-off."""
    for amplitudes in (None, [AMPLITUDE]):
        seeded, rows = energy_seed(seq, b0, iotas=[IOTA], amplitudes=amplitudes, verbose=False)
        div = float(compute_divergence_norm(seeded, seq) / seq.odd.l2_norm(seeded, 2))
        print(f"\n  amplitudes {amplitudes}: chains {[(r['m'], r['n']) for r in rows]}, div {div:.1e}")
        assert [(r["m"], r["n"]) for r in rows] == [(4, 3)]
        assert div < 1e3 * eps()
