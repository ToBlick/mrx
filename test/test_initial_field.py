"""The vacuum field of a file's domain (``initial_field(seq, vacuum=True)``, ``scripts/relax.py --vacuum``).

A divergence-free 2-form with ``B . n = 0`` is the harmonic form times its toroidal flux plus the curl of a 1-form
that vanishes on the wall, and that curl has no toroidal flux. The vacuum field with the toroidal flux of the file's
field is therefore the field of least energy with that flux: it has the file's flux, and the file's field minus it
is energy-orthogonal to it (Pythagoras), which is its weak current being zero.
"""
from mrx.nullspace import HARMONIC_TOL
from mrx.precision import eps
from mrx.relaxation.initial_conditions import initial_field, toroidal_flux


def test_the_vacuum_has_the_files_flux_and_least_energy(seq, b0):
    """On the Solov'ev tokamak: the vacuum field has the toroidal flux of the projected exact field to round-off, and
    the cosine between the vacuum and the exact field minus it in the energy's inner product is below the tolerance
    of the solve of the harmonic form (:data:`mrx.nullspace.HARMONIC_TOL` times the sequence's) plus round-off, so
    ``E(b0) = E(B_v) + E(b0 - B_v)``. The vacuum's energy is below the exact field's."""
    B_v, info = initial_field(seq, vacuum=True)
    odd = seq.odd
    M2 = odd.M[2]
    flux_v, flux_0 = float(toroidal_flux(seq, B_v)), float(toroidal_flux(seq, b0))
    d = b0 - B_v
    cos = float(B_v @ (M2 @ d)) / float(odd.l2_norm(B_v, 2) * odd.l2_norm(d, 2))
    E_v, E_0 = 0.5 * float(B_v @ (M2 @ B_v)), 0.5 * float(b0 @ (M2 @ b0))
    print(f"\n  flux {flux_v:.6e} against {flux_0:.6e}, cosine {cos:.2e}, energy {E_v:.6e} against {E_0:.6e}, "
          f"div {info['div']:.1e}")
    assert abs(flux_v - flux_0) < 1e3 * eps() * abs(flux_0)
    assert abs(cos) < HARMONIC_TOL * seq.tol + 1e3 * eps()
    assert E_v < E_0
