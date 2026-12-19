"""Island seeds: small resonant perturbations of an equilibrium field that let island chains open.

A field with nested flux surfaces (an equilibrium read from a file, or a relaxed field) gets, at its rational surfaces
``iota = nfp n / m``, a perturbation ``dB = curl(A B / |B|)`` with ``A = a(x) cos(alpha)`` (the SIESTA seed), so that
the relaxation can open island chains there. ``x = sqrt(s)`` is the flux label of the field
(:mod:`mrx.flux_label`) and ``alpha = 2 pi (m theta* - n zeta)`` the resonant phase in a straight-field-line angle
``theta*`` of the field itself (:func:`straight_field_line_angle`). On the resonant surface ``alpha`` is constant along
the field lines, so the seed is resonant on the field's surfaces and not only on the logical ones. The transform is
that of the field, measured on its label (:func:`mrx.relaxation.twist.iota_fit`), not the file's. ``dB`` is
divergence-free and tangent to the wall.

The seeded chains are those the mesh samples, ``m <= n_theta / 2`` and ``n <= n_zeta / 2`` with the cell counts
of the mesh per field period (Nyquist). This is the only way the mesh enters the chain list. Each seed lives on the
band ``|x - x0| < 1 / m`` around its resonant surface ``x0`` within ``[0, 1]``, the radial scale of an ``m`` mode,
and its profile ``a`` is a combination of the splines in ``s`` of the profile space of the pressure and current
targets (:func:`mrx.relaxation.shells.profile_basis`) whose support meets that band (:func:`band_splines`). The
profile space, and with it the seed, refines with the mesh like the targets' (a quarter of the radial cells, or
``cells``). The last spline, the only one nonzero at ``s = 1``, is never used: the seed's potential ``A`` is zero on
the wall, as the projection onto the 1-forms with zero tangential trace in :func:`parallel_seed` asks, so the seed's
resonant field ``dB . grad x`` goes to zero at the wall. Nor is the first, the only one nonzero at the axis, where
``cos(alpha)`` has no limit: the profiles go as ``s = x^2`` there.

- :func:`energy_seed` is the entry point. It seeds every resonance in the field's iota range that the mesh samples,
  or only the chains nearest the given ``iotas``, at once. By default the profiles are the ones that lower the energy
  the most, ``a* = -G^-1 g`` with ``g_i = <B, dB_i>`` and ``G_ij = <dB_i, dB_j>``, minus the L2 projection of ``B``
  onto the span of the seeds. ``g_i`` pairs the parallel current of the band with the potential of the seed. Given
  ``amplitudes`` the seed of each chain is the one of least energy with that resonant amplitude.
- :func:`parallel_seed` builds one seed on a given field.
- :func:`straight_field_line_angle` is the angle shift ``lambda`` of the field, ``theta* = theta + lambda``.
- :func:`resonances` lists the chains between two rotational transforms.

The resonant amplitude of a seed is a pairing of load vectors, with no grid and no point values,

    dBr = 2 <dB, w(x) sin(alpha) grad x> / <B, w(x) grad zeta>,

``w`` the bump :func:`band_weight` on the inner half of the band, ``|x - x0| < 1 / (2 m)``, centred on the resonant
surface. Near the wall (or the axis) the bump is truncated by the domain and not re-centred; the denominator
normalises it. In straight-field-line
coordinates the numerator is the mean over the surfaces, weighted by ``w`` and the flux density of the denominator,
of the ``sin(alpha)`` coefficient of ``dB . grad x / B . grad zeta``, the motion of a field line in ``x`` per field
period. So ``dBr`` is the amplitude of ``dx / dzeta = dBr sin(alpha)`` near the resonant surface, and the island it
opens has the full width ``w = sqrt(8 |dBr| nfp / (pi m diota))`` in ``x``, ``diota = |d iota / dx|``. A gradient
adds nothing to the pairing, since ``div dB = 0`` and ``dB . n = 0``.

The phase of a seed is not free. Under stellarator symmetry ``theta*`` is odd under ``(theta, zeta) -> (-theta,
-zeta)`` like ``theta``, the part of the seed with the wrong parity is removed, so a phase shift only rescales the seed
and its sign is the one choice left. Without the symmetry the phase is that of ``cos(alpha)``.
"""
from __future__ import annotations

import warnings
from math import gcd

import jax
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import PPoly

from mrx.flux_label import ANISOTROPY, MAXITER, enclosed_flux_map, flux_label_operator, flux_label_preconditioner
from mrx.precision import lift, to_working
from mrx.relaxation.shells import PROFILE_DEGREE, label, profile_cells, profile_knots, shell_table
from mrx.relaxation.twist import iota_fit
from mrx.solvers import solve_singular_cg

#: The half-width of the amplitude's weight in units of ``1 / m``: the inner half of the band. With the weights of
#: half-width 1, 1/2, 1/4 the (5,1) seed of the li383 wout has dBr -6.15e-3, -6.69e-3, -6.80e-3, the second within
#: 0.1 % from (24,32,16) to (48,64,24) (2026-12-19).
WEIGHT_HALF_WIDTH = 0.5


def resonances(iota_lo, iota_hi, nfp, m_max, n_max=None):
    """List the island chains ``(m, n)`` with ``iota_lo < nfp n / m < iota_hi``, ``m`` and ``n`` coprime,
    ``m <= m_max`` and ``n <= n_max`` (if given), sorted by increasing ``m``. ``n`` counts field periods."""
    out = []
    for m in range(1, int(m_max) + 1):
        n_lo, n_hi = int(np.floor(iota_lo * m / nfp)), int(np.ceil(iota_hi * m / nfp))
        if n_max is not None:
            n_hi = min(n_hi, int(n_max))
        for n in range(max(1, n_lo), n_hi + 1):
            if gcd(m, n) == 1 and iota_lo < nfp * n / m < iota_hi:
                out.append((m, n))
    return out


def band(x0, half):
    """The band ``(lo, hi)``, ``|x - x0| < half`` within ``[0, 1]``."""
    return max(0.0, x0 - half), min(1.0, x0 + half)


def band_weight(x, x0, half):
    """The bump ``(1 - xi^2)^2``, ``xi = (x - x0) / half``, on ``|x - x0| < half`` and zero outside. It vanishes with
    its slope at both ends. Where the domain ends inside ``|x - x0| < half`` the bump is cut there, not moved."""
    xi = (x - x0) / half
    return jnp.where(jnp.abs(xi) < 1.0, (1.0 - xi ** 2) ** 2, 0.0)


def band_splines(n, x0, m):
    """The indices of the splines of the profile space (``n`` of them, :func:`mrx.relaxation.shells.profile_basis`)
    that make the profiles of the chain with poloidal mode number ``m`` on the surface ``x0``: those whose support
    meets the band ``|x - x0| < 1 / m`` within ``[0, 1]`` (:func:`band`), without the first and the last spline, the
    only ones nonzero at the axis and on the wall."""
    t = profile_knots(n)
    lo, hi = band(x0, 1.0 / m)
    return [j for j in range(1, n - 1) if t[j] < hi ** 2 and t[j + PROFILE_DEGREE + 1] > lo ** 2]


def straight_field_line_angle(seq, B_jk, iota_q):
    """``(lam, info)``: the angle shift of the field with the reference components ``B_jk`` at the quadrature points,
    a 0-form on ``seq.odd.free`` in turns, and the signed count of its solve. ``theta* = theta + lam`` is a
    straight-field-line angle, ``B . grad theta* = (iota / nfp) B . grad zeta`` with ``iota_q`` the transform per
    full turn at the quadrature points and ``zeta`` one field period per unit.

    ``lam`` minimises ``int (b . grad lam - r)^2 + kperp |grad lam|^2 dV`` with ``r = ((iota / nfp) B . grad zeta -
    B . grad theta) / |B|``: the magnetic differential equation in least squares, regularised by the perpendicular
    conduction ``kperp`` of the flux label (:data:`mrx.flux_label.ANISOTROPY`). Its operator is the label's
    (:func:`mrx.flux_label.flux_label_operator`) on the free 0-forms, solved by preconditioned conjugate gradients
    like the label. On a surface the equation fixes ``lam`` up to a function of the surface. Under stellarator
    symmetry ``lam`` is odd, which removes that function. Without the symmetry the regularisation picks the smoothest
    one, and the constant, the kernel of the operator, is removed: ``lam`` has zero mean."""
    space = seq.odd.free
    Bh, g = jnp.asarray(B_jk), seq.metric_jkl
    rho = iota_q / seq.nfp * Bh[:, 2] - Bh[:, 1]
    # int r (b . grad psi) dV = int c . grad psi, c = J rho Bh / (Bh^T G Bh) in the reference components
    c = (seq.jacobian_j * rho / jnp.einsum('qi,qij,qj->q', Bh, g, Bh))[:, None] * Bh
    rhs = space.G[0].T @ space.vector_load_values(c, 2, 1)
    A = flux_label_operator(seq, Bh, ANISOTROPY, space)
    P = flux_label_preconditioner(seq, Bh, ANISOTROPY, space=space)
    lam, info = solve_singular_cg(A, rhs, lift(space.nullspace(0)), precond_matvec=P,
                                  mass_matvec=lambda v: space.M[0] @ v, tol=space.tol, maxiter=MAXITER)
    return to_working(lam), info


def parallel_seed(seq, B, alpha_q, a_q):
    """One seed ``dB = curl(A B / |B|)`` on the field ``B``, with ``A = a cos(alpha)``.

    ``alpha_q`` and ``a_q`` are the phase and the profile at the quadrature points. ``dB`` is a 2-form with zero normal
    component on the wall and exactly zero divergence."""
    odd = seq.odd
    Bq = odd.evaluate_at_quadrature(B, 2)                  # det(DPhi) B^i, shape (n_q, 3)
    g_B = jnp.einsum('qij,qj->qi', odd.metric_jkl, Bq)                     # g_ij B^j times det(DPhi)
    Bhat_cov = g_B / jnp.sqrt(jnp.einsum('qi,qi->q', g_B, Bq))[:, None]    # B_i / |B|, det(DPhi) cancels
    # project A B / |B| onto the 1-forms with zero tangential trace, so that its curl is divergence-free
    load = odd.vector_load_values((a_q * jnp.cos(alpha_q))[:, None] * Bhat_cov, 1, 1)
    return odd.G[1] @ odd.M[1].solve(load)


def energy_seed(seq, B, iotas=None, amplitudes=None, scale=1.0, verbose=True, T=None, cells=None):
    """Seed the field ``B`` of an equilibrium-file sequence. Returns ``(B + scale * dB, rows)``.

    ``rows`` has one dict per seeded resonant surface with ``m``, ``n``, the surface ``x = sqrt(s)``,
    ``diota = |d iota / dx|`` there, the signed resonant amplitude ``dBr`` of the seed (module docstring) and the
    island width estimate ``w = sqrt(8 |dBr| nfp / (pi m diota))``, in ``x``. The chains are those the mesh
    samples, ``m <= n_theta / 2`` and ``n <= n_zeta / 2`` (module docstring). A chain whose transform is reached on
    several surfaces is seeded on each, with one set of profiles, the splines that meet any of their bands.
    ``iotas`` restricts the seeds to the chains nearest those rotational transforms. ``amplitudes`` (one per entry of
    ``iotas``) makes the seed of each chain the one of least energy whose ``dBr`` takes the given value on each of its
    surfaces. If no such chain lies in the field's iota range, the field
    is returned unseeded with a warning and ``rows`` is empty. A surface whose predicted island reaches the wall,
    ``x + w / 2 > 1``, is seeded and marked in the printout. The profiles are splines of the profile space with
    ``cells`` cells, by default :func:`mrx.relaxation.shells.profile_cells`. The transform is measured on the flux
    label of ``B``, whose temperature ``T`` is solved here unless given. The function runs eagerly and cannot be
    traced by ``jax.jit``.
    """
    nfp = int(seq.nfp)
    odd, even = seq.odd, seq.even
    Bq = odd.evaluate_at_quadrature(B, 2)
    if T is None:
        _, T, info = label(seq, B, ANISOTROPY)
        if verbose:
            print(f"[seed] flux label CG {int(info)}", flush=True)
    # the label x = sqrt(s) and its gradient at the quadrature points: s is a spline of the temperature T
    T_q = even.evaluate_at_quadrature(T, 0)[:, 0]
    s_q, ds_dT = jax.jvp(enclosed_flux_map(seq, T, Bq), (T_q,), (jnp.ones_like(T_q),))
    x_q = jnp.sqrt(s_q)
    grad_x = (ds_dT / (2.0 * x_q))[:, None] * even.evaluate_at_quadrature(even.G[0] @ T, 1)
    iota_s = iota_fit(seq, B, s_q)                            # per full turn with its sign, a spline in s
    sign = float(np.sign(iota_s.integrate(0.0, 1.0)))         # the sign of the field's mean transform
    iota_abs = np.abs(iota_s(np.linspace(0.0, 1.0, 2001)))
    lo, hi = float(iota_abs.min()), float(iota_abs.max())

    chains = []                                               # (m, n, x0, |d iota / dx|)
    pieces = PPoly.from_spline(iota_s)
    m_max, n_max = seq.ns[1] // 2, seq.ns[2] // 2             # the chains the mesh samples
    for m, n in resonances(lo, hi, nfp, m_max, n_max):
        for s0 in pieces.solve(sign * nfp * n / m, extrapolate=False):
            if 0.0 < s0 < 1.0:
                chains.append((m, n, float(np.sqrt(s0)), abs(float(iota_s.derivative()(s0))) * 2.0 * np.sqrt(s0)))
    if not chains:
        warnings.warn(f"no island chain with m <= {m_max}, n <= {n_max} to seed in the field's iota range "
                      f"[{lo:.4f}, {hi:.4f}] (nfp = {nfp}): nothing is seeded")
        return B, []
    target = None
    if iotas is not None:
        # every surface of the chain nearest each requested transform. A chain may be picked only once
        values = sorted({nfp * n / m for m, n, *_ in chains})
        picked = [min(values, key=lambda v: abs(v - t)) for t in iotas]
        if len(set(picked)) < len(picked):
            raise ValueError(f"the iotas {list(iotas)} name one chain twice")
        chains = [ch for ch in chains if nfp * ch[1] / ch[0] in picked]
        if amplitudes is not None:
            target = np.array([amplitudes[picked.index(nfp * n / m)] for m, n, *_ in chains])

    # the radial cell at each surface, in r ~ x: the unit of the printed widths
    knots = np.unique(np.asarray(seq.basis_0.bases[0].bases[0].T))
    h = [float(np.diff(knots)[np.searchsorted(knots, x0) - 1]) for _, _, x0, _ in chains]       # 0 < x0 < 1
    n_splines = (profile_cells(seq) if cells is None else cells) + PROFILE_DEGREE
    values, indices = shell_table(n_splines, s_q)
    if verbose:
        print(f"[seed] {len(chains)} resonant surfaces with m <= {m_max}, n <= {n_max}, profiles on "
              f"{n_splines - PROFILE_DEGREE} cells in s: "
              + " ".join(f"({m},{n}) x {x0:.3f}" for m, n, x0, _ in chains), flush=True)

    lam, info = straight_field_line_angle(seq, Bq, jnp.asarray(iota_s(np.asarray(s_q))))
    if verbose:
        print(f"[seed] straight-field-line angle CG {int(info)}", flush=True)
    theta_star = odd.quad.x[:, 1] + odd.free.evaluate_at_quadrature(lam, 0)[:, 0]

    def phase(m, n):
        return 2.0 * jnp.pi * (m * theta_star - sign * n * odd.quad.x[:, 2])

    def amplitude(dB, m, n, x0):
        """``dBr`` of the 2-form ``dB`` at the chain ``(m, n)`` on the surface ``x0`` (module docstring)."""
        w = odd.quad.w * band_weight(x_q, x0, WEIGHT_HALF_WIDTH / m)
        dBq = odd.evaluate_at_quadrature(dB, 2)
        return float(2.0 * jnp.sum(w * jnp.sin(phase(m, n)) * jnp.sum(dBq * grad_x, axis=1)) / jnp.sum(w * Bq[:, 2]))

    # the profiles of a chain are the splines that meet the band of any of its surfaces, each once. C holds the dBr of
    # every profile on every surface, zero on the surfaces of the other chains
    dB, C = [], []
    for m, n in dict.fromkeys((m, n) for m, n, *_ in chains):
        alpha = phase(m, n)
        surfaces = [c for c, ch in enumerate(chains) if ch[:2] == (m, n)]
        for j in sorted({j for c in surfaces for j in band_splines(n_splines, chains[c][2], m)}):
            dB.append(parallel_seed(seq, B, alpha, jnp.sum(jnp.where(indices == j, values, 0.0), axis=1)))
            C.append([amplitude(dB[-1], m, n, chains[c][2]) if c in surfaces else 0.0 for c in range(len(chains))])
    C = np.array(C)
    dB = jnp.stack(dB)
    MdB = jnp.stack([odd.M[2] @ d for d in dB])
    g = np.asarray(MdB @ B, dtype=np.float64)
    G = np.asarray(dB @ MdB.T, dtype=np.float64)
    G = 0.5 * (G + G.T)
    a = -np.linalg.solve(G, g)
    if target is not None:
        # least energy at the given amplitudes: the optimum plus G^-1 C mu, which meets the constraints C^T a = target
        GC = np.linalg.solve(G, C)
        a = a + GC @ np.linalg.solve(C.T @ GC, target - C.T @ a)
    energy = 0.5 * float(odd.l2_norm(B, 2)) ** 2
    if verbose:
        print(f"[seed] {len(dB)} profiles, the seed changes the energy by "
              f"{(a @ g + 0.5 * a @ G @ a) / energy * 1e6:+.4f} ppm", flush=True)

    rows, amps = [], C.T @ a
    for c, (m, n, x0, diota) in enumerate(chains):
        amp = float(amps[c])
        rows.append(dict(m=m, n=n, x=x0, diota=diota, dBr=amp,
                         w=float(np.sqrt(8.0 * abs(amp) * nfp / (np.pi * m * diota)))))
        if verbose:
            wall = "  the island reaches the wall" if x0 + 0.5 * rows[-1]["w"] > 1.0 else ""
            print(f"  ({m},{n}) x {x0:.4f}  dBr {amp:+.3e}  w {rows[-1]['w']:.4f} = {rows[-1]['w'] / h[c]:.2f} cells"
                  + wall, flush=True)
    seeded = B + scale * (jnp.asarray(a, dtype=dB.dtype) @ dB)
    if verbose:
        print(f"[seed] ||dB|| / ||B|| = {float(odd.l2_norm(seeded - B, 2) / odd.l2_norm(B, 2)):.3e} (x {scale:g})",
              flush=True)
    return seeded, rows
