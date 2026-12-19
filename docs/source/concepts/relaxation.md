# Relaxation

`mrx/relaxation/` (`loop.py`, `physics.py`) descends the magnetic energy `E = ||B||^2_{M_2} / 2` of a
divergence-free Dirichlet 2-form `B` (`B . n = 0`) along an incompressible,
wall-tangent flow, which conserves the helicity up to grid-scale effects. The fixed point is
`J x H = grad p` with `p` the Lagrange multiplier: a finite-beta equilibrium. Here `H = Pi_1 B` is the
L2 projection of `B` onto the free 1-forms (`physics.induction_field`), the field the induction and the force
use (see The induction field, below).
`scripts/relax.py` is the driver ([Solve a relaxation problem](../relaxation.md)).
On a half-period sequence `B`, `J` and `E` live on `seq.odd`, the velocity,
the force and the pressures on `seq.even` ([Architecture](architecture.md)).

## 1. The force

The relaxation forms the force by the potential route:

1. `J = seq.M[1].solve(seq.D[1].T @ B)`, the weak curl: one k = 1 mass solve.
2. `load(J x H)`, the Lorentz force tested against the 2-form basis, not projected.
3. `S_1 a = curl^T load(J x H)`: one curl-curl solve for the force potential `a`
   (`seq.S[1].solve(b)`). The force is `F = curl a + c h`, with `c h` its harmonic part (zero for
   the even force of a half-period sequence). `a` is fixed only up to a gradient, which `curl` removes.

`F` is the divergence-free projection of `J x H`, the Riesz representative of `-grad E` among
divergence-free fields, with no pressure solve. Every solve is warm-started from the previous step's value.
`compute_force(B, seq)` returns the same projection by the Leray
route, the k = 3 Hodge split, which also gives the strong pressure `p`. The relaxation does not call it.

## 2. The step

`TimeStepper(seq, newton, newton_penalty, newton_tol, newton_maxiter, newton_mass_solve_tol, resistivity,
resistive_reference, shells, slips)`
is an `eqx.Module` (`ts.with_reference(B)` sets the reference of the drive, `ts.with_shells(shells)` and
`ts.with_slips(slips)` the targets' unknowns of the Newton step). `relaxation_step(state)` carries
the field along a fixed velocity `u` for a time `dt`, `dB/ds = curl E`, `E = Pi_1(u x H)`, and returns `B_{n+1}`, the warm
starts of the next step and the step's scalars:

1. **Direction** `u`. With `newton`, the Newton direction (below). Without,
   the smoothed force,
   `u = curl (M_1 + mu L_1)^{-1} M_1 a = (M_2 + mu L_2)^{-1} M_2 F`, with
   `mu = SMOOTHING_C h_r^2` (`h_r^2` = `radial_cell_sq(seq)`, the squared
   physical radial cell). The smoothing damps the radial two-cell mode on
   any mesh and commutes with the divergence. Only the curl enters, and
   `(M_1 + mu L_1)^{-1}` and `(M_1 + mu S_1)^{-1}` differ by an exact form,
   so it is one solve of `M_1 + mu S_1`
   (`seq.shifted_stiffness(1, mu).solve(...)`).
2. **Electric field** `E = M_1^{-1} load(u x H)`, one k = 1 mass solve and one free k = 1 mass solve
   for `H`.
3. **Increment** `dB = G_1 E`, the topological curl: `div B` is conserved
   exactly and the helicity to the solves.
4. **Step size**. `dt_star = <F, u>_M / ||dB||^2_M` minimises the energy
   along the increment, and `dt = dt_star`, with Newton at most 1, the full
   Newton step. There is no CFL cap on the step.
5. **Substeps**. The field is carried for `dt` in the fewest forward-Euler
   substeps of equal length that cross at most `CFL` = 0.5 logical cells
   each (`dt cfl_max / CFL` of them, `cfl_max` the largest logical CFL number
   of `u`), each one mass solve of steps 2 and 3 at the substep's field. The
   step is a descent whose error the next Newton step removes, so first-order
   substeps suffice. A step capped at one substep held back most early steps
   from a vacuum start (25 of the 33 steps to a squared residual of 1e-8 on
   W7-X, 47 of 68 on li383), the substeps halve those runs (14 and 37,
   2026-11-19). The first substep's increment is the one of step 3, so one
   loop holds the only mass solves of `H` and `u x H`.
6. **Resistive step**, with `resistivity > 0`: `resistive_step` below,
   towards `resistive_reference`.

The energy change of every step is recorded exactly (`dE`) next to the line
search's prediction (`dE_ls`), which is that of a single substep. For a
divergence-free `u` and one substep they agree to round-off. With several
substeps the field follows the flow of `u` further than the linear
increment, and `dE` differs from `dE_ls` by the higher orders. The force
residual is not monotone.

### The induction field

The electric field is `E = Pi_1(u x H)` with `H = Pi_1 B`, the L2 projection of `B`
onto the free 1-forms, and the force is `J x H`. Then
`(B, curl E)_M = (J, E)_{M_1} = -(u, J x H)`: the force is the exact
derivative of the energy along the flow. With `E = Pi_1(u x B)` the second
variation at the exact equilibrium shearedE of Landreman (2026), (32,48,32)
graded p = 2, has a negative direction, a checkerboard in zeta of flows
mostly along `B` carried by the terms in the current (Rayleigh value -0.25
against the mass, current part -0.57), and the relaxation leaves the
equilibrium along it. With `H` the same direction has +0.33 and a current
part of about zero (2026-11-21). `H` has no boundary condition: `B` is
tangential to the wall, where the Dirichlet 1-forms have no tangential
trace, and the Dirichlet projection puts a layer there (Gauss-Newton part 40
times larger on that direction. As the auxiliary field of 2026-09 it raised
the force floor fivefold and stalled the Newton steps).

### Newton

Along the flow of a divergence-free `u` the energy expands to second order
with the gradient `-load(J x H)` and the symmetric Hessian

```
(u, H v) = (Q_u, Q_v)_M + [(J, u x Pi_1 Q_v) + (J, v x Pi_1 Q_u)] / 2,    Q_u = curl Pi_1(u x H),
```

at an equilibrium minus the ideal-MHD force operator at `p = 0`
(`mrx.relaxation.newton.second_variation`). Without the two terms in `J` what
remains is the Gauss-Newton part `(u, H v) = (Q_u, Q_v)_M`, positive
semidefinite. The flows are `u = curl a + c h`, divergence-free by
construction, with `h` the harmonic 2-form of the domain (`seq.even.nullspace(2)`,
`B . n = 0` on the wall) and `c` a number. The curls are `M`-orthogonal to `h`, so
`curl a` alone never moves the field along `h`. The step solves the
Gauss-Newton system with that part of `H` for `a` and `c`,

```
[ curl^T H curl    curl^T H h ] [a]   [ curl^T load(J x H) ]
[ h^T H curl       h^T H h    ] [c] = [ h^T load(J x H)    ].
```

The right-hand side needs no projection. `curl^T` annihilates the gradient
part of the force exactly (`G_2 G_1 = 0`), and `h^T load(J x H)` is the
harmonic part of the force, the derivative of the energy along `h`. The force
`F` and the residual hold that part too. With stellarator symmetry `h` is odd
and the force even, so the harmonic part vanishes. The even flows of a
half-period sequence hold no `h`, and the step (`target_direction`) is the
first row alone. Without the symmetry it has the harmonic border, and the
trace records the norm of the force's harmonic part
(`F_h`) and of the harmonic displacement of each step (`c_h`). The system is
solved by MINRES, preconditioned by the spline atom on `a` and by
`1 / (h^T H h)` on `c`, warm-started from the previous potential, until the
residual in the norm of the preconditioner falls below `newton_tol` (0.1) of
the right-hand side or after `newton_maxiter` (300) iterations. `H` vanishes
on field-aligned flows `u = f B`, and a penalty of `newton_penalty` times the
strain along the field lifts that null space. The penalty also keeps
`h^T H h` positive on the vacuum field, where `h` is along `B`.

The spline atom is the Laplacian atom scaled on both sides by `lambda^{-1/2}`,
with `lambda` a model of `H`: on each logical component `u` of the 1-forms the
form `int (h_t d_theta u + h_z d_zeta u)^2 + (s + w) u^2`, with `h_t`, `h_z` the
angle averages of the field's logical components, `s` the field's strain along
the component's direction and `w` the penalty, discretised on the component's
splines. Its angular matrices are circulant on uniform knots, so per Fourier
mode the model is a pencil of two radial mass matrices, one with the model's
weight. The atom takes the pencil's diagonal, one number per radial spline and
Fourier mode. It stores as many numbers as a 1-form has coefficients and costs
two FFTs on each side of the Laplacian atom.

MINRES keeps its Lanczos vectors and makes each new one orthogonal to all
earlier ones. Without that the basis loses orthogonality within about 20
iterations, the converged top of the spectrum is found again and again, and
the solve needs 1.6 to 2.6 times the iterations. The cost is
`2 newton_maxiter` stored vectors of the 1-form space, about 0.4 GB on li383
graded (48,64,24).

Every apply of `H` contains two k = 1 mass solves, conjugate gradients with
the slab model to `newton_mass_solve_tol` (1e-6). MINRES is not a flexible
method, so the error of these solves enters its operator. At 1e-6 and 1e-8
the relaxation follows the same trajectory, at 1e-5 it reaches the force
residual 1e-8 four steps later, and at 1e-4 it stalls at 2e-7 (li383 graded
(48,64,24)). The right-hand side and the line search use the full accuracy,
so only the direction is approximate.

### Resistive step and drive

`resistive_step(B, seq, eps, B_ref)` is one backward-Euler step of
`dB/dt = -eta curl(curl B - J_ref)` over `eps = eta dt`, `J_ref` the current of
`B_ref`, solved for the increment,
`(M_2 + eps L_2) delta = -eps L_2 (B - B_ref)`.
For a divergence-free `B - B_ref` the solution is a curl, `delta = G_1 a` with
`(M_1 + eps S_1) a = -eps G_1^T M_2 (B - B_ref)`, one 1-form solve
(`seq.shifted_stiffness(1, eps).solve(...)`). So `div B` stays at
round-off, since `G_2 G_1 = 0`. It is unconditionally stable. The drive
of `scripts/relax.py --drive.resistivity C` applies it after every ideal
step with `eps = C h_r^2` towards the reference field's current. The field
then goes to the resistive steady state of that current.

## 3. Diagnostics

- `compute_helicity(B, seq, A_guess)`: `A` from one curl-curl solve
  `S_1 A = D_1^T B` (`seq.S[1].solve(b)`), then `H = <A, P_{21}(B + B_harm)>` with
  `B_harm = B - curl A`.
- `compute_divergence_norm(B, seq)`: `||G_2 B||`, no solve.
- `force_scale(seq, B) = ||grad(|B|^2/2)||`: the scale of the force residual
  `resid = ||F||^2_M / ||grad(|B|^2/2)||^2`, O(1) at any beta.
- `pressure_values(p, seq)`: the pressure of `compute_force` at the quadrature points, below.

### The pressure

The pressure `p` (from `compute_force`, a 3-form, computed on request) is the multiplier of the constrained
principle: the force is projected onto the Dirichlet 2-forms and split by the Leray projection, `J x H = F + grad p`.
It is the pressure the shell rows of a pressure target control, and every pressure diagnostic reads it: the error
against a target (`mrx.relaxation.shells.pressure_error`) and the pressure at the crossings of
`scripts/poincare_trace.py`. Its values are its reference component over the Jacobian (`pressure_values`), in T^2
(`mu_0` times the pressure in Pa). On a fixed wall it is defined up to a constant, which no flow changes, and the
split returns it with zero mean. With a target the constant is fixed by the gauge `<p> = <p*>`, and beta is the
target's (`target_beta`). A run without a target has no beta.

## 4. The loop

`State` holds the field `B_n` and two subtrees: `warm` (the warm starts)
and `best` (the field of lowest residual, its residual and step). What a
step measures (the force and velocity norms, `dt`, `dt_star`, the CFL
number, the iteration counts) goes into the trace, not the state.
`initial_state(B, ts)` evaluates the force once, so the first step's solves
start warm.

`relax(state, ts, steps, chunk, it0, tol, stall, stall_factor, on_chunk, rebuild, outer)` runs the steps
in compiled chunks (one `lax.scan` of `chunk` steps, returning the per-step
trace). Before every chunk it calls `rebuild`, which returns the state and the
stepper of the chunk (an outer loop sets its targets there). After every chunk it samples the diagnostics once per chunk (`sample`: energy, force
residual, helicity, `||J||/||B||`, `int J . B`, all at the
current field), calls `on_chunk`, and stops at the first boundary at which
the stop merit is below `tol`: the larger of the merit of the field
(`state_merit`, `mrx.relaxation.merit`), taken after the rebuild there, and the
merit `outer(it)` of the caller's outer loops, which is `None` where the run
tests no stop. It stops as stalled once the stop merits of its tests no longer
fall (`stall`, `stall_factor`), counted from the start or the last rebuild that
changed the field (a move of the mesh, a seed), or after `steps`. It returns a
`RelaxResult` (the state, the trace, the samples, the stopping reason, the
times of the chunks).
`write_checkpoint` / `read_checkpoint` store and restore a state as one
HDF5 file with the discretisation as attributes (`checkpoint_attrs`).

## 5. Initial conditions

`mrx/relaxation/initial_conditions.py` builds the field in the reference 2-form frame
(`det DPhi B^i`):

```
B_ref = Psi'(r) (0, iota(r) - d lambda / d zeta, 1 + d lambda / d theta)
```

with `Psi` the toroidal flux and `lambda` the angle shift to straight field
lines. This field is divergence-free and tangent to the wall for any
`lambda` and any geometry. `initial_field(seq)` builds it from the
equilibrium file with `potential_two_form(seq)`: the Clebsch potential
`A' = (-lambda Psi', 2 pi Psi, -(2 pi/nfp) chi)`, with `chi` the poloidal
flux, is histopolated on the free 1-forms (its wall trace carries the
toroidal flux), and `B = dA'` is taken by the incidence curl into the
Dirichlet 2-forms. So `div B = 0` to round-off, and no derivative of
`lambda` is ever sampled. It also returns the wall-normal part the
Dirichlet restriction discards, a check of the file.

The field is in the file's units, tesla on a map in metres. Its flux
through a section `zeta = const` is the file's toroidal flux. The norms
integrate over one field period, so the energy `E` is in T^2 m^3 (`mu_0`
times the energy in joules), the force norm `||F||_M` in T^2 m^1/2 and the
helicity in T^2 m^4. The step `dt u` does not depend on the field's scale.
The Newton `dt` is a number, the `dt` of gradient descent scales as
`|B|^-2`. The force residual `resid`, the relative energy and helicity
changes, the seed amplitudes and the iteration counts are
ratios and do not depend on it. A run from the field times any factor is
the same run up to round-off.
