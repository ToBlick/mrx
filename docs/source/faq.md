# FAQ

## Can MRX run in free-boundary mode?

Nothing in MRX identifies the computational boundary with the plasma
boundary. The domain is the mapped logical cube, its outer surface `r = 1`
is fixed, the field lives in the Dirichlet 2-form space with `B . n = 0`
there, and the relaxation velocity is tangent to it. That surface can be
the last closed surface of a GVEC or VMEC file, as in the tutorials, or lie
far out in vacuum. The relaxation then decides where the plasma ends: by
default the pressure is not prescribed on any surface, and it goes to zero
where the field carries no current. The plasma edge is an outcome of the run, and so
are islands and chaotic regions, which come from the initial field, a seed or
the resistive drive, since the ideal relaxation keeps the topology up to
grid-scale effects.

What stays fixed is the computational boundary. MRX has no coil model (yet), 
so the field in a vacuum region is what the initial condition put there and
the relaxation makes of it under `B . n = 0` on the outer surface. Choose
that surface far enough out that it does not matter.

## What about pressure?

By default pressure is not an input. MRX minimises the magnetic energy under
the constraint that the field moves with a divergence-free, wall-tangent
velocity, and the pressure is the Lagrange multiplier of that constraint.
At a fixed point `J x B = grad p`. The initial field 
sets how much pressure the equilibrium carries, and where the relaxed field 
has islands or chaotic regions the pressure flattens across them. 

A profile `p*(s)` on the flux label `s` of the field can be prescribed with
`--pressure.target`, and the run then ends at that pressure
([Prescribed pressure](relaxation.md#prescribed-pressure)). `--current.target`
prescribes the current, and `--iota.target` the rotational transform.

Beta is `beta = int p dV / int |B|^2/2 dV`. The field is in tesla and the
pressure in T^2 (`mu_0 p` with `p` in Pa), so beta is the usual one. In a
fixed boundary the pressure is defined up to a constant, so beta needs a
pressure target, whose gauge `<p> = <p*>` fixes it ([Relaxation](concepts/relaxation.md)).

## How expensive is MRX to run? Do I need a GPU?

It depends on the resolution. On a single GPU, setup (the compile, building
preconditioners, computing harmonic forms) takes minutes, and a Newton run
reaches the force residual floor in tens to hundreds of steps.

MRX runs on a CPU as well, which is fine for the tutorials (all six take about
40 minutes on 8 cores, see [Tutorials](tutorials.md)) and the tests.

We do not yet have benchmark numbers on strong consumer laptops. Feel free to
share them.

## Which precision does MRX use?

Float64 by default. On a device without float64 set `MRX_DTYPE=float32`
before importing `mrx` (`scripts/relax.py --geometry.precision float32`):
the arrays are then float32 and every solve is refined in double-single
arithmetic, which reaches the same tolerance
([Precision](concepts/precision.md)). Derivatives through the solves (the
shape optimization) need float64.

## Which equilibrium files can MRX read?

VMEC `wout_*.nc` files, GVEC state files (`*.dat`) and DESC output files
(`*.h5`). The extension selects the reader. Each gives the map of the domain
and the equilibrium's own field as the initial condition. Files without
stellarator symmetry are read as well, and `--geometry.symmetry` then has to
be `field-period` or `none` ([Equilibrium input](concepts/equilibrium_input.md)).

## How do I read the solver output?

Every solve reports a signed iteration count, negative when it did not
converge, and the `[nullspace]` lines report how harmonic each harmonic form
is. [Sharp bits](sharp_bits.md) says what to look for in both.
