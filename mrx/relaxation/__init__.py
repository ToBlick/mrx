"""Magnetic relaxation: driving a field towards a magnetostatic equilibrium.

- :mod:`~mrx.relaxation.physics` computes the Lorentz force, the pressures, the helicity and the
  resistive step.
- :mod:`~mrx.relaxation.loop` holds the time stepper and :func:`~mrx.relaxation.loop.relax`, the
  relaxation loop that also writes the checkpoints.
- :mod:`~mrx.relaxation.newton` computes the Newton direction from the second variation of the energy, and
  :mod:`~mrx.relaxation.merit` the merit of a field, on which a run stops.
- :mod:`~mrx.relaxation.shells` prescribes the pressure (the flux shells' volumes as Newton unknowns) and
  :mod:`~mrx.relaxation.twist` the net toroidal current (the poloidal flux slips) and, by an outer loop, the
  rotational transform.
- :mod:`~mrx.relaxation.mesh_motion` moves the mesh: its axis onto the magnetic axis, and its toroidal coordinate.
- :mod:`~mrx.relaxation.initial_conditions` builds the starting field and
  :mod:`~mrx.relaxation.seeding` adds island seeds to it.
- :mod:`~mrx.relaxation.config` is the run configuration used by ``scripts/relax.py``.
"""
