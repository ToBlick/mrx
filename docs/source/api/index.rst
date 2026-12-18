API reference
=============

The modules a script or a tutorial calls. The assembly and solver internals
(``mrx.operators``, ``mrx.mass``, ``mrx.metric_lumping``, ...) are
documented in their source and in the concept pages.

.. toctree::
   :maxdepth: 1
   :caption: Discretisation

   geometry
   derham_sequence
   spline_bases
   differential_forms
   symmetry
   nullspace
   solvers
   precision
   paths
   timings

.. toctree::
   :maxdepth: 1
   :caption: Equilibria

   equilibria

.. toctree::
   :maxdepth: 1
   :caption: Relaxation

   relaxation.physics
   relaxation.loop
   relaxation.newton
   relaxation.merit
   relaxation.shells
   relaxation.initial_conditions
   relaxation.seeding
   relaxation.twist
   relaxation.mesh_motion
   relaxation.config

.. toctree::
   :maxdepth: 1
   :caption: Diagnostics

   diagnostics.poincare
   diagnostics.residue
   flux_label
   diagnostics.plotting
   diagnostics.plotstyle

.. toctree::
   :maxdepth: 1
   :caption: Optimization

   optimization.shape_ad
   optimization.equilibrium_ad
