Changes from v2.7 to v2.8
=========================

We currently support Python 3.9 through 3.14.

A complete list of all new features and changes is given below.
`Relevant PRs and Issues,
<https://github.com/GalSim-developers/GalSim/milestone/25?closed=1>`_
whose issue numbers are listed below for the relevant items.

Dependency Changes
------------------


API Changes
-----------



Config Updates
--------------



New Features
------------

- Added warnings when the automatic n_photons calculation for photon shooting is potentially
  problematic, either because positive and negative fluxes cancel or because the resulting
  photon array would require a very large amount of memory. (#1352)


Performance Improvements
------------------------

- Added low_mem=True option for draw functions, which directs GalSim to try to keep memory as
  low as possible by releasing temporary data built as part of the draw process as soon as they
  aren't needed. For profiles that are not going to be reused, this can keep memory
  lower at little to no cost in runtime.


Bug Fixes
---------

- Fixed a bug in photon shooting sums of profiles where some of the photons have negative
  flux (e.g. OpticalPSF). This could lead to incorrect flux normalization. (#1352)
- Fixed a bug in shooting InterpolatedImage profiles where some of the input pixels have
  negative values. (#1352)
- Fixed a number of places where GalSim implicitly assumed that profiles have positive flux,
  including photon shooting, real-space convolution, and size measurements. (#1352)
