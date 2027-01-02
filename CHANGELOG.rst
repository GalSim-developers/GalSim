Changes from v2.8 to v2.9
=========================

We currently support Python 3.10 through 3.14.

A complete list of all new features and changes is given below.
`Relevant PRs and Issues,
<https://github.com/GalSim-developers/GalSim/milestone/26?closed=1>`_
whose issue numbers are listed below for the relevant items.

Dependency Changes
------------------


API Changes
-----------

- Changed the default x_interpolant for `InterpolatedImage` from 'quintic' to 'lanczos7'. This
  is mostly a numerical performance improvement in the precision of image rendering for most use cases (see below), but if you were relying on
  that for some purpose, you would now need to specify ``x_interpolant='quintic'`` explicitly.
  For photon shooting, Lanczos(7) typically requires about 3.3 times as many photons as
  Quintic, or gives higher noise at fixed ``n_photons``. So for photon shooting, you may want
  to select a different, less oscillatory interpolant.


Config Updates
--------------



New Features
------------

- Added warnings when the automatic n_photons calculation for photon shooting is potentially
  problematic, either because positive and negative fluxes cancel or because the resulting
  photon array would require a very large amount of memory. (#1352)
- Added an optional ``x_interpolant`` parameter to `ChromaticRealGalaxy`.


Performance Improvements
------------------------

- Changed the default x_interpolant for `InterpolatedImage` from 'quintic' to 'lanczos7'.
  This is significantly more accurate when the profile is drawn at different sub-pixel
  positions.
- Improved the accuracy of the flat field flux correction for the Lanczos kernel
  (i.e. when conserve_dc=True, which is the default).
- Changed the x_interpolant used by RealGalaxy and ChromaticRealGalaxy to 'sinc', which
  makes them more accurate than the previous Quintic and doesn't have the usual downsides,
  since these profiles can only be drawn in Fourier space.
- Changed the interpolant used for the intermediate InterpolatedImage when drawing a
  `ChromaticConvolution` to 'sinc' for the typical case where it will be drawn in
  Fourier space.
- Changed the interpolant used when drawing interpolated chromatic objects from 'quintic'
  to 'lanczos15'.


Bug Fixes
---------

- Fixed a bug in photon shooting sums of profiles where some of the photons have negative
  flux (e.g. OpticalPSF). This could lead to incorrect flux normalization. (#1352)
- Fixed a bug in shooting InterpolatedImage profiles where some of the input pixels have
  negative values. (#1352)
- Fixed a number of places where GalSim implicitly assumed that profiles have positive flux,
  including photon shooting, real-space convolution, and size measurements. (#1352)
- Fixed `InterpolatedImage` to respect the documented maximum values of stepk and maxk when
  ``calculate_stepk`` and ``calculate_maxk`` provide float values.
- Fixed `ChromaticOpticalPSF` to correctly use the optional ``geometric_shooting=True``
  parameter.
