Changes from v2.8 to v2.9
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

- Deprecated ``ImageIntegrator``. The base class for the chromatic integrators is now
  `ChromaticIntegrator` with different methods. The old name is kept as a deprecated alias in
  case you need it for ``isinstance`` calls, but if you created a custom subclass, you will
  probably need to rework it somewhat.
- Changed the way `ChromaticIntegrator` works from how the old ``ImageIntegrator`` worked.
  These are not usually used directly, so these changes should be largely seamless for most
  users, but if you used any of the integrators directly, you will likely need to modify
  your code to use the new methods.
- Renamed ``ContinuousIntegrator`` to `UniformIntegrator`. The old name still works, but it is
  deprecated.
- Changed the meaning of the ``iimult`` parameter for `ChromaticConvolution.drawImage`.
  The default behavior is the same, but now ``iimult=None`` turns off the intermediate
  InterpolatedImage usage for non-separable profiles, whereas before ``iimult=None`` was
  equivalent to ``iimult=1`` (which is the new default value).


Config Updates
--------------



New Features
------------

- Added `GaussLegendreIntegrator`, which works well for chromatic PSFs with relatively smooth
  wavelength dependence when the SED and bandpass don't have sharp features.
- Added `SEDWeightedIntegrator`, which works well for chromatic PSFs with relatively smooth
  wavelength dependence for tabulated SED and bandpass, which may have sharp features.


Performance Improvements
------------------------

- Changed chromatic drawing to (by default) combine the weighted monochromatic profiles before
  rendering. For FFT-based draws, the wavelength samples share a single inverse FFT. This also
  speeds up building the effective profile for chromatic convolution. If the profiles each use
  a lot of memory, this could be a regression as all the profiles are built before drawing.
  Set ``integrate_images=True`` to do the sums on the images instead, which reduces the memory
  required when the individual profiles are large.
- Made `LookupTable.integrate_product` more accurate when the table being multiplied uses
  spline interpolation.
- Increased the accuracy of `ChromaticObject.calculateFlux` when exactly one of the SED or
  bandpass is tabulated and when fast=False.
- Switched the default ``integrator`` for chromatic drawing to use `SEDWeightedIntegrator`,
  which is much more accurate than any of the previous options.
- Increased the accuracy of all integrated chromatic drawing (i.e. not using photon shooting)
  to normalize the final image to have the correct flux.


Bug Fixes
---------

- Changed chromatic drawing to correctly handle cases where the flux density is zero at some
  locations in the band, which used to raise an exception.
- Fixed a bug in chromatic photon shooting if the user supplies a `WavelengthSampler`, but
  doesn't put the PSFs in the ``photon_ops`` list.
- Fixed an error in photon shooting an interpolated profile to correctly correlate the photon
  wavelegnthss and positions.
