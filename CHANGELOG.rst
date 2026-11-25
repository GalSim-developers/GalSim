Changes from v2.8 to v2.9
=========================

This version includes a massive update to the roman module, bringing it current with the
latest reference data and handling of aberrations, focal plane geometry, pupil plane mask, etc.

A complete list of all new features and changes is given below.
`Relevant PRs and Issues,
<https://github.com/GalSim-developers/GalSim/milestone/25?closed=1>`_
whose issue numbers are listed below for the relevant items.

We currently support Python 3.10 through 3.15.

Build Changes
-------------

- Updated the build process to use more modern patterns, including putting more things in
  pyproject.toml and no longer recommending people use ``python setup.py install`` for
  anything, which has been a deprecated installation pattern for a while now.
  (#1370, #1371, #1372, #1373, #1380)


Dependency Changes
------------------


API Changes
-----------

- Changed the reference wavelength for the ``extra_aberrations`` option of `roman.getPSF`
  to the band's effective wavength, rather than 1293 nm for all bands, which should usually
  be a more sensible choice. To convert code using the previous convention, multiply the
  old coefficients by ``1293 / roman.getBandpass(bandpass).effective_wavelength``. (#
- Changed image flips and rotations, such as `Image.flip_ud`, to preserve the existing wcs
  rather than set it to None in the returned image. You should be careful with anything other
  than a PixelScale, but for a simple pixel scale, this is likely the expected behavior of
  these routines.


New Features
------------

- Added warnings when the automatic n_photons calculation for photon shooting is potentially
  problematic, either because positive and negative fluxes cancel or because the resulting
  photon array would require a very large amount of memory. (#1352)

Performance Improvements
------------------------

- Use the true center of generated and imported pupil plane masks rather than the integer
  center. For even-sized images, this led to a small asymmetry.

Bug Fixes
---------

- Fixed a bug in photon shooting sums of profiles where some of the photons have negative
  flux (e.g. OpticalPSF). This could lead to incorrect flux normalization. (#1352)
- Fixed a bug in shooting InterpolatedImage profiles where some of the input pixels have
  negative values. (#1352)
- Fixed a number of places where GalSim implicitly assumed that profiles have positive flux,
  including photon shooting, real-space convolution, and size measurements. (#1352)
- Fixed an error in the handling of sed * bandpass when the bandpass used units other than nm.
  (#1365, #1367)
- Fixed a few other subtle errors in unit handling in the SED in various edge cases. (#1367)
