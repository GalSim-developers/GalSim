Changes from v2.8 to v2.9
=========================

This version includes a massive update to the roman module, bringing it current with the
latest reference data and handling of aberrations, focal plane geometry, pupil plane mask, etc.
This overhaul included a number of API changes to the galsim.roman module, so users of that
module should check the below list of changes to see how they may need to modify their code.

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
- The new ``galsim_download_roman`` executable has a couple extra dependencies beyond
  what standard GalSim uses. To install those use ``pip install galsim[roman]``.


Roman Module API Changes
------------------------

- Stopped including the various roman data files with GalSim. Instead, you now need to
  run ``galsim_download_roman`` to get all the Roman reference data needed for the
  various functions in ``galsim.roman``. You will get an error trying to run most
  ``galsim.roman`` functions if you haven't run the downloader first.
- Changed the reference wavelength for the ``extra_aberrations`` option of `roman.getPSF`
  to the band's effective wavelength, rather than 1293 nm for all bands, which should usually
  be a more sensible choice. To convert code using the previous convention, multiply the
  old coefficients by ``1293 / roman.getBandpass(bandpass).effective_wavelength``.
- Changed `roman.getPSF` to require a named Roman filter. Historical names such as ``H158``
  and STPSF names such as ``F158`` are both accepted. The old values of ``long`` or ``short``
  are no longer allowed.
- Changed how `roman.getWCS` handles the position angle. We now use the Roman-standard
  meaning of the position angle of the telescope's +V3 axis at the boresight. This is
  called ``telescope_PA`` and it replaces ``PA`` and ``PA_is_FPA`` options.
- Changed `roman.getSkyLevel` to require a sky position.
- galsim.roman.max_sun_angle is now an Angle, not a value in degrees.


Roman Module Updates
--------------------

- Updated the pupil planes to the latest reference data, which now include a 5x5 grid
  of masks across each SCA. If you are using pupil_bin >= 2, it will now use the mask
  for the point closest to the requested image position. The full resolution pupil masks
  are only available at the SCA center, so for pupil_bin=1, it will use the appropriate
  image for the SCA, but it will not include the spatial variation across the SCA.
- Updated the aberrations to the latest reference data, which again are provided in a
  5x5 grid on each SCA for imaging bands. For these, we interpolate the coefficients across
  the image using a thin plate spline. Prism and grism only have 5 points, so those use a
  quadratic.
- Updated the WCS to use the latest WCS solution stored in CRDS. This will automatically
  get updated by ``galsim_download_roman`` whenever there is a newer WCS in CRDS.
- Updated the Roman bandpass throughputs to the latest curves from STPSF.
- Updated the sky background files to use spectra from the STScI Roman Background Tool.
  It includes zodiacal light, galactic emission, and cosmic infrared background (CIB).
- Added an optional ``SCA`` parameter to `roman.getBandpass`, `roman.getBandpasses` and
  `roman.applyIPC` to get the correct data for the given SCA. Omitting ``SCA`` uses the
  focal-plane mean in each case.
- Changed the ``RomanSCA`` config image type to automatically use the correct
  bandpass and IPC kernel for its SCA.


Other API Changes
-----------------

- Changed image flips and rotations, such as `Image.flip_ud`, to preserve the existing wcs
  rather than set it to None in the returned image. You should be careful with anything other
  than a PixelScale, but for a simple pixel scale, this is likely the expected behavior of
  these routines, so this could be considered a bug fix. But since the old behavior was
  correctly documented, this is technically an API change.

- Added warnings when the automatic n_photons calculation for photon shooting is potentially
  problematic, either because positive and negative fluxes cancel or because the resulting
  photon array would require a very large amount of memory. (#1352)

Performance Improvements
------------------------

- Use the true center of generated and imported pupil plane masks rather than the integer
  center. For even-sized images, this led to a small asymmetry.
- Removed an unnecessary array copy in some BaseDeviate generate methods. (#1351, #1381)
- Changed the interpolant used by `roman.getPSF` to Lanczos(15), which is significantly more
  accurate than the default Quintic interpolant.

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
- Fixed the way the Roman PSF gets rotated into sky coordinates. (#1377)
