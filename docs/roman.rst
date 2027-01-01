
The Roman Space Telescope Module
################################

The galsim.roman module contains information and functionality that can be used to simulate
images for the Roman Space Telescope.  Some of the functionality is specific to Roman per se, but
some of the routines are more generically simulating aspects of the HgCdTe detectors, which will
be used on Roman.  These routines might therefore be useful for simulating observations from
other telescopes that will use these detectors.

The demo script demo13.py illustrates the use of most of this functionality.

.. note::
    To use this module, you must separately ``import galsim.roman``.  These functions are
    not automatically imported when you ``import galsim``.


Downloading the Roman PSF data
==============================

The Roman module uses a lot of official data that comes from the Roman project at
Space Telescope. Specifically, the STPSF data files described in the STPSF documentation:
https://stpsf.readthedocs.io/en/latest/installation.html
Rather than include these files in the galsim repo, we let users download them if they want.
If you try to do something in galsim.roman that needs these data, you will get an error
instructing you to call::

    galsim_download_roman

This downloads the necessary data from a number of locations including the official
STPSF reference data archive, CRDS, as well as a few other urls. It then converts the
data into formats that GalSim needs and saves the final converted files in the GalSim
share directory (in a subdirectory called ``roman``).
Running the command again checks the installed files and updates them as needed.
Use ``--force`` to reinstall the current versions if any files are missing or corrupted.

This script has a couple extra dependencies that are not required for normal galsim usage,
but are required to convert the Roman CRDS distortion maps to GalSim WCS objects.
You can install these extra dependencies with ``pip install "galsim[roman]"``.

We are currently using version 2.3.0 of the STPSF reference files, along with the
higher-resolution central pupil masks from version 2.2.0. If these versions of the data
have already been downloaded locally, you can use them directly with::

    galsim_download_roman --stpsf-2.3-dir /path/to/stpsf-data-2.3.0 \
                          --stpsf-2.2-dir /path/to/stpsf-data-2.2.0

This will still do the necessary conversions, but it won't download anything for
the data that comes from these archives. (It will still check CRDS and other urls
and download those data as needed.) If either directory is missing or empty, the command
will offer to download the data and save it there, which may be easier than downloading
and unpacking the tarball manually.

Run::

    galsim_download_roman --help

to see the other available options.


Module-level Attributes
=======================

There are a number of attributes of the ``galsim.roman`` module, which define some numerical
parameters related to the Roman geometry.  Some of these parameters relate to the entire
wide-field imager.  Others, especially the return values of the functions to get the
PSF and WCS, are specific to each SCA (Sensor Chip Assembly, the equivalent of a chip for an optical
CCD) and therefore are indexed based on the SCA.  All SCA-related arrays are 1-indexed, i.e., the
entry with index 0 is None and the entries from 1 to n_sca are the relevant ones.  This is
consistent with diagrams and so on provided by the Roman project, which are 1-indexed.

The NIR detectors that will be used for Roman have a different photon detection process from CCDs.
In particular, the photon detection process begins with charge generation.  However, instead of
being read out along columns (as for CCDs), they are read directly from each pixel.  Moreover, the
actual quantity that is measured is technically not charge, but rather voltage.  The charge is
inferred based on the capacitance.  To use a common language with that for CCDs, we will often refer
to quantities measured in units of e-/pixel, but for some detector non-idealities, it is important
to keep in mind that it is voltage that is sensed.

Many of these constants require running ``galsim_download_roman`` before they will be
accessible. See `Downloading the Roman PSF data` for details.

gain
    The gain for all SCAs (sensor chip assemblies) is expected to be the roughly the same,
    and we currently have no information about how different they will be, so this is a
    single value rather than a list of values.  Once the actual detectors exist and have been
    characterized, it might be updated to be a dict with entries for each SCA.

pixel_scale
    The pixel scale in units of arcsec/pixel.  This value is approximate and does not
    include effects like distortion, which are included in the WCS.

diameter
    The telescope diameter in meters.

obscuration
    The linear obscuration of the telescope, expressed as a fraction of the diameter.
    This is an approximate estimate based on the real pupil plane images. We don't use
    this number for anything in normal operations, but it is available if you want to
    make an approximate analytic pupil plane rather than use the provided images.

collecting_area
    The actual collecting area after accounting for obscuration, struts, etc. in
        units of cm^2.

exptime
    The typical exposure time in units of seconds.  The number that is stored is for a
    single dither.  Each location within the survey will be observed with a total of 5-7
    dithers across 2 epochs.

n_dithers
    The number of dithers per filter (typically 5-7, so this is currently 6 as a
    reasonable effective average).

dark_current
    The dark current in units of e-/pix/s.

nonlinearity_beta
    The coefficient of the (counts)^2 term in the detector nonlinearity
    function.  This will not ordinarily be accessed directly by users; instead,
    it will be accessed by the convenience function in this module that defines
    the nonlinearity function as counts_out = counts_in + beta*counts_in^2.
    Alternatively users can use the `galsim.roman.applyNonlinearity` routine,
    which already knows about the expected form of the nonlinearity in the
    detectors.

reciprocity_alpha
    The normalization factor that determines the effect of reciprocity failure
    of the detectors for a given exposure time.  Alternatively, users can use
    the `galsim.roman.addReciprocityFailure` routine, which knows about this
    normalization factor already, and allows users to choose an exposure time or
    use the default Roman exposure time.

read_noise
    A total of 8.5e-.  This comes from 20 e- per correlated double sampling (CDS) and a
    5 e- floor, so the CDS read noise dominates.  The source of CDS read noise is the
    noise introduced when subtracting a single pair of reads; this can be reduced by
    averaging over multiple reads.  Also, this read_noise value might be reduced
    based on improved behavior of newer detectors which have lower CDS noise.

thermal_backgrounds
    The thermal backgrounds (in units of e-/pix/s) are from NASA's WFI imaging
    background table. The thermal backgrounds
    depend on the band, so this is not a single number; instead, it's a
    dictionary that is accessed by the name of the optical band, e.g.,
    ``galsim.roman.thermal_backgrounds['F184']`` (where the names of the
    bandpasses can be obtained using the `getBandpasses` routine described
    below).
    Note: The rates for the prism and grism are set to zero, since we could not find
    any published values for those elements.

pupil_plane_file
    The appropriate pupil plane image to use for the Roman PSF varies across the focal
    plane, since the view of the struts and the pupil obscuration is different from different
    locations in the field of view. The project supplies a 5x5 grid of pupil plane images
    for each band and SCA. When using `galsim.roman.getPSF`, we use the plane for the
    appropriate band and SCA, picking the image for the nearest grid point to the requested
    SCA position.

    However, we have historically provided a representative pupil plane file that people
    can use if they just want a single generic pupil plane for some purpose. This file
    is the pupil plane for the J129 filter at the center of SCA 2, near the center of the
    WFC field.

pupil_plane_scale
    The pixel scale in meters per pixel for the image in pupil_plane_file. This value is also
    available as PIXELSCL in the FITS header of the pupil plane file.

stray_light_fraction
    The fraction of the sky background that is allowed to contribute as stray
    light.  Currently this is required to be <10% of the background due to
    zodiacal light, so its value is set to 0.1 (assuming a worst-case).  This
    could be used to get a total background including stray light.

ipc_kernel
    The 3x3 focal-plane mean kernel for interpixel capacitance (IPC). To apply a
    detector-specific kernel, supply ``SCA`` to `galsim.roman.applyIPC`.

persistence_coefficients
    The retention fraction of the previous eight exposures in a simple,
    linear model for persistence.

persistence_fermi_params
    The parameters in the fermi persistence model.

n_sca
    The number of SCAs in the focal plane.

n_pix_tot
    Each SCA has n_pix_tot x n_pix_tot pixels.

n_pix
    The number of pixels that are actively used.  The 4 outer rows and columns will be
    attached internally to capacitors rather than to detector pixels, and used to monitor
    bias voltage drifts.  Thus, images seen by users will be n_pix x n_pix.

jitter_rms
    The worst-case RMS jitter per axis for Roman in the current design (reality
            will likely be much better than this).  Units: arcsec.

charge_diffusion
    The per-axis sigma to use for a Gaussian representing charge diffusion for
    Roman.  Units: pixels.

max_sun_angle
    The maximum allowed angle from the telescope solar panels to the sun as a `galsim.Angle`.
    The telescope normally tries to aim near 90 degrees from the sun, so the solar panels
    on the side of the telescope aim towards the sun. We use this to check if an observation
    is allowed for a given date.

For example, to get the gain value, use galsim.roman.gain.  Most numbers related to the nature of
the detectors are subject to change as further lab tests are done.

Roman Functions
===============

This module also contains the following routines:

`galsim.roman.getBandpasses`
    A utility to get a dictionary containing galsim.Bandpass objects for each of
    the Roman imaging bandpasses, which by default have AB zeropoints given using
    the GalSim zeropoint convention (see `getBandpasses` docstring for more details).

`galsim.roman.getSkyLevel`
    A utility to find the expected sky level due to zodiacal light at a given
    position, in a given band.

`galsim.roman.applyNonlinearity`
    A routine to apply detector nonlinearity of the type expected for Roman.

`galsim.roman.addReciprocityFailure`
    A routine to include the effects of reciprocity failure in images at
    the level expected for Roman.

`galsim.roman.applyIPC`
    A routine to incorporate the effects of interpixel capacitance in Roman images.

`galsim.roman.applyPersistence`
    A routine to incorporate the effects of persistence - the residual images
    from earlier exposures after resetting.

`galsim.roman.allDetectorEffects`
    A routine to add all sources of noise and all (implemented) detector
    effects to an image containing astronomical objects plus background.  In
    principle, users can simply use this routine instead of separately using
    the various routines like `galsim.roman.applyNonlinearity`.

`galsim.roman.getPSF`
    A routine to get a chromatic representation of the PSF in a single SCA.

`galsim.roman.getWCS`
    A routine to get the WCS for each SCA in the focal plane, for a given target RA, dec,
    and orientation angle.

`galsim.roman.findSCA`
    A routine that can take the WCS from `getWCS` and some sky position, and indicate in
    which SCA that position can be found, optionally including half of the gaps between
    SCAs (to identify positions that are in the focal plane array but in the gap between SCAs).

`galsim.roman.allowedPos`
    A routine to check whether Roman is allowed to look at a given position on a
    given date, given the constraints on orientation with respect to the sun.

`galsim.roman.bestPA`
    A routine to calculate the best observatory orientation angle for Roman when looking
    at a given position on a given date.

Another routine that may be necessary is `galsim.utilities.interleaveImages`.
The Roman PSFs at native Roman pixel scale are undersampled. A Nyquist-sampled PSF image can be
obtained by a two-step process:

    1. Call the `galsim.roman.getPSF` routine and convolve the PSF with the Roman pixel response
       to get the effective PSF.
    2. Draw the effective PSF onto an Image using drawImage routine, with a pixel scale lesser
       than the native pixel scale (using the 'method=no_pixel' option).

However, if pixel-level effects such as nonlinearity and interpixel capacitance must be applied to
the PSF images, then they must drawn at the native pixel scale. A Nyquist-sampled PSF image can be
obtained in such cases by generating multiple images with offsets (a dither sequence) and then
combining them using `galsim.utilities.interleaveImages`.


.. autofunction:: galsim.roman.getBandpasses

.. autofunction:: galsim.roman.getSkyLevel

.. autofunction:: galsim.roman.getPSF

.. autofunction:: galsim.roman.getWCS

.. autofunction:: galsim.roman.findSCA

.. autofunction:: galsim.roman.allowedPos

.. autofunction:: galsim.roman.bestPA

.. autofunction:: galsim.roman.convertCenter

.. autofunction:: galsim.roman.applyNonlinearity

.. autofunction:: galsim.roman.addReciprocityFailure

.. autofunction:: galsim.roman.applyIPC

.. autofunction:: galsim.roman.applyPersistence

.. autofunction:: galsim.roman.allDetectorEffects

