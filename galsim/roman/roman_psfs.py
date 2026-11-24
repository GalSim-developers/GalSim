# Copyright (c) 2012-2026 by the GalSim developers team on GitHub
# https://github.com/GalSim-developers
#
# This file is part of GalSim: The modular galaxy image simulation toolkit.
# https://github.com/GalSim-developers/GalSim
#
# GalSim is free software: redistribution and use in source and binary forms,
# with or without modification, are permitted provided that the following
# conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions, and the disclaimer given in the accompanying LICENSE
#    file.
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions, and the disclaimer given in the documentation
#    and/or other materials provided with the distribution.
#

import numpy as np
import os

from . import pixel_scale_mm
from . import n_pix, n_pix_tot, n_sca
from . import diameter, obscuration
from .roman_bandpass import getBandpass
from . import normalize_filter, stpsf_filter_name

from ..utilities import LRU_Cache
from ..position import PositionD
from ..errors import GalSimValueError, GalSimRangeError, GalSimIncompatibleValuesError
from ..bandpass import Bandpass
from ..angle import degrees
from ..celestial import CelestialCoord
from ..gsparams import GSParams
from ..phase_psf import Aperture
from .. import OpticalPSF, ChromaticOpticalPSF
from .. import meta_data, fits
from ..image import Image


"""
@file roman_psfs.py

Part of the Roman Space Telescope module.  This file includes routines needed to define a realistic
PSF for Roman.
"""

# Prefix for files containing information about Zernikes for each SCA for Cycle 9.
zemax_filepref = "Roman_Cycle-9_WFI_zim_zernikes_082623"
zemax_filesuff = '.txt'
zemax_wavelength = 1293. #nm

def getPSF(SCA, bandpass,
           SCA_pos=None, pupil_bin=4, wcs=None,
           n_waves=None, extra_aberrations=None,
           wavelength=None, gsparams=None,
           logger=None, high_accuracy=None, approximate_struts=None,
           boresight=None, telescope_PA=None, interpolant='lanczos15'):
    """Get a single PSF for Roman ST observations.

    The user must provide the SCA and bandpass; the latter is used when setting up the pupil
    plane configuration and when interpolating chromatic information, if requested.

    This routine carries out quadratic interpolation of the aberrations within a given SCA, based
    on the Roman Cycle 9 specification of the aberrations as a function of focal plane
    position, more specifically from the WebbPSF data files from webbpsf-data-1.2.1.tar.gz
    downloaded from https://webbpsf.readthedocs.io/en/latest/installation.html#data-install.
    The abberation file is webbpsf-data/WFI/wim_zernikes_cycle9.csv.

    The pupil masks use STPSF reference data 2.3.0, installed with ``galsim_download_roman``.
    Each SCA and filter has 25 masks in a 5x5 grid. We select the nearest one to the requested
    SCA_pos for the appropriate filter and SCA.

    The full pupil plane images are 2048 x 2048, which use a lot of memory and are somewhat slow
    to use, so we normally bin them by a factor of 4 (resulting in 512 x 512 images). This
    provides enough detail for most purposes and is much faster to render than using the full pupil
    plane images.  This bin factor is a settable parameter, called ``pupil_bin``.  If you want the
    more accurate, slower calculation using the full images, you can set it to 1. In the other
    direction, using pupil_bin=8 (resulting in a 256 x 256 image) still provides fairly reasonable
    results and is even faster to render.  It is not generally recommended to use higher binning
    than that, as the diffraction spikes will become noticeably degraded.

    At full resolution, the project provides 18 pupil mask images, corresponding to the centers
    of each SCA, for each filter. When pupil_bin=1, these images are used. They also provide
    1024 x 1024 images at 25 positions in each SCA, which track the slight changes in the
    mask as the viewing angle changes. When pupil_bin is 2 or higher, we use the nearest
    mask to the SCA_pos (and only bin them by half as much as requested, so pupil_bin=2 uses
    the full resolution of these smaller images). The full resolution masks come from the
    STPSF 2.2.0 reference data, and the lower resolution masks come from the STPSF 2.3.0
    reference data. Both sets are downloaded by ``galsim_download_roman``.

    .. note::

        This function will cache the aperture calculation, so repeated calls with the same
        SCA and bandpass should be much faster after the first call, as the pupil plane will
        already be loaded.  If you need to clear the cache for memory reasons, you may call::

            galsim.roman.roman_psfs._make_aperture.clear()

        to recover any memory currently being used for this cache.  Of course, subsequent calls to
        `getPSF` will need to rebuild the aperture at that point.

    The PSF that is returned by default will be oriented with respect to the SCA coordinates,
    not world coordinates as is typical in GalSim.  The pupil plane has a fixed orientation
    with respect to the focal plane, so the PSF rotates with the telescope.

    To orient the PSF on the sky, supply a ``wcs``. The local rotation and (if present) reflection
    will be applied, but not any distortion component of the WCS. This means that the distortion
    is correctly applied when drawing the PSF onto an image with the same WCS.

    For real observations, the rotation direction can be improved further by passing
    ``boresight`` and ``telescope_PA``. The latter in particular sets the field rotation
    of the Roman v3 axis at the boresight position. These values are available in Roman
    ASDF data files in ``roman.meta.pointing`` as the values ``ra_v1``, ``dec_v1``, and
    ``pa_v3``::

        boresight = galsim.CelestialCoord(ra_v1 * galsim.degrees, dec_v1 * galsim.degrees)
        psf = galsim.roman.getPSF(
            SCA, bandpass, SCA_pos=image_pos, wcs=wcs, boresight=boresight,
            telescope_PA=pa_v3 * galsim.degrees)

    The calculation takes advantage of the fact that the diffraction limit and aberrations have a
    simple, understood wavelength-dependence.  (The Roman abberation data for Cycle 9 does in fact
    provide aberrations as a function of wavelength, but the deviation from the expected chromatic
    dependence is sub-percent so we neglect it here.) The stored nominal coefficients are in
    waves at 1293 nm, in the entrance pupil frame. The resulting chromatic object can be
    used throughout the selected bandpass. The pupil configuration is specific to that bandpass.

    For applications that require very high accuracy in the modeling of the PSF, with very limited
    aliasing, you may want to lower the folding_threshold in the gsparams.  Otherwise very bright
    stars will show some reflections in the spider pattern and possibly some boxiness at the
    outskirts of the PSF.  Using ``gsparams = GSParams(folding_threshold=2.e-3)`` generally
    provides good results even for very bright (e.g. mag=10) stars.  In these cases, you probably
    also want to reduce ``pupil_bin`` somewhat from the default value of 4.

    By default, no additional aberrations are included above the basic design.  However, users can
    provide an optional keyword ``extra_aberrations`` that will be included on top of those that are
    part of the design.  This should be in the same format as for the ChromaticOpticalPSF class,
    with units of waves at the fiducial wavelength, 1293 nm. Currently, only aberrations up to order
    22 (Noll convention) are simulated.

    .. note::
        The ``extra_aberrations`` coefficients use the same entrance pupil frame as the
        nominal coefficients. They are added directly before propagation, without
        coefficient-sign changes. The resulting PSF is rotated by 180 degrees into the exit
        pupil orientation, which matches the detector frame, before any rotation due to the
        WCS or telescope orientation.

    Jitter and charge diffusion are, by default, not included.  Users who wish to include these can
    find some guidelines for typical length scales of the Gaussians that can represent these
    effects, and convolve the ChromaticOpticalPSF with appropriate achromatic Gaussians.

    The PSFs are always defined assuming the user will specify length scales in arcsec.

    Users may find they do not have to call `getPSF` for all objects in their simulations; for a
    given SCA and position within the SCA, and a given pupil plane configuration and wavelength
    information, it should be possible to reuse the PSFs.

    Parameters:
        SCA:                Single value specifying the SCA for which the PSF should be
                            loaded.
        bandpass:           Single string specifying the bandpass to use when defining the
                            pupil plane configuration and/or interpolation of chromatic PSFs.
                            A named bandpass is required, including when ``wavelength`` is given,
                            since each bandpass has its own pupil masks.
        SCA_pos:            Single galsim.PositionD indicating the position within the SCA
                            for which the PSF should be created. If None, the exact center of
                            the SCA is chosen. This should be given using the normal x,y
                            position in the image using the normal (1,1) origin convention.
                            [default: None]
        pupil_bin:          The binning to apply to the pupil plane image. (See discussion above.)
                            [default: 4]
        wcs:                The image WCS used to orient the PSF in world coordinates. With no
                            attitude information, only its local rotation and reflection are
                            used. With ``boresight`` and ``telescope_PA``, it must be celestial
                            and is used only to find the sky position at ``SCA_pos``.
                            [default: None, which retains the science-image orientation]
        n_waves:            Number of wavelengths to use for setting up interpolation of the
                            chromatic PSF objects, which can lead to much faster image
                            rendering.  If None, then no interpolation is used. Note that
                            users who want to interpolate can always set up the interpolation
                            later on even if they do not do so when calling `getPSF`.
                            [default: None]
        extra_aberrations:  Array of extra aberrations to include in the PSF model, on top of
                            those that are part of the Roman design.  These should be
                            provided in units of waves at the fiducial wavelength of 1293 nm,
                            as an array of length 23 with entries 4 through 22 corresponding
                            to defocus through the 22nd Zernike in the Noll convention.
                            The pupil axes are the original Project axes, shared with the
                            nominal coefficients, as described above.
                            [default: None]
        wavelength:         An option to get an achromatic PSF for a single wavelength, for
                            users who do not care about chromaticity of the PSF.  If None,
                            then the fully chromatic PSF is returned.  Alternatively the user
                            should supply either (a) a wavelength in nanometers, and they
                            will get an achromatic PSF for that wavelength, or (b) a bandpass
                            object, in which case they will get an achromatic PSF at the
                            effective wavelength of that bandpass.  [default: False]
        gsparams:           An optional GSParams argument.  See the docstring for GSParams
                            for details. [default: None]
        boresight:          Telescope boresight as a `CelestialCoord`. [default: None]
        telescope_PA:       Position angle of the telescope V3 axis at ``boresight``, measured
                            from celestial north toward east, as a `galsim.Angle`. [default: None]
        interpolant:        Interpolant instance or string to pass to `OpticalPSF`.
                            [default: 'lanczos15']

    Returns:
        A single PSF object (either a ChromaticOpticalPSF or an OpticalPSF depending on the
        inputs).

    """

    # Deprecated options
    if bandpass == 'W149':
        from ..deprecated import depr
        depr('W149', 2.5, 'W146', 'Note: this is to match current Roman filter naming schemes')
        bandpass = 'W146'
    if high_accuracy:
        if approximate_struts:
            from ..deprecated import depr
            depr('high_accuracy=True,approximate_struts=True', 2.3,
                 'pupil_bin=4, gsparams=galsim.GSParams(folding_threshold=2.e-3)',
                 'Note: this is not actually equivalent to the old behavior, but it should '
                 'be both faster and more accurate than the corresponding PSF in v2.2.')
            # Set folding_threshold 2.5x smaller than default.
            gsparams = GSParams.check(gsparams, folding_threshold=2.e-3)
            pupil_bin = 4
        else:
            from ..deprecated import depr
            depr('high_accuracy=True', 2.3,
                 'pupil_bin=1, gsparams=galsim.GSParams(folding_threshold=2.e-3)',
                 'Note: this is not actually equivalent to the old behavior, but it should '
                 'be both faster and more accurate than the corresponding PSF in v2.2.')
            # Set folding_threshold 2.5x smaller than default.
            gsparams = GSParams.check(gsparams, folding_threshold=2.e-3)
            pupil_bin = 1
    elif approximate_struts:
        from ..deprecated import depr
        depr('approximate_struts=True', 2.3, 'pupil_bin=8',
             'Note: this is not actually equivalent to the old behavior, but it should '
             'be both faster and more accurate than the corresponding PSF in v2.2.')
        pupil_bin = 8
    elif approximate_struts is False or high_accuracy is False:
        # If they are explicitly given, rather than default (None), then trigger this.
        from ..deprecated import depr
        depr('approximate_struts=False, high_accuracy=False', 2.3, 'pupil_bin=4',
             'Note: this is not actually equivalent to the old behavior, but it should '
             'be both faster and more accurate than the corresponding PSF in v2.2.')
        pupil_bin = 4

    if SCA <= 0 or SCA > n_sca:
        raise GalSimRangeError("Invalid SCA.", SCA, 1, n_sca)

    # SCA_pos: if None, then all should just be center of the SCA.
    if SCA_pos is None:
        SCA_pos = PositionD((n_pix+1)/2, (n_pix+1)/2)

    # Parse the bandpasses to see which pupil plane image is needed
    bandpass = normalize_filter(bandpass)
    if bandpass not in stpsf_filter_name:
        raise GalSimValueError("A named Roman bandpass is required.", bandpass,
                               list(stpsf_filter_name))

    if not isinstance(wavelength, (Bandpass, float, type(None))):
        raise TypeError("wavelength should either be a Bandpass, float, or None.")

    # Attitude information must include both boresight and telescope_PA.
    if (boresight is None) != (telescope_PA is None):
        raise GalSimIncompatibleValuesError(
            "boresight and telescope_PA must be supplied together",
            boresight=boresight, telescope_PA=telescope_PA)

    # Now call _get_single_PSF().
    psf = _get_single_PSF(SCA, bandpass, SCA_pos, pupil_bin,
                          n_waves, extra_aberrations, wavelength,
                          gsparams, interpolant)

    if boresight is not None:
        # The boresight direction is what Roman defines as the V1 axis.
        # V3 is a fixed direction perpendicular to this. It is normal to the Solar Array
        # Sun Shield. Also called OBS +Z in the spacecraft coordinates.
        # The telescope_PA is defined as the rotation angle between +V3 and North, where the
        # sign is defined as sweeping from North towards East to the +V3 axis.
        # The raw PSF we have now is oriented so "up" is -60 degrees from the V3 direction.
        # So we need to rotate the PSF by approximately (telescope_PA - 60) degrees.
        # Approximately, because the direction towards north varies across the focal plane.
        # That is the angle to use at the boresight. In general, we need the direction of the
        # V3 axis and find the local rotation angle at the given source position.

        # Determine the V3 direction. We need it to be 90 degrees away from boresight and
        # telescope_PA degrees rotated from local north.
        # The Postel projection has this cool property that it preserves the angular distance
        # from the origin, so if we set a point at 90 degrees from the origin in (u,v) at the
        # correct angle from North (+v direction), then deprojecting with Postel will give us
        # the CelestialCoord with the correct direction at a right angle to the boresight.
        # Projected u increases towards west, so its eastward component has a minus sign.
        sin_pa, cos_pa = telescope_PA.sincos()
        v3 = boresight.deproject(-90*degrees*sin_pa, 90*degrees*cos_pa, projection='postel')

        # Now measure the direction of V3 relative to local north at the source to get the
        # correct rotation at the source position.
        sky_pos = wcs.toWorld(SCA_pos)
        north = CelestialCoord(0*degrees, 90*degrees)
        theta = sky_pos.angleBetween(north, v3)
        psf = psf.rotate(theta - 60*degrees)
    elif wcs is not None:
        # Without an explicit rotation angle from telescope_PA, we can get a good approximation
        # to the correct rotation and possible reflection from the WCS directly. We don't want
        # to apply the distortion, since that's real and needs to get applied when drawing, but
        # we can use the orthogonal part of the jacobian to orient the PSF nearly correctly.
        _, _, theta, flip = wcs.jacobian(image_pos=SCA_pos).getDecomposition()
        if flip:
            psf = psf.transform(0, 1, 1, 0)
        psf = psf.rotate(theta)

    return psf

def __make_aperture(SCA, pupil_band, pupil_number, pupil_bin, wave, gsparams):
    directory = os.path.join(meta_data.share_dir, 'roman')
    if pupil_bin == 1:
        filename = os.path.join(directory, f'RST_HighresPupil_{pupil_band}_WFI{SCA:02d}.fits.gz')
        if not os.path.isfile(filename):
            raise FileNotFoundError(
                'Roman high-resolution pupil data are not installed at %s. '
                'Run galsim_download_roman to download and install them.' % filename)
        pupil_plane_im = fits.read(filename, read_header=True)
        pupil_plane_im.scale = pupil_plane_im.header['PIXELSCL']
    else:
        filename = os.path.join(directory, f'Roman_pupils_{pupil_band}_SCA{SCA:02d}.npz')
        if not os.path.isfile(filename):
            raise FileNotFoundError(
                'Roman pupil data are not installed at %s. Run galsim_download_roman '
                'to download and install them.' % filename)
        with np.load(filename) as data:
            pupil_plane_im = Image(data[f'pupil_{pupil_number}'], dtype=np.float32,
                                   scale=data['pupil_plane_scale'].item())
        # Keep pupil_bin relative to the original 2048-pixel grid.
        if pupil_bin % 2 == 0:
            # Even values are simple. Just bin by pupil_bin/2
            if pupil_bin > 2:
                pupil_plane_im = pupil_plane_im.bin(pupil_bin//2, pupil_bin//2)
        else:
            # Not sure if anyone uses odd pupil_bin, but just in case, we continue to
            # support it, even on the smaller images. It means we need to subsample the bins
            # first and then bin by the full pupil_bin
            pupil_plane_im = pupil_plane_im.subsample(2,2)
            pupil_plane_im = pupil_plane_im.bin(pupil_bin, pupil_bin)

    # This aperture is in terms of the entrance pupil orientation, which is also the frame
    # the project uses to define the aberrations. We'll keep everything in this orientation
    # and then rotate to the exit pupil coordinates at the end of _get_single_PSF.
    aper = Aperture(lam=wave, diam=diameter,
                    obscuration=obscuration,
                    pupil_plane_im=pupil_plane_im,
                    gsparams=gsparams)
    return aper

# Usually a given run will only need one or a few different apertures for repeated getPSF calls.
# So cache those apertures here to avoid having to remake them.
_make_aperture = LRU_Cache(__make_aperture)

def _get_single_PSF(SCA, bandpass, SCA_pos, pupil_bin,
                    n_waves, extra_aberrations, wavelength,
                    gsparams, interpolant):
    """Routine for making a single PSF.  This gets called by `getPSF` after it parses all the
       options that were passed in.  Users will not directly interact with this routine.
    """
    if wavelength is None:
        wave = zemax_wavelength
    elif isinstance(wavelength, Bandpass):
        wave = wavelength = wavelength.effective_wavelength
    else:
        wave = wavelength

    # All parameters relevant to the aperture.  We may be able to use a cached version.
    pupil_band = stpsf_filter_name[bandpass]
    if pupil_band.startswith('Grism'):
        pupil_band = 'Grism'
    if pupil_bin == 1:
        # The high-resolution mask is fixed at the SCA center, so positions share a cache entry.
        pupil_number = 13
    else:
        # Match STPSF's nearest point on its ideal 5x5 science-pixel grid. Convert the
        # one-based GalSim coordinates to zero-based pixels; grism orders share pupils.
        # Off-detector queries use the nearest edge pupil.
        column = int(np.clip(np.rint(4*(n_pix_tot-SCA_pos.x+1)/n_pix_tot), 0, 4))
        # Round the one-based row as STPSF does; moving +1 outside changes half-to-even ties.
        row = int(np.clip(np.rint(4*(SCA_pos.y-1)/n_pix_tot+1), 1, 5))
        pupil_number = column*5+row
    aper = _make_aperture(SCA, pupil_band, pupil_number, pupil_bin, wave, gsparams)

    # Start reading in the aberrations for that SCA
    aberrations, x_pos, y_pos = _read_aberrations(SCA)
    # Interpolate using the center and four corner values.
    use_aberrations = _interp_aberrations(aberrations, x_pos, y_pos, SCA_pos)

    if extra_aberrations is not None:
        use_aberrations[:len(extra_aberrations)] += extra_aberrations
    # We don't want to use piston, tip, or tilt aberrations.  The former doesn't affect the
    # appearance of the PSF, and the latter cause centroid shifts.  So, we set the first 4
    # numbers (corresponding to a place-holder, piston, tip, and tilt) to zero.
    use_aberrations[0:4] = 0.

    # Now set up the PSF, including the option to interpolate over waves
    if wavelength is None:
        PSF = ChromaticOpticalPSF(lam=zemax_wavelength,
                                  diam=diameter, aberrations=use_aberrations,
                                  aper=aper, gsparams=gsparams, interpolant=interpolant)
        if n_waves is not None:
            # To decide the range of wavelengths to use, check the bandpass.
            bp = getBandpass(bandpass)
            PSF = PSF.interpolate(waves=np.linspace(bp.blue_limit, bp.red_limit, n_waves),
                                  oversample_fac=1.5)
    else:
        tmp_aberrations = use_aberrations * zemax_wavelength / wavelength
        PSF = OpticalPSF(lam=wavelength, diam=diameter,
                         aberrations=tmp_aberrations,
                         aper=aper, gsparams=gsparams, interpolant=interpolant)

    # The project's pupil plane mask and aberrations are all defined in terms of the entrance
    # pupil. We need to rotate this by 180 degrees into the exit pupil coordinates, which
    # matches the detector frame.
    # cf. https://stpsf.readthedocs.io/en/stable/STPSF_Roman_Pupil_Orientation.html
    # Fourier propagation commutes with this rotation, so transform the completed PSF.
    return PSF.transform(-1, 0, 0, -1)

def _read_aberrations(SCA):
    """
    This is a helper routine that reads in aberrations for a particular SCA and wavelength (given as
    galsim.roman.roman_psfs.zemax_wavelength) from stored files, and returns them along with the
    field positions. The returned coefficients use the entrance pupil frame.

    Parameters:
        SCA:        The identifier for the SCA, from 1-18.

    Returns:
        NumPy arrays containing the aberrations, and x and y field positions.
    """
    # Construct filename.
    sca_str = '_%02d'%SCA
    infile = os.path.join(meta_data.share_dir, 'roman',
                          zemax_filepref + sca_str + zemax_filesuff)

    # Read in data.
    dat = np.loadtxt(infile)
    # Put it in the required format: an array of shape (5 field positions, 23 Zernikes),
    # with the first entry in each column empty (Zernike polynomials are 1-indexed so we
    # use entries 1-22).  The units are waves.
    aberrations = np.zeros((5,23))
    aberrations[:,1:] = dat[:,5:]

    # The table's local positions uses the FPA axes rather than the image coordinate
    # (aka science frame). Science pixels have the opposite x direction and the same y direction
    # as the FPA coordinates on every SCA. Also, the positions in the file are relative to the
    # center rather than the corner. We use the GalSim standard convention of one-based
    # coordinates, so the center is at (1+n_pix)/2.
    x = -dat[:,1]/pixel_scale_mm
    y = dat[:,2]/pixel_scale_mm
    x += (n_pix+1)/2
    y += (n_pix+1)/2

    return aberrations, x, y

def _interp_aberrations(aberrations, x_pos, y_pos, SCA_pos):
    """Fit five samples quadratically through Z11 and with bilinear least squares above Z11.

    The input data for Z12+ seem to be significantly noisier than Z4-11, so rather than let
    the fit be fully quadratic through the 5 points (4 corners + center), we instead limit the
    interpolation to bilinear and use the 5 points to get a least-squares fit.
    """
    # Shift to the requested position and scale both coordinates by the field extent.
    # This preserves the polynomial space while keeping the solve well conditioned.
    scale = max(np.ptp(x_pos), np.ptp(y_pos))
    x = (x_pos-SCA_pos.x)/scale
    y = (y_pos-SCA_pos.y)/scale
    basis = np.array([np.ones(5), x, y, x*y, x*x+y*y])

    # For Z4-11, do the full fit.
    # Each column is the basis at one sample. At the requested position, x=y=0,
    # so solve for weights whose basis values are [1, 0, 0, 0, 0].
    weights = np.linalg.solve(basis, [1., 0., 0., 0., 0.])
    low_coeff = weights @ aberrations[:,:12]

    # For Z12+, do a least squares fit.
    # Omit the final row of the basis matrix.
    # The value at x=y=0 is the constant coefficient of the fit, so take the first
    # row of the returned solution.
    high_coeff = np.linalg.lstsq(basis[:4].T, aberrations[:,12:], rcond=None)[0][0]

    return np.concatenate((low_coeff, high_coeff))
