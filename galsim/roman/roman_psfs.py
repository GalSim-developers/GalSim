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

from . import n_pix, n_pix_tot, n_sca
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

def getPSF(SCA, bandpass,
           SCA_pos=None, pupil_bin=4, wcs=None,
           n_waves=None, extra_aberrations=None,
           wavelength=None, gsparams=None,
           logger=None, high_accuracy=None, approximate_struts=None,
           boresight=None, telescope_PA=None, interpolant='lanczos15',
           _force_stepk=0., _force_maxk=0.):
    """Get a single PSF for Roman ST observations.

    The user must provide the SCA and bandpass; the latter is used when setting up the pupil
    plane configuration and when interpolating chromatic information, if requested.

    For the imaging bands, we fit a lightly smoothed thin-plate spline to the project's
    25 samples (5x5 grid) on each SCA, using all coefficients through Z210. The fits are
    computed when installing the data with ``galsim_download_roman`` and evaluated here.
    The grism and prism only include 5 sample points and coefficients through Z45.
    For those, we fit a quadratic, leaving out the x^2-y^2 term, for all coefficients.
    The coefficients are distributed with STPSF reference data version 2.3.0.
    Its post-SCIPA imaging model is described at
    https://stpsf.readthedocs.io/en/stable/STPSF_Roman_PostSCIPA.html.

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

    There are two possible ways to orient the PSF to sky coordinates. The best method is
    to provide ``boresight`` and ``telescope_PA``, which precisely set the field rotation
    to apply. These values are available in Roman ASDF data files in ``roman.meta.pointing``
    as the values ``ra_v1``, ``dec_v1``, and ``pa_v3``::

        boresight = galsim.CelestialCoord(ra_v1 * galsim.degrees, dec_v1 * galsim.degrees)
        psf = galsim.roman.getPSF(
            SCA, bandpass, SCA_pos=image_pos, wcs=wcs, boresight=boresight,
            telescope_PA=pa_v3 * galsim.degrees)

    If you are using a WCS that comes from the galsim.roman.getWCS() function, then it
    has the boresight and telescope_PA values stored as attributes. You can just provide
    the wcs and it will use the correct values automatically.

    If you don't have a wcs from galsim.roman, and don't know the boresight or telescope_PA,
    then the alternative way to orient the PSF is to just give the wcs that you are going
    to use for drawing. It will pull out the rotation and reflection (if present) and apply
    those.

    The other subtlety with respect to the wcs is that the pupil planes used to make the PSF
    already include distortion. To avoid applying that distortion a second time when drawing
    with the wcs, this routine will extract the distortion in the local wcs and remove it
    for the version of the PSF in sky coordinates. Then drawing with the wcs will reapply
    it once, which is correct.

    The reference files for the aberrations provide values at a range of wavelengths. We
    interpolate these values to the requested wavelength. The nominal coefficients are
    in meters, in the entrance pupil coordinate frame.

    For applications that require very high accuracy in the modeling of the PSF, with very limited
    aliasing, you may want to lower the folding_threshold in the gsparams.  Otherwise very bright
    stars will show some reflections in the spider pattern and possibly some boxiness at the
    outskirts of the PSF.  Using ``gsparams = GSParams(folding_threshold=2.e-3)`` generally
    provides good results even for very bright (e.g. mag=10) stars.  In these cases, you probably
    also want to reduce ``pupil_bin`` somewhat from the default value of 4.

    By default, no additional aberrations are included above the basic design.  However, users can
    provide an optional keyword ``extra_aberrations`` that will be included on top of those that are
    part of the design.  This should be in the same format as for the ChromaticOpticalPSF class,
    with units of waves at the bandpass's effective wavelength. Most bandpasses include aberrations
    through Z210 in the Noll convention; grism and prism include terms through Z45.

    .. note::

        The ``extra_aberrations`` coefficients use the same entrance pupil frame as the
        nominal coefficients. The resulting PSF is rotated by 180 degrees into the exit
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
                            pupil plane configuration, nominal aberrations, and interpolation
                            of chromatic PSFs. A named Roman bandpass is required even when
                            ``wavelength`` is provided.
        SCA_pos:            Single galsim.PositionD indicating the position within the SCA
                            for which the PSF should be created. If None, the exact center of
                            the SCA is chosen. This should be given using the normal x,y
                            position in the image using the normal (1,1) origin convention.
                            [default: None]
        pupil_bin:          The binning to apply to the pupil plane image. (See discussion above.)
                            [default: 4]
        wcs:                The image WCS used to orient the PSF in world coordinates and to
                            remove the telescope distortion when projecting to sky coordinates.
                            If ``boresight`` and ``telescope_PA`` are provided, they are used for
                            the orientation and the wcs is only used for the telescope distortion.
                            [default: None, which retains the science-image orientation]
        n_waves:            Number of wavelengths to use for setting up interpolation of the
                            chromatic PSF objects, which can lead to much faster image
                            rendering.  If None, then no interpolation is used. Note that
                            users who want to interpolate can always set up the interpolation
                            later on even if they do not do so when calling `getPSF`.
                            [default: None]
        extra_aberrations:  Array of extra aberrations to include in the PSF model, on top of
                            those that are part of the Roman design.  These should be
                            provided in units of waves at the effective wavelength of the
                            given band as an array of up to length 211 for imaging bands,
                            or length 46 for non-imaging bands. These are Zernike coefficients
                            up to n=210 or 45 respectively in the Noll convention. Shorter arrays
                            are permitted. [default: None]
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
        _force_stepk:       If positive, use this stepk (in inverse arcseconds) for the underlying
                            OpticalPSF at all wavelengths. [default: 0.]
        _force_maxk:        If positive, use this maxk (in inverse arcseconds) for the underlying
                            OpticalPSF at all wavelengths. [default: 0.]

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

    # If this is a wcs from getWCS(), it has boresight and telescope_PA as attributes,
    # which we can use here.
    if boresight is None and telescope_PA is None:
        boresight = getattr(wcs, 'boresight', None)
        telescope_PA = getattr(wcs, 'telescope_PA', None)

    # Attitude information must include both boresight and telescope_PA.
    if (boresight is None) != (telescope_PA is None):
        raise GalSimIncompatibleValuesError(
            "boresight and telescope_PA must be supplied together",
            boresight=boresight, telescope_PA=telescope_PA)
    if boresight is not None and wcs is None:
        raise GalSimIncompatibleValuesError(
            "wcs is required when supplying boresight and telescope_PA",
            wcs=wcs, boresight=boresight, telescope_PA=telescope_PA)

    # The downloader installs the optical-model data together and writes a completion marker.
    data_dir = os.path.join(meta_data.share_dir, 'roman')
    if not os.path.isfile(os.path.join(data_dir, 'version.txt')):
        raise FileNotFoundError(
            'Roman optical-model data are not installed in %s. Run galsim_download_roman '
            'to download and install.' % data_dir)
    with open(os.path.join(data_dir, 'version.txt')) as stream:
        version = stream.readline().strip()
    if version != '2.3.0 2.2.0':
        raise OSError(
            'Roman optical-model data in %s need updating '
            '(installed: %s; required: 2.3.0 2.2.0). '
            'Run galsim_download_roman to update.' % (data_dir, version))

    # Now call _get_single_PSF().
    psf = _get_single_PSF(SCA, bandpass, SCA_pos, pupil_bin,
                          n_waves, extra_aberrations, wavelength,
                          gsparams, interpolant, _force_stepk, _force_maxk)

    if wcs is not None:
        _, wcs_shear, wcs_theta, flip = wcs.jacobian(image_pos=SCA_pos).getDecomposition()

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
        # to the correct rotation and possible reflection from the WCS directly.
        if flip:
            psf = psf.transform(0, 1, 1, 0)
        psf = psf.rotate(wcs_theta)

    if wcs is not None:
        # The PSF already includes the telescope distortion via the pupil plane masks.
        # We don't want to apply that a second time when drawing. So here, we explicitly
        # remove the telescope distortion for the version in sky coordinates.
        # Careful -- this needs to happen after rotation because of how getDecomposition
        # orders the matrix operations.
        psf = psf.shear(wcs_shear)

    return psf

def __make_aperture(SCA, pupil_band, pupil_number, pupil_bin, wave, gsparams):
    from . import diameter, obscuration

    directory = os.path.join(meta_data.share_dir, 'roman')
    if pupil_bin == 1:
        filename = os.path.join(directory, f'RST_HighresPupil_{pupil_band}_WFI{SCA:02d}.fits.gz')
        pupil_plane_im = fits.read(filename, read_header=True)
        pupil_plane_im.scale = pupil_plane_im.header['PIXELSCL']
    else:
        filename = os.path.join(directory, f'Roman_pupils_{pupil_band}_SCA{SCA:02d}.npz')
        with np.load(filename) as data:
            pupil_plane_im = Image(data[f'pupil_{pupil_number}'], dtype=np.float32,
                                   scale=data['pupil_plane_scale'].item())
        if pupil_bin % 2 == 0:
            # Keep pupil_bin relative to the original 2048-pixel grid.
            # So on these images that are half the size, the bin factor is half as well.
            bin_factor = pupil_bin//2
        else:
            # Not sure if anyone uses odd pupil_bin, but just in case, we continue to
            # support it, even on the smaller images. It means we need to subsample the image
            # into 2x2 sub-pixels first and then bin by the full pupil_bin
            pupil_plane_im = pupil_plane_im.subsample(2, 2)
            bin_factor = pupil_bin
        if bin_factor > 1:
            # One thing to be careful about is that Aperture requires an even-sized image.
            # When pupil_bin isn't a power of 2, the result can be an odd size.
            # So pad the image by a little bit, equally on all sides, to get to a
            # multiple of 2*bin_factor.
            # This preserves the pupil center and gives Aperture an even-sized image.
            size = pupil_plane_im.array.shape[0]
            remainder = size % (2*bin_factor)  # NB. This is always even.
            if remainder > 0:
                padding = (2*bin_factor-remainder)//2
                pupil_plane_im = Image(np.pad(pupil_plane_im.array, padding),
                                       scale=pupil_plane_im.scale)
            pupil_plane_im = pupil_plane_im.bin(bin_factor, bin_factor)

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
                    gsparams, interpolant, _force_stepk, _force_maxk):
    """Routine for making a single PSF.  This gets called by `getPSF` after it parses all the
       options that were passed in.  Users will not directly interact with this routine.
    """
    # All modes use wavelength-dependent coefficients from the STPSF tables.
    interpolants, centers, waves = _read_aberrations(bandpass)
    use_aberrations = _interp_aberrations(interpolants[SCA-1], centers[SCA-1], SCA_pos)

    if wavelength is None:
        wave = waves[len(waves)//2]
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

    if wavelength is None or extra_aberrations is not None:
        bp = getBandpass(bandpass)

    if extra_aberrations is not None:
        # extra_aberrations is given in waves at the bandpass's effective wavelength.
        # Convert this to the optical path difference (OPD) in meters.
        fiducial_wave = bp.effective_wavelength
        use_aberrations[..., :len(extra_aberrations)] += (
            np.asarray(extra_aberrations)*fiducial_wave*1.e-9)

    # We don't want to use piston, tip, or tilt aberrations.  The former doesn't affect the
    # appearance of the PSF, and the latter cause centroid shifts.  So, we set the first 4
    # numbers (corresponding to a place-holder, piston, tip, and tilt) to zero.
    use_aberrations[..., :4] = 0.

    # Now set up the PSF, including the option to interpolate over waves
    if wavelength is None:
        PSF = RomanChromaticPSF(waves, use_aberrations, aper, bp.blue_limit, bp.red_limit,
                                gsparams, interpolant, _force_stepk, _force_maxk)
        if n_waves is not None:
            PSF = PSF.interpolate(waves=np.linspace(bp.blue_limit, bp.red_limit, n_waves),
                                  oversample_fac=1.5)
    else:
        use_aberrations = _interp_wavelength(waves, use_aberrations, wavelength)
        tmp_aberrations = use_aberrations / (wavelength*1.e-9)
        PSF = OpticalPSF(lam=wavelength, diam=aper.diam,
                         aberrations=tmp_aberrations,
                         aper=aper, gsparams=gsparams, interpolant=interpolant,
                         _force_stepk=_force_stepk, _force_maxk=_force_maxk)

    # The project's pupil plane mask and aberrations are all defined in terms of the entrance
    # pupil. We need to rotate this by 180 degrees into the exit pupil coordinates, which
    # matches the detector frame.
    # cf. https://stpsf.readthedocs.io/en/stable/STPSF_Roman_Pupil_Orientation.html
    # Fourier propagation commutes with this rotation, so transform the completed PSF.
    return PSF.transform(-1, 0, 0, -1)


@LRU_Cache
def _read_aberrations(bandpass):
    """Read and cache all SCAs' fitted interpolants, centers, and wavelengths for the
    given bandpass.
    """
    filename = os.path.join(meta_data.share_dir, 'roman',
                            'Roman_postSCIPA_aberrations_%s.npz' % stpsf_filter_name[bandpass])
    with np.load(filename) as data:
        interpolants = data['interpolants']
        centers = (data['positions']-(n_pix+1)/2)/n_pix
        waves = data['waves']
    return interpolants, centers, waves


def _aberration_basis(x, y, centers):
    """Evaluate the interpolation basis for a given location.
    """

    # For imaging bands, we use a thin-plate spline basis:
    #
    #   f(x,y) = sum_i w_i phi(|(x,y)-(x_i,y_i)|) + b0 + bx*x + by*y
    #
    # where phi(r) = r^2 log(r), with phi(0)=0.
    #
    # For prism and grism, we use a quadratic, omitting the x^2-y^2 term:
    #
    #   f(x,y) = [1 x y xy x^2+y^2] w
    #
    # See download_roman._convert_aberrations for more extensive comments.
    if len(centers) == 5:
        return np.stack((np.ones_like(x), x, y, x*y, x*x+y*y), axis=-1)
    else:
        x, y = np.asarray(x), np.asarray(y)
        radius = np.hypot(x[..., None]-centers[:, 0], y[..., None]-centers[:, 1])
        log_radius = np.zeros_like(radius)
        np.log(radius, out=log_radius, where=radius > 0)
        affine = np.stack((np.ones_like(x), x, y), axis=-1)
        return np.concatenate((radius**2*log_radius, affine), axis=-1)


def _interp_aberrations(interpolant, centers, SCA_pos):
    """Evaluate an aberration interpolant at a given position in the SCA.
    """
    x = (SCA_pos.x-(n_pix+1)/2)/n_pix
    y = (SCA_pos.y-(n_pix+1)/2)/n_pix
    basis = _aberration_basis(x, y, centers)
    return np.tensordot(basis, interpolant, axes=1)


def _interp_wavelength(waves, aberrations, wave):
    """Interpolate the aberrations to the given wavelength.
    """
    # Outside the range, use the endpoint.
    # OPD is roughly constant, so this is a reasonable extrapolation and matches what STPSF does.
    if wave <= waves[0]:
        return aberrations[0]
    if wave >= waves[-1]:
        return aberrations[-1]
    # Within the range of provided values, interpolate linearly between the nearest two values.
    index = np.searchsorted(waves, wave)
    fraction = (wave-waves[index-1])/(waves[index]-waves[index-1])
    return (1-fraction)*aberrations[index-1]+fraction*aberrations[index]


class RomanChromaticPSF(ChromaticOpticalPSF):
    """An optical PSF that lets the OPD vary with wavelength according to the given
    tabulated values.
    """
    def __init__(self, waves, aberrations, aper, blue_limit, red_limit,
                 gsparams=None, interpolant='lanczos15', _force_stepk=0., _force_maxk=0.):
        self._waves = np.asarray(waves)
        self._aberrations = np.asarray(aberrations)
        self.blue_limit = float(blue_limit)
        self.red_limit = float(red_limit)
        index = len(self._waves)//2
        wave = self._waves[index]
        nominal = self._aberrations[index]/(wave*1.e-9)
        super().__init__(lam=wave, diam=aper.diam, aberrations=nominal,
                         aper=aper, gsparams=gsparams, interpolant=interpolant,
                         _force_stepk=_force_stepk, _force_maxk=_force_maxk)

    @property
    def wave_list(self):
        return self._waves

    def _get_aberrations(self, wave):
        if not self.blue_limit <= wave <= self.red_limit:
            raise GalSimRangeError("Wavelength is outside the Roman PSF range.", wave,
                                   self.blue_limit, self.red_limit)
        aberrations = _interp_wavelength(self._waves, self._aberrations, wave)
        return aberrations / (wave*1.e-9)

    def __eq__(self, other):
        return (isinstance(other, RomanChromaticPSF) and super().__eq__(other)
                and self.blue_limit == other.blue_limit and self.red_limit == other.red_limit
                and np.array_equal(self._waves, other._waves)
                and np.array_equal(self._aberrations, other._aberrations))

    def __hash__(self):
        return hash((super().__hash__(), tuple(self._waves), tuple(self._aberrations.ravel()),
                     self.blue_limit, self.red_limit))

    def __repr__(self):
        return ('galsim.roman.roman_psfs.RomanChromaticPSF(%r, %r, %r, %r, %r, %r, %r, %r, %r)' %
                (self._waves.tolist(), self._aberrations.tolist(), self._aper,
                 self.blue_limit, self.red_limit, self.gsparams, self.interpolant,
                 self._force_stepk, self._force_maxk))
