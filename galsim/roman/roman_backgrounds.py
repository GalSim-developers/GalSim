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
"""
@file roman_backgrounds.py

Part of the Roman Space Telescope module.  This file includes any routines needed to define the
background level, for which the main contribution is zodiacal light.
"""

import numpy as np
import os

from .. import degrees, LookupTable, SED
from .. import GalSimValueError
from .. import meta_data
from ..utilities import LRU_Cache


def _read_bkg_spectra(filename):
    if not os.path.isfile(filename):
        raise FileNotFoundError(
            'Roman sky background data are missing. Run galsim_download_roman to install them.')
    return dict(np.load(filename))

_read_bkg_spectra = LRU_Cache(_read_bkg_spectra, maxsize=1)


def _interpolate_spectrum(axes, spectra, position):
    # Linear interpolation between the nearest points in each axis.
    # Zodiacal light has 3 axes: ecliptic (lat, long) plus solar_offset), while diffuse
    # light has 2: galactic (lat, long). So we write this generically for n axes.
    right_indices = [min(len(axis)-1, np.searchsorted(axis, value, side='right'))
                     for axis, value in zip(axes, position)]
    # result starts as an array with 2-elements along each axis.
    # Interpolate each in turn to get down to the final spectrum, which is a 1d array.
    result = spectra[tuple(slice(i-1, i+1) for i in right_indices)]
    for axis, value, i in zip(axes, position, right_indices):
        fraction = (value-axis[i-1]) / (axis[i]-axis[i-1])
        result = (1-fraction)*result[0] + fraction*result[1]
    return result


def getSkyLevel(bandpass, world_pos, exptime=None, epoch=2025, date=None):
    """
    Get the expected astronomical sky background for a Roman ST observation.

    The calculation interpolates spectra from the STScI Roman Background Tool. Zodiacal light
    varies with the pointing and the position of the Sun on the observation date. Galactic
    emission and the cosmic infrared background depend only on the sky position.
    This function requires that ``galsim_download_roman`` has been run to download and
    install the spectra in the GalSim ``share`` directory.

    The spectrum is integrated through the supplied ``bandpass`` and scaled by
    ``galsim.roman.collecting_area`` and the exposure time. For Roman bandpasses, the
    throughput includes detector quantum efficiency, so the result is in e-/arcsec^2.
    Multiply the result by the pixel area to get e-/pix, or use `BaseWCS.makeSkyImage`
    to account for the changing pixel area across a distorted detector.

    If the requested position is invalid for the given date (because it is pointing too much
    either toward or away from the Sun), this function will raise a GalSimValueError.

    Parameters:
        bandpass:   A Bandpass object.
        world_pos:  The sky position, given as a CelestialCoord object, at which to evaluate
                    the background spectrum.
        exptime:    Exposure time in seconds.  If None, use the default Roman exposure time.
                    [default: None]
        epoch:      The epoch to be used for estimating the obliquity of the ecliptic when
                    converting ``world_pos`` to ecliptic coordinates.  This keyword is only used
                    if ``date`` is None, otherwise ``date`` is used to determine the ``epoch``.
                    [default: 2025]
        date:       The date of the observation, provided as a python datetime object. If None,
                    assume the target's ecliptic longitude is 90 degrees ahead of the Sun's.
                    [default: None]

    Returns:
        the expected sky level in e-/arcsec^2.
    """
    from . import collecting_area
    from . import exptime as default_exptime

    if exptime is None:
        exptime = default_exptime

    if date is None:
        solar_offset = 90.*degrees
    else:
        epoch = date.year
        solar_offset, _ = world_pos.ecliptic(epoch=epoch, date=date)
    longitude, latitude = world_pos.ecliptic(epoch=epoch)

    filename = os.path.join(meta_data.share_dir, 'roman', 'Roman_sky_spectra.npz')
    data = _read_bkg_spectra(filename)
    zodiacal_axes = (data['longitudes'], data['latitudes'], data['solar_offsets'])
    zodiacal_position = (longitude.deg % 360, latitude.deg, solar_offset.deg)

    if date is not None:
        # The data include a map of the valid range of solar_offset as a function of
        # latitude and longitude. It's not really another "spectrum", but it interpolates
        # the same way, so we can use the existing _interpolate_spectrum function to get
        # the allowed range.
        coverage = _interpolate_spectrum(zodiacal_axes[:2], data['zodiacal_coverage'],
                                        zodiacal_position[:2])
        # Different limits for toward vs away from the sun.
        lower, upper = coverage[0 if solar_offset.deg < 0 else 1]
        if not lower <= solar_offset.deg <= upper:
            raise GalSimValueError(
                "This pointing is invalid on this date. No available zodiacal light spectrum",
                (world_pos, date))

    flux_density = _interpolate_spectrum(zodiacal_axes, data['zodiacal_spectra'], zodiacal_position)

    galactic_lon, galactic_lat = world_pos.galactic()
    galactic_position = (galactic_lon.deg % 360, galactic_lat.deg)
    diffuse_axes = (data['galactic_longitudes'], data['galactic_latitudes'])
    diffuse_log_spectrum = _interpolate_spectrum(diffuse_axes, data['diffuse_log_spectra'],
                                                 galactic_position)
    # Both spectra taper to zero at the first wavelength.
    flux_density[1:] += np.exp(diffuse_log_spectrum)
    sky = SED(LookupTable(data['wavelengths'], flux_density, interpolant='linear'),
              wave_type='nm', flux_type='fnu')

    # The flux includes gain, so it is in e-/s/cm^2/arcsec^2
    # Multiply by area and exptime to get e-/arcsec^2
    return sky.calculateFlux(bandpass) * collecting_area * exptime
