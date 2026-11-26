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
@file roman_bandpass.py

Part of the Roman Space Telescope module.  This file includes any routines needed to define the
Roman ST bandpasses.
"""

import numpy as np
import os

from .. import meta_data
from ..errors import GalSimRangeError, GalSimValueError, galsim_warn
from .. import Bandpass, LookupTable

from . import normalize_filter, stpsf_filter_name

def getBandpasses(AB_zeropoint=True, default_thin_trunc=True, include_all_bands=False, bandnames=None,
    SCA=None, **kwargs):
    """Utility to get a dictionary containing the Roman ST bandpasses used for imaging.

    This routine reads in a file containing a list of wavelengths and throughput for all Roman
    bandpasses, and uses the information in the file to create a dictionary. This file is in units
    of effective area (m^2), which includes the nominal mirror size and obscuration in each
    bandpass.  We divide these by the nominal roman.collecting_area, so the bandpass objects
    include both filter transmission losses and the obscuration differences relevant for
    each bandpass.  I.e. you should always use roman.collecting_area for the collecting area
    in any flux calculation, and the bandpass will account for the differences from this.

    In principle it should be possible to replace the version of the file with another one, provided
    that the format obeys the following rules:

    - There is a column called 'Wave', containing the wavelengths in microns.
    - The other columns are labeled by the name of the bandpass.

    The bandpasses can be either truncated or thinned before setting the zero points, by passing in
    the keyword arguments that need to get propagated through to the Bandpass.thin() and/or
    Bandpass.truncate() routines.  Or, if the user wishes to thin and truncate using the defaults
    for those two routines, they can use ``default_thin_trunc=True``.  This option is the default,
    because the stored 'official' versions of the bandpasses cover a wide wavelength range.  So even
    if thinning is not desired, truncation is recommended.

    By default, the routine will set an AB zeropoint (unless ``AB_zeropoint=False``).  The
    zeropoint in GalSim is defined such that the flux is 1 photon/cm^2/sec through the
    bandpass. This differs from an instrumental bandpass, which is typically defined such that the
    flux is 1 photon/sec for that instrument.  The difference between the two can be calculated as
    follows::

        # Shift zeropoint based on effective collecting area in cm^2.
        delta_zp = 2.5 * np.log10(galsim.roman.collecting_area)

    ``delta_zp`` will be a positive number that should be added to the GalSim zeropoints to compare
    with externally calculated instrumental zeropoints.  When using the GalSim zeropoints for
    normalization of fluxes, the ``area`` kwarg to drawImage can be used to get the right
    normalization (giving it the quantity ``galsim.roman.collecting_area``).

    This routine also loads information about sky backgrounds in each filter, to be used by the
    galsim.roman.getSkyLevel() routine.  The sky background information is saved as an attribute in
    each Bandpass object.

    There are some subtle points related to the filter edges, which seem to depend on the field
    angle at some level.  This is more important for the grism than for the imaging, so currently
    this effect is not included in the Roman bandpasses in GalSim.

    The bandpass throughput file is translated from a spreadsheet Roman_effarea_20201130.xlsx at
    https://roman.gsfc.nasa.gov/science/WFI_technical.html.

    Example::

        >>> roman_bandpasses = galsim.roman.getBandpasses()
        >>> f184_bp = roman_bandpasses['F184']

    Parameters:
        AB_zeropoint:       Should the routine set an AB zeropoint before returning the bandpass?
                            If False, then it is up to the user to set a zero point.  [default:
                            True]
        default_thin_trunc: Use the default thinning and truncation options?  Users who wish to
                            use no thinning and truncation of bandpasses, or who want control over
                            the level of thinning and truncation, should have this be False.
                            [default: True]
        include_all_bands:  Should the routine include the non-imaging bands (e.g., grisms)?
                            This does not implement any dispersion physics by itself.
                            There is currently no estimate for the thermal background for these
                            bands and they are set to zero arbitrarily. [default: False]
        bandnames:          Iterable of bandpass names to get. If None, it gets all the imaging
                            bands if ``include_all_bands`` is False, or all bands if
                            ``include_all_bands`` is True.
        SCA:                Detector number (1–18). If None, use the mean of the detector
                            throughputs at each wavelength before truncation and thinning.
                            [default: None]
        **kwargs:           Other kwargs are passed to either `Bandpass.thin` or
                            `Bandpass.truncate` as appropriate.

    @returns A dictionary containing bandpasses for all Roman imaging filters.
    """
    from . import non_imaging_bands, n_sca

    if SCA is not None and (not isinstance(SCA, (int, np.integer)) or not 1 <= SCA <= n_sca):
        raise GalSimRangeError("Invalid SCA.", SCA, 1, n_sca)

    if bandnames is None:
        bandnames = [name for name in stpsf_filter_name
                     if include_all_bands or name not in non_imaging_bands]
    else:
        bandnames = [normalize_filter(name) for name in bandnames]
    if invalid_bandnames := set(bandnames).difference(stpsf_filter_name):
        raise GalSimValueError("Invalid Roman bandpasses requested;",
                               value=invalid_bandnames,
                               allowed_values=stpsf_filter_name,
                               )

    datafile = os.path.join(meta_data.share_dir, "roman", "Roman_throughputs.npz")
    if not os.path.isfile(datafile):
        raise FileNotFoundError(
            'Roman throughput data are missing. Run galsim_download_roman to install them.')

    suffix = '' if SCA is None else f'_{SCA:d}'
    data = np.load(datafile)

    # Read in and manipulate the sky background info.
    sky_file = os.path.join(meta_data.share_dir, "roman", "roman_sky_backgrounds.txt")
    sky_data = np.genfromtxt(sky_file, names=True)
    ecliptic_lat = sky_data['Latitude']
    ecliptic_lon = sky_data['Longitude']

    # Parse kwargs for truncation, thinning, etc., and check for nonsense.
    truncate_kwargs = ['blue_limit', 'red_limit', 'relative_throughput']
    thin_kwargs = ['rel_err', 'trim_zeros', 'preserve_range', 'fast_search']
    tmp_truncate_dict = {}
    tmp_thin_dict = {}
    if default_thin_trunc:
        if len(kwargs) > 0:
            galsim_warn('default_thin_trunc is true, but other arguments have been passed'
                        ' to getBandpasses().  Using the other arguments and ignoring'
                        ' default_thin_trunc.')
            default_thin_trunc = False
    if len(kwargs) > 0:
        for key in list(kwargs.keys()):
            if key in truncate_kwargs:
                tmp_truncate_dict[key] = kwargs.pop(key)
            if key in thin_kwargs:
                tmp_thin_dict[key] = kwargs.pop(key)
        if len(kwargs) != 0:
            raise TypeError("Unknown kwargs: %s"%(' '.join(kwargs.keys())))

    # Set up a dictionary.
    bandpass_dict = {}
    # Loop over the bands.
    for bp_name in bandnames:
        waves, throughput = data[stpsf_filter_name[bp_name]+suffix]
        bp = Bandpass(LookupTable(waves, throughput, interpolant='linear'), wave_type='nm')

        # Use any arguments related to truncation, thinning, etc.
        if len(tmp_truncate_dict) > 0 or default_thin_trunc:
            bp = bp.truncate(**tmp_truncate_dict)
        if len(tmp_thin_dict) > 0 or default_thin_trunc:
            bp = bp.thin(**tmp_thin_dict)

        # Set the zeropoint if requested by the user:
        if AB_zeropoint:
            bp = bp.withZeropoint('AB')

        # Store the sky level information as an attribute.
        bp._ecliptic_lat = ecliptic_lat
        bp._ecliptic_lon = ecliptic_lon
        bp._sky_level = sky_data[bp_name]

        # Add it to the dictionary.
        bp.name = bp_name
        bandpass_dict[bp.name] = bp

    return bandpass_dict

def getBandpass(bandname, AB_zeropoint=True, default_thin_trunc=True, SCA=None, **kwargs):
    """Utility to get a single bandpass from the Roman ST bandpasses used.

    If you need to get more than one bandpass, use `getBandpasses` instead.
    This function just provides a cleaner interface when only one bandpass
    is needed.

    See also `getBandpasses`.

    Parameters:
        bandname:           Name of the bandpass to get.
        AB_zeropoint:       Should the routine set an AB zeropoint before returning the bandpass?
                            If False, then it is up to the user to set a zero point.  [default:
                            True]
        default_thin_trunc: Use the default thinning and truncation options?  Users who wish to
                            use no thinning and truncation of bandpasses, or who want control over
                            the level of thinning and truncation, should have this be False.
                            [default: True]
        SCA:                Detector number, or None for the focal-plane mean. [default: None]
        **kwargs:           Other kwargs are passed to either `Bandpass.thin` or
                            `Bandpass.truncate` as appropriate.

    @returns A Bandpass object for the specified band.
    """
    bandname = normalize_filter(bandname)
    return getBandpasses(AB_zeropoint=AB_zeropoint, default_thin_trunc=default_thin_trunc,
                         bandnames=[bandname], SCA=SCA, **kwargs)[bandname]
