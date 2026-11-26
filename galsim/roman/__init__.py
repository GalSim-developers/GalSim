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
The galsim.roman module, containing information GalSim needs to simulate images for the Roman
Space Telescope.
"""
import json
import os
import numpy as np
from .. import meta_data, Image
from ..utilities import LRU_Cache

# There are a number of constants that are available in GalSim as galsim.roman.*name*.
# These used to be stored directly as attributes, but we now get them directly from the
# STPSF data files and save them in a json file when running galsim_download_roman.
# They are still accessible with the same syntax as before through the magic of __getattr__,
# but the implementation is to read them from the json file.
class RomanConstants:
    """Read the constants installed with the Roman reference data.
    """
    names = ('collecting_area',)

    def __init__(self):
        self._read = LRU_Cache(self._read_file, maxsize=1)

    @staticmethod
    def _read_file(filename):
        try:
            with open(filename) as stream:
                return json.load(stream)
        except FileNotFoundError as error:
            raise FileNotFoundError(
                'Roman constants are missing. Run galsim_download_roman to install them.'
            ) from error

    def get(self, name):
        filename = os.path.join(meta_data.share_dir, 'roman', 'roman_constants.json')
        return self._read(filename)[name]

# A global singleton that is tasked with getting the constants from the json file.
_constants = RomanConstants()

def __getattr__(name):
    if name in _constants.names:
        return _constants.get(name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')

def __dir__():
    return sorted(set(globals()).union(_constants.names))

# Some other attributes that we keep available for making Roman simulations:

gain = 1.0
pixel_scale = 0.11  # arcsec / pixel
diameter = 2.36312  # meters (updated from STPSF/PSFSim)
obscuration = 0.32
exptime = 139.8  # s
dark_current = 0.015 # e-/pix/s
nonlinearity_beta = -6.e-7
reciprocity_alpha = 0.0065
read_noise = 8.5 # e-
n_dithers = 6

# These are from https://roman.gsfc.nasa.gov/science/WFI_technical.html, as of October, 2023
thermal_backgrounds = {'R062': 0.00, # e-/pix/s
                       'Z087': 0.00,
                       'Y106': 0.00,
                       'J129': 0.00,
                       'H158': 0.04,
                       'F184': 0.17,
                       'K213': 4.52,
                       'W146': 0.98,
                       'SNPrism': 0.00,
                       'Grism_0thOrder': 0.00,
                       'Grism_1stOrder': 0.00,
                       }

# Physical pixel size
pixel_scale_mm = 0.01 # mm

# There are actually separate pupil plane files for each SCA, since the view of the pupil
# obscuration is different from different locations on the focal plane. It's also modestly
# wavelength dependent, so there is a different file appropriate for each filter. This file
# is for J129 at the center of SCA2, which is near the center of the focal plane, so in some
# sense it is the most typical example of the pupil mask. If anyone needs a generic pupil
# plane file to use, this one should be fine.
pupil_plane_file = os.path.join(meta_data.share_dir, 'roman',
                                'RST_HighresPupil_F129_WFI02.fits.gz')

# Physical scale in meters per pixel of the above pupil plane at the entrance pupil.
# This value is also given as PIXELSCL in the FITS header.
pupil_plane_scale = 0.001246344926097782

# The separation between long and short waves is historical. Now there are reference files
# for each filter separately, but we preserve the old names in case people were using them.
longwave_bands = ['F184', 'K213']
non_imaging_bands = ['Grism_0thOrder', 'Grism_1stOrder', 'SNPrism']
shortwave_bands = ['R062', 'Z087', 'Y106', 'J129', 'H158', 'W146'] + non_imaging_bands

# The project has changed their official names for the filters over the years. We still keep
# the old names as canonical in our data products, but we allow users to use the new names
# if they prefer.
# This maps the historical names to STPSF's preferred names:
stpsf_filter_name = {
    'R062': 'F062',
    'Z087': 'F087',
    'Y106': 'F106',
    'J129': 'F129',
    'W146': 'F146',
    'H158': 'F158',
    'F184': 'F184',
    'K213': 'F213',
    'Grism_0thOrder': 'Grism0',
    'Grism_1stOrder': 'Grism1',
    'SNPrism': 'Prism'
}
# This maps the STPSF names to the historical names used by GalSim:
galsim_filter_name = {new: old for old, new in stpsf_filter_name.items()}

def normalize_filter(filter):
    """Return the historical name used by GalSim corresponding to the given name, which may
    be either a new STPSF name or already a GalSim name.
    """
    return galsim_filter_name.get(filter, filter)

stray_light_fraction = 0.1

# IPC kernel is unnormalized at first.  We will normalize it.
ipc_kernel = np.array([ [0.001269938, 0.015399776, 0.001199862], \
                        [0.013800177, 1.0, 0.015600367], \
                        [0.001270391, 0.016129619, 0.001200137] ])
ipc_kernel /= np.sum(ipc_kernel)
ipc_kernel = Image(ipc_kernel)

persistence_coefficients = np.array([0.045707683,0.014959818,0.009115737,0.00656769,0.005135571,0.004217028,0.003577534,0.003106601])/100.

# parameters in the fermi model = [ A, x0, dx, a, r, half_well]
# The following parameters are for H4RG-lo, the conservative model for low influence level x.
# The info and implementation can be found in roman_detectors.applyPersistence() and roman_detectors.fermi_linear().
persistence_fermi_parameters = np.array([0.017, 60000., 50000., 0.045, 1., 50000.])

n_sca = 18
n_pix_tot = 4096
n_pix = 4088
jitter_rms = 0.014
charge_diffusion = 0.1

# Maximum allowed angle from the telecope solar panels to the sun in degrees.
max_sun_angle = 36.

from .roman_bandpass import getBandpass, getBandpasses
from .roman_backgrounds import getSkyLevel
from .roman_psfs import getPSF
from .roman_wcs import getWCS, findSCA, allowedPos, bestPA, convertCenter
from .roman_detectors import applyNonlinearity, addReciprocityFailure, applyIPC, applyPersistence, allDetectorEffects, NLfunc
from . import roman_config
