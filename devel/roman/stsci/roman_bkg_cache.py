# Adapted from the STScI Roman Notebooks project. See the adjacent LICENSE.
# Specifically, this function was adapted from read_bkg_data_from_url in this notebook:
# https://github.com/spacetelescope/roman_notebooks/blob/72d774376ab93c66176744dabb63e1bea882d842/notebooks/background_visualization_tool/rbt.py#L153

import numpy as np

# This was their self.sl_abs_nwave
_n_waves = 108

# Fixed header shared by the full reader and the diffuse-only download.
_header_dtype = np.dtype([
    ('pix_ra', '<f8'),
    ('pix_dec', '<f8'),
    ('upos', [('x', '<f8'), ('y', '<f8'), ('z', '<f8')]),
    ('nonzodi_bg', ('<f8', _n_waves)),
])

# We need this in download_roman to read the right length of header data.
bkg_header_size = _header_dtype.itemsize

# date_map has 366 entries: -1 for invalid, >=0 for valid mapping
_calendar_dtype = np.dtype(('<i4', 366))
_daily_dtype = np.dtype([
    ('zodi_bg', ('<f8', _n_waves)),
    ('stray_light_bg', ('<f8', _n_waves)),  # unused for Roman
])

# Both readers use this helper.
def _read_header(stream):
    return np.frombuffer(stream.read(bkg_header_size), dtype=_header_dtype, count=1)[0]


def read_diffuse_bkg_data(stream):
    """Read the time-independent background spectrum from the cache header.

    This includes both galactic emission and cosmic infrared background (CIB), which
    the STSci code calls simply non-zodiacal background.
    """
    return _read_header(stream)['nonzodi_bg']


def read_zodiacal_bkg_data(stream):
    """Read one Roman background file (.bin), parse it into arrays, and return a structured dict.

    The cache file with the background data is a raw binary file without really any metadata.
    We follow the function read_bkg_data_from_url in the STSci notebook mentioned above
    to understand the structure of the file.

    It has a header with the position and non-zodiacal spectrum, then some calendar
    data that is used to tell when that position on the sky is visible by the Roman telescope.
    Then the zodiacal light spectrum.
    """
    # For ease of testing, we open the url in the calling code, rather than here.
    # The original function opened the url in this function.

    # Read the header data
    header = _read_header(stream)

    # Then the calendar data.
    # Initial "calendar" are the day-of-year indices with data
    # (sun-angle constraints are already encoded in the cache date_map)
    date_map = np.frombuffer(stream.read(_calendar_dtype.itemsize), dtype=_calendar_dtype,
                             count=1)[0]
    calendar = np.flatnonzero(date_map >= 0)

    # Map from calendar (day-of-year) to the sequential index space in zodi_sl_bgs
    # The file packs only valid days sequentially; the mapping is via date_map
    packed_index = date_map[calendar]  # guaranteed >= 0 for valid days

    # Extract zodi on the valid packed indices
    zodi_sl_bgs = np.frombuffer(stream.read(), dtype=_daily_dtype)
    zodi_bgs = zodi_sl_bgs['zodi_bg'][packed_index]

    # The original function also combines these into a single total spectrum including
    # separately-loaded thermal background.
    # We do the thermal background separately, so we skip that step here.

    return {
        'calendar': calendar,
        'ra': header['pix_ra'],
        'dec': header['pix_dec'],
        'zodi_bg': zodi_bgs,
    }
