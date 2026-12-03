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

"""Build the Roman sky-spectra asset for galsim_download_roman.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime
import hashlib
import logging
from pathlib import Path
import socket
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

import coord
import numpy as np

from stsci.roman_bkg_cache import bkg_header_size, read_diffuse_bkg_data, read_zodiacal_bkg_data


CACHE_URL = 'https://archive.stsci.edu/missions/roman/simulations/straylight/sl_cache'


def bkg_cache_pixel(sky_pos):
    """Return the index of the HEALPix pixel corresponding to the given CelestialCoord,
    assuming RING ordering with nside=128.

    Rather than add either healpy or astropy-healpix for this one function, we implement
    this ourselves. The formulae implemented here follow Górski et al. (2005), Sections 5.1–5.3,
    which describe the ring numbering and how to compute the correct pixel for a given
    RA/Dec. cf. https://arxiv.org/pdf/astro-ph/0409513

    For comparison, the equivalent calculation in ``healpy`` or ``astropy-healpix`` would
    be the following, which give nearly identical values as our implementation.

    .. code-block:: python

        import healpy
        import astropy.units as u
        import astropy_healpix

        ra, dec = sky_pos.ra.deg, sky_pos.dec.deg
        healpy.ang2pix(128, ra, dec, nest=False, lonlat=True)
        astropy_healpix.lonlat_to_healpix(ra*u.deg, dec*u.deg, 128, order='ring')
    """
    nside = 128
    z = sky_pos.dec.sin()
    longitude = sky_pos.ra.deg % 360 / 90
    ncap = 2*nside*(nside-1)
    npix = 12*nside**2
    if abs(z) <= 2/3:
        # Count rings and pixels from the start of the equatorial zone.
        ascending = int(nside*(0.5+longitude-0.75*z))
        descending = int(nside*(0.5+longitude+0.75*z))
        ring = nside+1+ascending-descending
        shift = 1-ring%2
        pixel = (ascending+descending-nside+shift+1)//2
        return ncap+(ring-1)*4*nside+pixel%(4*nside)

    # In the polar caps, the number of pixels per ring decreases toward the pole.
    quadrant_fraction = longitude % 1
    ring_scale = nside*np.sqrt(3*(1-abs(z)))
    ring = int(quadrant_fraction*ring_scale)+int((1-quadrant_fraction)*ring_scale)+1
    pixel = int(longitude*ring)
    if z > 0:
        return 2*ring*(ring-1)+pixel
    return npix-2*ring*(ring+1)+pixel


def resample_sky_spectra(offsets, spectra, target_offsets, periodic):
    """Resample the spectra and return the covered range on each side of the Sun.
    """
    if periodic:
        resampled = np.column_stack([np.interp(target_offsets, offsets, flux, period=360)
                                     for flux in spectra.T])
        return resampled, np.array([[-180., 0.], [0., 180.]])
    else:
        # np.interp requires non-periodic samples to be sorted
        order = np.argsort(offsets)
        offsets, spectra = offsets[order], spectra[order]

        # Interpolate the two sides separately. Beyond each sampled range,
        # np.interp holds the spectrum at the nearest endpoint.
        resampled = []
        coverage = []
        for side, samples in ((target_offsets < 0, offsets < 0),
                              (target_offsets >= 0, offsets >= 0)):
            side_offsets = offsets[samples]
            resampled.append(np.column_stack([
                np.interp(target_offsets[side], side_offsets, flux)
                for flux in spectra[samples].T]))

            # Keep track of the allowed range of solar offsets for this location.
            # The sorted offsets array currently has the valid values, so the min/max
            # give the allowed range.
            # We add a margin of about 1 extra day on each side to make sure we don't
            # error out when the pointing is just barely allowed, but falls outside the
            # range we have from the calendar values.
            # The Sun moves about 1 degree per day, so add 1 degree at each end.
            coverage.append([side_offsets[0]-1., side_offsets[-1]+1.])
        return np.concatenate(resampled), np.array(coverage)


def build_sky_spectra(output_file, logger):
    """Build the zodiacal and diffuse spectra from the STScI Roman background cache.
    """

    # The NASA observatory specs here:
    # https://science.nasa.gov/mission/roman-space-telescope/observatory-technical/#telescope-parameters
    # include the line:
    #     Allowed pitch angle range: 54-126 degrees (0 degrees = towards the Sun; 180 degrees =
    #     away from the Sun)
    # This implies a max_sun_angle of the solar panels to the sun of 36 degrees.
    # (I couldn't find a more authoritative place to get this number, so rather than download
    # anything, I just set it explicitly here.)
    max_sun_angle = 36

    logger.info('Sampling the STScI Roman sky background cache')
    # The spectra in the cache only go down to 500 nm, but R062 extends a little lower
    # than this (472 nm). We follow the STScI Roman Background Tool's linear taper
    # to zero at 410 nm all the bandpasses are fully covered by the spectrum. The remaining
    # 21 points are the cache samples up to 2500 nm.
    wavelengths = np.concatenate(([410.], np.linspace(500., 2500., 21)))
    n_waves = len(wavelengths)-1  # the number of samples we get from the cache.

    # The zodiacal light doesn't vary much in ecliptic longitude, but it varies a lot with
    # ecliptic latitude. Consequently, we use pretty coarse sampling in lon, but small steps
    # in lat, especially near the ecliptic (lat < 5 deg).
    longitudes = np.arange(0., 360., 45.)
    latitudes = np.arange(-90., 91.1, 2.5)
    latitudes = np.union1d(latitudes, np.arange(-5., 5.1, 0.5))

    # The cache gives daily spectra, with different valid days at each sky position.
    # To make it easier for getSkyLevel to interpolate the grid for a given observation time,
    # we resample them onto a shared grid in terms of the angle to the sun in longitude.
    # A 2-degree grid gives a reasonable data size and showed no loss of accuracy vs using
    # the full original daily table.
    solar_offsets = np.arange(-180., 181., 2.)

    # Interpret cache day 0 as midnight UTC on January 1 of the J2000 reference year.
    start_date = datetime.datetime(2000, 1, 1)
    sun = [coord.util.sun_position_ecliptic(start_date+datetime.timedelta(days=i))
           for i in range(366)]
    # Map each (longitude, latitude) grid point to its STScI HEALPix cache index.
    zodiacal_pixel_grid = np.array([
        [bkg_cache_pixel(coord.CelestialCoord.from_ecliptic(lon*coord.degrees, lat*coord.degrees))
         for lat in latitudes]
        for lon in longitudes
    ])
    zodiacal_pixels = np.unique(zodiacal_pixel_grid)

    # Sample Galactic emission and the CIB every 3.75 degrees in longitude.
    # Use 0.5-degree latitude spacing within 10 degrees of the plane and 5 degrees elsewhere.
    galactic_longitudes = np.arange(0., 360., 3.75)
    galactic_latitudes = np.union1d(np.arange(-90., 91., 5.), np.arange(-10., 10.1, 0.5))
    diffuse_pixel_grid = np.array([
        [bkg_cache_pixel(coord.CelestialCoord.from_galactic(lon*coord.degrees, lat*coord.degrees))
         for lat in galactic_latitudes]
        for lon in galactic_longitudes
    ])
    diffuse_pixels = np.unique(diffuse_pixel_grid)

    def resample_zodiacal(sky_pos, calendar, flux):
        # Use the actual cache pixel center to convert each valid day to a signed
        # longitude offset from the Sun in [-180, 180) degrees.
        lon, _ = sky_pos.ecliptic(epoch=2000)
        offsets = np.array([(lon-sun[day]).wrap().deg for day in calendar])
        periodic = len(calendar) == len(sun)
        return resample_sky_spectra(offsets, flux[:, :n_waves], solar_offsets, periodic)

    def cache_pixel_url(pixel):
        return f'{CACHE_URL}/{pixel//100:04d}/sl_pix_{pixel:06d}.bin'

    def read_from_url(request, read_data):
        # The url reads sometimes timeout, even with 60 seconds each, probably due to the
        # large number of requests we need to make. Before letting them fail, we retry
        # any initial failures up to 2 additional times.
        url = request.full_url if isinstance(request, Request) else request
        attempts = 3
        for attempt in range(1, attempts+1):
            try:
                with urlopen(request, timeout=60) as stream:
                    return read_data(stream)
            except (TimeoutError, socket.gaierror, URLError) as error:
                reason = error.reason if isinstance(error, URLError) else error
                if not isinstance(reason, (TimeoutError, socket.gaierror)):
                    raise
                if attempt == attempts:
                    raise OSError(f'Could not download {url} after {attempt} attempts: '
                                  f'{reason}') from error
                logger.warning('Could not download %s (%s). Retrying (%d/%d).',
                               url, reason, attempt+1, attempts)
                time.sleep(attempt)

    # We use very different spatial sampling around the sky for the zodiacal light and the
    # diffuse background. The former has finer sampling along the ecliptic, while the latter
    # has finer sampling along the galactic plane. Therefore, we have different download
    # functions for the two components, so we only read the data we need from the pixels
    # in each set, which are largely disjoint.
    def download_zodiacal(pixel):
        data = read_from_url(cache_pixel_url(pixel), read_zodiacal_bkg_data)
        sky_pos = coord.CelestialCoord(data['ra']*coord.degrees, data['dec']*coord.degrees)
        return resample_zodiacal(sky_pos, data['calendar'], data['zodi_bg'])

    def download_diffuse(pixel):
        # The diffuse spectrum is in the header, ahead of the daily data.
        # This limits the network traffic to just that initial data chunk.
        request = Request(cache_pixel_url(pixel), headers={'Range': f'bytes=0-{bkg_header_size-1}'})
        return read_from_url(request, read_diffuse_bkg_data)[:n_waves]

    # These files total about 277 MB (mostly the zodiacal light), but there are thousands of
    # requests, since the diffuse spectral data are spread across so many different files.
    # Download in parallel to reduce the impact of latency in these requests.
    # With 8 workers on my laptop, the time dropped from about 11 minutes to 1.5 minutes.
    with ThreadPoolExecutor(max_workers=8) as pool:
        zodiacal_by_pixel = dict(zip(zodiacal_pixels, pool.map(download_zodiacal, zodiacal_pixels)))
        diffuse_by_pixel = dict(zip(diffuse_pixels, pool.map(download_diffuse, diffuse_pixels)))

    # getSkyLevel interpolates the zodiacal table over longitude, latitude, and
    # Sun-relative offset. Each grid point along those three axes stores a spectrum.
    shape = (len(longitudes)+1, len(latitudes), len(solar_offsets), len(wavelengths))
    zodiacal_spectra = np.zeros(shape, dtype=np.float32)
    # Store [min, max] for the negative and positive solar offset ranges.
    zodiacal_coverage = np.empty(shape[:2]+(2, 2))
    # zodiacal_pixel_grid indices i,j index longitude and latitude, respectively.
    for i, row in enumerate(zodiacal_pixel_grid):
        for j, pixel_index in enumerate(row):
            # pixel_index is the HEALPix pixel for this long, lat.
            # 1: in the last axis keeps the value 0 for the first wavelength, so we
            # taper to zero at the blue edge.
            zodiacal_spectra[i, j, :, 1:], zodiacal_coverage[i, j] = zodiacal_by_pixel[pixel_index]

    # Duplicate 0 degrees at 360 degrees so the interpolation can cross the seam.
    zodiacal_spectra[-1] = zodiacal_spectra[0]
    zodiacal_coverage[-1] = zodiacal_coverage[0]
    longitudes = np.append(longitudes, 360.)

    # Convert MJy/sr to erg/s/cm^2/Hz/arcsec^2 for the SED.
    flux_density_scale = 1.e-17 / (180*3600/np.pi)**2
    zodiacal_spectra *= flux_density_scale

    # The diffuse table has only Galactic longitude, Galactic latitude, and wavelength.
    diffuse_spectra = np.array([
        [diffuse_by_pixel[pixel] for pixel in row]
        for row in diffuse_pixel_grid
    ])
    diffuse_spectra = np.concatenate((diffuse_spectra, diffuse_spectra[:1]), axis=0)
    galactic_longitudes = np.append(galactic_longitudes, 360.)
    # Interpolating log intensity performed a bit better than linear in terms of rms
    # error for hold-one-out predictions. It causes a small bias for the brightest
    # galactic emission locations, but we don't care about these too much.
    diffuse_log_spectra = np.log(diffuse_spectra * flux_density_scale).astype(np.float32)
    np.savez_compressed(output_file, longitudes=longitudes, latitudes=latitudes,
                        solar_offsets=solar_offsets, wavelengths=wavelengths,
                        zodiacal_spectra=zodiacal_spectra,
                        zodiacal_coverage=zodiacal_coverage,
                        galactic_longitudes=galactic_longitudes,
                        galactic_latitudes=galactic_latitudes,
                        diffuse_log_spectra=diffuse_log_spectra,
                        max_sun_angle=max_sun_angle, source=CACHE_URL)


def test_sky_spectra():
    """Check the accuracy of the converted spectra using synthetic cache pixels.
    """
    from io import BytesIO
    from unittest.mock import patch

    # Use distinct zodiacal and diffuse spectra, both in MJy/sr, to check their
    # units and their placement on the two sky grids.
    zodiacal = np.linspace(1., 5., 21)
    diffuse = np.linspace(2., 6., 21)
    header = np.zeros(5+108, dtype='<f8')
    header[2] = 1.  # Unit direction for RA=Dec=0.
    header[5:26] = diffuse
    bright_header = header.copy()
    bright_header[5:26] *= 2

    # Use the actual visibility windows from the cache pixel that includes (0, 0).
    visible_days = np.concatenate((np.arange(27), np.arange(136, 211), np.arange(321, 366)))
    calendar = np.full(366, -1, dtype='<i4')
    calendar[visible_days] = np.arange(len(visible_days))
    daily = np.zeros((len(visible_days), 2, 108), dtype='<f8')
    daily[:, 0, :21] = zodiacal
    daily[calendar[321], 0, :21] *= 2
    sample = header.tobytes() + calendar.tobytes() + daily.tobytes()
    daily[:, 0, :21] *= 3
    bright_sample = header.tobytes() + calendar.tobytes() + daily.tobytes()

    def open_cache_pixel(request, timeout):
        if isinstance(request, Request):
            # Galactic (0, 0) is HEALPix pixel 146043.
            pixel_header = (bright_header if request.full_url.endswith('/sl_pix_146043.bin')
                            else header)
            return BytesIO(pixel_header.tobytes())
        elif request.endswith('/sl_pix_098048.bin'):  # Ecliptic (0, 0).
            return BytesIO(bright_sample)
        else:
            return BytesIO(sample)

    output = BytesIO()
    with patch(__name__ + '.urlopen', side_effect=open_cache_pixel):
        build_sky_spectra(output, logging.getLogger(__name__))
    output.seek(0)

    # The ordinary and bright pixels should give their input spectra in physical
    # flux units, with the zodiacal blue taper and the diffuse log transform.
    # Allow for rounding when the values and unit conversion are stored in float32.
    scale = 1.e-17/(180*3600/np.pi)**2
    with np.load(output) as data:
        np.testing.assert_array_equal(data['wavelengths'],
                                      np.concatenate(([410.], np.arange(500., 2600., 100.))))
        latitude = np.searchsorted(data['latitudes'], 0.)
        offset = np.searchsorted(data['solar_offsets'], -90.)
        spectra = data['zodiacal_spectra']
        np.testing.assert_allclose(spectra[0, 0, offset], np.concatenate(([0.], zodiacal))*scale,
                                   rtol=2.e-7, atol=0)
        np.testing.assert_allclose(spectra[0, latitude, offset],
                                   np.concatenate(([0.], 3*zodiacal))*scale, rtol=2.e-7, atol=0)

        # The coverage extends one degree past the first and last samples in each window.
        start_date = datetime.datetime(2000, 1, 1)
        boundary_days = [[210, 136], [26, 321]]
        expected = [[(-coord.util.sun_position_ecliptic(
            start_date+datetime.timedelta(days=day))).wrap().deg for day in side]
            for side in boundary_days]
        expected = np.array(expected) + [-1., 1.]
        np.testing.assert_allclose(data['zodiacal_coverage'][0, latitude], expected)
        np.testing.assert_array_equal(data['zodiacal_coverage'][-1],
                                      data['zodiacal_coverage'][0])

        # Beyond the first November sample, keep that day's spectrum.
        offset = np.searchsorted(data['solar_offsets'], 126.)
        np.testing.assert_allclose(spectra[0, latitude, offset],
                                   np.concatenate(([0.], 6*zodiacal))*scale, rtol=2.e-7, atol=0)

        # The diffuse spectra are stored in log flux units.
        latitude = np.searchsorted(data['galactic_latitudes'], 0.)
        log_spectra = data['diffuse_log_spectra']
        np.testing.assert_allclose(log_spectra[0, 0], np.log(diffuse*scale))
        np.testing.assert_allclose(log_spectra[0, latitude], np.log(2*diffuse*scale))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_file', nargs='?', type=Path, default=Path('Roman_sky_spectra.npz'),
                        help='Output NPZ file [default: %(default)s]')
    parser.add_argument('--test', action='store_true', help='Run the offline accuracy checks')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    if args.test:
        test_sky_spectra()
        print('Sky-spectra accuracy checks passed.')
        return
    build_sky_spectra(args.output_file, logging.getLogger(__name__))
    checksum = hashlib.sha256(args.output_file.read_bytes()).hexdigest()
    print(f'{checksum}  {args.output_file}')


if __name__ == '__main__':
    main()
