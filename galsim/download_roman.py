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
"""Download and prepare the official Roman optical-model data for GalSim."""

import argparse
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tarfile
from tempfile import TemporaryDirectory

import numpy as np
import coord

from .meta_data import share_dir
from .download_cosmos import query_yes_no, open_url
from .main import make_logger
from ._pyfits import pyfits

# Define the Roman reference data that we will be using.
# We get the data from two different versions, since they no longer ship the high-res
# pupil planes with the 2.3.0 data. So these come from 2.2.0.
# We will download these (if not already downloaded) and convert the data into the
# format that galsim.roman expects.
im_filters = ['F062', 'F087', 'F106', 'F129', 'F146', 'F158', 'F184', 'F213']
spec_filters = ['Grism', 'Prism']
spec_filters_ab = ['GRISM0', 'GRISM1', 'PRISM']  # Aberrations are different for 0th and 1st order
data_info = {
    'stpsf_data': {
        '2.3.0': {
            'url': 'https://stsci.box.com/shared/static/6bddlzcocmty1fsvfgpxrbo2s836z90j.gz',
            'sha256': 'c1bcaacea472b424795ae8b202ade2a330328ee01bc2de1f8d0030a4b14e7431',
            'sources': ['version.txt'] +
                # pupil planes, 25 per sca (not full resolution -- pupil_bin >= 2)
                [f'WFI/pupils/RST_WFI_pupil_{band}_WFI{sca:02d}_allfieldpoints.fits.gz'
                 for  band in im_filters+spec_filters for sca in range(1, 19)] +
                # aberrations at 25 locations per sca
                [f'WFI/aberrations/{band}_25fields_zernike_Z210_multiwavelength.csv'
                 for band in im_filters] +
                [f'WFI/aberrations/{band}_5fields_zernike_Z45_multiwavelength.csv'
                 for band in spec_filters_ab] +
                [f'WFI/filters/WFI{sca:02d}/{band}_throughput.fits'
                 for band in im_filters+spec_filters_ab for sca in range(1, 19)] +
                ['WFI/ipc_kernel_by_det.fits']
        },
        '2.2.0': {
            'url': 'https://stsci.box.com/shared/static/mjst9j056ibf2uph4gxy8qxmi89tjzwk.gz',
            'sha256': 'bbdfbe7c5aa7ee7fdb60efed13720ba3e0619c976b77aa0d63941dd59a4b6a98',
            'sources': ['version.txt'] +
                # pupil planes at full resolution, but only at the centers of the scas.
                [f'WFI/pupils/RST_WIM_Filter_{band}_WFI{sca:02d}.fits.gz'
                 for band in im_filters for sca in range(1, 19)] +
                [f'WFI/pupils/RST_WSM_{spec}_{spec.lower()}_WFI{sca:02d}.fits.gz'
                 for spec in spec_filters for sca in range(1, 19)]
        },
    },
    'sky_data': {
        # Built from the STScI cache by devel/roman/build_sky_spectra.py.
        'tag': 'v2.8.5',
        'sha256': 'ee7eb65d041fb582a2637556df8472b84feda4bcf2fad2eac8294f3371152ecf',
    },
    'technical_data': {
        # The collecting area isn't included in the stpsf data files, but it is derivable from
        # data on the official NASA technical info page.
        'effective_area_url': (
            'https://raw.githubusercontent.com/RomanSpaceTelescope/roman-technical-information/'
            '14a9b0c98b0da723d0f2e4c6277956183c1fdd06/roman_technical_information/data/'
            'WideFieldInstrument/Imaging/EffectiveAreas/Roman_effarea_v8_SCA01_20240301.ecsv'
        ),
        # Thermal backgrounds are from NASA’s Roman WFI Internal thermal backgrounds table,
        # dated June 3, 2024.
        'thermal_background_url': (
            'https://raw.githubusercontent.com/RomanSpaceTelescope/roman-technical-information/'
            '1e751cf2510b3aefc6729225096af84f6004070a/roman_technical_information/data/'
            'WideFieldInstrument/Imaging/Backgrounds/internal_thermal_backgrounds.ecsv'
        ),
    },
    # The convert functions will populate this with our complete list of files installed into
    # the appropriate share/roman directory.
    'filenames': []
}

def convert_aberrations(data_info, output_dir, constants, logger):
    """Convert the data in the csv file to binary npz format.
    """
    from .roman import n_pix
    from .roman.roman_psfs import _aberration_basis

    tables = [(band, 25, 210) for band in im_filters]
    tables += [(band, 5, 45) for band in spec_filters_ab]
    info = data_info['stpsf_data']['2.3.0']
    data_dir = info['data_dir']
    logger.info('Converting Roman aberration tables from %s' % data_dir)
    source_location = str(data_dir.resolve()) if info['dir'] is not None else info['url']
    version = (data_dir/'version.txt').read_text().strip()
    if version != '2.3.0':
        raise ValueError('Expected STPSF data 2.3.0; found %s' % version)
    output_dir.mkdir(parents=True, exist_ok=True)
    for band, n_field, n_zernike in tables:
        source = data_dir/'WFI'/'aberrations'/(
            f'{band}_{n_field}fields_zernike_Z{n_zernike}_multiwavelength.csv')
        with source.open() as stream:
            rows = list(csv.DictReader(stream))
        waves = sorted({float(row['wave']) for row in rows})
        coefficients = np.zeros((18, n_field, len(waves), n_zernike+1))
        positions = np.empty((18, n_field, 2))
        # Group the wavelength samples by SCA
        samples_by_sca = {}
        for row in rows:
            sca = int(row['sca'])
            # The delivered SCI coordinates are zero-based; GalSim uses one-based pixels.
            position = float(row['SCI_X'])+1, float(row['SCI_Y'])+1
            sca_samples = samples_by_sca.setdefault(sca, {})
            sca_samples.setdefault(position, []).append(row)
        # Each SCA has samples at a number of positions. 25 for most bands. 5 for grism/prism.
        # For each one, there are multiple wavelengths.
        for sca, sca_samples in samples_by_sca.items():
            # i indexes the positions of the samples
            for i, (position, sample_rows) in enumerate(sca_samples.items()):
                positions[sca-1, i] = position
                for row in sample_rows:
                    # j indexes the wavelength
                    j = waves.index(float(row['wave']))
                    # Each position/wavelength has an array of Zernike coefficients.
                    coefficients[sca-1, i, j, 1:] = [
                        float(row[f'Z{j}']) for j in range(1, n_zernike+1)]

        # Solve the interpolating functions for each Zernike coefficient using coordinates
        # scaled by the chip width. There is a separate fit for each filter and SCA.
        fit_positions = (positions-(n_pix+1)/2)/n_pix
        interpolants = []
        for samples, sca_positions in zip(coefficients, fit_positions):
            basis = _aberration_basis(sca_positions[:, 0], sca_positions[:, 1], sca_positions)
            values = samples.reshape(len(samples), -1)
            if n_field == 5:
                # The prism and grism only have 5 samples. For these, we use a quadratic fit
                # omitting the x^2-y^2 term.
                solution = np.linalg.lstsq(basis, values, rcond=None)[0]
            else:
                # The rest have 25 samples in a 5x5 grid.
                # We tried a number of interpolation schemes using the total OPD error
                # from holding out one sample at a time and using the rest to predict it.
                # The best in terms of minimum rms OPD prediction error was a thin-plate spline.
                #
                # A thin-plate spline fits a surface like a thin elastic sheet, penalizing
                # bending while leaving an affine surface (a plane) unpenalized. Unlike a
                # typical bicubic spline on a rectangular grid, it uses radial functions
                # centered on the actual sample positions:
                #   f(x,y) = sum_i w_i phi(|(x,y)-(x_i,y_i)|) + b0 + bx*x + by*y,
                # where phi(r) = r^2 log(r), with phi(0)=0. Each sample contributes to
                # the whole surface, without choosing separate spline knots along x and y.
                # The surface has continuous first derivatives everywhere, and the second
                # derivatives are continuous everywhere except at the sample locations where
                # they have logarithmic singularities.
                #
                # Solve for the weights w_i, b_i.
                # The basis returned from _aberration_basis (defined in roman_psfs.py)
                # is [K P], where K contains the radial function evaluated at each point and
                # P has the affine part. The columns of K correspond to the 25 centers around
                # which the radial basis is constructed. The rows are the 25 sample points.
                #
                # The exact equation with no smoothing would be:
                # [K P] [w] = [d]
                #       [b]
                # where d are the values given for the samples at each point.
                #
                # This is only 25 equations for 28 unknowns, so we add three more equations:
                # sum_i w_i = sum_i w_i x_i = sum_i w_i y_i = 0.
                # These are the standard side conditions for a thin-plate spline. Together
                # with the sample equations, they determine the 28 coefficients uniquely.
                #
                # In terms of the matrix equation, this becomes:
                # [K   P] [w] = [d]
                # [P.T 0] [b]   [0]
                #
                # Finally, we add some smoothing by adding a small multiple of I to the
                # upper-left block.
                # [K + sI  P] [w] = [d]
                # [ P.T    0] [b]   [0]
                #
                # This is a regularization that penalizes the total integrated squared curvature
                # in the final surface. Essentially, it allows a tradeoff of small errors at each
                # sample location in exchange for less bending. Formally, it minimizes
                #
                # Sum_i (f(x_i,y_i) - d_i)^2 + s w.T K w
                #
                # The value 0.01 was selected using the held-out total OPD prediction described
                # above.
                # See scipy.interpolate.RBFInterpolator for this system and kernel.
                s = 0.01  # Smoothing amplitude.
                matrix = np.zeros((n_field+3, n_field+3))
                matrix[:n_field] = basis
                matrix[:n_field, :n_field] += s * np.eye(n_field)
                matrix[n_field:, :n_field] = basis[:, -3:].T
                rhs = np.concatenate((values, np.zeros((3, values.shape[1]))))
                solution = np.linalg.solve(matrix, rhs)
            interpolants.append(solution.reshape(len(solution), *samples.shape[1:]))

        band = band.capitalize()
        destination = output_dir/f'Roman_postSCIPA_aberrations_{band}.npz'
        np.savez_compressed(destination, coefficients=coefficients, positions=positions,
                            interpolants=np.array(interpolants), waves=waves, bandpass=band,
                            units='m', data_version=version, source=source_location)
        data_info['filenames'].append(destination.name)


def convert_pupils(data_info, output_dir, constants, logger):
    """Convert the pupil masks to compressed npz files separated by band and sca.
    """
    info = data_info['stpsf_data']['2.3.0']
    data_dir = info['data_dir']
    logger.info('Converting Roman pupil planes from %s' % data_dir)
    source_location = str(data_dir.resolve()) if info['dir'] is not None else info['url']
    version = (data_dir/'version.txt').read_text().strip()
    if version != '2.3.0':
        raise ValueError('Expected STPSF data 2.3.0; found %s' % version)
    output_dir.mkdir(parents=True, exist_ok=True)
    for band in im_filters+spec_filters:
        for sca in range(1, 19):
            source = data_dir/'WFI'/'pupils'/(
                f'RST_WFI_pupil_{band}_WFI{sca:02d}_allfieldpoints.fits.gz')
            with pyfits.open(source) as hdus:
                pupil = hdus[0].data
                scale = hdus[0].header['PUPLSCAL']
                planes = {f'pupil_{number}': plane for number, plane in enumerate(pupil, 1)}
                destination = output_dir/f'Roman_pupils_{band}_SCA{sca:02d}.npz'
                np.savez_compressed(destination, **planes, pupil_plane_scale=scale,
                                    data_version=version, source=source_location)
                data_info['filenames'].append(destination.name)


def convert_highres_pupils(data_info, output_dir, constants, logger):
    """Stage high-resolution pupils with standardized filenames.
    """
    info = data_info['stpsf_data']['2.2.0']
    data_dir = info['data_dir']
    logger.info('Preparing high-resolution Roman pupil planes from %s' % data_dir)
    version = (data_dir/'version.txt').read_text().strip()
    if version != '2.2.0':
        raise ValueError('Expected STPSF data 2.2.0; found %s' % version)
    output_dir.mkdir(parents=True, exist_ok=True)
    for source in info['sources']:
        if source == 'version.txt':
            continue
        name = Path(source).name.replace('RST_WIM_Filter_', 'RST_HighresPupil_')
        name = name.replace('RST_WSM_Prism_prism_', 'RST_HighresPupil_Prism_')
        name = name.replace('RST_WSM_Grism_grism_', 'RST_HighresPupil_Grism_')
        # Preserve reusable input directories; temporary extracted files can be consumed.
        if info['dir'] is None:
            shutil.move(data_dir/source, output_dir/name)
        else:
            shutil.copyfile(data_dir/source, output_dir/name)
        data_info['filenames'].append(name)

    # Make the SCA 2, J129 pupil plane image available as a generic "typical" pupil plane.
    # This is mostly for backwards compatibility in case people have been using this attribute.
    name = 'RST_HighresPupil_F129_WFI02.fits.gz'
    pupil, header = pyfits.getdata(output_dir/name, header=True)
    constants['pupil_plane_file'] = name
    constants['diameter'] = header['ENTRANCE PUPIL DIAMETER X']/1000  # mm to m
    # Physical scale in meters per pixel of the above pupil plane at the entrance pupil.
    # This value is also given as PIXELSCL in the FITS header.
    constants['pupil_plane_scale'] = header['PIXELSCL']

    # Estimate the obscuration from this pupil plane mask.
    # This is another historical constant we have made available in the galsim.roman modules.
    # It's not really used for anything important. We always use the real pupil plane mask
    # for making the PSF.
    # We sample a bunch of angles in 6 sectors to avoid the struts, and find the diameter of
    # the central obscuration and the diameter of the illuminated region. The ratio of these
    # averages is the reported obscuration.
    center = (pupil.shape[0]-1)/2
    r = np.arange(pupil.shape[0]//2)
    angles = np.deg2rad(np.concatenate((np.arange(26, 42), np.arange(83, 99),
                                        np.arange(141, 157))))
    angles = np.concatenate((angles, angles+np.pi))
    first_light = []
    last_light = []
    for angle in angles:
        x = np.rint(center + np.cos(angle)*r).astype(int)
        y = np.rint(center + np.sin(angle)*r).astype(int)
        illuminated_radii = r[pupil[y, x] > 0.5]
        # Place each edge halfway between its adjacent dark and illuminated samples.
        first_light.append(illuminated_radii[0] - 0.5)
        last_light.append(illuminated_radii[-1] + 0.5)
    obscuration = np.mean(first_light)/np.mean(last_light)
    # Only 3 decimal places to not imply this is a super precise number.
    # It varies by more than that much among different bands and SCAs.
    # In particular, it is quite a bit larger for F and K bands (~0.39 vs ~0.32 on RZYJK).
    constants['obscuration'] = round(obscuration, 3)


def convert_throughputs(data_info, output_dir, constants, logger):
    """Store the detector throughput information and derive their collecting-area normalization.
    """
    info = data_info['stpsf_data']['2.3.0']
    source_dir = info['data_dir']/'WFI'/'filters'
    logger.info('Converting Roman throughputs from %s' % source_dir)
    bands = {}
    for band in im_filters+spec_filters_ab:
        # The provided filter curves have wavelength in Angstroms and dimensionless throughput
        # (not the effective area that they used to provide in m^2).
        data = [pyfits.getdata(source_dir/f'WFI{sca:02d}'/f'{band}_throughput.fits', 1)
                for sca in range(1, 19)]
        band = band.capitalize()
        for sca, sca_data in enumerate(data, 1):
            bands[f'{band}_{sca}'] = np.vstack(
                [sca_data['WAVELENGTH']/10, sca_data['THROUGHPUT']])

        # We also compute a single mean throughput curve for when users don't provide an SCA
        # to getBandpasses(). The provided curves don't quite all have the same wavelength range
        # so we align them all to a common range by padding zeros at the ends where necessary
        # (and some interior zeros for GRISM0).
        waves = np.unique(np.concatenate([samples['WAVELENGTH'] for samples in data]))
        throughputs = [np.interp(waves, samples['WAVELENGTH'], samples['THROUGHPUT'],
                                 left=0, right=0) for samples in data]
        bands[band] = np.vstack([waves/10, np.mean(throughputs, axis=0)])
    destination = output_dir/'Roman_throughputs.npz'
    np.savez_compressed(destination, **bands)
    data_info['filenames'].append(destination.name)

    # They don't seem to provide the effective collecting area anywhere, so we calculate it
    # by comparing one of the throughput curves to the effective area curve they provide as
    # part of their technical information. I verified that all bands and all SCAs give the
    # same ratio, so the choice of F158, SCA 1 is arbitrary.
    url = data_info['technical_data']['effective_area_url']
    logger.info('Reading the Roman effective-area reference from %s' % url)
    with open_url(url, logger) as stream:
        rows = (line.decode('ascii') for line in stream if not line.startswith(b'#'))
        reference = np.genfromtxt(rows, delimiter=',', names=True)
    waves, throughput = bands['F158_1']
    # On this page, the wavelengths are in um, not A or nm. Go figure.
    # The units of the effective area are m^2.
    effective_area = np.interp(waves/1000, reference['Wave'], reference['F158'])
    peak = np.argmax(throughput)
    area = effective_area[peak]/throughput[peak]
    # Sanity check that the two curves agree after accounting for this factor.
    if not area > 0 or not np.allclose(effective_area, area*throughput, rtol=1.e-10, atol=1.e-12):
        raise ValueError('The SCA 1 F158 throughput and effective-area tables disagree.')
    # Save this in cm^2 to match our documented API.
    constants['collecting_area'] = round(area*1.e4, 6)


def convert_ipc(data_info, output_dir, constants, logger):
    """Install the IPC kernels for each SCA and store their mean in the Roman constants.
    """
    from .roman import n_sca

    source = data_info['stpsf_data']['2.3.0']['data_dir']/'WFI'/'ipc_kernel_by_det.fits'
    logger.info('Converting Roman IPC kernels from %s', source)
    with pyfits.open(source) as hdus:
        kernels = np.array([hdus[f'WFI{sca:02d}'].data for sca in range(1, n_sca+1)],
                           dtype=float)
    # STPSF convolves the image with these kernels. Image.applyIPC expects weights
    # for the neighbors contributing to each output pixel, so reverse both axes.
    kernels = kernels[:, ::-1, ::-1]
    kernels /= kernels.sum(axis=(1, 2), keepdims=True)
    filename = output_dir/'Roman_ipc_kernels.npz'
    np.savez_compressed(filename, kernels=kernels)
    data_info['filenames'].append(filename.name)

    # We have historically had a single kernel in the galsim.roman namespace.
    # Use the mean kernel over all the SCAs for that.
    # Normal usage uses the per-SCA kernel in the above file.
    constants['ipc_kernel'] = kernels.mean(axis=0).tolist()


def convert_sky_backgrounds(data_info, output_dir, constants, logger):
    """Stage the prebuilt sky spectra and collect the background constants.
    """
    from .roman import non_imaging_bands, normalize_filter

    source = data_info['sky_data']['source']
    with np.load(source) as data:
        constants['max_sun_angle'] = data['max_sun_angle'].item()
    shutil.move(source, output_dir/source.name)
    data_info['filenames'].append(source.name)

    # The thermal background comes from a different url.
    # These are just a single number for each band, which we store in the constants file.
    url = data_info['technical_data']['thermal_background_url']
    logger.info('Reading Roman thermal background rates from %s' % url)
    with open_url(url, logger) as stream:
        lines = (line.decode('ascii') for line in stream
                 if line.strip() and not line.startswith(b'#'))
        rows = csv.DictReader(lines, skipinitialspace=True)
        rates = {normalize_filter(row['filter']): float(row['rate']) for row in rows}
    # The imaging table supplies no rate for the prism or grism.
    rates.update(dict.fromkeys(non_imaging_bands, 0.))
    constants['thermal_backgrounds'] = rates


def _crds_distortion_map(context):
    """Resolve the name of the Roman WFI distortion map, reusing cached CRDS mappings.
    """
    from crds.client import api
    from crds.core import rmap

    pipeline = api.dump_mappings(context, mappings=[context])[context]
    instrument = rmap.load_mapping(pipeline).selector['WFI']
    instrument = api.dump_mappings(context, mappings=[instrument])[instrument]
    distortion_map = rmap.load_mapping(instrument).selector.get('DISTORTION', 'N/A')
    if distortion_map == 'N/A':
        raise ValueError(f'CRDS context {context} has no WFI distortion map.')
    return distortion_map


def _measure_sca_gaps(sca_wcs, n_pix, constants):
    # For each neighboring pair, map each facing edge midpoint into the other
    # detector's pixels. We average the gap measurement from the two directions,
    # And also average over all SCA pairs that are relevant.
    # The horizontal gaps all have (roughly) the same size, but the vertical gaps for
    # the top row are wider than the ones on the bottom, so average these separately.

    from .position import PositionD

    # First SCA in each column, in science +x order.
    columns = (16, 13, 10, 1, 4, 7)
    horizontal_gaps = []
    top_vertical_gaps = []
    bottom_vertical_gaps = []
    low, high, mid = 0.5, n_pix+0.5, (n_pix+1)/2

    # Measure the mean horizontal gap
    for left, right in zip(columns, columns[1:]):
        for row in range(3):
            a, b = sca_wcs[left+row], sca_wcs[right+row]
            gap_from_left = a.toImage(b.toWorld(PositionD(low, mid))).x - high
            gap_from_right = low - b.toImage(a.toWorld(PositionD(high, mid))).x
            horizontal_gaps.append((gap_from_left + gap_from_right)/2)
    mean_horizontal = np.mean(horizontal_gaps)

    # Measure the mean vertical gaps
    for top in columns:
        a, b, c = sca_wcs[top], sca_wcs[top+1], sca_wcs[top+2]
        gap_from_above = low - a.toImage(b.toWorld(PositionD(mid, high))).y
        gap_from_below = b.toImage(a.toWorld(PositionD(mid, low))).y - high
        top_vertical_gaps.append((gap_from_above + gap_from_below)/2.)

        gap_from_above = low - b.toImage(c.toWorld(PositionD(mid, high))).y
        gap_from_below = c.toImage(b.toWorld(PositionD(mid, low))).y - high
        bottom_vertical_gaps.append((gap_from_above + gap_from_below)/2.)
    mean_top_vertical = np.mean(top_vertical_gaps)
    mean_bottom_vertical = np.mean(bottom_vertical_gaps)

    # Round these to the nearest integer to avoid claiming too much precision for these.
    constants['horizontal_gap'] = round(mean_horizontal)
    constants['top_vertical_gap'] = round(mean_top_vertical)
    constants['bottom_vertical_gap'] = round(mean_bottom_vertical)


def convert_wcs(data_info, output_dir, constants, logger):
    """Convert the downloaded detector-to-telescope transforms to TAN-SIP.
    """
    import asdf
    from asdf.extension import ManifestExtension
    from asdf_astropy.extensions import TRANSFORM_CONVERTERS
    from .bounds import BoundsI
    from .fitswcs import FittedSIPWCS
    from .roman import n_pix

    # Workaround for an incompatibility in asdf-astropy. They fixed it in version 0.8.0,
    # but Python 3.10 is still on 0.7.1. It can read the CRDS transforms with its
    # existing converters, but does not register the transform 1.7 manifest.
    # So we can add the necessary extensions here.
    extension_uri = 'asdf://asdf-format.org/transform/extensions/transform-1.7.0'
    extensions = []
    if all(ext.extension_uri != extension_uri for ext in asdf.get_config().extensions):
        manifest_uri = 'asdf://asdf-format.org/transform/manifests/transform-1.7.0'
        extensions.append(ManifestExtension.from_uri(manifest_uri, converters=TRANSFORM_CONVERTERS))

    info = data_info['crds_data']
    logger.info('Converting Roman WCS from CRDS context %s (%s) into a Tan-SIP WCS.',
                info['context'], info['distortion_map'])
    x, y = np.meshgrid(np.linspace(1., n_pix, 11), np.linspace(1., n_pix, 11))
    x, y = x.ravel(), y.ravel()
    center_pixel = (n_pix-1)/2
    bounds = BoundsI(1, n_pix, 1, n_pix)
    primary = pyfits.PrimaryHDU()
    primary.header['HIERARCH CRDS_CONTEXT'] = info['context']
    primary.header['HIERARCH DISTORTION_MAP'] = info['distortion_map']
    primary.header['HIERARCH CRDS_VERSION'] = info['crds_client_version']
    hdus = [primary]
    sca_centers = []
    sca_wcs = {}
    for sca, filename in enumerate(info['sources'], 1):
        name = f'WFI{sca:02d}'
        logger.debug('Converting Roman distortion for WFI%02d from %s', sca, filename.name)
        with asdf.open(filename, ignore_unrecognized_tag=True,
                       ignore_missing_extensions=True, extensions=extensions) as af:
            transform = af['roman']['coordinate_distortion_transform']
            # CRDS uses 0-based science pixels and spherical V2/V3 in arcseconds.
            v2, v3 = transform(x-1, y-1)
            v2_center, v3_center = transform(center_pixel, center_pixel)
        sca_centers.append((v2_center, v3_center))

        # In the CRDS distortion model, V2 is longitude and V3 is latitude in the coordinate
        # system where the boresight is at (0,0).
        # cf. https://www.stsci.edu/files/live/sites/www/files/home/jwst/documentation/technical-documents/_documents/JWST-STScI-001550.pdf#page=23
        # The real boresight direction and telescope roll angle will be applied in getWCS().
        # For now this is all just relative to the telescope coordinates.
        center = coord.CelestialCoord(v2_center*coord.arcsec, v3_center*coord.arcsec)

        # Fit a Tan-SIP WCS to the (x,y) -> (u,v) mapping.
        # With order=5, the max error relative to the original CRDS mapping is about 5e-8 arcsec.
        wcs = FittedSIPWCS(x, y, np.deg2rad(v2/3600), np.deg2rad(v3/3600),
                           order=5, center=center)
        sca_wcs[sca] = wcs

        # Write this to a FITS header. One hdu per SCA.
        hdu = pyfits.ImageHDU(name=name)
        wcs.writeToFitsHeader(hdu.header, bounds)
        hdu.header['ASDFFILE'] = filename.name
        hdus.append(hdu)

    # Define the focal-plane center as the mean V2 and V3 of the 18 SCA centers.
    v2_cen, v3_cen = np.mean(sca_centers, axis=0)
    primary.header['HIERARCH WFI_CENTER_V2'] = v2_cen
    primary.header['HIERARCH WFI_CENTER_V3'] = v3_cen

    # Measure the mean gap sizes in effective pixels and store them in constants.
    # These numbers used to be used by _calculate_minmax_pix in roman_wcs.py.
    # We now use the actual gap around each SCA there, but the average numbers seem
    # like they might still be useful metadata, so we calculate them here and put
    # them in the constants file.
    _measure_sca_gaps(sca_wcs, n_pix, constants)

    name = 'Roman_wcs.fits'
    pyfits.HDUList(hdus).writeto(output_dir/name)
    data_info['filenames'].append(name)


def write_constants(data_info, output_dir, constants, logger):
    """Write the constants collected during conversion.
    """
    logger.info('Saving constants in roman_constants.json')
    destination = output_dir/'roman_constants.json'
    destination.write_text(json.dumps(constants, indent=2)+'\n')
    data_info['filenames'].append(destination.name)


def parse_args(command_args):
    """Handle the command line arguments using argparse.
    """
    parser = argparse.ArgumentParser(
        description='Download official Roman data and store relevant parts in share directory.')
    parser.add_argument('-d', '--dir', type=Path,
                        help='Install into an alternate directory and link from the GalSim share directory')
    parser.add_argument('--nolink', action='store_true',
                        help="Don't link to the alternate directory from the GalSim share directory")
    parser.add_argument('--stpsf-2.3-dir', dest='stpsf_2_3_dir', type=Path,
                        help='Reuse local v2.3.0 STPSF data, or offer to download and save it here')
    parser.add_argument('--stpsf-2.2-dir', dest='stpsf_2_2_dir', type=Path,
                        help='Reuse local v2.2.0 STPSF data, or offer to download and save it here')
    parser.add_argument('--crds-context', metavar='CONTEXT',
                        help='Use a Roman CRDS context for the WCS, e.g. 93 or roman_0093.pmap '
                             '[default: latest]')
    parser.add_argument('-f', '--force', action='store_true',
                        help='Reinstall already installed data')
    parser.add_argument('-q', '--quiet', action='store_true',
                        help="Don't ask questions (implied by verbosity=0)")
    parser.add_argument('-v', '--verbosity', type=int, default=2, choices=(0, 1, 2, 3),
                        help='Integer verbosity level: min=0, max=3 [default=2]')
    args = parser.parse_args(command_args)
    args.quiet = args.quiet or args.verbosity == 0
    args.log_file = None
    args.log_format = None
    return args

def _download_stpsf_data(version, info, work_dir, quiet, logger):
    """Reuse local reference data or download, verify, and extract an official archive.
    """
    data_dir = info['dir']
    if data_dir is None:
        # If we aren't given a local dir, make a temporary directory.
        data_dir = work_dir/f'stpsf-data-{version}'

        # We'll only bother extracting the sources in info['sources']
        only_sources = True
    else:
        data_dir = data_dir.expanduser()
        # If the given directory exists and has all the files we need, we don't need to do anything.
        if all((data_dir/source).is_file() for source in info['sources']):
            logger.info(f"Using data from {data_dir}")
            return data_dir

        # If it exists here, it must not have everything we need.
        # See if the user wants us to re-download it.
        incomplete = data_dir.exists()
        if incomplete:
            logger.warning('STPSF data %s in %s seem incomplete.' % (version, data_dir))

        # Ask whether to (Re-)download the data into data_dir.
        # If quiet, we just assume they want us to.
        if not quiet:
            action = 'Re-download' if incomplete else 'Download'
            answer = query_yes_no('%s STPSF data %s and save it in %s?' %
                                  (action, version, data_dir), default=None)
            if answer == 'no':
                return None

        # When data_dir is given, we extract everything, not just the sources we will use.
        only_sources = False

    # Download the tarball.
    archive = work_dir/f'stpsf-data-{version}.tar.gz'
    logger.info('Downloading STPSF data %s from %s' % (version, info['url']))
    with open_url(info['url'], logger) as stream, archive.open('wb') as out:
        shutil.copyfileobj(stream, out)
    with archive.open('rb') as stream:
        checksum = hashlib.sha256()
        for block in iter(lambda: stream.read(1024*1024), b''):
            checksum.update(block)
    if checksum.hexdigest() != info['sha256']:
        raise ValueError('STPSF archive checksum does not match the expected data release. ' +
                         f"Got {checksum.hexdigest()}, expected {info['sha256']}")

    # If the user requested to save the download into a local directory, do that now.
    # Otherwise, just unpack the files we need into the temporary directory.
    with tarfile.open(archive, 'r:gz') as package:
        for member in package:
            if not member.isfile():
                # Skip directory entries. They'll get made automatically.
                continue
            name = Path(member.name).relative_to('stpsf-data')
            if only_sources and name.as_posix() not in info['sources']:
                continue
            target = data_dir/name
            target.parent.mkdir(parents=True, exist_ok=True)
            with package.extractfile(member) as source, target.open('wb') as out:
                shutil.copyfileobj(source, out)
    return data_dir


def _check_crds_data(context, logger):
    """Resolve the requested CRDS context and its WFI distortion map.
    """
    try:
        import asdf_astropy  # Required for ASDF to deserialize the Astropy model.
        import crds
        from crds.client import api
    except ImportError as error:
        raise ImportError('Roman WCS installation requires CRDS and asdf-astropy. '
                          'Install them with pip install "galsim[roman]".') from error

    if 'CRDS_PATH' not in os.environ:
        cache_dir = str(Path.home()/'crds_cache')
        os.environ['CRDS_PATH'] = cache_dir
        logger.warning('CRDS_PATH is unset in your environment. The default CRDS cache is %s. '
                       'Set CRDS_PATH to use a different location.', cache_dir)
    api.set_crds_server(os.environ.get('CRDS_SERVER_URL', 'https://roman-crds.stsci.edu'))
    if context is None:
        context = crds.get_default_context('roman')
    elif re.fullmatch(r'[0-9]+', context):
        context = f'roman_{int(context):04d}.pmap'
    elif re.fullmatch(r'roman_[0-9]{4,}\.pmap', context):
        # Provided context is valid.
        pass
    else:
        raise ValueError(f'Invalid Roman CRDS context {context!r}. '
                         'Use a number such as 93 or a filename such as roman_0093.pmap.')

    return context, _crds_distortion_map(context)


def _download_crds_data(info, logger):
    """Get the CRDS references for a WCS update, reusing files in the CRDS cache.
    """
    import crds
    from .roman import n_sca

    context = info['context']
    distortion_map = info['distortion_map']
    info['crds_client_version'] = crds.__version__
    logger.info('Getting Roman WCS references for CRDS context %s (%s).', context, distortion_map)
    # Use a single calibration set for all simulations. The simulated observing date only
    # determines visibility and orientation, and is independent of reference selection.
    parameters = {
        'ROMAN.META.INSTRUMENT.NAME': 'WFI',
        'ROMAN.META.INSTRUMENT.OPTICAL_ELEMENT': 'F129',
        'ROMAN.META.EXPOSURE.START_TIME': datetime.datetime.now(datetime.timezone.utc).strftime(
            '%Y-%m-%dT%H:%M:%S'),
    }
    sources = []
    for sca in range(1, n_sca+1):
        parameters['ROMAN.META.INSTRUMENT.DETECTOR'] = f'WFI{sca:02d}'
        refs = crds.getreferences(parameters, reftypes=['distortion'], context=context,
                                  observatory='roman')
        sources.append(Path(refs['distortion']))
    return sources


def _download_sky_data(info, work_dir, logger):
    """Download and verify the prebuilt Roman sky spectra.

    This file is built by devel/roman/build_sky_spectra.py and attached to a GalSim
    version as an additional asset. If we need to rebuild it, just attach the new version
    to a different release and update the tag in data_info['sky_data'].
    """
    name = 'Roman_sky_spectra.npz'
    url = ('https://github.com/GalSim-developers/GalSim/releases/download/'
           f"{info['tag']}/{name}")
    logger.info('Downloading Roman sky spectra from %s', url)
    with open_url(url, logger) as stream:
        contents = stream.read()
    checksum = hashlib.sha256(contents).hexdigest()
    if checksum != info['sha256']:
        raise ValueError('Roman sky spectra checksum does not match the expected release asset. '
                         f"Got {checksum}, expected {info['sha256']}")
    filename = work_dir/name
    filename.write_bytes(contents)
    return filename


def _link_data(destination, args, logger):
    """Link an alternate Roman data directory from the GalSim share directory.
    """
    # If share/roman is already the destination, we don't need to link anything.
    roman_dir = Path(share_dir)/'roman'
    destination = destination.resolve()
    if destination == roman_dir.resolve():
        return

    # Remove any existing link or data so we can link to the new installation location.
    if roman_dir.is_symlink():
        roman_dir.unlink()
    elif roman_dir.exists():
        if not args.force and not args.quiet:
            question = (f'This will delete {roman_dir.resolve()} and all its contents.\n'
                        f'Replace that directory with a link to {destination.resolve()}?')
            answer = query_yes_no(question, default='no')
            if answer == 'no':
                return
        shutil.rmtree(roman_dir)

    # Link share/roman to where we installed the data files.
    roman_dir.parent.mkdir(parents=True, exist_ok=True)
    roman_dir.symlink_to(destination, target_is_directory=True)
    logger.info('Linked Roman optical-model data from %s to %s' % (roman_dir, destination))


def download_roman(args, logger):
    """Install files needed by the galsim.roman module into the GalSim share directory.

    Includes:
        1. Roman_postSCIPA_aberrations_{band}.npz
           contain the aberration coefficients as a function of SCA, position, wavelength.
        2. Roman_pupils_{band}_SCA{sca}.npz
           contain 25 pupil plane masks for each band and SCA.
        3. RST_HighresPupil_{band}_WFI{sca}.fits.gz
           are high-resolution pupil plane mask for each filter at the center of each SCA
        4. Roman_throughputs.npz
           contains all the bandpass information for all bands.
        5. Roman_sky_spectra.npz
           contains spectra for sky backgrounds, including both zodiacal and diffuse light.
        6. Roman_wcs.fits
           contains WCS solutions in the telescope frame for each SCA.
        7. Roman_ipc_kernels.npz
           contains the interpixel capacitance kernel for each SCA.
        8. roman_constants.json
           has various constants that we make accessible as attributes of galsim.roman.
    """
    stpsf_data = data_info['stpsf_data']
    installed_version = ' '.join(stpsf_data)
    sky_tag = data_info['sky_data']['tag']
    destination = args.dir.expanduser() if args.dir is not None else Path(share_dir)/'roman'

    # Check for a dysfunctional dir specification.
    roman_dir = Path(share_dir)/'roman'
    if not roman_dir.is_symlink() and roman_dir.resolve() in destination.resolve().parents:
        raise ValueError('--dir cannot be inside the normal Roman data directory: %s' %
                         roman_dir.resolve())

    # Check if the destination already has the sentinel for the current versions, so we
    # know if we need install (or reinstall) anything.
    version_file = destination/'version.txt'
    if version_file.is_file():
        with version_file.open() as stream:
            current_stpsf_version = stream.readline().strip()
            current_crds_context, current_distortion_map = stream.readline().split()
            current_sky_tag = stream.readline().strip()
    else:
        current_stpsf_version = current_crds_context = current_distortion_map = current_sky_tag = ''

    # If the version file indicates that the STPSF data is current, we'll skip that.
    install_stpsf_data = args.force or current_stpsf_version != installed_version
    if not install_stpsf_data:
        logger.warning('Roman optical-model data are already installed in %s. '%destination +
                       'Use --force to replace them.')

    # CRDS is a little more complicated. We need to resolve what context is being requested
    # and then see if that has a newer WCS version. The WCS version is indicated by the
    # name of the distortion_map.
    crds_context, distortion_map = _check_crds_data(args.crds_context, logger)
    install_crds_data = args.force or distortion_map != current_distortion_map
    if args.crds_context is None and crds_context < current_crds_context:
        logger.warning('Installed Roman WCS from context %s is newer than available context %s. '
                       'Update CRDS and refresh the Roman CRDS cache.',
                       current_crds_context, crds_context)
        crds_context = current_crds_context
        distortion_map = current_distortion_map
        install_crds_data = False
    elif not install_crds_data:
        if crds_context == current_crds_context:
            logger.info('Roman WCS is already installed for CRDS context %s.', crds_context)
        else:
            logger.info('CRDS context %s uses the installed distortion map %s. '
                        'No update is necessary.',
                        crds_context, distortion_map)

    install_sky_data = args.force or sky_tag != current_sky_tag
    if not install_sky_data:
        logger.info('Roman sky spectra from %s are already installed.', sky_tag)

    # If we don't have to install anything new, just update the symlink (if needed) and quit.
    version_contents = f'{installed_version}\n{crds_context} {distortion_map}\n{sky_tag}\n'
    if not (install_stpsf_data or install_crds_data or install_sky_data):
        if crds_context != current_crds_context:
            # Slightly paranoid pattern - write to a temporary location and then move it
            # like we normally do to avoid any corruption from an interrupted write.
            with TemporaryDirectory(dir=destination) as temporary:
                staged_version = Path(temporary)/version_file.name
                staged_version.write_text(version_contents)
                staged_version.replace(version_file)
        if not args.nolink:
            _link_data(destination, args, logger)
        return

    # Prepare all the converted files in a temporary location before replacing installed data.
    # If there are no errors during conversion, we'll move all the files at the end to the
    # destination directory.
    with TemporaryDirectory() as temporary:
        work_dir = Path(temporary)

        if install_stpsf_data:
            # Download the data or reuse the existing data.
            # Either way, the data will be in data_dir for further processing.
            stpsf_data['2.3.0']['dir'] = args.stpsf_2_3_dir
            stpsf_data['2.2.0']['dir'] = args.stpsf_2_2_dir
            for version, info in stpsf_data.items():
                info['data_dir'] = _download_stpsf_data(version, info, work_dir,
                                                        args.quiet or args.force, logger)
                if info['data_dir'] is None:
                    return

        if install_crds_data:
            crds_data = {'context': crds_context, 'distortion_map': distortion_map}
            crds_data['sources'] = _download_crds_data(crds_data, logger)
            data_info['crds_data'] = crds_data

        if install_sky_data:
            sky_data = data_info['sky_data']
            sky_data['source'] = _download_sky_data(sky_data, work_dir, logger)

        converted = work_dir/'converted'
        converted.mkdir()
        constants = {}
        data_info['filenames'] = []

        # Process the files we care about:
        if install_stpsf_data:
            convert_aberrations(data_info, converted, constants, logger)
            convert_pupils(data_info, converted, constants, logger)
            convert_highres_pupils(data_info, converted, constants, logger)
            convert_throughputs(data_info, converted, constants, logger)
            convert_ipc(data_info, converted, constants, logger)

        if install_crds_data:
            convert_wcs(data_info, converted, constants, logger)

        if install_sky_data:
            convert_sky_backgrounds(data_info, converted, constants, logger)

        # This is last. It writes any constants accumulated along the way to the constants file.
        installed_constants = destination/'roman_constants.json'
        # Preserve constants from any data sources that were already current.
        if (not (install_stpsf_data and install_crds_data and install_sky_data)
                and installed_constants.is_file()):
            with installed_constants.open() as stream:
                constants = {**json.load(stream), **constants}
        write_constants(data_info, converted, constants, logger)

        # Move all processed files to the GalSim share directory.
        destination.mkdir(parents=True, exist_ok=True)

        # Stage the sentinel on the destination filesystem so it can be renamed atomically
        # even when the download and conversion use a different filesystem.
        with TemporaryDirectory(dir=destination) as temporary:
            staged_version = Path(temporary)/version_file.name
            staged_version.write_text(version_contents)

            # Remove any existing version_file before moving files, so its existence marks a
            # successful install.
            version_file.unlink(missing_ok=True)
            for name in data_info['filenames']:
                shutil.move(converted/name, destination/name)

            # The sentinel is the last file moved into place.
            staged_version.replace(version_file)
        logger.info('Installed Roman data in %s' % destination)

    if not args.nolink:
        _link_data(destination, args, logger)

def main(command_args):
    """The whole process given command-line parameters in their native (non-ArgParse) form.
    """
    args = parse_args(command_args)
    logger = make_logger(args)
    download_roman(args, logger)

def run_main():
    """Run the installed command-line entry point."""
    main(sys.argv[1:])
