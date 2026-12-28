"""Tests for installation of the optional Roman optical-model data."""

from contextlib import contextmanager, redirect_stdout
import csv
import hashlib
import json
from io import BytesIO, StringIO
import logging
import os
import shutil
from pathlib import Path
import sys
import tarfile
from textwrap import dedent
from unittest import mock

import numpy as np
import pytest

pytest.importorskip('asdf')
pytest.importorskip('asdf_astropy')
pytest.importorskip('crds')

import galsim
from galsim import download_roman
from galsim_test_helpers import timer, assert_raises, runtests, CaptureLog
from test_download import remove_handler
from galsim._pyfits import pyfits


fixture_dir = Path(__file__).parent/'output'
stpsf_2_3_dir = fixture_dir/'stpsf-2.3-data'
stpsf_2_2_dir = fixture_dir/'stpsf-2.2-data'
aberration_dir = fixture_dir/'stpsf-aberrations'
crds_cache = fixture_dir/'crds'
crds_context_maps = {91: 6, 92: 6, 93: 7, 94: 6, 95: None}


def make_aberration_tables(data_dir, waves):
    """Write synthetic STPSF aberration tables at the requested wavelengths.
    """
    if data_dir.exists():
        shutil.rmtree(data_dir)
    tables = [(band, 25, 210) for band in
              ['F062', 'F087', 'F106', 'F129', 'F146', 'F158', 'F184', 'F213']]
    tables += [('GRISM0', 5, 45), ('GRISM1', 5, 45), ('PRISM', 5, 45)]
    source_dir = data_dir/'WFI'/'aberrations'
    source_dir.mkdir(parents=True, exist_ok=True)
    (data_dir/'version.txt').write_text('2.3.0\n')
    for band, nf, nz in tables:
        source = source_dir/(
            f'{band}_{nf}fields_zernike_Z{nz}_multiwavelength.csv')
        with source.open('w') as stream:
            writer = csv.writer(stream)
            writer.writerow(['sca', 'fov', 'wave', 'SCI_X', 'SCI_Y'] +
                            [f'Z{j}' for j in range(1, nz+1)])
            for sca in range(1, 19):
                for wave in waves:
                    for position in range(1, nf+1):
                        # The first three values identify the row; the rest identify Zernike terms.
                        coefficients = [sca, position, wave, position**2]+list(range(5, nz+1))
                        if nf == 25:
                            x = (position-1)%5*1000
                            y = (position-1)//5*1000
                        else:
                            x, y = [(2000, 2000), (0, 0), (4000, 0),
                                    (0, 4000), (4000, 4000)][position-1]
                        writer.writerow([
                            sca, position, wave, x, y]+coefficients)
    return tables


def make_stpsf_2_3_data(data_dir):
    """Write a small version of the 2.3.0 reference data for quicker testing.
    """
    tables = make_aberration_tables(data_dir, [1000.])
    pupil_bands = [band for band, _, _ in tables[:8]] + ['Prism', 'Grism']
    (data_dir/'other-data.txt').write_text('Some other data file we do not use.\n')
    for sca in range(1, 19):
        filters = data_dir/'WFI'/'filters'/f'WFI{sca:02d}'
        filters.mkdir(parents=True)
        for band, _, _ in tables:
            wavelength = pyfits.Column(name='WAVELENGTH', format='D', unit='Angstrom',
                                       array=[10000., 11000.+10*sca, 12000.])
            throughput = pyfits.Column(name='THROUGHPUT', format='D',
                                       array=[0., 0.7+0.005*(sca-1), 0.])
            pyfits.BinTableHDU.from_columns([wavelength, throughput]).writeto(
                filters/f'{band}_throughput.fits')

    pupil_dir = data_dir/'WFI'/'pupils'
    pupil_dir.mkdir(exist_ok=True)
    for band in pupil_bands:
        for sca in range(1, 19):
            pupils = np.zeros((25, 8, 8), dtype=np.uint8)
            for number in range(25):
                pupils[number, number//8, (number+sca)%8] = 1
            header = pyfits.Header()
            header['PUPLSCAL'] = 0.002+sca*1.e-6
            filename = pupil_dir/f'RST_WFI_pupil_{band}_WFI{sca:02d}_allfieldpoints.fits.gz'
            pyfits.writeto(filename, pupils, header, overwrite=True)

    ipc = [pyfits.PrimaryHDU()]
    for sca in range(1, 19):
        kernel = np.array([[0.001, 0.012, 0.001],
                           [0.013, 0.94, 0.015],
                           [0.001, 0.016+0.0002*sca, 0.001]])
        ipc.append(pyfits.ImageHDU(kernel, name=f'WFI{sca:02d}'))
    pyfits.HDUList(ipc).writeto(data_dir/'WFI'/'ipc_kernel_by_det.fits')
    return tables, pupil_bands


def make_stpsf_2_2_data(data_dir):
    """Write a small version of the 2.2.0 reference data for quicker testing.
    """
    if data_dir.exists():
        shutil.rmtree(data_dir)
    prefixes = {band: f'RST_WIM_Filter_{band}' for band in
                ['F062', 'F087', 'F106', 'F129', 'F146', 'F158', 'F184', 'F213']}
    prefixes.update(Prism='RST_WSM_Prism_prism', Grism='RST_WSM_Grism_grism')
    pupil_dir = data_dir/'WFI'/'pupils'
    pupil_dir.mkdir(parents=True, exist_ok=True)
    (data_dir/'version.txt').write_text('2.2.0\n')
    (data_dir/'other-data.txt').write_text('Other high-resolution release data.\n')
    for prefix in prefixes.values():
        for sca in range(1, 19):
            pupil = np.zeros((16, 16))
            pupil[sca//16, sca%16] = 1.
            pupil[8, 9] = 0.25
            header = pyfits.Header()
            header['PIXELSCL'] = 0.001+sca*1.e-6
            header['HIERARCH ENTRANCE PUPIL DIAMETER X'] = 2364.5
            if prefix == prefixes['F129'] and sca == 2:
                # Use a circular central obstruction in the representative pupil.
                coordinate = (np.arange(128)-63.5)*0.01
                radius = np.hypot.outer(coordinate, coordinate)
                pupil = ((radius > 0.3*0.55) & (radius < 0.55)).astype(float)
                pupil[np.abs(coordinate) < 0.065, 64:] = 0.
                header['PIXELSCL'] = 0.01
            pyfits.writeto(pupil_dir/f'{prefix}_WFI{sca:02d}.fits.gz', pupil, header, overwrite=True)
    return prefixes


def make_crds_references(cache, rmap_numbers):
    """Write synthetic CRDS distortion references for the requested test maps.
    """
    import asdf
    from astropy.modeling import models

    cache.mkdir(exist_ok=True)

    # Use very simple WCS tranforms without nonlinear terms.
    # Gaps are 301 pixels in x and 820, 390 in y.
    # The rmap=7 version shifts the v2 values by 1 arcsec relative to rmap=6.
    references = {}
    width = 4088
    columns = (16, 13, 10, 1, 4, 7)
    row_offsets = (0, width+820, 2*width+820+390)
    for sca in range(1, 19):
        row = (sca-1)%3
        col = columns.index(sca-row)
        v2_ref = 1400. + (col-3)*0.11*(width+301)
        v3_ref = -1000. - 0.11*row_offsets[row]
        for rmap_number in rmap_numbers:
            v2 = models.Polynomial2D(1, c0_0=v2_ref+rmap_number-0.11*2043.5, c1_0=0.11)
            v3 = models.Polynomial2D(1, c0_0=v3_ref-0.11*2043.5, c0_1=0.11)
            transform = models.Mapping((0, 1, 0, 1)) | (v2 & v3)
            reference = cache/f'roman_wfi_distortion_{rmap_number+2*(sca-1):04d}.asdf'
            with asdf.AsdfFile({'roman': {'coordinate_distortion_transform': transform}}) as af:
                af.write_to(reference)
            references[rmap_number, sca] = reference
    return references


def make_crds_mappings(cache):
    """Write the CRDS context and instrument mappings for the synthetic references.
    """
    def write_mapping(name, header, selector):
        header.update(name=name, observatory='ROMAN', derived_from='')
        text = 'header = {\n' + ''.join(f'    {key!r}: {value!r},\n'
                                      for key, value in header.items())
        text += f'}}\nselector = {selector!r}\n'
        checksum = hashlib.sha1(text.encode()).hexdigest()
        text = text.replace('header = {\n', f"header = {{\n    'sha1sum': {checksum!r},\n")
        (cache/name).write_text(text)

    # CRDS's main versioning uses file names referred to as "contexts".
    # The WCS information may be the same in multiple contexts, so we also keep track in the
    # download code whether we already have the underlying wcs data name, called an rmap
    # Here we have 3 contexts. Three of them refer to the same rmap number, and one has a
    # different one.
    for context_number, rmap_number in crds_context_maps.items():
        context = f'roman_{context_number:04d}.pmap'
        instrument = f'roman_wfi_{context_number:04d}.imap'
        distortion = 'N/A' if rmap_number is None else f'roman_wfi_distortion_{rmap_number:04d}.rmap'
        write_mapping(context, dict(mapping='PIPELINE', parkey=('ROMAN.META.INSTRUMENT.NAME',)),
                      {'WFI': instrument})
        write_mapping(instrument, dict(mapping='INSTRUMENT', instrument='WFI', parkey=('REFTYPE',)),
                      {'DISTORTION': distortion})


def setup_module():
    """Build the shared synthetic STPSF and CRDS inputs once for this module.
    """
    global stpsf_2_3_tables, pupil_bands, pupil_prefixes, crds_references
    stpsf_2_3_tables, pupil_bands = make_stpsf_2_3_data(stpsf_2_3_dir)
    pupil_prefixes = make_stpsf_2_2_data(stpsf_2_2_dir)
    make_aberration_tables(aberration_dir, [1000., 1500.])
    crds_references = make_crds_references(crds_cache, (6, 7))
    make_crds_mappings(crds_cache)


@contextmanager
def mock_crds_downloads():
    """Serve the synthetic CRDS files in place of real downloads.
    """
    import crds
    from crds.client import api

    def get_references(parameters, reftypes, context, observatory):
        context_number = int(Path(context).stem.removeprefix('roman_'))
        detector = parameters['ROMAN.META.INSTRUMENT.DETECTOR']
        sca = int(detector[3:])
        return {'distortion': str(crds_references[crds_context_maps[context_number], sca])}

    def dump_mappings(context, mappings):
        return {name: str(crds_cache/name) for name in mappings}

    # Mock the functions in crds to have it serve our fake files rather than real data.
    with mock.patch.object(crds, 'get_default_context', return_value='roman_0093.pmap') as latest, \
         mock.patch.object(api, 'dump_mappings', side_effect=dump_mappings), \
         mock.patch.object(crds, 'getreferences', side_effect=get_references):
        yield latest


@timer
def test_roman_download_args():
    """Check the downloader's argument parsing.
    """
    # Default is to download from the URL with info verbosity.
    args = download_roman.parse_args([])
    assert args.dir is None
    assert not args.nolink
    assert args.stpsf_2_3_dir is None
    assert args.stpsf_2_2_dir is None
    assert args.crds_context is None
    assert not args.force
    assert not args.quiet
    assert args.verbosity == 2
    assert args.log_file is None
    assert args.log_format is None

    # Check some non-default options:
    args = download_roman.parse_args(('--dir=share --stpsf-2.3-dir local-data '
                                      '--stpsf-2.2-dir stpsf-2.2-data --force -v3').split())
    assert args.dir == Path('share')
    assert args.stpsf_2_3_dir == Path('local-data')
    assert args.stpsf_2_2_dir == Path('stpsf-2.2-data')
    assert args.force
    assert args.verbosity == 3
    assert download_roman.parse_args(['--nolink']).nolink
    assert download_roman.parse_args(['-q']).quiet
    assert download_roman.parse_args(['--quiet']).quiet
    assert download_roman.parse_args(['-v0']).quiet
    for context in ('91', 'roman_0091.pmap'):
        assert download_roman.parse_args(['--crds-context', context]).crds_context == context
    with assert_raises(SystemExit):
        download_roman.parse_args(['--verbosity', '4'])
    with assert_raises(SystemExit):
        download_roman.parse_args(['--help'])


@timer
def test_download_data():
    """Check the basic download operations, including checking for missing or incomplete data.
    """
    # Keep small test artifacts in output for inspection after failures.
    root = Path('output')
    # Make a small version of the download data to use for testing.
    # We mock open_url so this test won't require actually downloading anything.
    source = root/'stpsf-data'
    if source.exists():
        shutil.rmtree(source)
    source.mkdir(exist_ok=True)
    (source/'version.txt').write_text('2.3.0\n')
    (source/'needed.txt').write_text('Required reference data.\n')
    (source/'other.txt').write_text('Other reference data.\n')
    archive = root/'official.tar.gz'
    with tarfile.open(archive, 'w:gz') as package:
        package.add(source, arcname='stpsf-data')
    info = {
        'url': 'https://example.test/stpsf-data.tar.gz',
        'sha256': hashlib.sha256(archive.read_bytes()).hexdigest(),
        'dir': None,
        'sources': ['version.txt', 'needed.txt'],
    }
    work = root/'work'
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(exist_ok=True)
    logger = logging.getLogger('galsim')
    with mock.patch.object(download_roman, 'open_url',
                           side_effect=lambda url, logger: archive.open('rb')) as mock_open_url:
        # The normal behavior is to download to a temporary directory, and only write
        # the files that we need for GalSim.
        extracted = download_roman._download_stpsf_data('2.3.0', info, work, False, logger)
        mock_open_url.assert_called_once_with(info['url'], logger)
        assert extracted == work/'stpsf-data-2.3.0'
        assert (extracted/'needed.txt').read_bytes() == (source/'needed.txt').read_bytes()
        assert not (extracted/'other.txt').exists()

        # If the user gives an alternate directory, and the directory doesn't exist yet,
        # it will download and extract the full tarball there.
        info['dir'] = root/'saved'
        if info['dir'].exists():
            shutil.rmtree(info['dir'])
        with mock.patch('galsim.download_cosmos.get_input', return_value='y'):
            saved = download_roman._download_stpsf_data('2.3.0', info, work, False, logger)
        assert saved == info['dir']
        assert (saved/'other.txt').read_bytes() == (source/'other.txt').read_bytes()
        assert mock_open_url.call_count == 2

        # If the download script is run again, it will reuse that directory.
        mock_open_url.reset_mock()
        with CaptureLog() as cl:
            reused = download_roman._download_stpsf_data('2.3.0', info, work, False, cl.logger)
        assert reused == saved
        assert f'Using data from {saved}' in cl.output
        mock_open_url.assert_not_called()

        # If the directory exists, but doesn't have all the right files, it will
        # ask to re-download the data.
        # Declining a re-download leaves the incomplete directory unchanged.
        (saved/'needed.txt').unlink()
        with CaptureLog() as incomplete_log, \
             mock.patch('galsim.download_cosmos.get_input', return_value='n'):
            result = download_roman._download_stpsf_data('2.3.0', info, work, False,
                                                         incomplete_log.logger)
        assert result is None
        assert 'seem incomplete' in incomplete_log.output
        assert not (saved/'needed.txt').exists()
        mock_open_url.assert_not_called()

        # Accepting a re-download restores the missing source.
        with mock.patch('galsim.download_cosmos.get_input', return_value='y'):
            assert download_roman._download_stpsf_data('2.3.0', info, work, False, logger) == saved
        mock_open_url.assert_called_once_with(info['url'], logger)
        assert (saved/'needed.txt').read_bytes() == (source/'needed.txt').read_bytes()
        assert (saved/'other.txt').read_bytes() == (source/'other.txt').read_bytes()

        # Quiet mode repairs an incomplete directory without asking for input.
        (saved/'needed.txt').unlink()
        mock_open_url.reset_mock()
        with mock.patch('galsim.download_cosmos.get_input',
                        side_effect=AssertionError('Unexpected prompt')):
            assert download_roman._download_stpsf_data('2.3.0', info, work, True, logger) == saved
        mock_open_url.assert_called_once_with(info['url'], logger)
        assert (saved/'needed.txt').read_bytes() == (source/'needed.txt').read_bytes()

        # If the SHA checksum is wrong, an error is emitted.
        info['dir'] = root/'failed'
        info['sha256'] = 'incorrect'
        with assert_raises(ValueError):
            download_roman._download_stpsf_data('2.3.0', info, work, True, logger)
        assert not info['dir'].exists()
        assert (saved/'other.txt').read_bytes() == (source/'other.txt').read_bytes()


@timer
def test_download_roman():
    """Check installation of the downloaded data into the share/roman directory.
    """
    # Make a small version of the data to check installation.
    root = Path('output')
    data_dir_2_3 = stpsf_2_3_dir
    data_dir_2_2 = stpsf_2_2_dir

    # The declared sources match both reference fixtures, excluding unrelated data.
    for version, directory in [('2.3.0', data_dir_2_3), ('2.2.0', data_dir_2_2)]:
        expected = [path.relative_to(directory).as_posix() for path in directory.rglob('*')
                    if path.is_file() and path.name != 'other-data.txt']
        assert sorted(download_roman.data_info['stpsf_data'][version]['sources']) == sorted(expected)
    installed = root/'roman-data'
    (installed/'version.txt').unlink(missing_ok=True)
    sky_tag = download_roman.data_info['sky_data']['tag']
    installed_version = dedent(f"""\
        2.3.0 2.2.0
        roman_0093.pmap roman_wfi_distortion_0007.rmap
        {sky_tag}
    """)

    # Don't overwrite the normal share/roman contents.
    roman_dir = root/'normal-share'/'roman'
    effective_area = b'# Effective area in m^2\nWave,F158\n1.0,0\n1.101,2.52\n1.2,0\n'
    thermal_background = b'# Thermal rates in e-/pix/s\n\nfilter, rate\nF158, 0.048\n'
    sky_url = ('https://github.com/GalSim-developers/GalSim/releases/download/'
               f'{sky_tag}/Roman_sky_spectra.npz')
    sky_asset = BytesIO()
    np.savez_compressed(sky_asset, max_sun_angle=36)
    technical_data = download_roman.data_info['technical_data']
    files = {
        technical_data['effective_area_url']: effective_area,
        technical_data['thermal_background_url']: thermal_background,
        sky_url: sky_asset.getvalue(),
    }
    checksum = hashlib.sha256(files[sky_url]).hexdigest()

    with mock.patch.object(download_roman, 'share_dir', str(root/'normal-share')), \
         mock.patch.dict(download_roman.data_info['sky_data'], sha256=checksum), \
         mock.patch.object(download_roman, 'open_url',
                           side_effect=lambda url, logger: BytesIO(files[url])) as mock_open_url, \
         mock_crds_downloads():
        remove_handler()
        download_roman.main(['--dir', str(installed),
                             '--stpsf-2.3-dir', str(data_dir_2_3),
                             '--stpsf-2.2-dir', str(data_dir_2_2), '-v1', '-q'])
        logger = logging.getLogger('galsim')
        assert logger.level == logging.WARNING
        assert roman_dir.is_symlink()
        assert roman_dir.resolve() == installed.resolve()

        # Check that all the expected files are installed.
        version_file = installed/'version.txt'
        assert version_file.read_text() == installed_version
        filenames = list(installed.glob('Roman_postSCIPA_aberrations_*.npz'))
        assert len(filenames) == len(stpsf_2_3_tables)
        assert len(list(installed.glob('Roman_pupils_*.npz'))) == 18 * len(pupil_bands)
        assert len(list(installed.glob('RST_HighresPupil_*.fits.gz'))) == 18 * len(pupil_prefixes)
        assert (installed/'Roman_throughputs.npz').is_file()
        assert (installed/'Roman_ipc_kernels.npz').is_file()
        assert (installed/'Roman_sky_spectra.npz').is_file()
        assert (installed/'roman_constants.json').is_file()
        assert (installed/'Roman_wcs.fits').is_file()

        # If the files are already installed, it says so and exits without downloading or
        # converting anything.
        args = download_roman.parse_args(['--dir', str(installed)])
        mock_open_url.reset_mock()
        with CaptureLog() as cl:
            download_roman.download_roman(args, cl.logger)
        assert 'Roman optical-model data are already installed' in cl.output
        mock_open_url.assert_not_called()

        # A change to the sky asset tag updates the sky data independently.
        old_version = installed_version.replace(sky_tag, 'v2.8.4')
        version_file.write_text(old_version)
        sky_filename = installed/'Roman_sky_spectra.npz'
        sky_filename.write_bytes(b'Previous sky asset')
        constants_file = installed/'roman_constants.json'
        previous_constants = json.loads(constants_file.read_text())
        previous_constants['max_sun_angle'] = 35
        previous_constants['thermal_backgrounds']['H158'] = 0.04
        constants_file.write_text(json.dumps(previous_constants))
        download_roman.download_roman(args, logger)
        assert mock_open_url.call_args_list == [
            mock.call(sky_url, logger),
            mock.call(technical_data['thermal_background_url'], logger),
        ]
        assert sky_filename.read_bytes() == files[sky_url]
        assert version_file.read_text() == installed_version
        previous_constants['max_sun_angle'] = 36
        previous_constants['thermal_backgrounds']['H158'] = 0.048
        assert json.loads(constants_file.read_text()) == previous_constants

        # A bad checksum leaves the current sky table and version marker intact.
        version_file.write_text(old_version)
        with mock.patch.dict(download_roman.data_info['sky_data'], sha256='incorrect'):
            with assert_raises(ValueError) as error:
                download_roman.download_roman(args, logger)
        assert 'Roman sky spectra checksum' in str(error.exception)
        assert sky_filename.read_bytes() == files[sky_url]
        assert version_file.read_text() == old_version

        # Declining to download into a new local STPSF directory preserves the installation.
        args.stpsf_2_3_dir = root/'declined-stpsf-data'
        version_file.write_text(installed_version.replace('2.3.0 2.2.0', '2.3.0'))
        old_version = version_file.read_text()
        mock_open_url.reset_mock()
        with mock.patch('galsim.download_cosmos.get_input', return_value='n'):
            download_roman.download_roman(args, logger)
        assert version_file.read_text() == old_version
        mock_open_url.assert_not_called()

        # The --force option with local input directories overwrites existing share files.
        args.force = True
        args.stpsf_2_3_dir = data_dir_2_3
        args.stpsf_2_2_dir = data_dir_2_2
        filename = filenames[0]
        filename.write_bytes(b'Outdated data')
        sky_filename.write_bytes(b'Outdated sky data')
        download_roman.download_roman(args, logger)
        assert filename.read_bytes() != b'Outdated data'
        assert sky_filename.read_bytes() == files[sky_url]

        # Check the real galsim_download_roman executable, installing into an alternate dir.
        alternate = root/'alternate'
        remove_handler()
        with mock.patch.object(sys, 'argv', [
                'galsim_download_roman', '--dir', str(alternate),
                '--stpsf-2.3-dir', str(data_dir_2_3),
                '--stpsf-2.2-dir', str(data_dir_2_2), '-v3']):
            download_roman.run_main()
        assert logger.level == logging.DEBUG
        assert (alternate/filename.name).is_file()

        # If the installed version is obsolete according to the version.txt file, it will
        # re-install.
        args.force = False
        version_file.write_text(dedent(f"""\
            2.3.0
            roman_0093.pmap roman_wfi_distortion_0007.rmap
            {sky_tag}
        """))
        mock_open_url.reset_mock()
        download_roman.download_roman(args, logger)
        mock_open_url.assert_called_once_with(technical_data['effective_area_url'], logger)
        assert version_file.read_text() == installed_version

        # Likewise if there is no version.txt file.
        version_file.unlink()
        download_roman.download_roman(args, logger)
        assert version_file.read_text() == installed_version

        # If the version file is there and correct, but some other files are missing,
        # it will only reinstall with --force.
        filename.unlink()
        download_roman.download_roman(args, logger)
        assert not filename.is_file()
        args.force = True
        download_roman.download_roman(args, logger)
        assert filename.is_file()

        # If there is a failure during one of the converters, the existing installed files
        # are not overwritten or left in an inconsistent state.
        source_version = data_dir_2_2/'version.txt'
        before = filename.read_bytes()
        source_version.write_text('2.1.0\n')
        try:
            with assert_raises(ValueError):
                # This fails because the nominal 2.2 directory was actually 2.1.
                download_roman.download_roman(args, logger)
        finally:
            source_version.write_text('2.2.0\n')
        assert filename.read_bytes() == before
        assert version_file.read_text() == installed_version

        # If the CRDS conversion fails, it doesn't install anything.
        # Any existing installed files are unchanged.
        filename.write_bytes(b'Existing optical data')
        missing_reference = root/'missing-distortion.asdf'
        with mock.patch('crds.getreferences', return_value={'distortion': str(missing_reference)}):
            with assert_raises(FileNotFoundError) as error:
                download_roman.download_roman(args, logger)
        assert missing_reference.name in str(error.exception)
        assert filename.read_bytes() == b'Existing optical data'
        assert version_file.read_text() == installed_version

    # Release the test logger's handler before the next test.
    remove_handler()


@timer
def test_roman_download_links():
    """Check some options around the use of linking to an alternate location.
    """
    # An existing alternate installation can be used without creating a link.
    # Keep small test artifacts in output for inspection after failures.
    root = Path('output')
    alternate = root/'alternate'
    alternate.mkdir(parents=True, exist_ok=True)
    sky_tag = download_roman.data_info['sky_data']['tag']
    installed_version = dedent(f"""\
        2.3.0 2.2.0
        roman_0093.pmap roman_wfi_distortion_0007.rmap
        {sky_tag}
    """)
    (alternate/'version.txt').write_text(installed_version)
    normal_share = root/'normal-share'
    roman = normal_share/'roman'
    if roman.is_symlink():
        roman.unlink()
    elif roman.exists():
        shutil.rmtree(roman)
    logger = logging.getLogger('galsim')

    with mock.patch.object(download_roman, 'share_dir', str(normal_share)), \
         mock_crds_downloads():
        # If the requested dir to link to is just the normal location, no link is necessary.
        roman.mkdir(parents=True, exist_ok=True)
        (roman/'version.txt').write_text(installed_version)
        args = download_roman.parse_args(['--dir', str(normal_share/'roman')])
        download_roman.download_roman(args, logger)
        assert not roman.is_symlink()

        # A destination inside the normal data directory is rejected before installing anything.
        nested = roman/'nested'
        args = download_roman.parse_args(['--dir', str(nested), '--force', '--quiet'])
        with assert_raises(ValueError) as error:
            download_roman.download_roman(args, logger)
        assert 'inside the normal Roman data directory' in str(error.exception)
        assert not nested.exists()
        assert not roman.is_symlink()
        assert (roman/'version.txt').read_text() == installed_version

        # The no-link option leaves the normal data location absent.
        args = download_roman.parse_args(['--dir', str(alternate), '--nolink'])
        shutil.rmtree(roman)
        download_roman.download_roman(args, logger)
        assert not roman.exists()

        # Broken links are replaced.
        args.nolink = False
        roman.symlink_to(root/'missing')
        download_roman.download_roman(args, logger)
        assert roman.resolve() == alternate.resolve()

        # Using a subdirectory of the current alternate is allowed; the symlink gets updated.
        child = alternate/'roman'
        child.mkdir(exist_ok=True)
        (child/'version.txt').write_text(installed_version)
        nested_args = download_roman.parse_args(['--dir', str(child)])
        download_roman.download_roman(nested_args, logger)
        assert roman.resolve() == child.resolve()
        assert (alternate/'version.txt').read_text() == installed_version

        # Replacing a real directory requires user approval.
        roman.unlink()
        roman.mkdir(exist_ok=True)
        (roman/'old-data').write_text('Old data')
        with mock.patch('galsim.download_cosmos.get_input', return_value='n'), \
             redirect_stdout(StringIO()) as prompt:
            download_roman.download_roman(args, logger)
        assert f'delete {roman.resolve()}' in prompt.getvalue()
        assert f'link to {alternate.resolve()}' in prompt.getvalue()
        assert not roman.is_symlink()
        assert (roman/'old-data').read_text() == 'Old data'

        # Approving the replacement links to the directory named in the prompt.
        with mock.patch('galsim.download_cosmos.get_input', return_value='y'):
            download_roman.download_roman(args, logger)
        assert roman.is_symlink()
        assert roman.resolve() == alternate.resolve()

        # Quiet mode replaces a real directory without prompting or regenerating cached data.
        roman.unlink()
        roman.mkdir(exist_ok=True)
        (roman/'old-data').write_text('Old data')
        args.quiet = True
        download_roman.download_roman(args, logger)
        assert roman.is_symlink()
        assert roman.resolve() == alternate.resolve()


@timer
def test_update_crds():
    """Test various ways that the CRDS data may need to be updated, independent of the STPSF data.
    """
    root = Path('output')
    destination = root/'roman-wcs'/'roman'
    destination.mkdir(parents=True, exist_ok=True)
    filename = destination/'Roman_wcs.fits'
    filename.unlink(missing_ok=True)
    version_file = destination/'version.txt'
    sky_tag = download_roman.data_info['sky_data']['tag']
    version_file.write_text(dedent(f"""\
        2.3.0 2.2.0
        roman_0090.pmap roman_wfi_distortion_0005.rmap
        {sky_tag}
    """))
    (destination/'roman_constants.json').write_text('{"max_sun_angle": 36}\n')
    args = download_roman.parse_args(['--dir', str(destination), '--nolink', '--crds-context', '91'])
    logger = logging.getLogger('galsim')

    with mock_crds_downloads() as latest:
        # At the start, context 90 is installed with rmap 5.
        # The STPSF data is already "2.3.0 2.2.0", so download_roman ignores it and only
        # updates the CRDS data.
        with mock.patch.dict(os.environ):
            os.environ.pop('CRDS_PATH', None)
            download_roman.download_roman(args, logger)
            assert os.environ['CRDS_PATH'] == str(Path.home()/'crds_cache')
        assert version_file.read_text().splitlines() == [
            '2.3.0 2.2.0', 'roman_0091.pmap roman_wfi_distortion_0006.rmap', sky_tag]
        with pyfits.open(filename) as hdus:
            assert hdus[0].header['DISTORTION_MAP'] == 'roman_wfi_distortion_0006.rmap'
            assert hdus['WFI01'].header['ASDFFILE'] == 'roman_wfi_distortion_0006.asdf'

        # The constants file still has any stpsf constants that were already there.
        constants = json.loads((destination/'roman_constants.json').read_text())
        assert constants['max_sun_angle'] == 36

        # A newer context that uses the same map only updates the recorded context.
        args.crds_context = None
        latest.return_value = 'roman_0092.pmap'
        with CaptureLog() as cl:
            download_roman.download_roman(args, cl.logger)
        assert 'uses the installed distortion map' in cl.output
        assert version_file.read_text().splitlines()[1] == (
            'roman_0092.pmap roman_wfi_distortion_0006.rmap')
        with pyfits.open(filename) as hdus:
            # The wcs file doesn't actually change, since the rmap didn't change.
            # So the CRDS_CONTEXT here is still the one that was current when it was made.
            assert hdus[0].header['CRDS_CONTEXT'] == 'roman_0091.pmap'
            assert hdus[0].header['DISTORTION_MAP'] == 'roman_wfi_distortion_0006.rmap'
            assert hdus['WFI01'].header['ASDFFILE'] == 'roman_wfi_distortion_0006.asdf'

        # Repeating with the same current context doesn't update anything.
        with CaptureLog() as cl:
            download_roman.download_roman(args, cl.logger)
        assert 'Roman WCS is already installed for CRDS context roman_0092.pmap' in cl.output

        # A context that uses a new rmap file installs the new wcs information.
        latest.return_value = 'roman_0093.pmap'
        download_roman.download_roman(args, logger)
        assert version_file.read_text().splitlines()[1] == (
            'roman_0093.pmap roman_wfi_distortion_0007.rmap')
        with pyfits.open(filename) as hdus:
            assert hdus[0].header['CRDS_CONTEXT'] == 'roman_0093.pmap'
            assert hdus[0].header['DISTORTION_MAP'] == 'roman_wfi_distortion_0007.rmap'
            assert hdus['WFI01'].header['ASDFFILE'] == 'roman_wfi_distortion_0007.asdf'

        # A new context can also revert to an older rmap.
        latest.return_value = 'roman_0094.pmap'
        download_roman.download_roman(args, logger)
        assert version_file.read_text().splitlines()[1] == (
            'roman_0094.pmap roman_wfi_distortion_0006.rmap')
        with pyfits.open(filename) as hdus:
            assert hdus[0].header['CRDS_CONTEXT'] == 'roman_0094.pmap'
            assert hdus[0].header['DISTORTION_MAP'] == 'roman_wfi_distortion_0006.rmap'
            assert hdus['WFI01'].header['ASDFFILE'] == 'roman_wfi_distortion_0006.asdf'

        # If crds's default context is older than the current installed context, it doesn't
        # revert the installation. Rather, it tells the user they should update their
        # crds installation.
        latest.return_value = 'roman_0092.pmap'
        with CaptureLog() as cl:
            download_roman.download_roman(args, cl.logger)
        assert 'is newer than available context' in cl.output
        assert version_file.read_text().splitlines()[1] == (
            'roman_0094.pmap roman_wfi_distortion_0006.rmap')

        # It's possible to roll-back to an older version by explicitly giving an older context.
        download_roman.main(['--dir', str(destination), '--nolink', '--crds-context',
                             'roman_0093.pmap', '-v1'])
        assert version_file.read_text().splitlines()[1] == (
            'roman_0093.pmap roman_wfi_distortion_0007.rmap')
        with pyfits.open(filename) as hdus:
            assert hdus[0].header['DISTORTION_MAP'] == 'roman_wfi_distortion_0007.rmap'
            assert hdus['WFI01'].header['ASDFFILE'] == 'roman_wfi_distortion_0007.asdf'

        # A malformed context raises an error and leaves the current WCS installed.
        installed_version = version_file.read_text()
        args.crds_context = 'invalid'
        with assert_raises(ValueError) as error:
            download_roman.download_roman(args, logger)
        assert 'Invalid Roman CRDS context' in str(error.exception)
        assert version_file.read_text() == installed_version

        # Likewise a context that doesn't have a distortion map.
        args.crds_context = '95'
        with assert_raises(ValueError) as error:
            download_roman.download_roman(args, logger)
        assert 'has no WFI distortion map' in str(error.exception)
        assert version_file.read_text() == installed_version

    # If crds isn't installed, it raises an error that explains how to install the extra
    # dependencies required for galsim_download_roman.
    with mock.patch.dict(sys.modules, {'crds': None}):
        with assert_raises(ImportError) as error:
            download_roman.download_roman(args, logger)
    assert 'galsim[roman]' in str(error.exception)
    remove_handler()


@timer
def test_convert_aberrations():
    """Check the conversion of the aberration tables into GalSim's preferred format.
    """
    # Convert small versions of the tables for quicker testing.
    root = Path('output')
    data_dir = aberration_dir
    data_info = {
        'stpsf_data': {
            '2.3.0': {
                'dir': data_dir,
                'data_dir': data_dir,
                'sources': download_roman.data_info['stpsf_data']['2.3.0']['sources'],
            },
        },
        'filenames': [],
    }
    output_dir = root/'converted'
    logger = logging.getLogger('galsim')
    download_roman.convert_aberrations(data_info, output_dir, {}, logger)

    # Check that the converted npz files have the same underlying information as the
    # original files.
    for band, output_band, nf, nz in [('F062', 'F062', 25, 210),
                                      ('F158', 'F158', 25, 210),
                                      ('GRISM0', 'Grism0', 5, 45),
                                      ('GRISM1', 'Grism1', 5, 45),
                                      ('PRISM', 'Prism', 5, 45)]:
        filename = output_dir/f'Roman_postSCIPA_aberrations_{output_band}.npz'
        source = f'WFI/aberrations/{band}_{nf}fields_zernike_Z{nz}_multiwavelength.csv'
        assert source in data_info['stpsf_data']['2.3.0']['sources']
        assert filename.name in data_info['filenames']
        with np.load(filename) as data:
            coefficients = data['coefficients']
            positions = data['positions']
            assert coefficients.shape == (18, nf, 2, nz+1)
            assert coefficients.dtype == np.float64
            np.testing.assert_array_equal(coefficients[..., 0], 0.)
            np.testing.assert_array_equal(data['waves'], [1000., 1500.])
            for sca in range(1, 19):
                for position in range(1, nf+1):
                    if nf == 25:
                        x = (position-1)%5*1000
                        y = (position-1)//5*1000
                    else:
                        x, y = [(2000, 2000), (0, 0), (4000, 0),
                                (0, 4000), (4000, 4000)][position-1]
                    np.testing.assert_array_equal(
                        positions[sca-1, position-1], [x+1, y+1])
                    for index, wave in enumerate([1000., 1500.]):
                        expected = [sca, position, wave, position**2]+list(range(5, nz+1))
                        np.testing.assert_array_equal(
                            coefficients[sca-1, position-1, index, 1:], expected)
            assert data['units'] == 'm'
            assert data['bandpass'] == output_band
            assert data['data_version'] == '2.3.0'
            assert data['source'] == str(data_dir.resolve())

    # Compare our thin-plate splite fit to what scipy's RBFInterpolator does.
    # It should give the same answers both in the grid and outside it.
    from scipy.interpolate import RBFInterpolator
    from galsim.roman import n_pix, roman_psfs
    with np.load(output_dir/'Roman_postSCIPA_aberrations_F062.npz') as data:
        centers = (data['positions'][6]-(n_pix+1)/2)/n_pix
        # Doing all 210 aberrations caused trouble for the SciPy solver on Python 3.11.
        # Probably a bug they've solved since the last 3.11 version, but checking all 210
        # is pretty overkill for this purpose. So just test Z4 to Z11.
        coefficients = data['coefficients'][6, :, :, 4:12]
        reference = RBFInterpolator(centers, coefficients,
                                    kernel='thin_plate_spline', smoothing=0.01, degree=1)
        for query in [galsim.PositionD(1, 1), galsim.PositionD(1789, 2345),
                      galsim.PositionD(4200, 4200)]:
            actual = roman_psfs._interp_aberrations(data['interpolants'][6], centers, query)
            normalized = (np.array([[query.x, query.y]])-(n_pix+1)/2)/n_pix
            np.testing.assert_allclose(actual[:, 4:12], reference(normalized)[0],
                                       rtol=1.e-12, atol=1.e-12)

    # The grism/prism quadratic recovers all five samples at both wavelengths through Z45.
    for band in ['Grism0', 'Grism1', 'Prism']:
        with np.load(output_dir/f'Roman_postSCIPA_aberrations_{band}.npz') as data:
            centers = (data['positions'][6]-(n_pix+1)/2)/n_pix
            for row, position in zip(data['coefficients'][6], data['positions'][6]):
                actual = roman_psfs._interp_aberrations(
                    data['interpolants'][6], centers, galsim.PositionD(*position))
                np.testing.assert_allclose(actual[:, 4:], row[:, 4:], rtol=1.e-12, atol=1.e-12)

    # Incompatible reference-data versions are rejected before overwriting output.
    before = filename.read_bytes()
    incompatible = root/'incompatible-stpsf-2.3'
    incompatible.mkdir(exist_ok=True)
    (incompatible/'version.txt').write_text('2.0.0\n')
    data_info['stpsf_data']['2.3.0']['data_dir'] = incompatible
    with assert_raises(ValueError):
        download_roman.convert_aberrations(data_info, output_dir, {}, logger)
    assert filename.read_bytes() == before


@timer
def test_convert_pupils():
    """Check the conversion of pupil plane images.
    """
    root = Path('output')
    data_dir = stpsf_2_3_dir
    data_info = {
        'stpsf_data': {
            '2.3.0': {
                'dir': data_dir,
                'data_dir': data_dir,
                'sources': download_roman.data_info['stpsf_data']['2.3.0']['sources'],
            },
        },
        'filenames': [],
    }
    output = root/'converted'
    logger = logging.getLogger('galsim')
    download_roman.convert_pupils(data_info, output, {}, logger)

    # Check that the converted npz files have the same images as the original files.
    for band in ['F062', 'F158', 'Prism', 'Grism']:
        for sca in [1, 2, 18]:
            source = data_dir/'WFI'/'pupils'/(
                f'RST_WFI_pupil_{band}_WFI{sca:02d}_allfieldpoints.fits.gz')
            original, header = pyfits.getdata(source, header=True)
            filename = output/f'Roman_pupils_{band}_SCA{sca:02d}.npz'
            assert source.relative_to(data_dir).as_posix() in data_info['stpsf_data']['2.3.0']['sources']
            assert filename.name in data_info['filenames']
            with np.load(filename) as data:
                for number in range(1, 26):
                    np.testing.assert_array_equal(data[f'pupil_{number}'], original[number-1])
                assert data['pupil_plane_scale'] == header['PUPLSCAL']
                assert data['data_version'] == '2.3.0'
                assert data['source'] == str(data_dir.resolve())

    # An incompatible upstream release is rejected before replacing converted data.
    filename = output/'Roman_pupils_F062_SCA01.npz'
    before = filename.read_bytes()
    incompatible = root/'incompatible-stpsf-2.3'
    incompatible.mkdir(exist_ok=True)
    (incompatible/'version.txt').write_text('2.2.0\n')
    data_info['stpsf_data']['2.3.0']['data_dir'] = incompatible
    with assert_raises(ValueError):
        download_roman.convert_pupils(data_info, output, {}, logger)
    assert filename.read_bytes() == before


@timer
def test_convert_highres_pupils():
    """Check that the highres pupil images are copied to the right places.
    """
    # Reusable STPSF inputs remain intact while every staged pupil preserves its original bytes.
    # Keep small test artifacts in output for inspection after failures.
    root = Path('output')
    source_dir = stpsf_2_2_dir
    data_info = {
        'stpsf_data': {
            '2.2.0': {
                'dir': source_dir,
                'data_dir': source_dir,
                'sources': download_roman.data_info['stpsf_data']['2.2.0']['sources'],
            },
        },
        'filenames': [],
    }
    output = root/'converted'
    logger = logging.getLogger('galsim')
    constants = {}
    download_roman.convert_highres_pupils(data_info, output, constants, logger)

    # Check that the copied fits files are identical to the originals.
    for band, prefix in pupil_prefixes.items():
        for sca in range(1, 19):
            source = source_dir/'WFI'/'pupils'/f'{prefix}_WFI{sca:02d}.fits.gz'
            target = output/f'RST_HighresPupil_{band}_WFI{sca:02d}.fits.gz'
            assert target.read_bytes() == source.read_bytes()
            assert target.name in data_info['filenames']

    # The representative pupil supplies the basename, diameter, sampling, and obscuration.
    assert constants['pupil_plane_file'] == 'RST_HighresPupil_F129_WFI02.fits.gz'
    assert constants['diameter'] == 2.3645
    assert constants['pupil_plane_scale'] == 0.01
    np.testing.assert_allclose(constants['obscuration'], 0.30, rtol=0, atol=0.002)

    # There is a slightly different path if dir=None. In this case the files get moved
    # rather than copied, since we don't need to save the download version.
    source = source_dir/'WFI'/'pupils'/'RST_WIM_Filter_F129_WFI02.fits.gz'
    original = source.read_bytes()
    downloaded = root/'stpsf-2.2-download'
    shutil.copytree(source_dir, downloaded, dirs_exist_ok=True)
    data_info['stpsf_data']['2.2.0']['dir'] = None
    data_info['stpsf_data']['2.2.0']['data_dir'] = downloaded
    download_roman.convert_highres_pupils(data_info, output, constants, logger)
    assert (output/constants['pupil_plane_file']).read_bytes() == original


@timer
def test_convert_throughputs():
    """Check that throughput conversion derives the correct collecting area in cm^2.
    """
    root = Path('output')
    data_dir = stpsf_2_3_dir
    output = root/'converted'
    output.mkdir(exist_ok=True)
    data_info = {
        'stpsf_data': {
            '2.3.0': {'data_dir': data_dir},
        },
        'technical_data': download_roman.data_info['technical_data'],
        'filenames': [],
    }
    constants = {}
    # The synthetic SCA 1 F158 peak has throughput 0.7 and effective area 2.52 m^2.
    # This implies a collecting area of 2.52 / 0.7 = 3.6 m^2 = 36000 cm^2.
    effective_area = b'# Effective area in m^2\nWave,F158\n1.0,0\n1.101,2.52\n1.2,0\n'
    logger = logging.getLogger('galsim')
    with mock.patch.object(download_roman, 'open_url', return_value=BytesIO(effective_area)):
        download_roman.convert_throughputs(data_info, output, constants, logger)
    assert constants['collecting_area'] == 36000.

    # If the effective_area and throughput are not consistent with a single overall normalization,
    # it rejects the calculation and raises an error.
    wrong_area = effective_area.replace(b'1.2,0', b'1.2,0.5')
    with mock.patch.object(download_roman, 'open_url', return_value=BytesIO(wrong_area)):
        with assert_raises(ValueError) as error:
            download_roman.convert_throughputs(data_info, output, {}, logger)
    assert 'throughput and effective-area tables disagree' in str(error.exception)


@timer
def test_convert_sky_backgrounds():
    """Check that sky background conversion adds the per-filter thermal rates.
    """
    # Imaging rates use GalSim filter names. The prism and grism default to zero.
    root = Path('output')
    output = root/'converted'
    output.mkdir(exist_ok=True)
    sky_file = root/'Roman_sky_spectra.npz'
    np.savez_compressed(sky_file, max_sun_angle=36)
    thermal_file = root/'thermal_backgrounds.ecsv'
    thermal_file.write_text('# Thermal rates in e-/pix/s\nfilter, rate\nF129, 0.01\nF158, 0.048\n')
    data_info = {
        'sky_data': {'source': sky_file},
        'technical_data': {'thermal_background_url': thermal_file.resolve().as_uri()},
        'filenames': [],
    }
    constants = {}
    logger = logging.getLogger('galsim')
    download_roman.convert_sky_backgrounds(data_info, output, constants, logger)
    assert constants['thermal_backgrounds'] == {
        'J129': 0.01,
        'H158': 0.048,
        'Grism_0thOrder': 0.,
        'Grism_1stOrder': 0.,
        'SNPrism': 0.,
    }


@timer
def test_convert_wcs():
    """Check the conversion of the wcs from the CRDS format to GalSim's FITS format.
    """
    # Setup fake synthetic WCS files to test against.
    root = Path('output')
    output = root/'converted'
    output.mkdir(exist_ok=True)
    filename = output/'Roman_wcs.fits'
    filename.unlink(missing_ok=True)
    data_info = {
        'crds_data': {
            'context': 'roman_0091.pmap',
            'distortion_map': 'roman_wfi_distortion_0006.rmap',
            'crds_client_version': 'test',
            'sources': [crds_references[6, sca] for sca in range(1, 19)],
        },
        'filenames': [],
    }
    constants = {}
    logger = logging.getLogger('galsim')
    download_roman.convert_wcs(data_info, output, constants, logger)

    assert data_info['filenames'] == [filename.name]
    with pyfits.open(filename) as hdus:
        header = hdus[0].header
        # Check the WFI center position in the telescope frame.
        np.testing.assert_allclose(header['WFI_CENTER_V2'], 1164.605, rtol=0, atol=1.e-8)
        np.testing.assert_allclose(header['WFI_CENTER_V3'], -1524.113333333333, rtol=0, atol=1.e-8)

        # There is one hdu per SCA.
        assert [hdu.name for hdu in hdus[1:]] == [f'WFI{sca:02d}' for sca in range(1, 19)]

        # Just grab one of them to compare.
        wcs, _ = galsim.wcs.readFromFitsHeader(hdus['WFI01'].header)

    # GalSim can use the converted TAN-SIP coefficients directly. The test fixture
    # puts the center at GalSim pixel (2044.5, 2044.5) with 0.11 arcsec per pixel.
    x, y = 3051.5, 1453.5
    expected = [1406. + 0.11*(x-2044.5), -1000. + 0.11*(y-2044.5)]
    np.testing.assert_allclose(wcs.xyToradec(x, y, units=galsim.arcsec), expected,
                               rtol=0, atol=1.e-6)
    np.testing.assert_allclose(wcs.radecToxy(*expected, units=galsim.arcsec), (x, y),
                               rtol=0, atol=1.e-5)

    # The average gaps are computed from the SCA geometry.
    # These values are correct for the synthetic test fixture.
    assert constants['horizontal_gap'] == 301
    assert constants['top_vertical_gap'] == 820
    assert constants['bottom_vertical_gap'] == 390


@timer
def test_missing_roman_data():
    """Missing or obsolete Roman PSF data should explain how to install the required data.
    """
    # Functions in the roman module that need the stpsf-data give an error that explains
    # how to download the data.
    import galsim.roman
    root = Path('output')/'missing-share'
    with mock.patch.object(galsim.meta_data, 'share_dir', str(root)):
        with assert_raises(OSError) as error:
            galsim.roman.getPSF(1, 'H158', wavelength=1500.)
        assert 'not installed' in str(error.exception)
        assert 'galsim_download_roman' in str(error.exception)

    # An existing installation with an old version gives an update message.
    root = Path('output')/'obsolete'
    roman_dir = root/'roman'
    roman_dir.mkdir(parents=True, exist_ok=True)
    version_file = roman_dir/'version.txt'
    version_file.write_text('2.2.0\n')
    with mock.patch.object(galsim.meta_data, 'share_dir', str(root)):
        with assert_raises(OSError) as error:
            galsim.roman.getPSF(1, 'H158', wavelength=1500.)
        assert 'installed: 2.2.0' in str(error.exception)
        assert 'required: 2.3.0 2.2.0' in str(error.exception)
        assert 'galsim_download_roman to update' in str(error.exception)

    # The other front-end user functions give similar errors:
    bandpass = galsim.roman.getBandpass('H158')
    world_pos = galsim.CelestialCoord(90*galsim.degrees, 0*galsim.degrees)
    constants_file = roman_dir/'roman_constants.json'
    constants_file.unlink(missing_ok=True) # in case written in a previous test run.
    with mock.patch.object(galsim.meta_data, 'share_dir', str(root)):
        # getWCS
        with assert_raises(OSError) as error:
            galsim.roman.getWCS(world_pos=world_pos)
        assert 'Roman WCS data are missing' in str(error.exception)
        assert 'galsim_download_roman' in str(error.exception)

        # getBandpass or getBandpasses (same message)
        with assert_raises(OSError) as error:
            galsim.roman.getBandpass('H158')
        assert 'Roman throughput data are missing' in str(error.exception)
        assert 'galsim_download_roman' in str(error.exception)

        # applyIPC
        with assert_raises(OSError) as error:
            galsim.roman.applyIPC(galsim.ImageD(5,5), SCA=1)
        assert 'Roman IPC kernels are missing' in str(error.exception)
        assert 'galsim_download_roman' in str(error.exception)

        # accessing a constant
        with assert_raises(OSError) as error:
            galsim.roman.diameter
        assert 'Roman constants are missing' in str(error.exception)
        assert 'galsim_download_roman' in str(error.exception)

        # getSkyLevel actually hits the missing constants file first:
        with assert_raises(OSError) as error:
            galsim.roman.getSkyLevel(bandpass=bandpass, world_pos=world_pos)
        assert 'Roman constants are missing' in str(error.exception)
        assert 'galsim_download_roman' in str(error.exception)

        # ... but if the constants are preset and not the background, it gives a message about
        # the backgrounds being missing.
        constants_file.write_text('{"collecting_area": 36000}\n')
        with assert_raises(OSError) as error:
            galsim.roman.getSkyLevel(bandpass=bandpass, world_pos=world_pos)
        assert 'Roman sky background data are missing' in str(error.exception)
        assert 'galsim_download_roman' in str(error.exception)


if __name__ == '__main__':
    runtests(__file__)
