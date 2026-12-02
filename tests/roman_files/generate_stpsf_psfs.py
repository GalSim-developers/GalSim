"""Generate Roman PSF references using current STPSF pupils and aberrations.

Run from the repository root with STPSF and its reference data installed::

    STPSF_PATH=/path/to/current-stpsf-data python tests/roman_files/generate_stpsf_psfs.py

Pupils and aberrations use STPSF reference data 2.3.0. STPSF performs its own
field/wavelength interpolation and pupil selection. No GalSim products or optical
method mocks are used. High-frequency OPD is excluded because GalSim does not yet
include that component. Reference images retain STPSF's native output orientation.

The eight reference cases retain STPSF's SIAF distortion helper and POPPY's
pixel binning to compare GalSim's WCS rendering. Native optical distortion in the
new pupil masks is present in both calculations. Use the bundled January 2022 Roman SIAF
for this comparison. PySIAF also supplies the sky
positions and telescope attitude, independently of GalSim's TAN-SIP implementation.
The GalSim WCS fixture uses the preflight references selected by CRDS context
``roman_0102.pmap`` for March 20, 2025, which reproduce the bundled SIAF transforms.

The cases mix SCAs, bands, chip positions, and wavelengths, including all four
corners of the camera without taking the Cartesian product of those choices.
POPPY's Zernike phase is temporarily patched to continue outside its normalization
circle. A direct pure-piston probe verifies this behavior during generation.

One separate, finely sampled SCA 8 image resolves its split diffraction spike.
It is used only to compare the spike directions, retaining normal STPSF phase handling.
"""

import argparse
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import astropy.units as u
from astropy.io import fits
import crds
import numpy as np
import poppy
import pysiaf
from pysiaf.utils import rotations
import stpsf

from galsim import download_roman


# Monkey patch to fix a bug in Poppy. See https://github.com/spacetelescope/poppy/pull/694
def poppy_clips_phase():
    """Determine whether POPPY zeros Zernike OPD outside the normalization circle."""
    # A pure piston is constant everywhere, so an exterior zero unambiguously
    # identifies clipping without comparing PSFs or duplicating a Zernike evaluator.
    piston = 1.e-9
    optic = poppy.ZernikeWFE(coefficients=[piston]*u.m, radius=1*u.m)
    wave = poppy.Wavefront(npix=8, diam=4.)
    y, x = wave.coordinates()
    outside = np.hypot(x, y) > 1
    opd = optic.get_opd(wave)
    np.testing.assert_allclose(opd[~outside], piston, rtol=1.e-12, atol=0)
    if np.all(opd[outside] == 0):
        return True
    else:
        np.testing.assert_allclose(opd[outside], piston, rtol=1.e-12, atol=0)
        return False

# This will be patched in as poppy.ZernikeWFE.get_opd
def unclipped_zernike_opd(self, wave):
    """Temporarily continue POPPY's Zernike phase beyond its normalization circle."""
    # Use POPPY's own radial polynomials and Noll ordering, with no GalSim calculation.
    # The normalization circle sets the coefficient scale, not the illuminated pupil.
    y, x = self.get_coordinates(wave)
    rho = np.hypot(x, y)/self.radius.to_value(u.m)
    theta = np.arctan2(y, x)
    opd = np.zeros(wave.shape)
    for j, coefficient in enumerate(self.coefficients, 1):
        coefficient = coefficient.to_value(u.m)
        if coefficient == 0:
            continue
        n, m = poppy.zernike.noll_indices(j)
        radial = poppy.zernike.R(n, m, rho)
        if m == 0:
            term = np.sqrt(n+1)*radial
        elif m > 0:
            term = np.sqrt(2*(n+1))*radial*np.cos(m*theta)
        else:
            term = np.sqrt(2*(n+1))*radial*np.sin(abs(m)*theta)
        opd += coefficient*term
    if self.aperture_stop:
        opd[rho > 1] = 0
    return opd


def make_reference(sca, band, position, wavelength, aperture, size):
    """Use normal STPSF pupil and aberration selection.
    """
    wfi = stpsf.WFI()
    wfi.detector = 'WFI%02d' % sca
    wfi.filter = band
    wfi.detector_position = position
    pupil_header = fits.getheader(wfi.pupil)
    image_scale = wavelength*1.e-9 / (
        2*pupil_header['NAXIS1']*pupil_header['PUPLSCAL']) * (180/np.pi) * 3600
    padding = 0
    if aperture is not None:
        # Eight samples per detector pixel permit square-pixel integration below.
        image_scale = (aperture.XSciScale + aperture.YSciScale)/2/8
        # The distortion warp can sample beyond the requested stamp. Supply a four-pixel
        # detector margin and crop it after warping, before pixel integration.
        padding = 4*8

    # STPSF adds a detector-specific wavefront-error map to the Zernike aberrations.
    # GalSim currently uses only the Zernike table, so disable that extra map.
    # The public pupilopd setter rejects assignments after a detector is selected, so
    # update the private attribute directly.
    # Note: The extra wavefront map changes the image by <1% in L2 norm of the difference,
    # and the size by <5e-4 in YJH bands. It's a bit more in bluer bands, but still small.
    # It does change some micro features of the image, so our tests that the images match
    # at each pixel fail if we don't disable it here.
    wfi._pupilopd = None
    wfi.options['jitter'] = None
    wfi.options['add_ipc'] = False
    wfi.pixelscale = image_scale
    result = wfi.calc_psf(monochromatic=wavelength * 1.e-9, fov_pixels=size+2*padding,
                          detector_oversample=1, fft_oversample=3)

    # The primary image is optical only; detector effects are in separate extensions.
    # Keep STPSF's native output orientation, including its WFI pupil/phase inversion.
    header = fits.Header()
    header['WAVELEN'] = wavelength*1.e-9
    header['DETXPIXL'], header['DETYPIXL'] = position
    header['PIXELSCL'] = image_scale
    if aperture is None:
        image = result[0].data
    else:
        # Integrate the oversampled image over the pixels.
        # STPSF records zero-based pixels, whereas PySIAF's SCI coordinates are
        # one-based. This affects only the distortion helper's input metadata.
        result[0].header['DET_X'] = position[0]+1
        result[0].header['DET_Y'] = position[1]+1
        distorted = stpsf.distortion.distort_image(result, aper=aperture)
        distorted = distorted[padding:-padding, padding:-padding]
        image = poppy.utils.rebin_array(distorted, rc=(8, 8))
        header['PIXELSCL'] = image_scale*8
        header['SIAFVER'] = pysiaf.__version__
    image /= image.sum()

    header['SCA'] = sca
    header['BANDPASS'] = band
    header['STPSFVER'] = stpsf.__version__
    header['POPPYVER'] = poppy.__version__
    header['ABERDATA'] = (Path(stpsf.utils.get_stpsf_data_path())/'version.txt').read_text().strip()
    header['PUPLDATA'] = (Path(wfi.pupil).parents[2]/'version.txt').read_text().strip()

    return image, header


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--crds-context', default='roman_0102.pmap',
                        help='Roman CRDS context [default: %(default)s]')
    args = parser.parse_args()

    # Monkey patch poppy if the current version still has the bug reported here:
    # https://github.com/spacetelescope/poppy/pull/694
    if poppy_clips_phase():
        poppy.ZernikeWFE.get_opd = unclipped_zernike_opd
    assert not poppy_clips_phase()

    if True:
        # Test at 8 points in the focal plane across different SCAs, filters, position
        # on the sensor, and wavelength relative to the band fiducial.
        # Positions are zero-based science pixels.
        cases = [
            (7, 'F184', (2043, 2043), 1842.),  # Chip center, fiducial wavelength.
            (9, 'F129', (8, 8), 1131.),        # Lower left, blue side of band.
            (16, 'F158', (4079, 4079), 1774.), # Upper right, red side of band.
            (18, 'F062', (4079, 8), 620.),     # Lower right, fiducial wavelength.
            (1, 'F087', (8, 4079), 977.),      # Upper left, red side of band.
            (3, 'F106', (2043, 2043), 927.),   # Chip center, blue side of band.
            (11, 'F146', (1031, 3027), 1464.), # Off center, near band fiducial.
            (14, 'F213', (4079, 4079), 2300.), # Upper right, red side of band.
        ]

        # Define one nonzero roll independently with PySIAF. Specify the pointing at the
        # WFI center, then get the V1 boresight and roll for getWCS.
        siaf = pysiaf.Siaf('Roman')
        center = siaf['WFI_CEN']
        fpa_ra, fpa_dec, fpa_pa = 90., 0., 27.
        attitude = rotations.attitude(center.V2Ref, center.V3Ref, fpa_ra, fpa_dec, fpa_pa)
        v1_ra, v1_dec = rotations.pointing(attitude, 0, 0)
        v1_pa = rotations.posangle(attitude, 0, 0)
        references = []
        for sca, band, position, wavelength in cases:
            aperture = siaf['WFI%02d_FULL' % sca]
            aperture.set_attitude_matrix(attitude)
            image, header = make_reference(sca, band, position, wavelength,
                                           aperture, 41*8)
            x, y = position[0]+1, position[1]+1
            ra, dec = aperture.sci_to_sky(x, y)
            header['FPA_RA'], header['FPA_DEC'], header['FPA_PA'] = fpa_ra, fpa_dec, fpa_pa
            header['V1_RA'], header['V1_DEC'], header['V3_PA'] = v1_ra, v1_dec, v1_pa
            header['STAR_RA'], header['STAR_DEC'] = ra, dec
            # Finite differences in a local west/north tangent plane give the
            # independent sky Jacobian. Longitude increments include cos(dec).
            for axis, dx, dy in [('X', 1, 0), ('Y', 0, 1)]:
                ra1, dec1 = aperture.sci_to_sky(x+dx, y+dy)
                header['DUD'+axis] = -(ra1-ra)*np.cos(np.deg2rad(dec))*3600
                header['DVD'+axis] = (dec1-dec)*3600
            hdu_type = fits.PrimaryHDU if not references else fits.ImageHDU
            references.append(hdu_type(image.astype(np.float32), header=header))

        # In addition to the images drawn on the science images including the pixel integration,
        # we draw the SCA 8 profile at finer resolution. This one is particularly interesting,
        # since one of the diffraction spikes visibly splits into two lines, so the position
        # of this split is a strong validation of the overall orientation of the profile.
        sca, band, position, wavelength = 8, 'F184', (2043, 2043), 1842.
        image, header = make_reference(sca, band, position, wavelength,
                                       None, 2049)
        # Keep the 104-116 degree sector at 350-400 lambda/D used by the spike test,
        # with at least 16 pixels of margin for cubic interpolation. Preserve pixel
        # coordinates relative to the PSF center, which is outside this cutout.
        center = (image.shape[0]-1)//2
        header['GS_XMIN'] = 639-center
        header['GS_YMIN'] = 1650-center
        image = image[1650:1840, 639:869]
        spike_filename = Path(__file__).with_name('stpsf_spikes.fits')
        fits.PrimaryHDU(image.astype(np.float32), header=header).writeto(
            spike_filename, overwrite=True)
        print('Wrote', spike_filename)

    filename = Path(__file__).with_name('stpsf_psfs.fits')
    fits.HDUList(references).writeto(filename, overwrite=True)
    print('Wrote', filename)

    # Make a test fixture from the crds context that corresponds to the above PySIAF aperture.
    # This keeps the test consistent rather than dependent on any crds updates that get
    # installed with galsim_download_roman.
    logger = logging.getLogger('galsim')
    context, distortion_map = download_roman._check_crds_data(args.crds_context, logger)
    crds_data = {'context': context, 'distortion_map': distortion_map,
                 'crds_client_version': crds.__version__, 'sources': []}
    # crds selects the right rmap based on the date. This context has newer maps from
    # commissioning data that get selected if the date is after launch. Set the date to
    # a pre-launch date so it returns the same pre-flight solution we have from PySIAF.
    parameters = {
        'ROMAN.META.INSTRUMENT.NAME': 'WFI',
        'ROMAN.META.INSTRUMENT.OPTICAL_ELEMENT': 'F129',
        'ROMAN.META.EXPOSURE.START_TIME': '2025-03-20T09:02:00',
    }
    for sca in range(1, 19):
        detector = f'WFI{sca:02d}'
        parameters['ROMAN.META.INSTRUMENT.DETECTOR'] = detector
        refs = crds.getreferences(parameters, reftypes=['distortion'], context=context,
                                  observatory='roman')
        crds_data['sources'].append(Path(refs['distortion']))
    destination = filename.parent/'stpsf_wcs'/'roman'
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as directory:
        data_info = {'crds_data': crds_data, 'filenames': []}
        download_roman.convert_wcs(data_info, Path(directory), {}, logger)
        wcs_filename = Path(directory)/'Roman_wcs.fits'
        wcs_filename.replace(destination/wcs_filename.name)
    print('Wrote', destination/'Roman_wcs.fits')
