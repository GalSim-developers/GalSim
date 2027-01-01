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

import logging
import os
import sys
import numpy as np
import datetime
from unittest import mock

import galsim
import galsim.roman
from galsim_test_helpers import *


@timer
def test_roman_wcs():
    """Test Roman WCS pixel areas, detector membership, and pointing round trips.
    """
    # Build the full focal plane at several visible pointings with different rolls.
    date = datetime.date(2025, 3, 20)
    pointings = [(90., 10., 0.), (270., -30., 45.), (0., 65., -70.)]
    n_pix = galsim.roman.n_pix
    center = (n_pix+1)/2
    image_center = galsim.PositionD(center, center)
    for ra, dec, roll in pointings:
        wfi_center = galsim.CelestialCoord(ra*galsim.degrees, dec*galsim.degrees)
        telescope_PA = roll*galsim.degrees
        gs_wcs_dict = galsim.roman.getWCS(world_pos=wfi_center,
                                          telescope_PA=telescope_PA, date=date)
        assert set(gs_wcs_dict) == set(range(1, galsim.roman.n_sca+1))

        for sca, wcs in gs_wcs_dict.items():
            # The SCA center has the expected pixel area and belongs to that SCA.
            np.testing.assert_allclose(wcs.pixelArea(image_pos=image_center), 0.012, atol=0.001)
            sca_center = wcs.toWorld(image_center)
            assert galsim.roman.findSCA(gs_wcs_dict, sca_center) == sca

            # Points near the left and top edges are found to be in the sca.
            for inside in (galsim.PositionD(10, center), galsim.PositionD(center, 4000)):
                world_pos = wcs.toWorld(inside)
                assert galsim.roman.findSCA(gs_wcs_dict, world_pos) == sca
                assert galsim.roman.findSCA(gs_wcs_dict, world_pos, include_border=True) == sca

            # Points slightly off the edge are only included if include_border=True.
            for outside in (galsim.PositionD(-2., center), galsim.PositionD(center, n_pix+3)):
                world_pos = wcs.toWorld(outside)
                assert galsim.roman.findSCA(gs_wcs_dict, world_pos) is None
                assert galsim.roman.findSCA(gs_wcs_dict, world_pos, include_border=True) == sca

            # Check the ability of convertCenter to find the center of the focal plane.
            est_center = galsim.roman.convertCenter(sca_center, int(sca), telescope_PA=telescope_PA,
                                                    date=date)
            assert est_center.distanceTo(wfi_center) < 0.5*galsim.arcsec

    # Check whether we're allowed to look at certain positions on certain dates.
    # Let's choose RA=90 degrees, dec=10 degrees.
    # We know that it's best to look about 90 degrees from the Sun.  So on the vernal and autumnal
    # equinox, this should be a great place to look, but not midway in between.
    pos = galsim.CelestialCoord(90.*galsim.degrees, 10.*galsim.degrees)
    assert galsim.roman.allowedPos(pos, datetime.date(2025,3,20))
    assert galsim.roman.allowedPos(pos, datetime.date(2025,9,20))
    assert not galsim.roman.allowedPos(pos, datetime.date(2025,6,20))
    assert galsim.roman.bestPA(pos, datetime.date(2025,6,20)) is None

    # Finally make sure it does something reasonable for the observatory position angle.
    # When the sun is at (0,0), and we look at (90,0), +V3 points west toward the Sun,
    # giving a PA of -90 degrees.
    pos = galsim.CelestialCoord(90.*galsim.degrees, 0.*galsim.degrees)
    test_date = datetime.datetime(2025,3,20,9,2)
    pa = galsim.roman.bestPA(pos, test_date)
    np.testing.assert_almost_equal(pa.rad, -np.pi/2, decimal=3)

    # If the sun is more than 90 degrees away, it still works.
    # (This wasn't true with the original gnomonic projection that bestPA used to use.)
    pos = galsim.CelestialCoord(90.1*galsim.degrees, 0.*galsim.degrees)
    pa = galsim.roman.bestPA(pos, test_date)
    np.testing.assert_almost_equal(pa.rad, -np.pi/2, decimal=3)

    # Now make it look at the same RA as the sun but quite different declination.  It wants +V3
    # pointing north toward the Sun, so we'll get a PA of 0 degrees.
    pos = galsim.CelestialCoord(0.*galsim.degrees, -70.*galsim.degrees)
    pa = galsim.roman.bestPA(pos, test_date)
    np.testing.assert_almost_equal(pa.rad, 0., decimal=3)

    # The default wcs uses this position angle.
    default_wcs = galsim.roman.getWCS(pos, date=test_date, SCAs=1)[1]
    assert default_wcs.telescope_PA == pa

    # Supplying the roll explicitly gives the same mapping
    explicit_wcs = galsim.roman.getWCS(pos, telescope_PA=pa, date=test_date, SCAs=1)[1]
    pixel = galsim.PositionD(1024, 3072)
    world1 = default_wcs.toWorld(pixel)
    world2 = explicit_wcs.toWorld(pixel)
    assert world2.distanceTo(world1) < 1.e-8*galsim.arcsec

    # Also if the boresight is given explicitly.
    explicit_wcs = galsim.roman.getWCS(boresight=default_wcs.boresight, telescope_PA=pa,
                                       date=test_date, SCAs=1)[1]
    world3 = explicit_wcs.toWorld(pixel)
    assert world3.distanceTo(world1) < 1.e-8*galsim.arcsec

    # Check that convertCenter with no telescope_PA finds the right location.
    # Use SCA=16 near the edge, where the bestPA iteration is particularly important.
    # Specifically we check that the WCS that gets produced puts the center of the SCA
    # at the requested position.
    sky_center = galsim.roman.convertCenter(pos, 16, date=test_date)
    sca_wcs = galsim.roman.getWCS(sky_center, date=test_date, SCAs=16)[16]
    assert sca_wcs.toWorld(image_center).distanceTo(pos) < 0.5*galsim.arcsec

    # The tol parameter to convertCenter is deprecated.
    with assert_warns(galsim.GalSimDeprecationWarning):
        sky_center2 = galsim.roman.convertCenter(pos, 16, date=test_date, tol=0.5*galsim.arcsec)
    assert sky_center2== sky_center

    # Looking toward the sun doesn't have a "best" PA.
    sun_pos= galsim.CelestialCoord(0*galsim.degrees, 0*galsim.degrees)
    sun_pa = galsim.roman.bestPA(sun_pos, test_date)
    assert sun_pa is None

    # When the pointing is exactly at either pole, north and south are ill-defined. We choose
    # to define them as the direction for a point slightly off the exact pole with the given RA.
    north1 = galsim.CelestialCoord(0*galsim.degrees, 90*galsim.degrees)
    north2 = galsim.CelestialCoord(45*galsim.degrees, 90*galsim.degrees)
    south1 = galsim.CelestialCoord(0*galsim.degrees, -90*galsim.degrees)
    south2 = galsim.CelestialCoord(45*galsim.degrees, -90*galsim.degrees)
    north1_pa = galsim.roman.bestPA(north1, test_date)
    north2_pa = galsim.roman.bestPA(north2, test_date)
    south1_pa = galsim.roman.bestPA(south1, test_date)
    south2_pa = galsim.roman.bestPA(south2, test_date)
    np.testing.assert_allclose(abs(north1_pa.deg), 180, atol=0.1)
    np.testing.assert_allclose(north2_pa.deg, -135, atol=0.1)
    np.testing.assert_allclose(south1_pa.deg, 0, atol=0.1)
    np.testing.assert_allclose(south2_pa.deg, -45, atol=0.1)

    # Check various invalid inputs to getWCS:
    # Invalid to give both world_pos and boresight.
    with assert_raises(galsim.GalSimIncompatibleValuesError):
        galsim.roman.getWCS(world_pos=pos, boresight=default_wcs.boresight, telescope_PA=pa)
    # Invalid to give boresight without telescope_PA or vice versa.
    with assert_raises(galsim.GalSimIncompatibleValuesError):
        galsim.roman.getWCS(boresight=default_wcs.boresight)
    with assert_raises(galsim.GalSimIncompatibleValuesError):
        galsim.roman.getWCS(telescope_PA=pa)
    with assert_raises(TypeError):
        galsim.roman.getWCS(world_pos=galsim.PositionD(300,400))
    with assert_raises(galsim.GalSimError):
        galsim.roman.getWCS(world_pos=sun_pos, date=test_date)
    with assert_raises(TypeError):
        galsim.roman.getWCS(world_pos=pos, telescope_PA=33.)
    with assert_raises(galsim.GalSimRangeError):
        galsim.roman.getWCS(world_pos=pos, SCAs=[-1,1])
    with assert_raises(galsim.GalSimRangeError):
        galsim.roman.getWCS(world_pos=pos, SCAs=[1,23])

    with assert_raises(TypeError):
        galsim.roman.findSCA(wcs_dict=None, world_pos=pos)
    with assert_raises(TypeError):
        galsim.roman.findSCA(wcs_dict=gs_wcs_dict, world_pos=galsim.PositionD(300,400))

    with assert_raises(galsim.GalSimError):
        galsim.roman.convertCenter(sun_pos, 1, date=test_date)

    # Trying to get the WCS without running galsim_download_roman doesn't work and
    # tells the user to run that command.
    with mock.patch.object(galsim.meta_data, 'share_dir', 'output/missing-roman-wcs'):
        with assert_raises(OSError) as error:
            galsim.roman.getWCS(world_pos=world_pos, date=date)
        assert 'galsim_download_roman' in str(error.exception)


@timer
def test_roman_backgrounds():
    """Test the Roman background estimation routines for basic sanity.
    """
    import datetime

    # The cache does not cover this position near the Sun on the requested date.
    bp_dict = galsim.roman.getBandpasses()
    bp = bp_dict['J129'] # one of the standard filters, doesn't really matter which
    with assert_raises(ValueError) as error:
        galsim.roman.getSkyLevel(
                # near autumn equinox
                bp, world_pos=galsim.CelestialCoord(180.*galsim.degrees, 5.*galsim.degrees),
                date=datetime.date(2025, 9, 15))
    assert 'No available zodiacal light spectrum' in str(error.exception)

    # All SCA centers should have a background spectrum for an allowed pointing near
    # the solar elongation limits, even if a center lies just outside the visibility range.
    # These are some position/dates where the center is very close to edge of visibility.
    # Without the 1 degree slack we allow, some SCAs would have invalid positions for getSkyLevel.
    for ra, dec, date in [(53.1, -28.1, datetime.datetime(2027, 10, 1)),
                          (197., 55., datetime.datetime(2027, 9, 5)),
                          (127., -38., datetime.datetime(2028, 8, 17))]:
        pointing = galsim.CelestialCoord(ra*galsim.degrees, dec*galsim.degrees)
        wcs_dict = galsim.roman.getWCS(pointing, date=date)
        center = (galsim.roman.n_pix+1)/2
        for wcs in wcs_dict.values():
            position = wcs.toWorld(galsim.PositionD(center, center))
            assert galsim.roman.getSkyLevel(bp, position, date=date) > 0.

    # Without a date, use the sky level for the target 90 degrees ahead of the Sun.
    date = datetime.date(2025, 4, 1)
    # With a provided date, this function is relative to the sun's position on that date.
    # So lon=90 here means 90 degrees ahead of the Sun.
    # It returns a position in the sky that has that solar offset for this date.
    position = galsim.CelestialCoord.from_ecliptic(90.*galsim.degrees, 30.*galsim.degrees,
                                                   epoch=2025, date=date)
    sky_level = galsim.roman.getSkyLevel(bp, position)
    ref_sky_level = galsim.roman.getSkyLevel(bp, position, date=date)
    np.testing.assert_allclose(sky_level, ref_sky_level)
    assert sky_level > 0

    # Different detector throughputs produce different background rates for the same filter.
    detector = galsim.roman.getBandpass('J129', SCA=18)
    assert galsim.roman.getSkyLevel(detector, position) != sky_level

    # The same target has a different zodiacal background when the Sun moves.
    later_date = datetime.date(2025, 4, 15)
    assert galsim.roman.getSkyLevel(bp, position, date=later_date) != sky_level

    # Sky counts are proportional to the exposure time.
    sky_level_2 = galsim.roman.getSkyLevel(bp, position, exptime=1.7*galsim.roman.exptime)
    np.testing.assert_allclose(sky_level_2, 1.7*sky_level, rtol=1.e-12)


@timer
def test_roman_bandpass():
    """Test the Roman bandpasses for basic sanity.
    """
    from galsim._pyfits import pyfits

    # Obtain the bandpasses with AB_zeropoint set
    bp = galsim.roman.getBandpasses(AB_zeropoint=True)

    # Check if the zeropoints have been set correctly
    AB_spec = lambda x: (3631e-23)
    AB_sed = galsim.SED(spec=AB_spec, wave_type='nm', flux_type='fnu')
    for filter_name, filter_ in bp.items():
        mag = AB_sed.calculateMagnitude(bandpass=filter_)
        np.testing.assert_almost_equal(mag,0.0,decimal=6,
            err_msg="Zeropoint not set accurately enough for bandpass filter "+filter_name)

    # Do a slightly less trivial check of bandpass-related calculations:
    # Jeff Kruk (at Goddard) took an SED template from the Castelli-Kurucz library, normalized it to
    # a particular magnitude in SDSS g band, and checked the count rates he expects for the Roman
    # bands.  I (RM) independently did the same calculation (downloading the templates and bandpass
    # myself and using GalSim for all the important bits of the calculation) and my results agree a
    # the 5% level.  Given that I didn't quite have the same SED, we were very happy with this level
    # of agreement.  The unit test below reproduces this test, and requires agreement at the 10%
    # level.
    # Jeff used the C-K template with solar metallicity, T=9550K, surface gravity logg=3.95.  I
    # downloaded a grid of templates and just used the nearest one, which has solar metallicity,
    # T=9500K, surface gravity logg=4.0.
    with pyfits.open(os.path.join('roman_files','ckp00_9500.fits')) as fits:
        sed_data = fits[1].data
    lam = sed_data.WAVELENGTH.astype(np.float64)
    t = sed_data.g40.astype(np.float64)
    sed_tab = galsim.LookupTable(x=lam, f=t, interpolant='linear')
    sed = galsim.SED(sed_tab, wave_type='A', flux_type='flambda')

    # Now take the SDSS g bandpass:
    # gfile =  '/Users/rmandelb/Downloads/g.dat'
    bp_dat = np.loadtxt(os.path.join('roman_files','g.dat')).transpose()
    bp_tab = galsim.LookupTable(x=bp_dat[0,:], f=bp_dat[1,:], interpolant='linear')
    bp_ref = galsim.Bandpass(bp_tab, wave_type='A').withZeropoint('AB')
    # Now get a new SED that has magnitude -0.093 in this filter, since that's the normalization
    # that Jeff imposed for his tests.
    sed = sed.withMagnitude(-0.093, bp_ref)

    # Reference count rates, from Jeff:
    reference = {}
    reference['Z087'] = 1.98e10
    reference['Y106'] = 1.97e10
    reference['J129'] = 1.52e10
    reference['H158'] = 1.11e10
    reference['F184'] = 0.58e10
    reference['W146'] = 4.34e10

    # Only 15% accuracy required because did not use quite the same stellar template.  Fortunately,
    # bugs can easily lead to orders of magnitude errors, so this unit test is still pretty
    # non-trivial.
    for filter_name, filter_ in bp.items():
        if filter_name not in reference:
            continue
        flux = sed.calculateFlux(filter_)  # photons / cm^2 / s
        count_rate = flux * galsim.roman.collecting_area  # photons / s
        print(count_rate, reference[filter_name])
        np.testing.assert_allclose(
            count_rate, reference[filter_name], rtol=0.15,
            err_msg="Count rate for stellar model not as expected for bandpass "
            "{0}".format(filter_name))

    # Finally, compare against some external zeropoint calculations from the Roman microlensing
    # group: https://roman.ipac.caltech.edu/sims/MABuLS_sim.html
    # They calculated instrumental zero points, defined such that the flux is 1 photon/sec (taking
    # into account the Roman collecting area).  We convert ours to their definition by adding
    # `delta_zp` calculated below:
    area_eff = galsim.roman.collecting_area
    delta_zp = 2.5 * np.log10(area_eff)

    # Define the zeropoints that they calculated:
    # Note: with the new bandpass changes since their calculation, the agreement is only about
    # 0.3 magnitudes.
    ref_zp = {
        'W146': 27.554,
        'Z087': 26.163
        }
    for key in ref_zp.keys():
        galsim_zp = bp[key].zeropoint + delta_zp
        # They use slightly different versions of the bandpasses, so we only require agreement to
        # 0.1 mag.
        print('zp for %s: '%key, galsim_zp, ref_zp[key])
        np.testing.assert_allclose(galsim_zp, ref_zp[key], atol=0.3,
                                   err_msg="Wrong zeropoint for bandpass "+key)

    # Note: the difference is not due to our default thinning.  This isn't any better.
    nothin_bp = galsim.roman.getBandpasses(AB_zeropoint=True, default_thin_trunc=False)
    for key in ref_zp.keys():
        galsim_zp = nothin_bp[key].zeropoint + delta_zp
        print('nothin zp for %s: '%key, galsim_zp, ref_zp[key])
        np.testing.assert_allclose(galsim_zp, ref_zp[key], atol=0.3,
                                   err_msg="Wrong zeropoint for bandpass "+key)

    # Even with fairly extreme thinning, the error is still 0.3 mag.
    verythin_bp = galsim.roman.getBandpasses(AB_zeropoint=True, default_thin_trunc=False,
                                             relative_throughput=0.05, rel_err=0.1)
    for key in ref_zp.keys():
        galsim_zp = verythin_bp[key].zeropoint + delta_zp
        print('verythin zp for %s: '%key, galsim_zp, ref_zp[key])
        np.testing.assert_allclose(galsim_zp, ref_zp[key], atol=0.3,
                                   err_msg="Wrong zeropoint for bandpass "+key)

    with assert_raises(TypeError):
        galsim.roman.getBandpasses(default_thin_trunc=False, rel_tp=0.05)
    with assert_warns(galsim.GalSimWarning):
        galsim.roman.getBandpasses(relative_throughput=0.05, rel_err=0.1)

    # Can also not bother to set the zeropoint.
    nozp_bp = galsim.roman.getBandpasses(AB_zeropoint=False)
    for key in nozp_bp:
        assert nozp_bp[key].zeropoint is None

    # The default behavior is to give a single bandpass for the whole focal plane, but the
    # project actually supplies separate throughput curves for each SCA. These vary quite
    # a lot actually, so precise usage should really use a different bandpass for each SCA.
    mean = bp['H158']
    detectors = [galsim.roman.getBandpass('H158', SCA=sca)
                 for sca in range(1, galsim.roman.n_sca+1)]
    assert detectors[0] != detectors[-1]
    assert detectors[0] != mean
    mean_flux = AB_sed.calculateFlux(mean)
    detector_fluxes = [AB_sed.calculateFlux(bp) for bp in detectors]
    # Largest difference is 7.7% on SCA 18.
    print('Largest H158 flux difference for an AB spectrum: %.1f%%' %
          (100*max(abs(flux/mean_flux-1) for flux in detector_fluxes)))
    np.testing.assert_allclose(detector_fluxes, mean_flux, rtol=0.10, atol=0)

    # The focal-plane bandpass is the arithmetic mean of the 18 detector bandpasses.
    # This is done before thinning, so verify this with unthinned throughputs.
    nothin_mean = nothin_bp['H158']
    wavelengths = nothin_mean.wave_list
    nothin_detectors = [galsim.roman.getBandpass('H158', SCA=sca, default_thin_trunc=False)
                        for sca in range(1, galsim.roman.n_sca+1)]
    np.testing.assert_allclose(nothin_mean(wavelengths),
                               np.mean([bp(wavelengths) for bp in nothin_detectors], axis=0),
                               rtol=0, atol=1.e-15)

    # The SCA path also accepts STPSF names.
    assert galsim.roman.getBandpasses(bandnames=['F158'], SCA=18)['H158'] == detectors[-1]

    # An invalid SCA raises an error.
    with assert_raises(galsim.GalSimRangeError):
        galsim.roman.getBandpass('H158', SCA=19)


@timer
def test_roman_nonimaging_bandpass():
    """Test the Roman non-imaging bandpasses for basic sanity.
    """
    bp_imaging = galsim.roman.getBandpasses(AB_zeropoint=True)
    bp_all = galsim.roman.getBandpasses(AB_zeropoint=True, include_all_bands=True)

    # Check that the imaging bandpasses are in the all bandpasses
    for key in bp_imaging:
        assert key in bp_all

    # Check that the non-imaging bandpasses are in the all bandpasses
    assert 'Grism_0thOrder' in bp_all
    assert 'Grism_1stOrder' in bp_all
    assert 'SNPrism' in bp_all

    # Check that the non-imaging bandpasses are not in the imaging bandpasses
    assert 'Grism_0thOrder' not in bp_imaging
    assert 'Grism_1stOrder' not in bp_imaging
    assert 'SNPrism' not in bp_imaging

@timer
def test_roman_bandpass_subsets():
    """Test that we can get a subset of Roman bandpasses.
    """
    bandnames = ["J129", "H158"]
    bp_dict = galsim.roman.getBandpasses(bandnames=bandnames)

    # Check that the imaging bandpasses are a subset of the all bandpasses
    for bandname in bandnames:
        assert bandname in bp_dict
        bp_dict.pop(bandname)

    # Check that we have no bandpasses left
    assert len(bp_dict) == 0

    # Test that we get an error for invalid bandpasses
    with assert_raises(galsim.GalSimValueError):
        galsim.roman.getBandpasses(bandnames=["u", "g", "r", "i"])

@timer
def test_roman_single_bandpass():
    """Test getting a single bandpass from the Roman bandpass utility.
    """
    bp = galsim.roman.getBandpass('F184')
    assert bp.name == 'F184'

    # Check that the default values are the same for getBandpass and getBandpasses.
    bp_dict = galsim.roman.getBandpasses()
    assert bp == bp_dict[bp.name]

    # Explicitly check for the W-band, since that's a special case.
    bp = galsim.roman.getBandpass("W146")
    assert bp == bp_dict[bp.name]

    # Test for a non-imaging bandpass.
    bp = galsim.roman.getBandpass("SNPrism")
    assert bp.name == "SNPrism"

@timer
def test_roman_bandpass_aliases():
    """Check STPSF aliases for the traditional bandpass and PSF names.
    """
    # Both names select identical throughput, sky background, and pupil data.
    for old, new in [('R062', 'F062'), ('Z087', 'F087'), ('Y106', 'F106'),
                     ('J129', 'F129'), ('W146', 'F146'), ('H158', 'F158'),
                     ('K213', 'F213'), ('SNPrism', 'Prism'),
                     ('Grism_0thOrder', 'Grism0'), ('Grism_1stOrder', 'Grism1')]:
        bandpass = galsim.roman.getBandpass(new)
        assert bandpass.name == old
        assert bandpass == galsim.roman.getBandpass(old)
        assert set(galsim.roman.getBandpasses(bandnames=[new], include_all_bands=True)) == {old}
        old_psf = galsim.roman.getPSF(1, old, wavelength=1000., pupil_bin=8)
        new_psf = galsim.roman.getPSF(1, new, wavelength=1000., pupil_bin=8)
        assert old_psf == new_psf


@timer
def test_roman_detectors():
    """Test the Roman detector routines for consistency with standard detector routines.
    """
    # This seems almost silly, but for now the Roman detector routines are defined in terms of the
    # standard GalSim detector routines, and we should check that even if the routines are modified,
    # they still can agree given the same inputs.
    # So start by making a fairly simple image.
    obj = galsim.Gaussian(sigma=3.*galsim.roman.pixel_scale, flux=1.e5)
    im = obj.drawImage(scale=galsim.roman.pixel_scale)
    im.replaceNegative(0.)

    # Make copies that we transform using both sets of routines, and check for consistency.
    # First we do nonlinearity:
    im_1 = im.copy()
    im_2 = im.copy()
    im_1.applyNonlinearity(NLfunc=galsim.roman.NLfunc)
    galsim.roman.applyNonlinearity(im_2)
    assert im_2.scale == im_1.scale
    assert im_2.wcs == im_1.wcs
    assert im_2.dtype == im_1.dtype
    assert im_2.bounds == im_1.bounds
    np.testing.assert_array_equal(
        im_2.array, im_1.array,
        err_msg='Nonlinearity results depend on function used.')

    # Then we do reciprocity failure:
    im_1 = im.copy()
    im_2 = im.copy()
    im_1.addReciprocityFailure(exp_time=galsim.roman.exptime,
                               alpha=galsim.roman.reciprocity_alpha,
                               base_flux=1.0)
    galsim.roman.addReciprocityFailure(im_2)
    assert im_2.scale == im_1.scale
    assert im_2.wcs == im_1.wcs
    assert im_2.dtype == im_1.dtype
    assert im_2.bounds == im_1.bounds
    np.testing.assert_array_equal(
        im_2.array, im_1.array,
        err_msg='Reciprocity failure results depend on function used.')

    # Then we do Persistence
    im_1 = im.copy()
    im_2 = im.copy()

    rng = galsim.BaseDeviate(1234567)
    im0 = galsim.Image(im.bounds)       # create a new image for two noise images as 'ghost images'
    im0_1 = im0.copy()
    im0_1.addNoise(galsim.GaussianNoise(rng,sigma=10.))

    im0_2 = im0_1.copy()
    im0_2.addNoise(galsim.PoissonNoise(rng))

    im_list = [im0_1,im0_2]*4

    im_1.applyPersistence(im_list,galsim.roman.persistence_coefficients)
    galsim.roman.applyPersistence(im_2, im_list, method='linear') #check the linear method
    assert im_2.scale == im_1.scale
    assert im_2.wcs == im_1.wcs
    assert im_2.dtype == im_1.dtype
    assert im_2.bounds == im_1.bounds
    np.testing.assert_array_equal(
        im_2.array, im_1.array,
        err_msg='Persistence results depend on function used.')

    im_unit = galsim.Image(np.ones((2,2)), copy=True)
    im_f = im_unit*0.0
    im_f1 = im_unit*0.0
    illuminatin_list = [1.E3, 1.E4, 4.E4, 4.99E4, 5.01E4, 1.E5, 1.0E6]
    im_f_list = [x*im_unit for x in illuminatin_list]

    galsim.roman.applyPersistence(im_f, im_f_list, method='fermi') #check fermi method

    #Check the functionality of the fermi method.
    A, x0, dx, a, r, half_well = galsim.roman.persistence_fermi_parameters
    #formula of the fermi model. See the documentation of
    #galsim.roman.roman_detectors.applyPersistence for more info.
    f_fermi = lambda x, t: A* (x/x0)**a * (t/1000.)**(-r)/(np.exp( -(x-x0)/dx)+1.)
    ps = 0.0
    for i,x in enumerate(illuminatin_list):
        t = (0.5+i)*galsim.roman.exptime #mid-time of each exposure
        if x>=0.0 and x<half_well: #linear tail below half well of saturation
            ps += f_fermi(half_well, t)*x/half_well
        elif x>= half_well:
            ps += f_fermi(x,t)
    ps *= galsim.roman.exptime
    assert np.allclose( im_f.array, np.ones((2,2))*ps, rtol=1.E-06 ), 'Error in Fermi persistence model'

    galsim.roman.applyPersistence(im_f1, im_f_list)
    np.testing.assert_array_equal(im_f, im_f1,
        err_msg='The default method of roman.applyPersistence is not fermi.')

    assert_raises(TypeError, galsim.roman.applyPersistence, im_2, im0)
    assert_raises(galsim.GalSimValueError, galsim.roman.applyPersistence, im_2, im_list, method='wrong method')

    # Then we do IPC:
    im_1 = im.copy()
    im_2 = im.copy()
    im_1.applyIPC(IPC_kernel=galsim.roman.ipc_kernel, kernel_normalization=True)
    galsim.roman.applyIPC(im_2)
    assert im_2.scale == im_1.scale
    assert im_2.wcs == im_1.wcs
    assert im_2.dtype == im_1.dtype
    assert im_2.bounds == im_1.bounds
    np.testing.assert_array_equal(
        im_2.array, im_1.array,
        err_msg='IPC results depend on function used.')

    # We now have IPC kernels specific to each SCA.
    # Sanity check that they are all different from each other, and the mean is ipc_kernel.
    impulse = galsim.ImageD(5, 5)
    impulse.setValue(3, 3, 1.)
    ipc_images = []
    for sca in range(1, galsim.roman.n_sca+1):
        ipc_image = impulse.copy()
        galsim.roman.applyIPC(ipc_image, SCA=sca)
        np.testing.assert_allclose(ipc_image.array.sum(), 1.)
        ipc_images.append(ipc_image.array)
    assert not np.array_equal(ipc_images[0], ipc_images[-1])
    default_ipc = impulse.copy()
    galsim.roman.applyIPC(default_ipc)
    np.testing.assert_allclose(default_ipc.array, np.mean(ipc_images, axis=0))

    # Error to give an invalid SCA.
    assert_raises(galsim.GalSimRangeError, galsim.roman.applyIPC, impulse, SCA=0)

    # Finally, just check that this runs.
    # (Accuracy of component functionality is all tested elsewhere.)
    ntest = 10  # number of exposures for this test
    past_images = []
    for i in range(ntest):
        im = obj.drawImage(scale=galsim.roman.pixel_scale)
        past_images = galsim.roman.allDetectorEffects(im, past_images, rng=rng)
    assert len(past_images) == ntest


@timer
def test_roman_psfs(run_slow):
    """Test the Roman PSF routines for reasonable behavior.
    """
    # The Roman PSF routines can take a long time under some circumstances.  For example, storing
    # images for interpolation can be expensive, particularly when using the full pupil plane
    # functionality.  To speed up our calculations, we will limit the unit tests to certain
    # situations:
    # - fully chromatic PSFs without interpolation.  Then we just want to play with the objects in
    #   a fast way (e.g., evaluating at one  wavelength, not integrating over a bandpass).
    # - fully chromatic PSFs with interpolation, but only interpolating between two wavelengths.
    # - achromatic PSFs.
    #
    # We also only test pupil_bin=4,8 in pytest runs.  Tests of pupil_bin=1,2 are done in
    # __main__ runs.

    # Providing a wavelength returns achromatic PSFs
    psf_5 = galsim.roman.getPSF(SCA=5, bandpass='F184', wavelength=1950., pupil_bin=8)
    assert isinstance(psf_5, galsim.GSObject)
    # Make sure we do the case where we add aberrations
    psf_5_ab = galsim.roman.getPSF(SCA=5, bandpass='F184', wavelength=1950., pupil_bin=8,
                                   extra_aberrations=np.zeros(23)+0.001)
    # Check that we get the same answer if we specify the center of the focal plane.
    psf_5_tmp = galsim.roman.getPSF(SCA=5, bandpass='F184', wavelength=1950., pupil_bin=8,
                                    SCA_pos=galsim.PositionD((galsim.roman.n_pix+1)/2,
                                                             (galsim.roman.n_pix+1)/2))
    assert psf_5==psf_5_tmp

    # The extra_aberrations array is in units of waves at the bandpass's effective wavelength,
    # regardless of a targeting wavelength for a monochromatic PSF.
    for band, wave in [('R062', 600.), ('H158', 1650.), ('SNPrism', 1000.)]:
        extra = np.zeros(46)
        extra[11] = 0.01
        extra[45] = 0.001
        fiducial_wave = galsim.roman.getBandpass(band).effective_wavelength
        nominal = galsim.roman.getPSF(5, band, wavelength=wave, pupil_bin=8)
        perturbed = galsim.roman.getPSF(5, band, wavelength=wave, pupil_bin=8,
                                        extra_aberrations=extra)
        expected = nominal.original._screen.aberrations.copy()
        expected[:len(extra)] += extra*fiducial_wave/wave
        np.testing.assert_allclose(perturbed.original._screen.aberrations,
                                   expected, rtol=0, atol=1.e-16)
        chromatic = galsim.roman.getPSF(5, band, pupil_bin=8, extra_aberrations=extra)
        np.testing.assert_allclose(
            chromatic.evaluateAtWavelength(wave).original._screen.aberrations,
            perturbed.original._screen.aberrations, rtol=0, atol=1.e-16)

    # Check that if we specify a particular wavelength, the PSF that is drawn is the same as if we
    # had gotten chromatic PSFs and then used evaluateAtWavelength.  Note that this nominally seems
    # like a test of the chromatic functionality, but there are ways that getPSF() could mess up
    # inputs such that there is a disagreement.  That's why this unit test belongs here.
    use_sca = 5
    all_bp = galsim.roman.getBandpasses()
    zbp = all_bp['Z087']
    use_lam = zbp.effective_wavelength
    psf_chrom = galsim.roman.getPSF(use_sca, 'Z087', pupil_bin=8)
    psf_achrom = galsim.roman.getPSF(use_sca, 'Z087', wavelength=use_lam, pupil_bin=8)
    psf_achrom2 = galsim.roman.getPSF(use_sca, 'Z087', wavelength=use_lam, pupil_bin=8)
    # First, we can draw the achromatic PSF.
    im_achrom = psf_achrom.drawImage(scale=galsim.roman.pixel_scale)
    im_achrom2 = im_achrom.copy()
    im_achrom2 = psf_achrom2.drawImage(image=im_achrom2, scale=galsim.roman.pixel_scale)
    im_chrom = im_achrom.copy()
    obj_chrom = psf_chrom.evaluateAtWavelength(use_lam)
    im_chrom = obj_chrom.drawImage(image=im_chrom, scale=galsim.roman.pixel_scale)
    # Normalization should probably not be right.
    im_chrom *= im_achrom.array.sum()/im_chrom.array.sum()
    # But otherwise these images should agree *extremely* well.
    np.testing.assert_array_almost_equal(
        im_chrom.array, im_achrom.array, decimal=8,
        err_msg='PSF at a given wavelength and chromatic one evaluated at that wavelength disagree.')
    np.testing.assert_array_almost_equal(
        im_achrom.array, im_achrom2.array, decimal=8,
        err_msg='Two PSFs at a given wavelength specified in different ways disagree.')

    # getPSF passes forced stepk and maxk through to the optical PSF.
    stepk = 0.4
    maxk = 90.
    options = dict(pupil_bin=8, _force_stepk=stepk, _force_maxk=maxk)
    chromatic = galsim.roman.getPSF(use_sca, 'Z087', **options)
    achromatic = galsim.roman.getPSF(use_sca, 'Z087', wavelength=use_lam, **options)
    for psf in (achromatic, chromatic.evaluateAtWavelength(use_lam)):
        np.testing.assert_allclose(psf.stepk, stepk)
        np.testing.assert_allclose(psf.maxk, maxk)

    # Make a very limited check that interpolation works: just 2 wavelengths, 1 SCA.
    # use the blue and red limits for Z087:
    blue_limit = all_bp['Z087'].blue_limit
    red_limit = all_bp['Z087'].red_limit
    n_waves = 3
    psf_int = galsim.roman.getPSF(SCA=use_sca, bandpass='Z087', pupil_bin=8, n_waves=n_waves)
    # Check that evaluation at a single wavelength is consistent with previous results.
    im_int = im_achrom.copy()
    obj_int = psf_int.evaluateAtWavelength(use_lam)
    im_int = obj_int.drawImage(image=im_int, scale=galsim.roman.pixel_scale)
    # These images should agree well, but not perfectly.  One of them comes from drawing an image
    # from an object directly, whereas the other comes from drawing an image of that object, making
    # it into an InterpolatedImage, then re-drawing it.  Different accuracies are used for those
    # intermediate steps than would be used when drawing directly, so that can give rise to some
    # disagreement.  Check for agreement at the level of 2e-3 (requiring 1e-3 gives rise to failure
    # in 2 pixels!).
    diff_im = 0.5*(im_int.array-im_achrom.array)
    np.testing.assert_array_almost_equal(
        diff_im, np.zeros_like(diff_im), decimal=3,
        err_msg='PSF at a given wavelength and interpolated chromatic one evaluated at that '
        'wavelength disagree.')

    # Make sure the interpolated version isn't gratuitously copying the aperture.  It should be
    # able to use the same aperture object for each wavelength.
    interpolated_psf = psf_int.original
    for obj in interpolated_psf.objs[1:]:
        assert obj._aper is interpolated_psf.objs[0]._aper

    # Check some invalid inputs.
    with assert_raises(TypeError):
        galsim.roman.getPSF(SCA=use_sca, bandpass='Z087', n_waves=2, wavelength='Z087')
    with assert_raises(TypeError):
        galsim.roman.getPSF(SCA=use_sca, bandpass=None, n_waves=2, wavelength_limits=red_limit)
    with assert_raises(TypeError):
        galsim.roman.getPSF(SCA=use_sca, bandpass='Z087', wavelength='Z087')
    with assert_raises(ValueError):
        galsim.roman.getPSF(SCA=use_sca, bandpass='Z099', n_waves=2, wavelength='Z099')
    with assert_raises(ValueError):
        galsim.roman.getPSF(SCA=use_sca, bandpass='Z099', n_waves=2, wavelength='Z099')
    with assert_raises(TypeError):
        galsim.roman.getPSF(SCA=use_sca, bandpass='Z087', n_waves=2, wavelength='Z087')
    with assert_raises(TypeError):
        galsim.roman.getPSF(SCA=use_sca, bandpass='F184', n_waves=2, wavelength='F184')
    with assert_raises(galsim.GalSimValueError):
        galsim.roman.getPSF(SCA=use_sca, bandpass=3)

    # Filter-specific pupils require named bandpasses even for monochromatic PSFs.
    use_sca = 3
    for band in [None, 'short', 'long']:
        with assert_raises(galsim.GalSimValueError):
            galsim.roman.getPSF(use_sca, band, wavelength=use_lam, pupil_bin=8)

    # Test some variation in the accuracy settings.
    kwargs_list = [
        { 'pupil_bin':4 },
        { 'pupil_bin':8 },
    ]
    if run_slow:
        # A few more that are too slow to run in regular pytest
        kwargs_list.extend([
            { 'pupil_bin':1 },
            { 'pupil_bin':2 },
            { 'pupil_bin':1, 'gsparams':galsim.GSParams(folding_threshold=2.e-3) },
            { 'pupil_bin':2, 'gsparams':galsim.GSParams(folding_threshold=2.e-3) },
            { 'pupil_bin':4, 'gsparams':galsim.GSParams(folding_threshold=2.e-3) },
        ])
    for kwargs in kwargs_list:
        psf = galsim.roman.getPSF(use_sca, 'Z087', **kwargs)
        psf_achrom = galsim.roman.getPSF(use_sca, 'Z087', wavelength=zbp, **kwargs)
        psf_chrom = psf.evaluateAtWavelength(use_lam)
        im_achrom = psf_achrom.drawImage(scale=galsim.roman.pixel_scale)
        im_chrom = psf_chrom.drawImage(image=im_achrom.copy())
        #im_achrom.write('im_achrom.fits')
        #im_chrom.write('im_chrom.fits')
        print("chrom, achrom fluxes = ", im_chrom.array.sum(), im_achrom.array.sum())
        im_chrom *= im_achrom.array.sum()/im_chrom.array.sum()
        print("max diff = ",np.max(np.abs(im_chrom.array - im_achrom.array)))
        np.testing.assert_array_almost_equal(
            im_chrom.array, im_achrom.array, decimal=8,
            err_msg='getPSF with %s has discrepency for chrom/achrom'%kwargs)

    # Check the stated method for recovering memory used in aperture caches.
    # Despite using a leading-underscore, sub-module-level function, the fact that we
    # document it makes it officially part of the API.  It requires a proper deprecation
    # if we change the syntax of this.
    galsim.roman.roman_psfs._make_aperture.clear()

    # Check for exceptions if we:
    # (1) Include optional aberrations in an unacceptable form.
    # (2) Invalid SCA numbers.
    # (3) Invalid kwarg combination.
    assert_raises(ValueError, galsim.roman.getPSF, 3, 'J129', extra_aberrations=[0.03]*212)
    assert_raises(ValueError, galsim.roman.getPSF, 3, 'SNPrism', extra_aberrations=[0.03]*47)
    assert_raises(ValueError, galsim.roman.getPSF, 30, None)
    assert_raises(ValueError, galsim.roman.getPSF, 0, None)
    assert_raises(ValueError, galsim.roman.getPSF, 3, 'short', n_waves=10)


@timer
def test_RomanChromaticPSF():
    """Test basic functionality of the RomanChromaticPSF class.
    """
    from galsim.roman.roman_psfs import RomanChromaticPSF

    # Use a synthetic aberration table with a varying defocus and OPD in meters.
    waves = [450, 525, 625, 800]
    aberrations = np.zeros((4, 5))
    aberrations[:, 4] = np.array([10., 20., 40., 60.])*1.e-9
    aperture = galsim.Aperture(lam=600., diam=2.)
    optics = RomanChromaticPSF(waves, aberrations, aperture, 425., 825.)
    np.testing.assert_array_equal(optics.wave_list, waves)

    # Between knots, interpolate the OPD in meters before converting to waves.
    for wave, defocus_nm in [(450., 10.), (575., 30.), (625., 40.), (800., 60.)]:
        monochromatic = optics.evaluateAtWavelength(wave)
        np.testing.assert_allclose(monochromatic._screen.aberrations[4], defocus_nm/wave)

    # Outside the wavelength range, but inside the limits, it uses the nearest value.
    for wave, defocus_nm in [(425., 10.), (449., 10.), (801., 60.), (825., 60.)]:
        monochromatic = optics.evaluateAtWavelength(wave)
        np.testing.assert_allclose(monochromatic._screen.aberrations[4], defocus_nm/wave)

    # Outside the red/blue limits, it raises an error.
    for wave in [400., 850.]:
        with assert_raises(galsim.GalSimRangeError):
            optics.evaluateAtWavelength(wave)

    # Check picklability. Also includes repr, hash, eq.
    check_pickle(optics)

    # A rotation (or other similar transformation) adds the limits to the wave_list.
    rotated = optics.rotate(30*galsim.degrees)
    np.testing.assert_array_equal(rotated.wave_list, [425, *waves, 825])

    # The version we get from getPSF retains the underlying RomanChromaticPSF samples.
    psf = galsim.roman.getPSF(5, 'Z087', pupil_bin=8)
    np.testing.assert_array_equal(psf.wave_list[1:-1], psf.original.wave_list)

    # The limits are the limits of the bandpass.
    bandpass = galsim.roman.getBandpass('Z087')
    assert psf.wave_list[0] == bandpass.blue_limit
    assert psf.wave_list[-1] == bandpass.red_limit

    # Applying an SED retains its samples within the Roman PSF's valid range.
    sed = galsim.SED(galsim.LookupTable([100., 500., 600., 700., 2000.], [0., 1., 2., 1., 0.],
                                        interpolant='linear'),
                     wave_type='nm', flux_type='fphotons')
    spectral = rotated * sed
    np.testing.assert_array_equal(spectral.wave_list, [425, 450, 500, 525, 600, 625, 700, 800, 825])

    # A sum or convolution retains the samples from each component within their shared range.
    other = RomanChromaticPSF([550, 650], np.zeros((2, 5)), aperture, 550., 650.)
    np.testing.assert_array_equal((rotated + other).wave_list, [550, 625, 650])
    combined = galsim.Convolve(spectral, other)
    np.testing.assert_array_equal(combined.wave_list, [550, 600, 625, 650])


@timer
def test_roman_basic_numbers():
    """Trivial test of basic numbers stored in Roman module.
    """
    # Would be better to have a non-trivial test, but this will do for now.
    ref_gain = 1.0
    ref_pixel_scale = 0.11  # arcsec / pixel
    ref_diameter = 2.36312  # meters
    ref_obscuration = 0.323
    ref_exptime = 139.8  # s
    ref_dark_current = 0.015 # e-/pix/s
    ref_nonlinearity_beta = -6.e-7
    ref_reciprocity_alpha = 0.0065
    ref_read_noise = 8.5 # e-
    ref_n_dithers = 6
    ref_thermal_backgrounds = {'R062': 0.003, # e-/pix/s
                               'Z087': 0.003,
                               'Y106': 0.003,
                               'J129': 0.003,
                               'H158': 0.048,
                               'F184': 0.155,
                               'K213': 4.38,
                               'W146': 1.03,
                               'SNPrism': 0.00,
                               'Grism_0thOrder': 0.00,
                               'Grism_1stOrder': 0.00,
                              }
    ref_pupil_plane_file = os.path.join(
            galsim.meta_data.share_dir, 'roman', 'RST_HighresPupil_F129_WFI02.fits.gz')
    ref_stray_light_fraction = 0.1
    ref_persistence_coefficients = np.array(
        [0.045707683,0.014959818,0.009115737,0.00656769,0.005135571,
         0.004217028,0.003577534,0.003106601])/100.
    ref_persistence_fermi_parameters = np.array(
        [0.017, 60000., 50000., 0.045, 1., 50000.])
    ref_n_sca = 18
    ref_n_pix_tot = 4096
    ref_n_pix = 4088
    ref_jitter_rms = 0.014
    ref_charge_diffusion = 0.1

    assert galsim.roman.gain==ref_gain
    assert galsim.roman.pixel_scale==ref_pixel_scale
    assert galsim.roman.diameter==ref_diameter
    assert galsim.roman.obscuration==ref_obscuration
    assert galsim.roman.exptime==ref_exptime
    assert galsim.roman.dark_current==ref_dark_current
    assert galsim.roman.nonlinearity_beta==ref_nonlinearity_beta
    assert galsim.roman.reciprocity_alpha==ref_reciprocity_alpha
    assert galsim.roman.read_noise==ref_read_noise
    assert galsim.roman.n_dithers==ref_n_dithers
    assert galsim.roman.thermal_backgrounds.keys()==ref_thermal_backgrounds.keys()
    for key in ref_thermal_backgrounds.keys():
        assert galsim.roman.thermal_backgrounds[key]==ref_thermal_backgrounds[key]
    assert galsim.roman.pupil_plane_file==ref_pupil_plane_file
    assert galsim.roman.stray_light_fraction==ref_stray_light_fraction
    np.testing.assert_array_equal(ref_persistence_coefficients,
                                  galsim.roman.persistence_coefficients)
    np.testing.assert_array_equal(ref_persistence_fermi_parameters,
                                  galsim.roman.persistence_fermi_parameters)
    assert galsim.roman.n_sca==ref_n_sca
    assert galsim.roman.n_pix_tot==ref_n_pix_tot
    assert galsim.roman.n_pix==ref_n_pix
    assert galsim.roman.jitter_rms==ref_jitter_rms
    assert galsim.roman.charge_diffusion==ref_charge_diffusion

    # The representative pupil retains the original high resolution and entrance-pupil scale.
    pupil = galsim.fits.read(galsim.roman.pupil_plane_file, read_header=True)
    assert pupil.array.shape == (2048, 2048)
    np.testing.assert_allclose(galsim.roman.pupil_plane_scale, pupil.header['PIXELSCL'])

    # Check that the contents of the constants file are included in Python's dir
    assert 'collecting_area' in dir(galsim.roman)


@timer
def test_roman_pupils():
    """Check pupil binning, physical scale, and high-resolution aperture caching.
    """
    # pupil_bin=2 uses the native current 1024-pixel mask.
    wave = 1000.
    native = galsim.roman.getPSF(7, 'Y106', wavelength=wave, pupil_bin=2)
    native_image = native.original._aper._pupil_plane_im
    assert native_image.array.shape == (1024, 1024)

    # The default pupil_bin=4 is in terms of the full high-resolution mask, even though
    # we are using the current 1024-pixel images now.
    default = galsim.roman.getPSF(7, 'Y106', wavelength=wave)
    explicit = galsim.roman.getPSF(7, 'Y106', wavelength=wave, pupil_bin=4)
    assert default == explicit
    default_image = default.original._aper._pupil_plane_im
    assert default_image.array.shape == (512, 512)
    np.testing.assert_allclose(default_image.scale, 2*native_image.scale)

    # Odd pupil_bin factors work and give sizes consistent with binning the original size.
    # We also check 10, which is not odd, but would have produced an odd final image if
    # we didn't pad it.
    for pupil_bin, size in [(3, 684), (7, 294), (10, 206)]:
        psf = galsim.roman.getPSF(7, 'Y106', wavelength=wave, pupil_bin=pupil_bin)
        pupil_image = psf.original._aper._pupil_plane_im
        assert pupil_image.array.shape == (size, size)
        np.testing.assert_allclose(pupil_image.scale, pupil_bin/2*native_image.scale)
        assert psf.drawImage(nx=16, ny=16, scale=0.11).array.sum() > 0.

    # pupil_bin=1 uses the full 2048-pixel mask and reuses the aperture across chip positions.
    for sca, band in [(1, 'Y106'), (2, 'J129'), (3, 'K213'), (7, 'F184'),
                      (18, 'SNPrism'), (8, 'Grism_0thOrder'), (8, 'Grism_1stOrder')]:
        apertures = []
        for x, y in [(100, 4000), (4000, 100)]:
            high_resolution = galsim.roman.getPSF(
                sca, band, SCA_pos=galsim.PositionD(x, y), wavelength=wave, pupil_bin=1)
            assert high_resolution.original._aper._pupil_plane_im.array.shape == (2048, 2048)
            apertures.append(high_resolution.original._aper)
        # Reuse the actual cached object, rather than constructing equal apertures per position.
        assert apertures[0] is apertures[1]


@timer
def test_roman_diffraction_spikes():
    """Check the directions of SCA 8's two split-spike branches against STPSF in F184.

    Near the edge of the focal plane, one of the diffraction spikes splits into two pieces.
    This split is a distinctive feature that provides a clear test of the overall
    orientation of the image, including potential flips and rotations. We check that this
    feature appears in the same place for both GalSim and STPSF images.
    """
    # The finely sampled F184 reference resolves the split spike particularly clearly.
    # We use SCA 8 for this, where the feature is at about 110 degrees. It's a bit more
    # obvious on SCA 7, but there it is closer to 135 degrees, so provides a less definitive
    # test of the orientation we are trying to validate.
    from scipy.ndimage import map_coordinates
    from scipy.signal import find_peaks
    filename = os.path.join('roman_files', 'stpsf_spikes.fits')
    stpsf_image = galsim.fits.read(filename, read_header=True)
    header = stpsf_image.header
    wave = header['WAVELEN']*1.e9
    scale = header['PIXELSCL']
    position = galsim.PositionD(header['DETXPIXL']+1, header['DETYPIXL']+1)
    psf = galsim.roman.getPSF(header['SCA'], header['BANDPASS'], SCA_pos=position,
                              pupil_bin=2, wavelength=wave)
    # The reference cutout retains pixel coordinates relative to the PSF center at (0, 0).
    galsim_image = psf.drawImage(bounds=stpsf_image.bounds, scale=scale,
                                center=galsim.PositionD(0, 0), method='no_pixel')

    # The diffraction spike near 110 degrees from the x axis splits due to the strut in the
    # pupil plane having its two edges slightly non-parallel to each other, leading to two
    # slightly different spike directions for the diffraction spikes. I believe this is
    # a cable that runs along the strut, which becomes visible at this relatively large angle
    # on the focal plane.
    # We verify the split spike over a range of 350-400 lambda/D.
    # The two pieces have angles near 109.3 and 110.5 degrees from +x.
    diffraction_scale = wave*1.e-9/galsim.roman.diameter * (galsim.radians/galsim.arcsec)
    radii = np.linspace(350, 400, 201)*diffraction_scale/header['PIXELSCL']
    angles = np.linspace(104, 116, 1201)
    theta = np.deg2rad(angles)
    x = radii[:, None]*np.cos(theta) - stpsf_image.xmin
    y = radii[:, None]*np.sin(theta) - stpsf_image.ymin
    stpsf_profile = map_coordinates(stpsf_image.array, [y, x], order=3).mean(axis=0)
    galsim_profile = map_coordinates(galsim_image.array, [y, x], order=3).mean(axis=0)

    # Find peaks in the cross section of the spike on both images and verify that they
    # appear at the same angles on both to 0.02 degree tolerance.
    stpsf_peaks = find_peaks(stpsf_profile, prominence=0.1*stpsf_profile.max(), distance=50)[0]
    galsim_peaks = find_peaks(galsim_profile, prominence=0.1*galsim_profile.max(), distance=50)[0]
    assert len(stpsf_peaks) == 2
    assert len(galsim_peaks) == 2
    np.testing.assert_allclose(angles[galsim_peaks], angles[stpsf_peaks], rtol=0, atol=0.02)


@timer
def test_roman_stpsf():
    """Compare rendered images of the PSF to the images rendered by STPSF for a variety of
    focal plane positions and bandpasses.

    The reference images are generated by roman_files/generate_stpsf_psfs.py.
    That script requires stpsf, pysiaf, poppy, CRDS, and asdf-astropy. If there are significant
    updates to these packages, we should regenerate the reference images.

    Current reference images generated using:
        stpsf: 2.3.1
        pysiaf: 0.24.1
        poppy: 1.2.0
        STPSF reference data: 2.3.0.
        Pupils: post-SCIPA, from STPSF reference data 2.3.0.
        Aberrations: post-SCIPA, from STPSF reference data 2.3.0.
        Detector images: native STPSF, with the local pixel scale from the January 2022
            Roman SIAF. The GalSim WCS uses the matching preflight references from CRDS
            context roman_0102.pmap (observation date 2025-03-20).
    """
    from galsim._pyfits import pyfits
    # Read the reference images generated by STPSF.
    filename = os.path.join('roman_files', 'stpsf_psfs.fits')
    with pyfits.open(filename) as hdus:
        references = [galsim.fits.read(hdu_list=hdus, hdu=i, read_header=True)
                      for i in range(len(hdus))]
    assert len(references) == 8
    wcs_share_dir = os.path.abspath(os.path.join('roman_files', 'stpsf_wcs'))
    for reference in references:
        # Get the metadata from the header, so GalSim can make the equivalent image.
        header = reference.header
        position = galsim.PositionD(header['DETXPIXL']+1, header['DETYPIXL']+1)
        boresight = galsim.CelestialCoord(header['V1_RA']*galsim.degrees,
                                          header['V1_DEC']*galsim.degrees)
        telescope_PA = header['V3_PA']*galsim.degrees
        # Read the WCS corresponding to the one we used for the STPSF images.
        # This was a pre-flight WCS solution stored in CRDS context roman_0102.pmap.
        with mock.patch.object(galsim.meta_data, 'share_dir', wcs_share_dir):
            wcs = galsim.roman.getWCS(boresight=boresight, telescope_PA=telescope_PA,
                                      SCAs=header['SCA'])[header['SCA']]

        # Compare the fitted WCS with the coordinates and Jacobian from the raw CRDS transform.
        sky = galsim.CelestialCoord(header['STAR_RA']*galsim.degrees,
                                    header['STAR_DEC']*galsim.degrees)
        predicted = wcs.toImage(sky)
        assert abs(predicted.x-position.x) < 1.e-4
        assert abs(predicted.y-position.y) < 1.e-4
        jacobian = wcs.jacobian(image_pos=position)
        np.testing.assert_allclose(
            [jacobian.dudx, jacobian.dudy, jacobian.dvdx, jacobian.dvdy],
            [header['DUDX'], header['DUDY'], header['DVDX'], header['DVDY']],
            rtol=0, atol=1.e-6)

        # Draw an image of the psf with GalSim using this wcs.
        # Use pupil_bin=2 to match STPSF's native 1024-pixel pupil grid.
        reference.setCenter(int(position.x), int(position.y))
        wave = header['WAVELEN']*1.e9
        psf = galsim.roman.getPSF(
            header['SCA'], header['BANDPASS'], SCA_pos=position, pupil_bin=2,
            wavelength=wave, wcs=wcs)
        image = psf.drawImage(bounds=reference.bounds, wcs=wcs, center=position)
        image /= image.array.sum()
        # The remaining differences include field interpolation and wavelength dependence
        # of the tabulated aberrations, as well as image sampling.
        # Compare individual pixel values, with a small absolute floor near diffraction minima.
        # Both images have unit total flux.
        np.testing.assert_allclose(image.array, reference.array, rtol=0.03, atol=3.e-5)


@timer
def test_roman_psf_wcs():
    """Test the wcs and optional orientation parameters for the PSF."""

    # Make a PSF without giving a wcs
    image_pos = galsim.PositionD(153, 921)
    psf = galsim.roman.getPSF(SCA=5, bandpass='F184', wavelength=1950., pupil_bin=8,
                              SCA_pos=image_pos)

    # Draw it on an image with pixel_scale wcs
    im_scale = psf.drawImage(scale=galsim.roman.pixel_scale, center=image_pos)

    # Get a plausible commemorative observation for Roman's 100th birthday.
    world_pos = galsim.CelestialCoord(
        ra = galsim.Angle.from_hms('16:01:41.01257'),  # AG Draconis
        dec = galsim.Angle.from_dms('66:48:10.1312')
    )
    telescope_PA = 112*galsim.degrees  # Random.
    date = datetime.datetime(2025, 5, 16)  # NGR's 100th birthday.
    wcs_dict = galsim.roman.getWCS(telescope_PA=telescope_PA, world_pos=world_pos, date=date)
    wcs = wcs_dict[5]

    # With a wcs parameter, the PSF will be in sky coordinates.
    # Note -- the regular wcs has boresight and telescope_PA, which takes a different path.
    # Before checking that, check the old path that only uses the wcs to estimate the
    # rotation and reflection. We usethe local() version to remove these attributes,
    # since getPSf only cares about the local version of the WCS anyway.
    local_wcs = wcs.local(image_pos)
    sky_psf = galsim.roman.getPSF(SCA=5, bandpass='F184', wavelength=1950., pupil_bin=8,
                                  SCA_pos=image_pos, wcs=local_wcs)
    # Drawing through the full WCS cancels the orientation and shear applied by
    # getPSF, leaving the detector-frame PSF at the local area-equivalent pixel scale.
    im_wcs = sky_psf.drawImage(bounds=im_scale.bounds, wcs=wcs, center=image_pos)
    scale = np.sqrt(local_wcs.pixelArea())
    im_expected = psf.drawImage(bounds=im_scale.bounds, scale=scale, center=image_pos)
    np.testing.assert_allclose(im_wcs.array, im_expected.array, atol=1.e-12)
    assert not np.allclose(im_wcs.array, im_scale.array)

    # Supplying a PixelScale WCS is equivalent to the default case.
    scale_wcs = galsim.PixelScale(0.11)
    scale_psf = galsim.roman.getPSF(5, 'F184', wavelength=1950., pupil_bin=8,
                                    SCA_pos=image_pos, wcs=scale_wcs)
    im_scale2 = scale_psf.drawImage(scale=galsim.roman.pixel_scale, center=image_pos)
    np.testing.assert_allclose(im_scale2.array, im_scale.array, atol=1.e-8)

    # Reversing the WCS x-axis reflects the sky PSF. Drawing at positive pixel scale
    # preserves that reflection, so compare with a flipped reference image directly.
    reflected_wcs = galsim.JacobianWCS(-0.11, 0, 0, 0.11)
    reflected_psf = galsim.roman.getPSF(5, 'F184', wavelength=1950., pupil_bin=8,
                                        SCA_pos=image_pos, wcs=reflected_wcs)
    reference = psf.drawImage(nx=65, ny=65, scale=galsim.roman.pixel_scale)
    reflected_image = reflected_psf.drawImage(bounds=reference.bounds,
                                              scale=galsim.roman.pixel_scale)
    np.testing.assert_allclose(reflected_image.array, reference.flip_lr().array,
                               rtol=0, atol=1.e-8)

    # Supplying boresight and telescope_PA provides a means to specify the telescope's
    # orientation directly. At the boresight, the rotation is telescope_PA - 60 degrees.
    # This is artificial: Roman's camera is off-axis, so the boresight cannot actually be
    # observed on an SCA, but the known rotation makes it a useful test case.
    boresight = galsim.CelestialCoord(123*galsim.degrees, -35*galsim.degrees)
    telescope_PA = 42 * galsim.degrees
    affine = galsim.AffineTransform(0.11, 0, 0, 0.11, origin=image_pos)
    wcs = galsim.TanWCS(affine, boresight)
    oriented = galsim.roman.getPSF(5, 'F184', wavelength=1950., pupil_bin=8,
                                   SCA_pos=image_pos, wcs=wcs,
                                   boresight=boresight, telescope_PA=telescope_PA)
    expected = psf.rotate(-18*galsim.degrees).drawImage(scale=0.05)
    image = oriented.drawImage(bounds=expected.bounds, scale=0.05)
    np.testing.assert_allclose(image.array, expected.array, atol=1.e-8)

    # In a more realistic geometry, the WCS projection point is the SCA center, off-axis
    # from the boresight. The rotation needs to be with respect to local north at the source
    # position rather than at the boresight.
    sca_center = galsim.PositionD((galsim.roman.n_pix+1)/2, (galsim.roman.n_pix+1)/2)
    sky_center = galsim.CelestialCoord(123*galsim.degrees, -35.7*galsim.degrees)
    affine = galsim.AffineTransform(0.11, 0, 0, 0.11, origin=sca_center)
    wcs = galsim.TanWCS(affine, sky_center)
    sky_pos = galsim.CelestialCoord(122.98*galsim.degrees, -35.65*galsim.degrees)
    image_pos = wcs.toImage(sky_pos)
    psf = galsim.roman.getPSF(5, 'F184', wavelength=1950., pupil_bin=8,
                              SCA_pos=image_pos)

    # Independently construct V3 in Cartesian coordinates: at the boresight it is
    # cos(PA)*north + sin(PA)*east, where north and east are tangent unit vectors.
    # (This is intentionally a different method than we use in the code.)
    sin_ra, cos_ra = boresight.ra.sincos()
    sin_dec, cos_dec = boresight.dec.sincos()
    north = np.array([-sin_dec*cos_ra, -sin_dec*sin_ra, cos_dec])
    east = np.array([-sin_ra, cos_ra, 0.0])
    sin_pa, cos_pa = telescope_PA.sincos()
    v3 = cos_pa*north + sin_pa*east

    # V3's components along the source's east and north give its local position angle.
    # Subtract the pupil's 60-degree offset to get the expected PSF rotation.
    sin_ra, cos_ra = sky_pos.ra.sincos()
    sin_dec, cos_dec = sky_pos.dec.sincos()
    north = np.array([-sin_dec*cos_ra, -sin_dec*sin_ra, cos_dec])
    east = np.array([-sin_ra, cos_ra, 0.0])
    theta = np.arctan2(v3.dot(east), v3.dot(north))*galsim.radians
    assert np.isclose(theta.deg, 42.013387)  # I.e. not just 42 degrees.
    # Compare the sky profiles at a fixed pixel scale to check the off-axis rotation.
    jacobian = wcs.jacobian(image_pos=image_pos)
    _, distortion, _, _ = jacobian.getDecomposition()
    expected = psf.rotate(theta-60*galsim.degrees).shear(distortion).drawImage(scale=0.05)
    oriented = galsim.roman.getPSF(5, 'F184', wavelength=1950., pupil_bin=8,
                                   SCA_pos=image_pos, wcs=wcs,
                                   boresight=boresight, telescope_PA=telescope_PA)
    image = oriented.drawImage(bounds=expected.bounds, scale=0.05)
    np.testing.assert_allclose(image.array, expected.array, atol=1.e-8)

    # The WCS can supply the same boresight and roll as the explicit arguments.
    # Note -- these are automatically set for a WCS from roman.getWCS().
    wcs.boresight = boresight
    wcs.telescope_PA = telescope_PA
    from_wcs = galsim.roman.getPSF(5, 'F184', wavelength=1950., pupil_bin=8,
                                   SCA_pos=image_pos, wcs=wcs)
    assert from_wcs == oriented

    # Need both boresight and telescope_PA if either is provided.
    with assert_raises(galsim.GalSimIncompatibleValuesError):
        galsim.roman.getPSF(5, 'F184', boresight=boresight)
    with assert_raises(galsim.GalSimIncompatibleValuesError):
        galsim.roman.getPSF(5, 'F184', telescope_PA=telescope_PA)
    with assert_raises(galsim.GalSimIncompatibleValuesError):
        galsim.roman.getPSF(5, 'F184', boresight=boresight, telescope_PA=telescope_PA)

@timer
def test_config_psf():
    """Test RomanPSF config type"""

    # Start with default everything
    config = {
        'modules' : ['galsim.roman'],
        'psf' : { 'type' : 'RomanPSF', 'SCA': 4, 'bandpass': 'H158' }
    }

    galsim.config.ImportModules(config)
    psf1 = galsim.config.BuildGSObject(config, 'psf')[0]
    psf2 = galsim.roman.getPSF(SCA=4, bandpass='H158')
    print('psf1 = ',str(psf1))
    print('psf2 = ',str(psf2))
    assert psf1 == psf2

    # Now check some non-default options
    config = galsim.config.CleanConfig(config)
    config['psf']['pupil_bin'] = 8
    config['psf']['n_waves'] = 4
    config['psf']['extra_aberrations'] = [0.01, 0, 0, 0.03, -0.05]
    config['psf']['gsparams'] = {'folding_threshold' : 1.e-2}
    config['psf']['interpolant'] = 'lanczos5'
    psf1 = galsim.config.BuildGSObject(config, 'psf')[0]
    psf2 = galsim.roman.getPSF(SCA=4, bandpass='H158', pupil_bin=8, n_waves=4,
                               extra_aberrations=[0,0,0,0, 0.01, 0, 0, 0.03, -0.05],
                               gsparams=galsim.GSParams(folding_threshold=1.e-2),
                               interpolant='lanczos5')
    print('psf1 = ',str(psf1))
    print('psf2 = ',str(psf2))
    assert psf1 == psf2

    # Check using some values that are already loaded into base config dict.
    config = galsim.config.CleanConfig(config)
    del config['psf']['SCA']
    del config['psf']['bandpass']
    del config['psf']['n_waves']
    del config['psf']['interpolant']
    config['bandpass'] = galsim.roman.getBandpasses(AB_zeropoint=True)['Z087']
    config['SCA'] = 9
    config['image_pos'] = galsim.PositionD(123,456)
    config['psf']['use_SCA_pos'] = True
    config['psf']['wavelength'] = 985.
    psf1 = galsim.config.BuildGSObject(config, 'psf')[0]
    psf2 = galsim.roman.getPSF(SCA=9, bandpass='Z087', pupil_bin=8, wavelength=985.,
                               SCA_pos=galsim.PositionD(123,456),
                               extra_aberrations=[0,0,0,0, 0.01, 0, 0, 0.03, -0.05],
                               gsparams=galsim.GSParams(folding_threshold=1.e-2))
    print('psf1 = ',str(psf1))
    print('psf2 = ',str(psf2))
    assert psf1 == psf2

    # Let bandpass be built by RomanBandpass type
    config = galsim.config.CleanConfig(config)
    config['image'] = {
        'bandpass' : { 'type' : 'RomanBandpass', 'name' : 'J129' }
    }
    config['bandpass'] = galsim.config.BuildBandpass(config['image'], 'bandpass', config)[0]
    psf1 = galsim.config.BuildGSObject(config, 'psf')[0]
    psf2 = galsim.roman.getPSF(SCA=9, bandpass='J129', pupil_bin=8, wavelength=985.,
                               SCA_pos=galsim.PositionD(123,456),
                               extra_aberrations=[0,0,0,0, 0.01, 0, 0, 0.03, -0.05],
                               gsparams=galsim.GSParams(folding_threshold=1.e-2))
    print('psf1 = ',str(psf1))
    print('psf2 = ',str(psf2))
    assert psf1 == psf2

    # Include boresight and telescope_PA
    image_pos = galsim.PositionD(153, 921)
    boresight = galsim.CelestialCoord(123*galsim.degrees, -35*galsim.degrees)
    wcs = galsim.TanWCS(galsim.AffineTransform(0.11, 0, 0, 0.11, origin=image_pos), boresight)
    config = {
        'modules': ['galsim.roman'],
        'psf': {
            'type': 'RomanPSF',
            'SCA': 5,
            'bandpass': 'F184',
            'pupil_bin': 8,
            'wavelength': 1950.,
            'use_SCA_pos': True,
            'boresight': boresight,
            'telescope_PA': '42 degrees',
        },
        'image_pos': image_pos,
        'wcs': wcs,
    }
    psf = galsim.config.BuildGSObject(config, 'psf')[0]
    expected = galsim.roman.getPSF(5, 'F184', wavelength=1950., pupil_bin=8,
                                 SCA_pos=image_pos, wcs=wcs, boresight=boresight,
                                 telescope_PA=42*galsim.degrees)
    assert psf == expected


@timer
def test_config_sca():
    """Test RomanSCA config type"""

    # The standard size of a Roman SCA is a bit large for an efficient unit test,
    # so we use mock to reduce the size of the image being constructed here.

    logger = logging.getLogger('test_config_sca')
    logger.addHandler(logging.StreamHandler(sys.stdout))
    logger.setLevel(logging.DEBUG)

    with mock.patch('galsim.roman.roman_config.n_pix', 64):

        config = {
            'modules': ['galsim.roman'],
            'image': {
                'type': 'RomanSCA',

                # These are required:
                'nobjects' : 1,
                'SCA': 5,
                'ra': '16 hours',
                'dec': '66 degrees',
                'filter': 'H158',
                'date': datetime.datetime(2025, 5, 16),

                # Set the rng seed:
                'random_seed': 1234,

                # Start with all the extra effects turned off.
                'stray_light': False,
                'thermal_background': False,
                'reciprocity_failure': False,
                'dark_current': False,
                'nonlinearity': False,
                'ipc': False,
                'read_noise': False,
                'sky_subtract': False,

                # image_pos can be either here or in stamp.
                'image_pos': (23,17),
            },

            # Nothing complicated for the object to draw.
            'gal': {
                'type': 'Exponential',
                'half_light_radius': 1.2,
                'flux': 177,
            },
        }

        galsim.config.ImportModules(config)
        im1 = galsim.config.BuildImage(config, obj_num=0)

        # Compare to manually constructed image
        pointing = galsim.CelestialCoord(ra=16*galsim.hours, dec=66*galsim.degrees)
        date = datetime.datetime(2025, 5, 16)
        wcs = galsim.roman.getWCS(world_pos=pointing, SCAs=[5], date=date)[5]
        im2 = galsim.Image(64,64, wcs=wcs)
        bp = galsim.roman.getBandpass('H158', SCA=5)
        sky_level = galsim.roman.getSkyLevel(bp, world_pos=wcs.toWorld(im2.true_center), date=date)
        wcs.makeSkyImage(im2, sky_level)
        gal = galsim.Exponential(half_light_radius=1.2, flux=177)
        gal.drawImage(im2, center=(23,17), add_to_image=True)
        first_seed = galsim.BaseDeviate(1234).raw()
        poisson_noise = galsim.PoissonNoise(galsim.BaseDeviate(first_seed))
        im2.addNoise(poisson_noise)
        im2 /= galsim.roman.gain
        im2.quantize()
        assert im1 == im2

        # Repeat with all of the detector effects
        config = galsim.config.CleanConfig(config)
        config['image']['stray_light'] = True
        config['image']['thermal_background'] = True
        config['image']['reciprocity_failure'] = True
        config['image']['dark_current'] = True
        config['image']['nonlinearity'] = True
        config['image']['ipc'] = True
        config['image']['read_noise'] = True
        config['image']['sky_subtract'] = True
        im1 = galsim.config.BuildImage(config, obj_num=0, logger=logger)
        sky_level *= (1.0 + galsim.roman.stray_light_fraction)
        wcs.makeSkyImage(im2, sky_level)
        im2 += galsim.roman.thermal_backgrounds['H158'] * galsim.roman.exptime
        sky_image = im2.copy()
        gal.drawImage(im2, center=(23,17), add_to_image=True)
        rng = galsim.BaseDeviate(first_seed)
        poisson_noise = galsim.PoissonNoise(rng)
        im2.addNoise(poisson_noise)
        galsim.roman.addReciprocityFailure(im2)
        dc = galsim.roman.dark_current * galsim.roman.exptime
        sky_image += dc
        im2.addNoise(galsim.DeviateNoise(galsim.PoissonDeviate(rng, dc)))
        galsim.roman.applyNonlinearity(im2)
        galsim.roman.applyIPC(im2, SCA=5)
        im2.addNoise(galsim.GaussianNoise(rng, sigma=galsim.roman.read_noise))
        im2 /= galsim.roman.gain
        im2.quantize()
        sky_image /= galsim.roman.gain
        sky_image.quantize()
        im2 -= sky_image
        assert im1 == im2

        # If photon shooting, objects already have Poisson noise.
        # Also, all detector effects on is the default, so can remove these items from config.
        # And use explicit Bandpass, which is allowed (possibly to override the default bp's),
        # but in this case is equivalent to the default behavior.
        config = galsim.config.CleanConfig(config)
        del config['image']['stray_light']
        del config['image']['thermal_background']
        del config['image']['reciprocity_failure']
        del config['image']['dark_current']
        del config['image']['nonlinearity']
        del config['image']['ipc']
        del config['image']['read_noise']
        del config['image']['sky_subtract']
        config['stamp'] = { 'draw_method' : 'phot' }
        config['image']['bandpass'] = { 'type' : 'RomanBandpass', 'name' : 'H158', 'SCA' : 5 }
        im1 = galsim.config.BuildImage(config, obj_num=0, logger=logger)
        wcs.makeSkyImage(im2, sky_level)
        im2 += galsim.roman.thermal_backgrounds['H158'] * galsim.roman.exptime
        sky_image = im2.copy()
        rng = galsim.BaseDeviate(first_seed)
        poisson_noise = galsim.PoissonNoise(rng)
        im2.addNoise(poisson_noise)
        gal_rng = galsim.BaseDeviate(first_seed+1)
        gal.drawImage(im2, center=(23,17), add_to_image=True, method='phot', rng=gal_rng)
        galsim.roman.addReciprocityFailure(im2)
        dc = galsim.roman.dark_current * galsim.roman.exptime
        sky_image += dc
        im2.addNoise(galsim.DeviateNoise(galsim.PoissonDeviate(rng, dc)))
        galsim.roman.applyNonlinearity(im2)
        galsim.roman.applyIPC(im2, SCA=5)
        im2.addNoise(galsim.GaussianNoise(rng, sigma=galsim.roman.read_noise))
        im2 /= galsim.roman.gain
        im2.quantize()
        sky_image /= galsim.roman.gain
        sky_image.quantize()
        im2 -= sky_image
        assert im1 == im2


def _aberration_conjunctions():
    """Return a WCS and nearby field-position pairs across SCA boundaries."""
    # Make an arbitrary WCS.  We don't care about the sky positions, but we'll check
    # which SCAs have close neighbors on each side by round tripping through the sky.
    world_pos = galsim.CelestialCoord(127.*galsim.degrees, -70*galsim.degrees)
    date = datetime.datetime(2025,3,20,9,2,0)
    wcs = galsim.roman.getWCS(telescope_PA=0*galsim.degrees, world_pos=world_pos, date=date)

    # World position of the SCA centers.
    centers = { isca:  wcs[isca].toWorld(galsim.PositionD(2048,2048)) for isca in range(1,19) }

    # List of (x, y, dx, dy) for possible pairings.
    trial_positions = [(0,4046,-500,0), (2048,4096,0,500), (4096,4046,500,0),
                       (0,2048,-500,0),                    (4096,2048,500,0),
                       (0,50,-500,0),    (2048,0,0,-500),   (4096,50,500,0)    ]

    # Pairs will have tuples that look like:
    #   (sca1, x1, y1, sca2, x2, y2, far)
    # corresponding to points on two different SCAs that are physically close to each other.
    # far means we found a pair at 1000 pixels separation, but not 500.
    pairs = []
    for sca1 in range(1,19):
        for sca2 in range(sca1+1,19):
            # Nominal size of one SCA is 4096 * 0.11 arcsec/pix ~= 440 arcsec
            # If two SCAs are more than sqrt(2) times this apart, they don't share any edges.
            if centers[sca1].distanceTo(centers[sca2]) > 650 * galsim.arcsec: continue
            #print('Consider pair ', sca1, sca2)
            for x, y, dx, dy in trial_positions:
                pos2 = wcs[sca2].toImage(wcs[sca1].toWorld(galsim.PositionD(x+dx, y+dy)))
                #print('Position on sc2 = ',pos2)
                if 0 < pos2.x < 4096 and 0 < pos2.y < 4096:
                    #print('Valid')
                    pairs.append((sca1, x, y, sca2, pos2.x, pos2.y, False))
                elif x == 2048:
                    # For vertical offsets, also try doubling dy.
                    pos2 = wcs[sca2].toImage(wcs[sca1].toWorld(galsim.PositionD(x+dx, y+2*dy)))
                    #print('Far position on sc2 = ',pos2)
                    if 0 < pos2.x < 4096 and 0 < pos2.y < 4096:
                        #print('Valid for far')
                        pairs.append((sca1, x, y, sca2, pos2.x, pos2.y, True))

    for pair in pairs:
        print(pair)
    return wcs, pairs


@timer
def test_aberration_interpolation():
    """Check that the total OPD from the aberrations is relatively continuous across SCA
    boundaries.
    """
    # This test was originally imagined as a test that we had the chip orientaions right
    # when reading the aberrations file. We required that the Zernike coefficients extrapolated
    # off the edge of an SCA were close to the value on a neighboring SCA.
    # The high order Zernikes that are now shipped (up to 210) have too much numerical noise
    # in the decomposition from the raw OPD for that to work very reliably. So the test
    # now predicts the total OPD (optical path difference -- this is what the Zernike polynomials
    # say about the total wavefront in the pupil frame) at the neighboring SCA and check
    # that it is close to the value predicted from that SCA directly.

    # Sample the physical pupil on a 64x64 grid, including illuminated points outside
    # the nominal Zernike circle. The current masks all have the same physical sampling.
    roman_psfs = galsim.roman.roman_psfs
    psf = galsim.roman.getPSF(1, 'Y106', wavelength=1000., pupil_bin=32)
    pupil_image = psf.original._aper._pupil_plane_im
    coordinate = (np.arange(64)-31.5)*pupil_image.scale/(galsim.roman.diameter/2)
    pupil_x, pupil_y = np.meshgrid(coordinate, coordinate)
    zernikes = galsim.zernike.zernikeBasis(210, pupil_x.ravel(), pupil_y.ravel())[4:]

    def illumination(sca, band, position, wave):
        # Return illumination weights for the binned pupil cells at this position.
        psf = galsim.roman.getPSF(sca, band, SCA_pos=position, wavelength=float(wave),
                                 pupil_bin=32)
        pupil_image = psf.original._aper._pupil_plane_im
        return pupil_image.array.ravel()

    def opd_rms(difference, weights):
        # Return RMS OPD in nanometers, removing unobservable uniform piston.
        mask = weights > 0
        weights = weights[mask]
        opd = (difference[:, 4:]*1.e9) @ zernikes[:, mask]
        opd -= np.average(opd, axis=1, weights=weights)[:, None]
        return np.sqrt(np.average(opd**2, axis=1, weights=weights))

    # Get all locations where a sampled value is next to another SCA's edge.
    wcs, pairs = _aberration_conjunctions()

    # Check all imaging bands.
    bands = ['R062', 'Z087', 'Y106', 'J129', 'H158', 'F184', 'W146', 'K213']
    for band in bands:
        interpolants, centers, waves = roman_psfs._read_aberrations(band)
        filename = os.path.join(galsim.meta_data.share_dir, 'roman',
                                'Roman_postSCIPA_aberrations_%s.npz' %
                                galsim.roman.stpsf_filter_name[band])
        with np.load(filename) as data:
            aberrations = data['coefficients']
            positions = data['positions']

        # Check the rms of the OPD residual.
        # The 8 nm bound allows the measured extrapolation error (at most 6.8 nm).
        # For reference, the typical peak value of an OPD is 250 nm, and the rms
        # value is 58.
        for sca1, x1, y1, sca2, x2, y2, far in pairs:
            for source, target, x, y in [(sca1, sca2, x2, y2), (sca2, sca1, x1, y1)]:
                distance = np.hypot(positions[target-1, :, 0]-x, positions[target-1, :, 1]-y)
                sample = np.argmin(distance)
                target_pos = galsim.PositionD(*positions[target-1, sample])
                source_pos = wcs[source].toImage(wcs[target].toWorld(target_pos))
                actual = roman_psfs._interp_aberrations(
                    interpolants[source-1], centers[source-1], source_pos)
                reference = aberrations[target-1, sample]
                # Only test over the common illumination region. We're testing aberrations,
                # not pupil plane mask here.
                common = np.minimum(illumination(source, band, source_pos, waves[1]),
                                    illumination(target, band, target_pos, waves[1]))
                rms = opd_rms(actual-reference, common)
                assert np.all(rms < 8.), \
                    'Cross-SCA OPD extrapolation failed for %s, SCAs %d to %d: %s nm' % (
                        band, source, target, rms)


@timer
def test_roman_focal_plane(run_slow):
    """Test that every detector uses the common science-frame axis orientation on the sky."""
    # The science axes have the same orientation on every SCA, unlike the older
    # hardware-frame axes illustrated in mapping_v210503.pdf.

    # Boresight at 0,0, so RA, Dec are essentially observatory coordinates.
    world_pos = galsim.CelestialCoord(0.*galsim.degrees, 0*galsim.degrees)
    date = datetime.datetime(2025,5,20)
    # Zero PA, so +Dec is up.  (Remember that +RA is left.)
    wcs = galsim.roman.getWCS(telescope_PA=0*galsim.degrees, boresight=world_pos, date=date)

    red_arrows = {}
    blue_arrows = {}
    border = {}
    numbers = {}
    for sca in range(1,19):
        # Make the red arrow for this SCA.
        # x = 200, y = 200..3900, dotted.
        red_arrows[sca] = []
        x = 200
        for y in range(200,3901,10):
            if (y // 500) % 2 == 1: continue
            coord = wcs[sca].toWorld(galsim.PositionD(x,y))
            red_arrows[sca].append( (coord.ra.deg, coord.dec.deg) )

        # Make the blue arrow
        # y = 200, x = 200..3900, solid
        blue_arrows[sca] = []
        y = 200
        for x in range(200,3901,10):
            coord = wcs[sca].toWorld(galsim.PositionD(x,y))
            blue_arrows[sca].append( (coord.ra.deg, coord.dec.deg) )

        # Make a grey border around the edge
        border[sca] = []
        for xy in range(0,4096,10):
            coord = wcs[sca].toWorld(galsim.PositionD(xy,0))
            border[sca].append( (coord.ra.deg, coord.dec.deg) )
            coord = wcs[sca].toWorld(galsim.PositionD(0,xy))
            border[sca].append( (coord.ra.deg, coord.dec.deg) )
            coord = wcs[sca].toWorld(galsim.PositionD(xy,4096))
            border[sca].append( (coord.ra.deg, coord.dec.deg) )
            coord = wcs[sca].toWorld(galsim.PositionD(4096,xy))
            border[sca].append( (coord.ra.deg, coord.dec.deg) )

    # Make crude numbers for each SCA
    # Fit each number into rectangle from 1200<x<2800, 1000<y<3400
    numbers[1] = []
    x = 2000
    for y in range(1000,3401,10):
        numbers[1].append( (x,y) )
    for d in range(10,401,10):
        numbers[1].append( (2000-d, 3400-d) )

    numbers[2] = []
    for t in range(180,-91,-1):
        theta = t * galsim.degrees
        numbers[2].append( (2000+800*theta.cos(), 2600+800*theta.sin()) )
    for d in range(10,801,10):
        numbers[2].append( (2000-d, 1800-d) )
    y = 1000
    for x in range(1200,2801,10):
        numbers[2].append( (x, y) )

    numbers[3] = []
    for t in range(180,-91,-1):
        theta = t * galsim.degrees
        numbers[3].append( (2000+600*theta.cos(), 2800+600*theta.sin()) )
    for t in range(90,-181,-1):
        theta = t * galsim.degrees
        numbers[3].append( (2000+600*theta.cos(), 1600+600*theta.sin()) )

    numbers[4] = []
    x = 2400
    for y in range(1000,3401,10):
        numbers[4].append( (x,y) )
    for d in range(10,1201,10):
        numbers[4].append( (2400-d,3400-d) )
    y = 2200
    for x in range(1200,2801,10):
        numbers[4].append( (x,y) )

    numbers[5] = []
    for t in range(-160,161):
        theta = t * galsim.degrees
        numbers[5].append( (2000+800*theta.cos(), 1800+800*theta.sin()) )
    x = 1250
    for y in range(2080,3401,10):
        numbers[5].append( (x,y) )
    y = 3400
    for x in range(1250,2751,10):
        numbers[5].append( (x,y) )

    numbers[6] = []
    for t in range(30,180):
        theta = t * galsim.degrees
        numbers[6].append( (2000+800*theta.cos(), 2600+800*theta.sin()) )
    x = 1200
    for y in range(1800,2600,10):
        numbers[6].append( (x,y) )
    for t in range(-180,180):
        theta = t * galsim.degrees
        numbers[6].append( (2000+800*theta.cos(), 1800+800*theta.sin()) )

    numbers[7] = []
    for x in range(1200,2801,10):
        y = 1000 + 3*(x-1200)//2
        numbers[7].append( (x,y) )
    for x in range(1200,2801,10):
        numbers[7].append( (x,3400) )

    numbers[8] = []
    for t in range(0,360):
        theta = t * galsim.degrees
        numbers[8].append( (2000+600*theta.cos(), 2800+600*theta.sin()) )
    for t in range(0,360):
        theta = t * galsim.degrees
        numbers[8].append( (2000+600*theta.cos(), 1600+600*theta.sin()) )

    numbers[9] = []
    for t in range(-150,0):
        theta = t * galsim.degrees
        numbers[9].append( (2000+800*theta.cos(), 1800+800*theta.sin()) )
    x = 2800
    for y in range(1800,2600,10):
        numbers[9].append( (x,y) )
    for t in range(0,360):
        theta = t * galsim.degrees
        numbers[9].append( (2000+800*theta.cos(), 2600+800*theta.sin()) )

    numbers[10] = []
    for t in range(0,360):
        theta = t * galsim.degrees
        numbers[10].append( (2400+800*theta.cos(), 2200+1200*theta.sin()) )
    x = 1200
    for y in range(1000,3401,10):
        numbers[10].append( (x,y) )
    for d in range(10,401,10):
        numbers[10].append( (1200-d, 3400-d) )

    for sca in range(11,19):
        numbers[sca] = [(x+400,y) for x,y in numbers[sca-10]]
        x = 1200
        for y in range(1000,3401,10):
            numbers[sca].append( (x,y) )
        for d in range(10,401,10):
            numbers[sca].append( (1200-d, 3400-d) )

    # OK, now convert all the x,y in numbers to ra, dec
    for sca in range(1,19):
        coords = [wcs[sca].toWorld(galsim.PositionD(x,y)) for x,y in numbers[sca]]
        numbers[sca] = [(c.ra.deg, c.dec.deg) for c in coords]

    if run_slow:
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        # Make a plot of all these in the observatory coordinate system.
        fig = Figure(figsize=(6,6))
        ax = fig.subplots()
        ax.set_xlim(0.6, -0.6)  # +RA is left
        ax.set_ylim(-0.6, 0.6)
        ax.set_xlabel('RA')
        ax.set_ylabel('Dec')

        for sca in range(1,19):
            r,d = zip(*red_arrows[sca])
            ax.scatter(r, d, color='red', marker='.', s=2)
            r,d = zip(*blue_arrows[sca])
            ax.scatter(r, d, color='blue', marker='.', s=2)
            r,d = zip(*numbers[sca])
            ax.scatter(r, d, color='black', marker='.', s=2)
            r,d = zip(*border[sca])
            ax.scatter(r, d, color='grey', marker='.', s=1)

        canvas = FigureCanvasAgg(fig)
        fig.set_layout_engine('tight')
        file_name = os.path.join('output', 'test_roman_focal_plane.pdf')
        canvas.print_figure(file_name, dpi=300)
        print('Made ',file_name)
        print('The arrows use science coordinates on every SCA.')

    # The orientations are now simple compared to the old pattern where some SCAs were flipped
    # relative to the others.
    for sca in range(1,19):
        assert blue_arrows[sca][-1][0] < blue_arrows[sca][0][0]
        assert blue_arrows[sca][-1][1] < blue_arrows[sca][0][1]
        assert red_arrows[sca][-1][0] < red_arrows[sca][0][0]
        assert red_arrows[sca][-1][1] > red_arrows[sca][0][1]


if __name__ == "__main__":
    runtests(__file__)
