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
@file roman_wcs.py

Part of the Roman Space Telescope module.  This file includes any routines needed to define and use
the Roman WCS.  Current version is consistent with Roman wide-field channel optical design version
7.6.8, generated during Phase A and presented at the Roman System Requirements Review and Mission
Definition Review.
"""
import numpy as np
import os
import coord
import datetime

from . import n_sca, n_pix
from .. import meta_data
from .. import GSFitsWCS
from .. import PositionD
from .. import BoundsD
from .. import GalSimRangeError, GalSimError
from ..errors import GalSimIncompatibleValuesError
from .._pyfits import pyfits
from ..utilities import LRU_Cache


@LRU_Cache
def _read_telescope_wcs(share_dir):
    filename = os.path.join(share_dir, 'roman', 'Roman_wcs.fits')
    if not os.path.isfile(filename):
        raise OSError('Roman WCS data are missing from %s. Run galsim_download_roman '
                      'to install them.' % filename)
    with pyfits.open(filename) as hdus:
        primary = hdus[0].header
        wfi_center = coord.CelestialCoord(primary['WFI_CENTER_V2']*coord.arcsec,
                                             primary['WFI_CENTER_V3']*coord.arcsec)
        sca_wcs = {sca: GSFitsWCS(header=hdus[f'WFI{sca:02d}'].header)
                   for sca in range(1, n_sca+1)}
    return wfi_center, sca_wcs


# The V frame is one of the (several) standard coordinate systems used for the Roman telescope.
# As described here:
# https://roman-docs.stsci.edu/data-handbook/wfi-data-levels-and-products/coordinate-systems
# The +V1 axis is aligned with the boresight of the telescope.
# The +V3 is normal to center of the Solar Array Sun Shield
# The +V2 axis completes the right-handed system.
# In telescope longitude and latitude, +V1 is at (0°, 0°) and +V3 is the north pole (0°, 90°).
# We do a number of calculations with these axes to perform rotations and projections.
_v1_axis = coord.CelestialCoord(0*coord.degrees, 0*coord.degrees)
_v3_axis = coord.CelestialCoord(0*coord.degrees, 90*coord.degrees)


def _telescope_to_sky(direction, telescope_reference, sky_reference, PA):
    # Convert a direction in the telescope V frame to a sky direction.
    # The input direction is a CelestialCoord in terms of (long, lat) in the V frame,
    # and the returned value will be a CelestialCoord in (ra, dec).

    # The two references correspond to some other direction expressed in the telescope
    # and sky frames respectively (both CelestialCoord instances). For example, if
    # telescope_reference is _v1_axis (i.e. the V1 axis direction), then sky_reference
    # should be the (ra, dec) on the sky of the boresight for this observation.
    # At the reference direction, PA is the position angle of the telescope frame's north
    # relative to celestial north.

    # To implement this, we project onto a tangent plane centered on the telescope reference,
    # rotate the coordinates by PA, and then deproject at the sky reference.
    # Stereographic projection (as opposed to TAN, aka gnomonic) allows the direction to be
    # >= 90 degrees from the reference, which we use for +V3 relative to +V1.
    u, v = telescope_reference.project(direction, projection='stereographic')
    sin_pa, cos_pa = PA.sincos()
    # CelestialCoord's u axis points west, so a positive PA rotates north toward -u.
    rotated_u = cos_pa*u-sin_pa*v
    rotated_v = sin_pa*u+cos_pa*v
    return sky_reference.deproject(rotated_u, rotated_v, projection='stereographic').normal()


def _position_angle(sky_center, sky_pos):
    # Return the position angle of sky_pos relative to celestial north around the
    # given sky_center.

    # Most of the time, this is given by angleBetween, but when sky_center is either pole,
    # this doesn't work. At the poles, we use the limiting result you would get from approaching
    # dec = +-90 along the meridian with the given RA.
    # At the south pole, the angle is just the difference in the RA values.
    # At the north pole there is an extra 180 degrees.
    if sky_center.dec == -90*coord.degrees:
        return (sky_pos.ra - sky_center.ra).wrap()
    elif sky_center.dec == 90*coord.degrees:
        return (sky_center.ra - sky_pos.ra + 180*coord.degrees).wrap()
    else:
        north = coord.CelestialCoord(0*coord.degrees, 90*coord.degrees)
        return sky_center.angleBetween(north, sky_pos)


def _infer_boresight(world_pos, wfi_center, telescope_PA):
    # Find the boresight direction that projects the given wfi_center to world_pos
    # with the given rotation.
    # A good approximation can be obtained by swapping the roles of the boresight and
    # the wfi center. We can project the V1 axis using world_pos as the center.
    # This would be correct in a flat-sky approximation, but they are not equivalent
    # in spherical geometry.
    boresight = _telescope_to_sky(_v1_axis, wfi_center, world_pos, telescope_PA)

    # To refine this estimate, we iterate by checking what the error is using this
    # trial value and update the boresight based on that.
    # We stop when we are within about 1 arcsec of the right position.
    prev = None
    for _ in range(10):  # Typically takes at most 3 iterations.
        target = _telescope_to_sky(wfi_center, _v1_axis, boresight, telescope_PA)
        error = target.distanceTo(world_pos)

        # Adjust the trial boresight by the error displacement.
        dra = world_pos.ra - target.ra
        ddec = world_pos.dec - target.dec
        boresight = coord.CelestialCoord(
            boresight.ra + dra,
            np.clip((boresight.dec + ddec).deg, -90, 90) * coord.degrees)

        # Stop when error is smaller than about 1/3 arcsec.
        # The final error will be less than this, since we apply the final adjustment
        # after measuring the error.
        if error.deg < 1.e-4:
            break

    return boresight


def getWCS(world_pos=None, *, date=None, SCAs=None, boresight=None, telescope_PA=None):
    """
    This routine returns a dict containing a WCS for each of the Roman SCAs (Sensor Chip Array, the
    equivalent of a chip in an optical CCD).  The Roman SCAs are labeled 1-18, so these numbers are
    used as the keys in the dict.  Alternatively the user can request a subset of the SCAs using the
    ``SCAs`` option.

    The image coordinates expected for the WCS are what are called science coordinates for
    Roman. These are the usual (1-based) x,y on the science images, not the FPA coordinates
    used natively by the project in the original reference data for the WCS.

    You may provide either the sky position of the center of the focal plane (``world_pos``)
    or the telescope's pointing direction (``boresight``). When the boresight is supplied,
    you also need to specify the roll angle (``telescope_PA``). With ``world_pos``,
    the boresight is inferred and the roll defaults to the optimal orientation for the date.
    Near a celestial pole, the inferred pointing may leave the focal-plane center offset
    from ``world_pos``, especially if the chosen roll makes that position unreachable.
    The returned WCS objects carry the ``boresight`` and ``telescope_PA`` used to build them,
    for use by `getPSF`.

    To fully understand all possible inputs and outputs to this routine, users may wish to consult
    the diagram on the GalSim wiki,
    https://github.com/GalSim-developers/GalSim/wiki/GalSim-Roman-module-diagrams

    Parameters:
        world_pos:      A `galsim.CelestialCoord` indicating the position to observe at the center
                        of the focal plane array, defined by the mean V2 and V3 of the
                        18 SCA centers. [default: None]
        date:           The observation date used to check visibility and choose the default roll.
                        If None, use the vernal equinox in 2025. [default: None]
        SCAs:           A single number or iterable giving the SCAs for which the WCS should be
                        obtained.  If None, then the WCS is calculated for all SCAs.
                        [default: None]
        boresight:      Telescope boresight as a `CelestialCoord`. [default: None]
        telescope_PA:   Position angle of the telescope V3 axis at ``boresight``, measured
                        from celestial north toward east, as a `galsim.Angle`. [default: None]

    Returns:
        A dict of WCS objects for each SCA.
    """
    if ((world_pos is None) == (boresight is None) or
        (boresight is not None and telescope_PA is None)):
        raise GalSimIncompatibleValuesError(
            'Supply world_pos or the pair boresight and telescope_PA.',
            world_pos=world_pos, boresight=boresight, telescope_PA=telescope_PA)

    # Check that the inputs are valid and normalize SCAs.
    pointing = world_pos if boresight is None else boresight
    date, SCAs = _parse_WCS_inputs(pointing, telescope_PA, date, SCAs)

    # Read the data from the reference file.
    wfi_center, sca_wcs = _read_telescope_wcs(meta_data.share_dir)

    # We need boresight and telescope_PA for the below calculation.
    # Use defaults or infer them if they weren't provided explicitly.
    if boresight is None:
        if telescope_PA is None:
            telescope_PA = bestPA(world_pos, date)
        boresight = _infer_boresight(world_pos, wfi_center, telescope_PA)

    # We'll need the position of the +V3 axis in sky coordinates below.
    # Calculate it now, since it is the same for all SCAs.
    v3_sky = _telescope_to_sky(_v3_axis, _v1_axis, boresight, telescope_PA)

    wcs_dict = {}
    for sca in SCAs:
        # The initial wcs is defined in the telescope frame, where the boresight is (0,0).
        telescope_wcs = sca_wcs[sca]

        # We now need to adjust that so the boresight is the actual boresight RA, Dec and
        # it has the correct roll.
        # The two things in the wcs definition that relate to this are center and cd.
        # center is the sky location at the center of the tangent plane projection.
        # cd is a 2x2 matrix that rotates the local coordinates before projecting.

        # First determine the correct new center.
        # The information we have is that _v1_axis in the telescope frame maps to boresight,
        # and the center in the telescope frame is telescope_wcs.center.
        # We also need to make sure to apply the roll, described by telescope_PA.
        # See the _telescope_to_sky helper for how this works.
        sky_center = _telescope_to_sky(telescope_wcs.center, _v1_axis, boresight, telescope_PA)

        # Now figure out the correct cd matrix.
        # The cd matrix is (dudx  dudy) at the center of the tangent plane projection
        #                  (dvdx  dvdy)
        # where (u,v) are the coordinates in the tangent plane. It applies the overall
        # pixel scale, a rotation, and the average field distortion. We just need to adjust
        # the rotation part now based on telescope_PA.
        #
        # Naively, we could rotating by telescope_PA by multiplying a rotation matrix to the
        # current cd matrix, but that's not quite right, since telescope_PA is defined at the
        # boresight, not sky_center. Because of spherical geometry, the correct rotation to
        # apply at sky_center (which is what we need for the cd matrix) is a little different.
        # We need to rotate by the direction to v3 in sky coordinates relative to sky_center.
        local_roll = _position_angle(sky_center, v3_sky)

        # Apply the local_roll as a rotation matrix.
        sin_roll, cos_roll = local_roll.sincos()
        cd = np.array([[cos_roll, sin_roll], [-sin_roll, cos_roll]]) @ telescope_wcs.cd

        # XXX: I think this line is not necessary.
        sky_center = coord.CelestialCoord(sky_center.ra.wrap(180*coord.degrees), sky_center.dec)

        # Finally, make the correct wcs changing only cd and center.
        wcs = GSFitsWCS(_data=(telescope_wcs.wcs_type, telescope_wcs.crpix, cd, sky_center,
                               telescope_wcs.pv, telescope_wcs.ab, telescope_wcs.abp))

        # We also attech boresight and telescopy_PA as attributes, which may be used by
        # getPSF() to rotate the PSF properly.
        wcs.boresight = boresight
        wcs.telescope_PA = telescope_PA
        wcs_dict[sca] = wcs

    return wcs_dict


def convertCenter(world_pos, SCA, telescope_PA=None, date=None, tol=None):
    """
    This is a simple helper routine that takes an input position ``world_pos`` that is meant to
    correspond to the position of the center of an SCA, and tells where the center of the focal
    plane array should be.  The goal is to provide a position that can be used as an input to
    getWCS(), which wants the center of the focal plane array.

    If ``telescope_PA`` is omitted, it will iterate to find a focal-plane center whose `bestPA`
    places the SCA at the requested sky position.

    Parameters:
        world_pos:  A galsim.CelestialCoord indicating the position to observe at the center of the
                    given SCA.  Note that if the given position is not observable on
                    the given date, then the routine will raise an exception.
        SCA:        A single number giving the SCA for which the center should be located at
                    ``world_pos``.
        telescope_PA: Position angle of telescope +V3 at the boresight, east of celestial north,
                      as a `galsim.Angle`. If None, use the optimal orientation for the date.
                      [default: None]
        date:       The date of the observation, as a python datetime object.  If None, then the
                    vernal equinox in 2025 will be used.  [default: None]

    Returns:
        A CelestialCoord object indicating the sky position of the center of the focal plane.
    """
    if tol is not None:
        from ..deprecated import depr
        depr('tol', 2.9, None, 'This parameter is no longer used.')

    if not isinstance(SCA, int):
        raise TypeError("Must pass in an int corresponding to the SCA")
    date, _ = _parse_WCS_inputs(world_pos, telescope_PA, date, SCA)

    wfi_center, sca_wcs = _read_telescope_wcs(meta_data.share_dir)
    im_cent_pos = PositionD((n_pix+1)/2, (n_pix+1)/2)
    sca_center = sca_wcs[SCA].toWorld(im_cent_pos)

    # We want the bestPA at the sky position at the center of the focal plane, but we don't
    # know that yet (that's the point of this function), so iterate a few times to update
    # the sky position where we call bestPA. It only takes a few iterations to get a good
    # estimate.
    # If telescope_PA is given, we don't iterate.
    sky_center = world_pos
    for _ in range(5):
        if telescope_PA is None:
            pa = bestPA(sky_center, date)
            if pa is None:
                raise GalSimError('Roman cannot observe the given position on this date.')
        else:
            pa = telescope_PA
        boresight = _infer_boresight(world_pos, sca_center, pa)
        old_center = sky_center
        sky_center = _telescope_to_sky(wfi_center, _v1_axis, boresight, pa)
        if telescope_PA is not None or sky_center.distanceTo(old_center) < 0.1*coord.arcsec:
            break
    return sky_center


def findSCA(wcs_dict, world_pos, include_border=False):
    """
    This is a subroutine to take a dict of WCS (one per SCA) from galsim.roman.getWCS() and query
    which SCA a particular real-world coordinate would be located on.  The position (``world_pos``)
    should be specified as a galsim.CelestialCoord.  If the position is not located on any of the
    SCAs, the result will be None.  Note that if ``wcs_dict`` does not include all SCAs in it, then
    it's possible the position might lie on one of the SCAs that was not included.

    Depending on what the user wants to do with the results, they may wish to use the
    ``include_border`` keyword.  This keyword determines whether or not to include an additional
    border corresponding to half of the gaps between SCAs.  For example, if a user is drawing a
    single image they may wish to only know whether a given position falls onto an SCA, and if so,
    which one (ignoring everything in the gaps).  In contrast, a user who plans to make a sequence
    of dithered images might find it most useful to know whether the position is either on an SCA or
    close enough that in a small dither sequence it might appear on the SCA at some point.  Use of
    ``include_border`` switches between these scenarios.

    Parameters:
        wcs_dict:        The dict of WCS's output from galsim.roman.getWCS().
        world_pos:       A galsim.CelestialCoord indicating the sky position of interest.
        include_border:  If True, then include the half-border around SCA to cover the gap
                         between each sensor. [default: False]

    Returns:
        an integer value of the SCA on which the position falls, or None if the position is not
        on any SCA.

    """
    # Sanity check args.
    if not isinstance(wcs_dict, dict):
        raise TypeError("wcs_dict should be a dict containing WCS output by galsim.roman.getWCS.")

    if not isinstance(world_pos, coord.CelestialCoord):
        raise TypeError("Position on the sky must be given as a galsim.CelestialCoord.")

    # Set up the minimum and maximum pixel values, depending on whether or not to include the
    # border.  We put it immediately into a galsim.BoundsD(), since the routine returns xmin, xmax,
    # ymin, ymax:
    xmin, xmax, ymin, ymax = _calculate_minmax_pix(include_border, meta_data.share_dir)
    bounds_list = [ BoundsD(x1,x2,y1,y2) for x1,x2,y1,y2 in zip(xmin,xmax,ymin,ymax) ]

    sca = None
    for i_sca in wcs_dict:
        wcs = wcs_dict[i_sca]
        try:
            image_pos = wcs.toImage(world_pos)
        except GalSimError:
            # A detector's fitted distortion need not be invertible far outside
            # that detector. A source on another SCA can lie in this extrapolated
            # region; continue checking the remaining detectors.
            continue
        if bounds_list[i_sca].includes(image_pos):
            sca = i_sca
            break

    return sca

@LRU_Cache
def _calculate_minmax_pix(include_border, share_dir):
    """
    This is a helper routine to calculate the minimum and maximum pixel values that should be
    considered within an SCA, possibly including the complexities of including 1/2 of the gap
    between SCAs.  In that case it depends on the detailed geometry of the Roman focal plane.

    Parameters:
        include_border:     A boolean value that determines whether to include 1/2 of the gap
                            between SCAs as part of the SCA itself.
        share_dir:          The GalSim share directory containing the reference WCS.

    Returns:
        a tuple of NumPy arrays for the minimum x pixel value, maximum x pixel value, minimum y
        pixel value, and maximum y pixel value for each SCA.
    """
    # First, set up the default (no border).
    # Use the edges of the first and last pixels.
    min_x_pix = np.full(n_sca+1, 0.5)
    max_x_pix = np.full(n_sca+1, n_pix+0.5)
    min_y_pix = min_x_pix.copy()
    max_y_pix = max_x_pix.copy()

    if include_border:
        # We can use the telescope-frame WCS's to measure the actual border around each SCA.
        # They don't depend on the boresight or telescope_PA.
        _, sca_wcs = _read_telescope_wcs(share_dir)
        low, high, mid = 0.5, n_pix+0.5, (n_pix+1)/2
        # First SCA in each column, in science +x order.
        columns = (16, 13, 10, 1, 4, 7)

        # Project each facing edge midpoint into its neighbor. In each detector's
        # own pixel coordinates, set the border halfway to the neighboring edge.
        for left, right in zip(columns, columns[1:]):
            for row in range(3):
                a, b = sca_wcs[left+row], sca_wcs[right+row]

                gap_from_left = a.toImage(b.toWorld(PositionD(low, mid))).x - high
                max_x_pix[left+row] += gap_from_left/2

                gap_from_right = low - b.toImage(a.toWorld(PositionD(high, mid))).x
                min_x_pix[right+row] -= gap_from_right/2

                # For the outside columns, extend the border symmetrically with the nearest
                # interior gap.
                if left == columns[0]:
                    min_x_pix[left+row] -= gap_from_left/2
                if right == columns[-1]:
                    max_x_pix[right+row] += gap_from_right/2

        for top in columns:
            a, b, c = sca_wcs[top], sca_wcs[top+1], sca_wcs[top+2]
            gap_from_above = low - a.toImage(b.toWorld(PositionD(mid, high))).y
            min_y_pix[top] -= gap_from_above/2
            # Extend the border at the top by the same gap.
            max_y_pix[top] += gap_from_above/2

            gap_from_below = b.toImage(a.toWorld(PositionD(mid, low))).y - high
            max_y_pix[top+1] += gap_from_below/2
            gap_from_above = low - b.toImage(c.toWorld(PositionD(mid, high))).y
            min_y_pix[top+1] -= gap_from_above/2

            gap_from_below = c.toImage(b.toWorld(PositionD(mid, low))).y - high
            max_y_pix[top+2] += gap_from_below/2
            # Extend the border at the bottom by the same gap.
            min_y_pix[top+2] -= gap_from_below/2

    return min_x_pix, max_x_pix, min_y_pix, max_y_pix


def _parse_SCAs(SCAs):
    # This is a helper routine to parse the input SCAs (single number or iterable) and put it into a
    # convenient format.  It is used in roman_wcs.py.
    #
    # Check which SCAs are to be done.  Default is all (and they are 1-indexed).
    all_SCAs = np.arange(1, n_sca + 1, 1)
    # Later we will use the list of selected SCAs to decide which ones we're actually going to do
    # the calculations for.  For now, just check for invalid numbers.
    if SCAs is not None:
        # Make sure SCAs is iterable.
        if not hasattr(SCAs, '__iter__'):
            SCAs = [SCAs]
        # Then check for reasonable values.
        if min(SCAs) <= 0 or max(SCAs) > n_sca:
            raise GalSimRangeError("Invalid SCA.", SCAs, 1, n_sca)
        # Check for uniqueness.  If not unique, make it unique.
        SCAs = list(set(SCAs))
    else:
        SCAs = all_SCAs
    return SCAs

def _parse_WCS_inputs(pointing, telescope_PA, date, SCAs):
    """
    This routine parses the various input options to getWCS() and returns what the routine needs to
    do its job.  The reason to pull this out is so other helper routines can use it.
    """

    # Parse input position
    if not isinstance(pointing, coord.CelestialCoord):
        raise TypeError("Position on the sky must be given as a galsim.CelestialCoord!")

    # Get the date. (Vernal equinox in 2025, taken from
    # http://www.astropixels.com/ephemeris/soleq2001.html, if none was supplied.)
    if date is None:
        date = datetime.datetime(2025,3,20,9,2,0)

    # Are we allowed to look here?
    if not allowedPos(pointing, date):
        raise GalSimError("Error, Roman cannot look at this position on this date!")

    if telescope_PA is not None and not isinstance(telescope_PA, coord.Angle):
        raise TypeError("Position angle must be a galsim.Angle!")

    # Check which SCAs are to be done using a helper routine in the galsim.roman module.
    SCAs = _parse_SCAs(SCAs)

    return date, SCAs

def allowedPos(world_pos, date):
    """
    This routine can be used to check whether Roman would be allowed to look at a particular
    position (``world_pos``) on a given ``date``.   This is determined by the angle of this position
    relative to the Sun.

    In general, Roman can point at angles relative to the Sun in the range 90+/-36 degrees.
    Obviously, pointing too close to the Sun would result in overly high sky backgrounds.  It is
    less obvious why Roman cannot look at a spot directly opposite from the Sun (180 degrees on the
    sky).  The reason is that the observatory is aligned such that if the observer is looking at
    some sky position, the solar panels are oriented at 90 degrees from that position.  So it's
    always optimal for the observatory to be pointing at an angle of 90 degrees relative to the
    Sun.  It is also permitted to look within 36 degrees of that optimal position.

    Parameters:
        world_pos:      A galsim.CelestialCoord indicating the position at which the observer
                        wishes to look.
        date:           A python datetime object indicating the desired date of observation.

    Returns:
        True or False, indicating whether it is permitted to look at this position on this date.
    """
    from . import max_sun_angle

    # Find the Sun's location on the sky on this date.
    lam = coord.util.sun_position_ecliptic(date)
    sun = coord.CelestialCoord.from_ecliptic(lam, 0*coord.radians, date.year)

    return abs(world_pos.distanceTo(sun) - 90*coord.degrees) <= max_sun_angle

def bestPA(world_pos, date):
    """
    This routine determines the best position angle for the observatory for a given observation date
    and position on the sky.

    The best/optimal position angle is determined by the fact that the solar panels are at 90
    degrees to the position being observed, and it is best to have those facing the Sun as directly
    as possible.  Note that if a given ``world_pos`` is not actually observable on the given
    ``date``, then this routine will return None.

    Parameters:
        world_pos:      A galsim.CelestialCoord indicating the sky position of the focal-plane
                        center as defined in `getWCS`.
        date:           A python datetime object indicating the desired date of observation.

    Returns:
        The best ``telescope_PA`` for `getWCS` or None if the position is not observable.
    """
    # First check for observability.
    if not allowedPos(world_pos, date):
        return None

    # +V3 is normal to the Solar Array Sun Shield, so the optimal roll points it
    # toward the projection of the Sun onto the plane perpendicular to the line of sight.
    lam = coord.util.sun_position_ecliptic(date)
    sun = coord.CelestialCoord.from_ecliptic(lam, 0*coord.radians, date.year)
    return _position_angle(world_pos, sun)
