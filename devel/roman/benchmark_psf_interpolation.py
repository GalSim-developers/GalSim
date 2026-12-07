"""
This script compares the speed-accuracy trade off from interpolating a Roman
PSF using a small number of realized profiles and doing a weighted sum to get
the PSF at other locations.

The reference pupil planes and aberrations are provided on a 5x5 grid, so
there is not much reason to use higher resolution than that. But depending on
the memory demands of an application and the number of locations where you will
need a PSF, it may be useful to interpolate based on fewer than 25 samples.

Note -- using 25 samples is not the same as direct. Interpolating the full profiles
is different from interpolating the aberrations and then building the profile.
Also, the pupil planes are not interpolated -- the direct method just uses the
nearest available plane.

This script looks at the following interpolation options:

0. direct: Let GalSim build a fresh PSF at each location. This is the reference
        to which we compare the other methods.
1. four_bilinear: Render the PSF in the four corners of each SCA, and then do bilinear
        interpolation everywhere else in the detector.
2. five_triangles: Render the PSF in the corners plus the center of the SCA, and
        interpolate linearly within each triangle of the center plus two corners.
3. five_quadratic: Render the PSF in the corners plus the center, and do a global
        quadratic fit leaving out the x^2-y^2 term (i.e. [1, x, y, xy, x^2+y^2]).
4. nine_bilinear: Render the PSF in a 3x3 grid, so adding the middle of each side
        to the 5-point geometry. Do bilinear interpolation in each quadrant using
        the four nearest samples (corner, center, and two side-middles).
5. nine_spline: Render the PSF in a 3x3 grid and use a thin-plate spline to
        get the weights. Every location uses a weighted sum of all 9 profiles.
6. twentyfive_bilinear: Render the PSF in a 5x5 grid, and use bilinear interpolation
        in each square.

We also originally had twentyfive_spline, but that turned out to be slower than
the direct rendering, so it is no longer included in the script.

The 6 interpolation methods are compared with the direct method using several
accuracy metrics:

    - Relative size error, dT/T, where T is the usual moment trace, so has units
      of area.
    - Shear errors, dg1, dg2. These use the usual reduced shear convention.
    - L2 norm of the image difference relative to the L2 norm of the image.

It also compares the rendering times for each method, separating setup time from
the long-term time per object, and the memory used for each.

The setup time includes the spatial solver, creating the sample PSFs and one
rendering of each. The per-object time is the average time to render the PSF at
the target locations after setup is complete. These are all single-pass timings,
not timing averages, so CPU load can affect their accuracy. Each method runs in
a fresh process, and the measured times exclude imports, WCS/catalog creation,
diagnostics, and output.

The memory usage is recorded as RSS memory in MiB, including the Python process
and native allocations. We record the memory usage at several points in the
processing to calculate how much is actually required for the PSF rendering:

    - Baseline RSS is measured after catalog creation, before PSF setup.
    - Setup RSS is measured after preparing the reference profiles. This includes
      caches and allocator-retained storage. It is not merely the size of the
      profile objects alone.
    - Peak RSS is the high-water mark through the target rendering pass, including
      startup and temporary FFT storage, but excluding the optional repeat pass,
      moment diagnostics, and output.

To run the script, simply type:

    python benchmark_psf_interpolation.py

The default behavior is to render 200 stars per SCA on H158, over all 18 SCAs,
using 25-pixel stamps, pupil_bin=4, and a diffusion kernel convolved with the optics.
Moments use ngmix's wmom with 0.4 arcsec fwhm. There are options to change these
parameters. Use `--help` to see all the options.
"""

import argparse
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from textwrap import dedent

import galsim
import galsim.roman
import numpy as np
import psutil
from scipy.interpolate import RBFInterpolator
from scipy.spatial import Delaunay


METHODS = ('direct', 'four_bilinear', 'five_triangles', 'five_quadratic',
           'nine_bilinear', 'nine_spline', 'twentyfive_bilinear')

def make_wcs(sca):
    """Choose one fixed pointing and roll, independent of commissioning data.
    """
    return galsim.roman.getWCS(
        boresight=galsim.CelestialCoord(90 * galsim.degrees, -30 * galsim.degrees),
        telescope_PA=30 * galsim.degrees, SCAs=[sca])[sca]


def make_positions(nstars, seed, sca):
    """Sample reproducible positions independently per SCA, including pixel phases.
    """
    return np.random.default_rng([seed, sca]).uniform(1, galsim.roman.n_pix, (nstars, 2))


def five_basis(xy):
    """Evaluate five-point polynomial basis in normalized coordinates.
    """
    x, y = np.asarray(xy).T
    return np.stack((np.ones_like(x), x, y, x*y, x*x + y*y), axis=-1)


class SpatialWeights:
    """Prepare an interpolator based on the given method name.
    """

    def __init__(self, method):
        self.method = method
        self.ngrid = 5 if method.startswith('twentyfive') else (
            3 if method.startswith('nine') else 2)
        axis = np.linspace(0, 1, self.ngrid)
        x, y = np.meshgrid(axis, axis)
        self.nodes = np.column_stack((x.ravel(), y.ravel()))
        if method.startswith('five'):
            self.nodes = np.concatenate((self.nodes, [[0.5, 0.5]]))
        if method == 'five_quadratic':
            self.solver = np.linalg.inv(five_basis(self.nodes))
        elif method == 'five_triangles':
            self.triangles = Delaunay(self.nodes)
        elif method.endswith('spline'):
            # Interpolating the identity returns the cardinal weights. The affine
            # tail and r^2 log(r) kernel match GalSim's imaging-band aberration basis.
            self.spline = RBFInterpolator(self.nodes, np.eye(len(self.nodes)),
                                          kernel='thin_plate_spline', degree=1)

    def __call__(self, xy):
        """Return sample indices and their weights, with only local terms for cells.
        """
        if self.method == 'five_quadratic':
            return np.arange(5), five_basis(xy) @ self.solver
        elif self.method == 'five_triangles':
            simplex = self.triangles.find_simplex(xy)
            transform = self.triangles.transform[simplex]
            barycentric = transform[:2] @ (xy - transform[2])
            weights = np.concatenate((barycentric, [1 - barycentric.sum()]))
            return self.triangles.simplices[simplex], weights
        elif self.method.endswith('spline'):
            return np.arange(len(self.nodes)), self.spline(np.asarray(xy)[None, :])[0]
        else:
            cell_xy = np.asarray(xy) * (self.ngrid - 1)
            ix, iy = np.minimum(np.floor(cell_xy).astype(int), self.ngrid - 2)
            fx, fy = cell_xy - [ix, iy]
            ll = iy * self.ngrid + ix
            return (np.array([ll, ll+1, ll+self.ngrid, ll+self.ngrid+1]),
                    np.array([(1-fx)*(1-fy), fx*(1-fy), (1-fx)*fy, fx*fy]))


def optical_profile(args, sca, position, wavelength, wcs):
    """Evaluate nominal optics with exactly the same settings for every method.
    """
    return galsim.roman.getPSF(sca, args.filter, SCA_pos=galsim.PositionD(*position),
                               wavelength=wavelength, pupil_bin=args.pupil_bin, wcs=wcs)


def measure_moments(image, image_pos, weight_fwhm):
    """Measure fixed Gaussian-weighted moments using ngmix.

    Returns (flux, u, v, T, g1, g2, flag)
    """
    import ngmix

    jacobian = ngmix.Jacobian(row=image_pos.y - image.ymin,
                              col=image_pos.x - image.xmin,
                              wcs=image.wcs.jacobian(image_pos=image_pos))
    observation = ngmix.Observation(image.array, jacobian=jacobian)
    with np.errstate(divide='ignore', invalid='ignore'):
        result = ngmix.gaussmom.GaussMom(fwhm=weight_fwhm).go(observation)
    if result['flags'] != 0:
        return (0, 0, 0, 0, 0, 0, result['flags'])
    e1, e2 = result['e']
    esq = e1*e1 + e2*e2
    denom = 1 + np.sqrt(1 - esq)
    v, u = result['sums'][:2] / result['sums'][5]
    return result['flux'], u, v, result['T'], e1/denom, e2/denom, 0


def run_worker(args, method):
    """Time one isolated method, and save its images and moment diagnostics.
    """
    # Baseline includes general setup steps like loading the wcs and bandpass,
    # and setting up the star information.
    assert len(args.scas) == 1
    sca = args.scas[0]
    wcs = make_wcs(sca)
    positions = make_positions(args.nstars, args.seed, sca)
    image_positions = [galsim.PositionD(*position) for position in positions]
    wavelength = float(galsim.roman.getBandpass(args.filter).effective_wavelength)
    if args.diffusion:
        # This is the gaussian mixture model used by Piff for the diffusion component.
        diffusion = galsim.Add([
            galsim.Gaussian(sigma=sigma, flux=weight)
            for sigma, weight in zip((0.0163104018, 0.029035545, 0.0516832701),
                                     (0.17519, 0.53146, 0.29335))])
    label = f'SCA {sca:02d} {method}'
    process = psutil.Process()
    baseline_rss_mib = process.memory_info().rss / 1024**2

    # Setup stage includes constructing and drawing the reference profiles.
    print(f'{label}: preparing reference profiles', flush=True)
    start = time.perf_counter()
    if method == 'direct':
        interpolator, profiles = None, []
    else:
        interpolator = SpatialWeights(method)
        profiles = [optical_profile(args, sca, node * galsim.roman.n_pix, wavelength, wcs)
                    for node in interpolator.nodes]
    construction_seconds = time.perf_counter() - start
    start = time.perf_counter()
    if interpolator is not None:
        # Drawing each sample once includes pupil propagation and the cached PSF
        # Fourier transform in the fixed setup cost, rather than the first stars.
        for node, profile in zip(interpolator.nodes, profiles):
            local_wcs = wcs.local(image_pos=galsim.PositionD(*(node * galsim.roman.n_pix)))
            if args.diffusion:
                profile = galsim.Convolve(profile, diffusion)
            profile.drawImage(
                nx=args.stamp_size, ny=args.stamp_size, wcs=local_wcs, method='auto')
    reference_render_seconds = time.perf_counter() - start
    setup_seconds = construction_seconds + reference_render_seconds
    setup_rss_mib = process.memory_info().rss / 1024**2

    # Draw the profile at the star locations.
    def render_pass():
        images = []
        for position, image_pos in zip(positions, image_positions):
            if interpolator is None:
                profile = optical_profile(args, sca, position, wavelength, wcs)
            else:
                indices, weights = interpolator(position / galsim.roman.n_pix)
                profile = galsim.Add([profiles[i] * float(weight)
                                      for i, weight in zip(indices, weights)])
            if args.diffusion:
                profile = galsim.Convolve(profile, diffusion)
            image = profile.drawImage(nx=args.stamp_size, ny=args.stamp_size,
                                      wcs=wcs, center=image_pos, dtype=float, method='auto')
            images.append(image)
        return images

    print(f'{label}: rendering {args.nstars} stars', flush=True)
    start = time.perf_counter()
    images = render_pass()
    render_seconds = time.perf_counter() - start
    # macOS reports bytes; Linux reports KiB. Read before the repeat pass and diagnostics.
    maxrss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != 'darwin':
        maxrss_bytes *= 1024
    peak_rss_mib = maxrss_bytes / 1024**2

    # If requested do a second pass to see if anything changes when all caches are "warm".
    print(f'{label}: first pass {render_seconds:.2f} s', flush=True)
    repeat_seconds = 0
    if args.add_repeat_pass:
        start = time.perf_counter()
        repeat_images = render_pass()
        repeat_seconds = time.perf_counter() - start
        for repeat_image, image in zip(repeat_images, images):
            np.testing.assert_allclose(repeat_image.array, image.array, rtol=0, atol=1.e-14)

    # Finally, measure the moment diagnostics on all the images and write everything to disk.
    # This step happens after the timing and memory values are set.
    moments = []
    for image_pos, image in zip(image_positions, images):
        moments.append(measure_moments(image, image_pos, args.wmom_fwhm))
    np.savez_compressed(args.output / f'{method}.npz', positions=positions,
                        images=np.array([image.array for image in images]),
                        moments=np.asarray(moments),
                        nodes=np.empty((0, 2)) if interpolator is None else interpolator.nodes,
                        setup_seconds=setup_seconds, render_seconds=render_seconds,
                        sca=sca, filter=args.filter, seed=args.seed, nstars=args.nstars,
                        method=method, stamp_size=args.stamp_size, wmom_fwhm=args.wmom_fwhm,
                        pupil_bin=args.pupil_bin, diffusion=args.diffusion,
                        construction_seconds=construction_seconds,
                        reference_render_seconds=reference_render_seconds,
                        render_ms_per_star=1000 * render_seconds / args.nstars,
                        repeat_seconds=repeat_seconds,
                        baseline_rss_mib=baseline_rss_mib, setup_rss_mib=setup_rss_mib,
                        peak_rss_mib=peak_rss_mib,
                        reference_profiles=len(profiles), wavelength_nm=wavelength)
    print(f'{label}: setup {setup_seconds:.2f} s, '
          f'render {1000 * render_seconds / args.nstars:.2f} ms/star', flush=True)
    print(f'{label}: baseline RSS {baseline_rss_mib:.1f} MiB, '
          f'after setup {setup_rss_mib:.1f} MiB, peak {peak_rss_mib:.1f} MiB', flush=True)


def distribution(values):
    """Summarize a distribution of residuals, including the mean bias, rms, 95th percentile
    deviation, and the max deviation.
    """
    return dict(bias=float(np.mean(values)), rms=float(np.sqrt(np.mean(values**2))),
                p95_abs=float(np.percentile(np.abs(values), 95)),
                max_abs=float(np.max(np.abs(values))))


def combine_scas(args, sca_results):
    """Pool positions and residuals across SCAs, and average their timing and memory.
    """
    results = list(sca_results.values())
    residuals = {}
    combined = dict(positions=np.concatenate([result['positions'] for result in results]),
                    residuals=residuals, scas=sorted(sca_results))
    timing_keys = ('setup_seconds', 'render_seconds', 'render_ms_per_star',
                   'baseline_rss_mib', 'setup_rss_mib', 'peak_rss_mib')
    for method in ('direct', *args.methods):
        residuals[method], diagnostics = {}, {}
        for key in results[0]['residuals'][method]:
            values = np.concatenate([result['residuals'][method][key] for result in results])
            residuals[method][key] = values
            diagnostics[key] = distribution(values[np.isfinite(values)])
        timing = {key: float(np.mean([result[method]['data'][key]
                                      for result in results]))
                  for key in timing_keys}
        if args.add_repeat_pass:
            timing['repeat_seconds'] = float(np.mean([
                result[method]['data']['repeat_seconds'] for result in results]))
        else:
            timing['repeat_seconds'] = 0
        combined[method] = dict(
            timing=timing, diagnostics=diagnostics,
            nvalid=sum(result[method]['nvalid'] for result in results))
    return combined


def discover_saved_run(args):
    """Use saved worker outputs to select SCAs, methods, and rendering settings.
    """
    directories = sorted({path.parent for path in args.output.glob('sca*/*.npz')})
    reference_paths = [directory / 'direct.npz' for directory in directories]
    if not reference_paths:
        raise ValueError(f'No saved direct worker outputs found in {args.output}')
    for path in reference_paths:
        if not path.exists():
            raise ValueError(f'Missing direct reference output: {path}')
    with np.load(reference_paths[0]) as data:
        for key in ('filter', 'seed', 'nstars', 'stamp_size', 'wmom_fwhm',
                    'pupil_bin', 'diffusion'):
            setattr(args, key, data[key].item())
    args.scas = []
    methods_by_sca = {}
    repeats = []
    for path in reference_paths:
        with np.load(path) as data:
            sca = data['sca'].item()
            args.scas.append(sca)
        methods_by_sca[sca] = set()
        for method in METHODS:
            method_path = path.parent / f'{method}.npz'
            if method_path.exists():
                methods_by_sca[sca].add(method)
                with np.load(method_path) as data:
                    repeats.append(data['repeat_seconds'].item() != 0)
    saved_methods = methods_by_sca[args.scas[0]]
    for sca, methods in methods_by_sca.items():
        if methods != saved_methods:
            raise ValueError(f'SCA {sca} has saved methods {sorted(methods)}, '
                             f'but SCA {args.scas[0]} has {sorted(saved_methods)}')
    args.methods = [method for method in METHODS[1:] if method in saved_methods]
    if not args.methods:
        raise ValueError('No saved interpolation methods found; only direct outputs are present')
    args.add_repeat_pass = all(repeats)


def summarize(args):
    """Create summary diagnostics for all requested SCAs from completed worker runs.

    This function can be run without repeating the long timing run using --summarize-only
    on the command line, so edits to this function don't require a full rerun.
    """
    sca_results = {}
    for sca in args.scas:
        output = args.output / f'sca{sca:02d}'
        truth = np.load(output / 'direct.npz')
        positions, reference, ref_moments = truth['positions'], truth['images'], truth['moments']
        residuals = {}
        summary = dict(positions=positions, residuals=residuals)
        # Summarize each method individually.
        for method in ('direct', *args.methods):
            data = np.load(output / f'{method}.npz')
            # Check consistency of output files when reanalyzing a previous run.
            if args.summarize_only:
                assert data['sca'] == sca, (data['sca'], sca)
                for key in ('filter', 'seed', 'nstars', 'stamp_size', 'wmom_fwhm',
                            'pupil_bin', 'diffusion'):
                    assert data[key] == getattr(args, key), (key, data[key], getattr(args, key))
            np.testing.assert_array_equal(data['positions'], positions)
            images, moments = data['images'], data['moments']
            valid = (moments[:, 6] == 0) & (ref_moments[:, 6] == 0)
            errors = dict(
                image_l2 = np.sqrt(np.sum((images-reference)**2, axis=(1, 2))
                                   / np.sum(reference**2, axis=(1, 2))),
                du = moments[:, 1] - ref_moments[:, 1],
                dv = moments[:, 2] - ref_moments[:, 2],
                dTT = moments[:, 3] / ref_moments[:, 3] - 1,
                dg1 = moments[:, 4] - ref_moments[:, 4],
                dg2 = moments[:, 5] - ref_moments[:, 5])
            for name in errors:
                if name in ('dTT', 'dg1', 'dg2', 'du', 'dv'):
                    # Mark errors as NaN value, so later isfinite() excludes them.
                    errors[name][~valid] = np.nan
            summary[method] = dict(
                data = data,
                nvalid = int(valid.sum()),
                diagnostics = {name: distribution(value[np.isfinite(value)])
                               for name, value in errors.items()})
            residuals[method] = errors
        sca_results[sca] = summary
    return sca_results


def summarize_focal_plane(args, sca_results):
    """Summarize accuracy, timing and memory across the focal plane.

    It includes per-SCA timing and memory and converts positions to focal plane coords.
    """
    # Project SCA positions into tangent plane coordinates.
    # The u,v values are in arcminutes.
    boresight = galsim.CelestialCoord(90 * galsim.degrees, -30 * galsim.degrees)
    geometry = []
    for sca in sorted(sca_results):
        wcs = make_wcs(sca)
        corners = []
        for x, y in ((0, 0), (galsim.roman.n_pix, 0),
                     (galsim.roman.n_pix, galsim.roman.n_pix), (0, galsim.roman.n_pix)):
            u, v = boresight.project(wcs.toWorld(galsim.PositionD(x, y)))
            corners.append([u/galsim.arcmin, v/galsim.arcmin])
        points = []
        for position in sca_results[sca]['positions']:
            u, v = boresight.project(wcs.toWorld(galsim.PositionD(*position)))
            points.append([u/galsim.arcmin, v/galsim.arcmin])
        geometry.append(dict(sca=sca, corners_uv_arcmin=corners, positions_uv_arcmin=points))

    # Collect rms, bias, etc. for each SCA and calculate the overall ranges for the following
    # metrics across all the SCAs.
    metrics = ('setup_s', 'render_s', 'ms_per_star',
               'baseline_rss_mib', 'setup_rss_mib', 'peak_rss_mib',
               'image_rms', 'dTT_rms', 'dg_rms')
    methods = {}
    for method in ('direct', *args.methods):
        measurements = {}
        for sca in sorted(sca_results):
            result = sca_results[sca][method]
            data, diagnostics = result['data'], result['diagnostics']
            measurements[sca] = dict(
                setup_s=data['setup_seconds'].item(),
                render_s=data['render_seconds'].item(),
                ms_per_star=data['render_ms_per_star'].item(),
                baseline_rss_mib=data['baseline_rss_mib'].item(),
                setup_rss_mib=data['setup_rss_mib'].item(),
                peak_rss_mib=data['peak_rss_mib'].item(),
                image_rms=diagnostics['image_l2']['rms'],
                dTT_rms=diagnostics['dTT']['rms'],
                dg1_rms=diagnostics['dg1']['rms'],
                dg2_rms=diagnostics['dg2']['rms'],
                dg_rms=float(np.hypot(diagnostics['dg1']['rms'],
                                      diagnostics['dg2']['rms'])),
                dTT_bias=diagnostics['dTT']['bias'],
                g1_bias=diagnostics['dg1']['bias'],
                g2_bias=diagnostics['dg2']['bias'],
                image_p95=diagnostics['image_l2']['p95_abs'],
                image_max=diagnostics['image_l2']['max_abs'],
                nvalid=result['nvalid'])
        ranges = {}
        for metric in metrics:
            values = np.array([measurement[metric] for measurement in measurements.values()])
            ranges[metric] = dict(
                minimum=float(values.min()), median=float(np.median(values)),
                maximum=float(values.max()),
                sca_min=min(measurements, key=lambda sca: measurements[sca][metric]),
                sca_max=max(measurements, key=lambda sca: measurements[sca][metric]))
        methods[method] = dict(measurements=measurements, ranges=ranges)
    summary = dict(
        scas=sorted(sca_results),
        settings=dict(nstars_per_sca=args.nstars, filter=args.filter, seed=args.seed,
                      stamp_size=args.stamp_size, wmom_fwhm=args.wmom_fwhm,
                      pupil_bin=args.pupil_bin, diffusion=args.diffusion,
                      add_repeat_pass=args.add_repeat_pass),
        methods=methods, geometry=geometry)
    return summary


def plot_combined(args, combined):
    """Plot pooled residuals and mean timing and memory across SCAs.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    image_cmap = LinearSegmentedColormap.from_list(
        'neutral_red', plt.get_cmap('coolwarm')(np.linspace(0.5, 1, 256)))

    positions = combined['positions']
    methods = ('direct', *args.methods)
    scas = combined['scas']
    if len(scas) == 1:
        sca_label = f'SCA {scas[0]}'
    elif scas == list(range(1, 19)):
        sca_label = 'all SCAs'
    else:
        sca_label = 'SCAs ' + ', '.join(str(sca) for sca in scas)
    title = f'{args.filter}; {sca_label}; {args.nstars} stars/SCA'
    names = dict(dTT='size error dT/T', dg1='delta g1', dg2='delta g2',
                 image_l2='fractional image error (L2 norm)')

    # combined_<metric>.png
    # This plot shows the errors for each method separately vs SCA position.
    # Each figure shows one metric, with a panel per interpolation method.
    # Each point is a star at its detector position, colored by its residual relative
    # to direct rendering.
    residuals = combined['residuals']
    ncols = min(3, len(args.methods))
    nrows = (len(args.methods)+ncols-1)//ncols
    for name, label in names.items():
        fig, axes = plt.subplots(nrows, ncols, figsize=(5*ncols, 4.5*nrows),
                                 squeeze=False, constrained_layout=True)
        limit = max(np.nanmax(np.abs(residuals[m][name])) for m in args.methods)
        for ax, method in zip(axes.flat, args.methods):
            values = residuals[method][name]
            scatter = ax.scatter(positions[:, 0], positions[:, 1],
                                 c=values, s=3,
                                 # image_l2 is non-negative; use a light color at zero.
                                 # coolwarm is good for values with both +/- values.
                                 cmap=image_cmap if name == 'image_l2' else 'coolwarm',
                                 vmin=0 if name == 'image_l2' else -limit, vmax=limit)
            ax.set(xlim=(0, galsim.roman.n_pix), ylim=(0, galsim.roman.n_pix),
                   aspect='equal', title=method, xlabel='x (pixels)', ylabel='y (pixels)')
            stats = distribution(values[np.isfinite(values)])
            ax.text(0.98, 0.98, f'Max error: {stats["max_abs"]:.3g}\nRMS: {stats["rms"]:.3g}',
                    transform=ax.transAxes, ha='right', va='top', fontsize=9,
                    bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))
        for ax in list(axes.flat)[len(args.methods):]:
            ax.set_visible(False)
        fig.colorbar(scatter, ax=list(axes.flat)[:len(args.methods)], shrink=0.7, label=label)
        fig.suptitle(f'Spatial variation of {label} in detector coordinates\n{title}')
        fig.savefig(args.output / f'combined_{name}.png', dpi=150)
        plt.close(fig)

    # accuracy_timing.png
    # Top row: mean per-SCA setup/render time, rendering rate, and memory.
    # Bottom row: pooled size, shear-magnitude, and image-error distributions.
    fig, axes = plt.subplots(2, 3, figsize=(18, 11), constrained_layout=True)
    x = np.arange(len(methods))
    # Left panel: mean per-SCA setup and catalog-rendering times in seconds, as separate
    # bars. Optional dots show the mean repeat-pass time. No times are summed over SCAs.
    setup = [combined[m]['timing']['setup_seconds'] for m in methods]
    render = [combined[m]['timing']['render_seconds'] for m in methods]
    axes[0, 0].bar(x-0.2, setup, width=0.4, label='Setup time')
    axes[0, 0].bar(x+0.2, render, width=0.4, label=f'Time to render {args.nstars} stars')
    if args.add_repeat_pass:
        axes[0, 0].plot(x, [combined[m]['timing']['repeat_seconds'] for m in methods],
                     'ko', label='Time for second rendering pass')
    axes[0, 0].set(ylabel='Running time (seconds)', title='Total running time')
    axes[0, 0].legend()
    # Middle panel: rendering milliseconds per star, excluding setup. This is the rate
    # used to estimate rendering time for a different number of stars.
    axes[0, 1].bar(x, [combined[m]['timing']['render_ms_per_star'] for m in methods])
    axes[0, 1].set(ylabel='Render time per star (ms)', title='Rendering time per star')

    # The memory usage of each stage: the mean per-SCA baseline, post-setup, and peak RSS in MiB.
    # These are averages of independent worker measurements, not combined memory use.
    ax = axes[0, 2]
    for offset, key, label in ((-0.25, 'baseline_rss_mib', 'Baseline before PSF work'),
                                (0, 'setup_rss_mib', 'After setup reference profiles'),
                                (0.25, 'peak_rss_mib', 'Peak memory use')):
        ax.bar(x+offset, [combined[m]['timing'][key] for m in methods],
               width=0.25, label=label)
    ax.set(ylabel='RSS memory (MiB)', title='Memory use per-SCA')
    ax.legend(fontsize=8)

    # The mean is signed for dT/T. The 95th percentile and maximum use absolute
    # residuals. Shear errors are combined per star before computing any statistics.
    accuracy_x = np.arange(len(args.methods))
    for ax, metric, label in zip(axes[1], ('dTT', 'dg', 'image_l2'),
                                 ('Size error dT/T', 'Shear error |dg|',
                                  'Relative image error (L2 norm)')):
        statistics = []
        # Skip direct for the accuracy plots.
        for method in args.methods:
            values = (np.hypot(residuals[method]['dg1'], residuals[method]['dg2'])
                      if metric == 'dg' else residuals[method][metric])
            statistics.append(distribution(values[np.isfinite(values)]))
        for offset, key, statistic in ((-0.3, 'bias', 'Mean'), (-0.1, 'rms', 'RMS'),
                                       (0.1, 'p95_abs', '95% absolute'),
                                       (0.3, 'max_abs', 'Max absolute')):
            ax.bar(accuracy_x+offset, [stats[key] for stats in statistics], width=0.2,
                   label=statistic)
        ax.set(xticks=accuracy_x, xticklabels=args.methods, ylabel=label, title=label)
        ax.legend(fontsize=8)
    for ax in axes[0]:
        ax.set(xticks=x, xticklabels=methods)
    for ax in axes.flat:
        ax.tick_params(axis='x', rotation=65)
    for ax in axes[1]:
        ax.set_xlabel('Interpolation method')
    fig.suptitle(f'Accuracy, timing and memory trade-off\n{title}')
    fig.savefig(args.output / 'accuracy_timing.png', dpi=150)
    plt.close(fig)


def plot_focal_plane(args, sca_results, summary):
    """Plot each accuracy metric across the focal plane, with one panel per method.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import LinearSegmentedColormap

    image_cmap = LinearSegmentedColormap.from_list(
        'neutral_red', plt.get_cmap('coolwarm')(np.linspace(0.5, 1, 256)))

    scas = sorted(sca_results)

    polygons = {entry['sca']: np.array(entry['corners_uv_arcmin'])
                for entry in summary['geometry']}

    # Each figure shows one residual at individual stars' focal-plane positions.
    # Method panels share a color scale and report RMS and peak absolute error
    # over all stars and SCAs. Detector outlines show the focal-plane geometry.
    positions = np.concatenate([entry['positions_uv_arcmin'] for entry in summary['geometry']])
    names = dict(dTT='size error dT/T', dg1='delta g1', dg2='delta g2',
                 image_l2='fractional image error (L2 norm)')
    residuals = {}
    for method in args.methods:
        residuals[method] = {
            name: np.concatenate([sca_results[sca]['residuals'][method][name] for sca in scas])
            for name in names}
    ncols = min(3, len(args.methods))
    nrows = (len(args.methods)+ncols-1)//ncols
    for name, label in names.items():
        fig, axes = plt.subplots(nrows, ncols, figsize=(5*ncols, 4.5*nrows),
                                 squeeze=False, constrained_layout=True)
        limit = max(np.nanmax(np.abs(residuals[m][name])) for m in args.methods)
        for ax, method in zip(axes.flat, args.methods):
            values = residuals[method][name]
            scatter = ax.scatter(positions[:, 0], positions[:, 1],
                                 c=values, s=3,
                                 # image_l2 is non-negative; use a light color at zero.
                                 # coolwarm is good for values with both +/- values.
                                 cmap=image_cmap if name == 'image_l2' else 'coolwarm',
                                 vmin=0 if name == 'image_l2' else -limit, vmax=limit)
            ax.add_collection(PolyCollection(list(polygons.values()), facecolors='none',
                                             edgecolors='0.5', linewidths=0.4))
            ax.autoscale_view()
            ax.set(aspect='equal', xlabel='u (arcmin)', ylabel='v (arcmin)',
                   title=method)
            stats = distribution(values[np.isfinite(values)])
            ax.text(0.98, 0.98, f'Max error: {stats["max_abs"]:.3g}\nRMS: {stats["rms"]:.3g}',
                    transform=ax.transAxes, ha='right', va='top', fontsize=9,
                    bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))
        for ax in list(axes.flat)[len(args.methods):]:
            ax.set_visible(False)
        fig.colorbar(scatter, ax=list(axes.flat)[:len(args.methods)], shrink=0.7, label=label)
        fig.suptitle(f'Spatial variation of {label} across focal plane')
        fig.savefig(args.output / f'focal_plane_{name}.png', dpi=150)
        plt.close(fig)


def run_scas(args):
    """Run each SCA and method in its own single-threaded subprocess, sequentially.
    """
    for i, sca in enumerate(args.scas, start=1):
        # Write the output files for each sca in its own directory.
        output = args.output / f'sca{sca:02d}'
        output.mkdir(parents=True, exist_ok=True)

        environment = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                           MKL_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1',
                           NUMBA_NUM_THREADS='1')
        for method in ('direct', *args.methods):
            output_path = output / f'{method}.npz'
            # If we are resuming, check that the args are consistent with the previous run.
            if args.resume and output_path.exists():
                with np.load(output_path) as data:
                    np.testing.assert_array_equal(data['positions'],
                                                  make_positions(args.nstars, args.seed, sca))
                    assert data['sca'] == sca, (data['sca'], sca)
                    for key in ('filter', 'seed', 'nstars', 'diffusion', 'pupil_bin',
                                'stamp_size', 'wmom_fwhm'):
                        assert data[key] == getattr(args, key), (key, data[key], getattr(args, key))
                    assert data['method'] == method
                    if not args.add_repeat_pass or data['repeat_seconds'] != 0:
                        print(f'SCA {sca:02d} {method}: reusing completed measurement', flush=True)
                        continue
            # Run the worker process by recursing onto this executable with the special
            # --execute option to just run a single method.
            command = [sys.executable, str(Path(__file__).resolve()),
                       '--execute', method, '--nstars', str(args.nstars),
                       '--scas', str(sca), '--filter', args.filter,
                       '--seed', str(args.seed), '--output', str(output.resolve()),
                       '--stamp-size', str(args.stamp_size), '--wmom-fwhm', str(args.wmom_fwhm),
                       '--pupil-bin', str(args.pupil_bin)]
            if args.add_repeat_pass:
                command.append('--add-repeat-pass')
            if not args.diffusion:
                command.append('--no-diffusion')
            subprocess.run(command, check=True, env=environment)
        print(f'Completed {i}/{len(args.scas)} SCAs: {args.scas[:i]}', flush=True)


def test_combine_scas():
    """Check independent SCA sampling, pooled residuals, and mean per-SCA costs.
    """
    # Each SCA has reproducible positions distinct from the other SCA's positions.
    positions = {sca: make_positions(2, 12345, sca) for sca in (1, 2)}
    np.testing.assert_array_equal(positions[1], make_positions(2, 12345, 1))
    assert not np.array_equal(positions[1], positions[2])

    # Two SCAs have opposite residuals at independent positions and different costs.
    method = 'direct'
    results = {}
    for sca, values, cost in ((1, [1, -2], 2), (2, [-1, 2], 6)):
        timing = dict(
            setup_seconds=cost,
            render_seconds=cost,
            render_ms_per_star=cost,
            baseline_rss_mib=cost,
            setup_rss_mib=cost,
            peak_rss_mib=cost)
        results[sca] = dict(
            positions=positions[sca],
            residuals={method: {'dTT': np.array(values)}})
        results[sca][method] = dict(data=timing, nvalid=2)
    args = argparse.Namespace(methods=[], add_repeat_pass=False)
    combined = combine_scas(args, results)

    # Pooling retains every position and its associated residual in the same order.
    np.testing.assert_array_equal(combined['positions'],
                                  np.concatenate([positions[1], positions[2]]))
    np.testing.assert_array_equal(combined['residuals'][method]['dTT'], [1, -2, -1, 2])

    # Overall signed bias cancels, but mean square is (1 + 4 + 1 + 4)/4 = 2.5.
    assert combined[method]['diagnostics']['dTT']['bias'] == 0
    np.testing.assert_allclose(combined[method]['diagnostics']['dTT']['rms'],
                               np.sqrt(2.5))

    # Costs are averaged across SCAs, while valid measurement counts are pooled.
    assert combined[method]['timing']['setup_seconds'] == 4
    assert combined[method]['nvalid'] == 4


def test_spatial_weights(method):
    """Check sample reproduction, flux conservation, and linear spatial variation.
    """
    # Each method should reproduce the profiles on its own reference grid.
    interpolator = SpatialWeights(method)
    for i, node in enumerate(interpolator.nodes):
        indices, weights = interpolator(node)
        full_weights = np.zeros(len(interpolator.nodes))
        full_weights[indices] = weights
        expected = np.zeros(len(interpolator.nodes))
        expected[i] = 1
        np.testing.assert_allclose(full_weights, expected, rtol=0, atol=2.e-13)

    # Points in all four quadrants/triangles preserve flux and an affine field.
    sample_values = 1 + 2*interpolator.nodes[:, 0] - 3*interpolator.nodes[:, 1]
    for x, y in ((0.4, 0.1), (0.9, 0.4), (0.6, 0.9), (0.1, 0.6)):
        indices, weights = interpolator(np.array([x, y]))
        np.testing.assert_allclose(weights.sum(), 1, rtol=0, atol=2.e-13)
        np.testing.assert_allclose(weights @ sample_values[indices], 1 + 2*x - 3*y,
                                   rtol=0, atol=2.e-13)


def test_moments():
    """Check ngmix moments with a local WCS and fractional pixel center.
    """
    # Fixed bounds place the requested center at fractional pixel coordinates.
    image_pos = galsim.PositionD(123.2, 567.8)
    wcs = galsim.JacobianWCS(0.11, 0.02, -0.01, 0.09)
    image = galsim.Image(galsim.BoundsI(111, 135, 556, 580), wcs=wcs, dtype=float)

    # Sum Gaussian-weighted pixels directly to verify the centroid, T, and shear.
    # The non-diagonal Jacobian converts pixel offsets into u,v in arcsec.
    row, col = np.indices(image.array.shape)
    dx = col + image.xmin - image_pos.x
    dy = row + image.ymin - image_pos.y
    u = 0.11*dx + 0.02*dy
    v = -0.01*dx + 0.09*dy
    image.array[:] = np.exp(-0.5*((u-0.02)**2/0.13**2 + (v+0.01)**2/0.09**2))
    weight_fwhm = 0.4
    weight_sigma = weight_fwhm / (2*np.sqrt(2*np.log(2)))
    weighted = image.array * np.exp(-(u*u + v*v)/(2*weight_sigma**2))
    flux = weighted.sum()
    Iuu = (weighted*u*u).sum() / flux
    Ivv = (weighted*v*v).sum() / flux
    Iuv = (weighted*u*v).sum() / flux
    T = Iuu + Ivv
    shape = galsim.Shear(e1=(Iuu-Ivv)/T, e2=2*Iuv/T)
    expected = [(weighted*u).sum()/flux, (weighted*v).sum()/flux, T, shape.g1, shape.g2]
    measured = measure_moments(image, image_pos, weight_fwhm)
    assert measured[6] == 0
    # ngmix evaluates its Gaussian weight using an approximate exponential.
    np.testing.assert_allclose(measured[1:6], expected, rtol=1.e-4, atol=1.e-7)


def main():
    """Run the requested catalog through all methods and collect paired diagnostics.
    """
    descr = dedent("""
        Compare the speed-accuracy trade off from using a small number of samples of
        the Roman PSF and interpolating as a weighted sum to other locations.
        """)
    parser = argparse.ArgumentParser(description=descr)
    parser.add_argument('--test', action='store_true',
                        help='Run numerical unit tests and exit without rendering PSFs')
    parser.add_argument('--nstars', type=int, default=200)
    parser.add_argument('--scas', nargs='+', metavar='SCA', default=['all'],
                        choices=['all', *[str(sca) for sca in range(1, 19)]],
                        help='SCA numbers to run sequentially, or "all" for all 18 SCAs '
                             '(default: all)')
    parser.add_argument('--filter', default='H158')
    parser.add_argument('--seed', type=int, default=12345)
    parser.add_argument('--wmom-fwhm', type=float, default=0.4,
                        help='FWHM of the circular Gaussian moment weight in arcsec (default: 0.4)')
    parser.add_argument('--stamp-size', type=int, default=25,
                        help='Stamp width and height in pixels (default: 25)')
    parser.add_argument('--pupil-bin', type=int, default=4,
                        help='Pupil-plane binning factor (default: 4)')
    parser.add_argument('--no-diffusion', dest='diffusion', action='store_false',
                        help='Disable charge-diffusion convolution (enabled by default)')
    parser.add_argument('--methods', nargs='+', choices=METHODS[1:], default=METHODS[1:],
                        metavar='METHOD',
                        help='Interpolation methods to test (default: all). Choices: '
                             + ', '.join(METHODS[1:]))
    parser.add_argument('--output', type=Path,
                        default=Path(__file__).resolve().parent / 'psf_interpolation_output')
    parser.add_argument('--summarize-only', action='store_true',
                        help='Discover saved SCAs, methods and settings, and regenerate plots')
    parser.add_argument('--add-repeat-pass', action='store_true',
                        help='Add a second target rendering pass and report its time separately')
    parser.add_argument('--resume', action='store_true',
                        help='Reuse completed method outputs after validating their configuration')
    parser.add_argument('--execute', choices=METHODS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.scas == ['all']:
        args.scas = list(range(1, 19))
    else:
        args.scas = [int(sca) for sca in args.scas]
    args.output.mkdir(parents=True, exist_ok=True)

    # Unit tests for the non-trivial functions in this script.
    if args.test:
        for method in METHODS[1:]:
            test_spatial_weights(method)
        test_moments()
        test_combine_scas()
        print('All tests passed.')
        return

    # When doing a summarize-only run, automatically discover any non-default options from the
    # run that generated the data, rather than requiring the user to type them again.
    # (Most commonly, this would be to automatically figure out --scas=all.)
    if args.summarize_only:
        discover_saved_run(args)

    # Check the validity of the arguments.
    if args.nstars < 1:
        parser.error('--nstars must be positive')
    if args.stamp_size < 1:
        parser.error('--stamp-size must be positive')
    if args.pupil_bin < 1:
        parser.error('--pupil-bin must be positive')
    if not np.isfinite(args.wmom_fwhm) or args.wmom_fwhm <= 0:
        parser.error('--wmom-fwhm must be finite and positive')
    if len(set(args.methods)) != len(args.methods):
        parser.error('--methods must contain distinct methods')
    if (len(set(args.scas)) != len(args.scas)
            or any(sca < 1 or sca > 18 for sca in args.scas)):
        parser.error('--scas must contain distinct SCA numbers from 1 to 18')

    # This argument is used internally to run a single worker for one SCA and one method.
    if args.execute:
        with galsim.utilities.single_threaded():
            run_worker(args, args.execute)
        return

    print(f'Run parameters: filter={args.filter}, SCAs={args.scas}, '
          f'nstars={args.nstars} per SCA, pupil_bin={args.pupil_bin}', flush=True)
    print(f'Methods: {", ".join(("direct", *args.methods))}', flush=True)
    print(f'Output: {args.output}', flush=True)
    nondefaults = []
    for option in ('seed', 'wmom_fwhm', 'stamp_size'):
        if getattr(args, option) != parser.get_default(option):
            nondefaults.append(f'--{option.replace("_", "-")}={getattr(args, option)}')
    if not args.diffusion:
        nondefaults.append('--no-diffusion')
    for option in ('add_repeat_pass', 'resume', 'summarize_only'):
        if getattr(args, option):
            nondefaults.append(f'--{option.replace("_", "-")}')
    if nondefaults:
        print(f'Additional non-default options: {", ".join(nondefaults)}', flush=True)

    # The normal path is to loop over all the SCAs and methods and spawn a single worker
    # to execute the timing run one at a time.
    if not args.summarize_only:
        run_scas(args)

    # Now, we make all the summary statistics and diagnostic plots.
    sca_results = summarize(args)
    combined = combine_scas(args, sca_results)
    focal_plane = summarize_focal_plane(args, sca_results)
    plot_combined(args, combined)
    if len(sca_results) > 1:
        plot_focal_plane(args, sca_results, focal_plane)


if __name__ == '__main__':
    main()
