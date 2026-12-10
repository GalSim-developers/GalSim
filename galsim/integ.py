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

import re

import numpy as np

from . import _galsim
from .errors import GalSimError, GalSimIncompatibleValuesError, GalSimValueError, convert_cpp_errors
from ._utilities import LRU_Cache


def int1d(func, min, max, rel_err=1.e-6, abs_err=1.e-12):
    """Integrate a 1-dimensional function from min to max.

    Example usage::

        >>> def func(x): return x**2
        >>> galsim.integ.int1d(func, 0, 1)
        0.33333333333333337
        >>> galsim.integ.int1d(func, 0, 2)
        2.666666666666667
        >>> galsim.integ.int1d(func, -1, 1)
        0.66666666666666674

    .. note::

        This uses an adaptive Gauss-Kronrod-Patterson method for doing the integration.

        cf. https://www.jstor.org/stable/2004583

        If one or both endpoints are infinite, it will automatically use an appropriate
        transformation to turn it into a finite integral.

    Parameters:
        func:       The function to be integrated.  y = func(x) should be valid.
        min:        The lower end of the integration bounds (anything < -1.e10 is treated as
                    negative infinity).
        max:        The upper end of the integration bounds (anything > 1.e10 is treated as positive
                    infinity).
        rel_err:    The desired relative error [default: 1.e-6]
        abs_err:    The desired absolute error [default: 1.e-12]

    Returns:
        the value of the integral.
    """
    min = float(min)
    max = float(max)
    rel_err = float(rel_err)
    abs_err = float(abs_err)
    with convert_cpp_errors():
        success, result = _galsim.PyInt1d(func,min,max,rel_err,abs_err)
    if success:
        return result
    else:
        raise GalSimError(result)

def hankel(func, k, nu=0, rmax=None, rel_err=1.e-6, abs_err=1.e-12):
    r"""Perform an order nu Hankel transform of the given function f(r) at a specific k value.

    .. math::

        F(k) = \int_0^\infty f(r) J_\nu(k r) r dr

    .. note::

        For non-truncated Hankel integrals, this uses the method outlined in Ogata, 2005:
        http://www.kurims.kyoto-u.ac.jp/~prims/pdf/41-4/41-4-40.pdf

        For truncated integrals (and k=0), it uses the same adaptive Gauss-Kronrod-Patterson
        method used for `int1d`.

    Parameters:

        func:       The function f(r)
        k:          (float or numpy array) The value(s) of k for which to calculate F(k).
        nu:         The order of the Bessel function to use for the transform. [default: 0]
        rmax:       An optional truncation radius at which to have f(r) drop to 0. [default: None]
        rel_err:    The desired relative accuracy [default: 1.e-6]
        abs_err:    The desired absolute accuracy [default: 1.e-12]

    Returns:

        An estimate of F(k)
    """
    rel_err = float(rel_err)
    abs_err = float(abs_err)
    nu = float(nu)
    rmax = float(rmax) if rmax is not None else 0.

    k = np.ascontiguousarray(k, dtype=float)
    res = np.empty_like(k, dtype=float)
    N = 1 if k.shape == () else len(k)

    if np.any(k < 0):
        raise GalSimValueError("k must be >= 0",k)
    if nu < 0:
        raise GalSimValueError("nu must be >= 0",k)
    _k = k.__array_interface__['data'][0]
    _res = res.__array_interface__['data'][0]
    with convert_cpp_errors():
        _galsim.PyHankel(func, _k, _res, N, nu, rmax, rel_err, abs_err)
    return res

class IntegrationRule:
    """A class that can be used to integrate something more complicated than a normal
    scalar function.

    In GalSim, we use it to do the integration of chromatic images over a bandpass.
    Typically f is some kind of draw function, xs are the wavelengths, and w is the
    bandpass throughput.  But this class is abstracted away from all of that and can be used
    for anything where the function returns something complicated, but which can be added
    together to compute the quadrature.

    Specifically the return value from f must be closed under both addition and multiplication
    by a scalar (a float value).
    """
    def __init__(self):
        pass

    def __call__(self, f, xs, w=None):
        """Calculate the integral int(f(x) w(x) dx) using the appropriate Rule.

        Parameters:
            f:      Function to integrate.
            xs:     Locations at which to evaluate f.
            w:      Weight function if desired [default: None]

        Returns:
            The approximation to the integral.
        """
        gs = self.calculateWeights(xs, w)
        return sum(g * f(x) for g,x in zip(gs, xs))

class MidptRule(IntegrationRule):
    """Midpoint rule for integration.
    """
    def calculateWeights(self, xs, w):
        """Calculate the apporpriate weights for the midpoint rule integration

        Parameters:
            xs:     Locations at which to evaluate f.
            w:      Weight function if desired [default: None]

        Returns:
            The net weights to use at each location.
        """
        if len(xs) < 2:
            raise GalSimValueError("Not enough points for midptRule integration", xs)
        xs = np.asarray(xs)
        gs = np.empty_like(xs)
        gs[0] = (xs[1] - xs[0])
        gs[1:-1] = 0.5 * (xs[2:] - xs[:-2])
        gs[-1] = (xs[-1] - xs[-2])
        if w is not None:
            gs *= w(xs)
        return gs

class TrapzRule(IntegrationRule):
    """Trapezoidal rule for integration.
    """
    def calculateWeights(self, xs, w):
        """Calculate the apporpriate weights for the trapezoidal rule integration

        Parameters:
            xs:     Locations at which to evaluate f.
            w:      Weight function if desired [default: None]

        Returns:
            The net weights to use at each location.
        """
        if len(xs) < 2:
            raise GalSimValueError("Not enough points for trapzRule integration", xs)
        xs = np.asarray(xs)
        gs = np.empty_like(xs)
        gs[0] = 0.5 * (xs[1] - xs[0])
        gs[1:-1] = 0.5 * (xs[2:] - xs[:-2])
        gs[-1] = 0.5 * (xs[-1] - xs[-2])
        if w is not None:
            gs *= w(xs)
        return gs

class QuadRule(IntegrationRule):
    """Quadratic rule for integration

    This models both f and w as linear between the evaluation points, so the product is
    quadratic.
    """
    def calculateWeights(self, xs, w):
        """Calculate the apporpriate weights for the quadratic rule integration

        Parameters:
            xs:     Locations at which to evaluate f.
            w:      Weight function if desired [default: None]

        Returns:
            The net weights to use at each location.
        """
        if len(xs) < 2:
            raise GalSimValueError("Not enough points for quadRule integration", xs)
        if w is None:
            return TrapzRule().calculateWeights(xs,w)
        xs = np.asarray(xs)
        ws = w(xs)
        gs = np.empty_like(xs)
        gs[0] = (xs[1] - xs[0]) * (2*ws[0] + ws[1])
        gs[1:-1] = (xs[1:-1] - xs[:-2]) * (ws[:-2] + 2*ws[1:-1])
        gs[1:-1] += (xs[2:] - xs[1:-1]) * (2*ws[1:-1] + ws[2:])
        gs[-1] = (xs[-1] - xs[-2]) * (ws[-2] + 2*ws[-1])
        gs /= 6.
        return gs

# To ease backwards compatibility, these are an instantiated object of the above classes
midptRule = MidptRule()  #: For convenience, an instance of `MidptRule`
trapzRule = TrapzRule()  #: For convenience, an instance of `TrapzRule`
quadRule = QuadRule()    #: For convenience, an instance of `QuadRule`


class ChromaticIntegrator:
    """Provide a wavelength quadrature rule for chromatic drawing.

    Subclasses implement `getQuadrature` to specify wavelengths and weights.
    """
    def getQuadrature(self, obj, bandpass, *, sed=None):
        """Return quadrature wavelengths and weights for the monochromatic profiles.

        The weights include the bandpass throughput. The monochromatic profiles already include
        the object's spectrum.

        Parameters:
            obj:        The chromatic object to integrate.
            bandpass:   The `Bandpass` through which to integrate the object.
            sed:        An optional `SED`, which may be used for knot selection. [default: None]

        Returns:
            Two arrays giving the wavelengths in nanometers and their corresponding weights.
        """
        raise NotImplementedError("Subclass must implement getQuadrature")


class SampleIntegrator(ChromaticIntegrator):
    """Integrate using wavelength samples from the bandpass and sed as integration nodes.

    This rule can be selected in chromatic draw commands using e.g. ``integrator='midpoint'``
    if either the SED or bandpass is sampled at specific wavelengths.

    Parameters:
        rule:   Which integration rule to apply to the wavelength and monochromatic surface
                brightness samples.  Options include:

                - galsim.integ.midptRule: Use the midpoint integration rule
                - galsim.integ.trapzRule: Use the trapezoidal integration rule
                - galsim.integ.quadRule: Use the quadratic integration rule

    """
    def __init__(self, rule):
        self.rule = rule

    def getQuadrature(self, obj, bandpass, *, sed=None):
        """Return the combined wavelength grid and its integration weights.

        Parameters:
            obj:        The chromatic object supplying wavelength knots.
            bandpass:   The `Bandpass` supplying throughput, wavelength limits, and any knots.
            sed:        An optional `SED`, which may be used for knot selection. If it is an
                        `SED`, its wavelength knots and limits also contribute to the grid.
                        [default: None]
        """
        from .sed import SED
        from .utilities import combine_wave_list

        wave_objs = [obj, bandpass]
        if isinstance(sed, SED):
            wave_objs.append(sed)
        wave_list, _, _ = combine_wave_list(wave_objs)
        if len(wave_list) < 2:
            raise GalSimIncompatibleValuesError(
                "Cannot use SampleIntegrator when Bandpass and SED are both analytic.",
                integrator=self, bandpass=bandpass, sed=obj.sed)
        return wave_list, self.rule.calculateWeights(wave_list, bandpass)


class UniformIntegrator(ChromaticIntegrator):
    """Integrate using wavelength samples divided uniformly across the bandpass.

    This rule can be selected in chromatic draw commands using e.g. ``integrator='midpoint'``
    if the SED and bandpass are continuous functions, rather than sampled at specific
    wavelengths.

    Parameters:
        rule:           Which integration rule to apply to the wavelength and monochromatic
                        surface brightness samples.  Options include:

                        - galsim.integ.midptRule: Use the midpoint integration rule
                        - galsim.integ.trapzRule: Use the trapezoidal integration rule
                        - galsim.integ.quadRule: Use the quadratic integration rule

        N:              Number of equal wavelength intervals. [default: 250]
        use_endpoints:  Whether to sample the endpoints ``bandpass.blue_limit`` and
                        ``bandpass.red_limit``.  This should probably be True for a rule like
                        numpy.trapz, which explicitly samples the integration limits.  For a
                        rule like the midpoint rule, however, the integration limits are not
                        generally sampled, (only the midpoint between each integration limit and
                        its nearest interior point is sampled), thus ``use_endpoints`` should be
                        set to False in this case.  [default: True]
    """
    def __init__(self, rule, N=250, use_endpoints=True):
        self.rule = rule
        self.N = int(N)
        self.use_endpoints = use_endpoints

    def getQuadrature(self, obj, bandpass, *, sed=None):
        """Return equally spaced wavelengths and their integration weights.

        Parameters:
            obj:        The chromatic object to integrate. Unused by this rule.
            bandpass:   The `Bandpass` supplying the wavelength limits and throughput.
            sed:        An optional `SED`. Unused by this integrator. [default: None]
        """
        h = (bandpass.red_limit*1.0 - bandpass.blue_limit)/self.N
        if self.use_endpoints:
            waves = bandpass.blue_limit + h * np.arange(self.N + 1)
        else:
            waves = bandpass.blue_limit + h * (np.arange(self.N) + 0.5)
        return waves, self.rule.calculateWeights(waves, bandpass)


class ContinuousIntegrator(UniformIntegrator):
    """The former name for `UniformIntegrator`.

    .. deprecated:: 2.9
        Use `UniformIntegrator`.
    """
    def __init__(self, rule, N=250, use_endpoints=True):
        from .deprecated import depr

        depr('galsim.integ.ContinuousIntegrator', 2.9, 'galsim.integ.UniformIntegrator')
        super().__init__(rule, N=N, use_endpoints=use_endpoints)


class GaussLegendreIntegrator(ChromaticIntegrator):
    """Integrate using Gauss–Legendre integration using a specified number of nodes.

    This rule can be selected in chromatic draw commands using e.g.
    ``integrator='gausslegendre8'``, which uses this with N=8.

    Parameters:
        N: Number of wavelength nodes to use when evaluating the integral.
    """
    def __init__(self, N):
        self.N = int(N)
        if self.N < 1:
            raise GalSimValueError("N must be positive", N)

    def getQuadrature(self, obj, bandpass, *, sed=None):
        """Return N Gauss–Legendre nodes and weights.

        Parameters:
            obj:        The chromatic object to integrate. Unused by this rule.
            bandpass:   The `Bandpass` supplying the wavelength limits and throughput.
            sed:        An optional `SED`. Unused by this integrator. [default: None]
        """
        nodes, weights = _leggauss(self.N)
        half_width = 0.5 * (bandpass.red_limit - bandpass.blue_limit)
        waves = bandpass.blue_limit + half_width * (1 + nodes)
        return waves, half_width * weights * bandpass(waves)


_INTEGRATION_RULES = {
    'trapezoidal': trapzRule,
    'midpoint': midptRule,
    'quadratic': quadRule,
}

def resolve_integrator(integrator, obj, bandpass):
    """Resolve a chromatic integrator or a named integration rule to a concrete integrator.

    The rule names ``'quadratic'``, ``'trapezoidal'``, and ``'midpoint'`` select a
    `SampleIntegrator` when either the object or bandpass supplies wavelength samples within
    the band, or a `UniformIntegrator` otherwise.

    A name such as ``'gausslegendre8'`` selects a `GaussLegendreIntegrator` with N specified
    by the suffix.

    Parameters:
        integrator:     An existing `ChromaticIntegrator` or one of the rule names above.
        obj:            The chromatic object whose wavelengths are to be integrated.
        bandpass:       The bandpass through which to integrate the object.

    Returns:
        A `ChromaticIntegrator`. An integrator supplied directly is returned as given.
    """
    from .utilities import combine_wave_list

    if isinstance(integrator, str):
        # Sample or Uniform:
        if integrator in _INTEGRATION_RULES:
            rule = _INTEGRATION_RULES[integrator]
            wave_list, _, _ = combine_wave_list(obj, bandpass)
            if len(wave_list) > 0:
                return SampleIntegrator(rule)
            else:
                return UniformIntegrator(rule)

        # GaussLegendre:
        match = re.fullmatch(r'gausslegendre([0-9]+)', integrator)
        if match:
            return GaussLegendreIntegrator(int(match.group(1)))

        # Other strings are invalid.
        raise GalSimValueError("Unrecognized integration rule", integrator,
                               (*_INTEGRATION_RULES, 'gausslegendre<N>'))
    if not isinstance(integrator, ChromaticIntegrator):
        raise TypeError("Invalid type passed in for integrator!")
    return integrator


_leggauss = LRU_Cache(np.polynomial.legendre.leggauss)


def gq_annulus_points(r_outer, r_inner, n_rings, n_spokes):
    r""" Generate points and weights for Gaussian quadrature over an annulus.

    Sample points are generated on a grid of rings (constant radius) and spokes
    (constant azimuth).  The sample points with the weights can be used to
    approximate an integral over an annulus as

    .. math::
        \Int_annulus f(x, y) dx dy = \Sum_{x, y, w} f(x, y) * w

    To integrate a nth order 2d polynomial over an annulus exactly requires
        n_rings = n//2+1
        n_spokes = n+1

    References:
      - G. W. Forbes,
        "Optical system assessment for design: numerical ray tracing in the Gaussian pupil,"
        J. Opt. Soc. Am. A 5, 1943-1956 (1988)

      - Brian J. Bauman, Hong Xiao,
        "Gaussian quadrature for optical design with noncircular pupils and fields, and broad wavelength range,"
        Proc. SPIE 7652, International Optical Design Conference 2010, 76522S (9 September 2010); https://doi.org/10.1117/12.872773

    Parameters:
        r_outer: Outer radius of annulus
        r_inner: Inner radius of annulus
        n_rings: Number of sample rings to use in the Gaussian quadrature
        n_spokes: Number of sample spokes to use in the Gaussian quadrature

    Returns:
        x, y: Cartesian coordinates of the sample points
        weights: Weights to use for the Gaussian quadrature

    """
    Li, w = _leggauss(n_rings)
    eps = r_inner/r_outer
    area = np.pi*(r_outer**2 - r_inner**2)
    rings = np.sqrt(eps**2 + (1+Li)*(1-eps**2)/2)*r_outer
    spokes = np.linspace(0, 2*np.pi, n_spokes, endpoint=False)
    weights = w*area/(2*n_spokes)
    rings, spokes = np.meshgrid(rings, spokes)
    weights = np.broadcast_to(weights, rings.shape)
    rings = rings.ravel()
    spokes = spokes.ravel()
    weights = weights.ravel()
    x = rings*np.cos(spokes)
    y = rings*np.sin(spokes)
    return x, y, weights


def gq_annulus(f, r_outer, r_inner, n_rings, n_spokes):
    """ Integrate a function over an annular region, using Gaussian quadrature
    over an annulus.

    References:
      - G. W. Forbes,
        "Optical system assessment for design: numerical ray tracing in the Gaussian pupil,"
        J. Opt. Soc. Am. A 5, 1943-1956 (1988)

      - Brian J. Bauman, Hong Xiao,
        "Gaussian quadrature for optical design with noncircular pupils and fields, and broad wavelength range,"
        Proc. SPIE 7652, International Optical Design Conference 2010, 76522S (9 September 2010); https://doi.org/10.1117/12.872773

    The annulus is sampled on a grid of rings and spokes.
    To integrate a nth order 2d polynomial exactly, this technique requires
        n_rings = n//2+1
        n_spokes = n+1

    Parameters:
        f: Function to integrate
        r_inner: Inner radius of annulus
        r_outer: Outer radius of annulus
        n_rings: Number of sample rings to use in the Gaussian quadrature
        n_spokes: Number of sample spokes to use in the Gaussian quadrature

    Returns:
        The integral of f over the annulus
    """
    x, y, weights = gq_annulus_points(r_outer, r_inner, n_rings, n_spokes)
    val = np.array([f(x_, y_) for x_, y_ in zip(x, y)])
    return np.sum(val*weights)


def __getattr__(name):
    if name == 'ImageIntegrator':
        from .deprecated import depr

        depr('galsim.integ.ImageIntegrator', 2.9, 'galsim.integ.ChromaticIntegrator')
        return ChromaticIntegrator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
