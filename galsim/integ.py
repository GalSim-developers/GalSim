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
from .errors import galsim_warn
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
    def getQuadrature(self, obj, bandpass, *, flux_factor=None):
        """Return quadrature wavelengths and weights for the monochromatic profiles.

        The weights include the bandpass throughput. The monochromatic profiles already include
        the object's spectrum.

        Parameters:
            obj:         The chromatic object to integrate.
            bandpass:    The `Bandpass` through which to integrate the object.
            flux_factor: Additional flux factor for normalization and, for rules that use it,
                         knot selection. [default: None]

        Returns:
            Two arrays giving the wavelengths in nanometers and their corresponding weights.
        """
        raise NotImplementedError("Subclass must implement getQuadrature")

    @staticmethod
    def _normalize(waves, weights, sed, bandpass, flux_factor):
        # Make sure the integral defined by waves, weights gets the integrated flux correct.
        # This can be done using the full integration of the sed*bandpass, which can correct
        # normalization errors from the quadrature rule used for the profile integration.
        # It scales the weights by a constant normalization factor that gets the flux right.
        if flux_factor is not None:
            sed = sed * flux_factor
        sampled_flux = np.sum(weights * sed(waves))
        flux = sed.integrate(bandpass)
        if flux != 0:
            if sampled_flux != 0:
                weights *= flux / sampled_flux
            else:
                galsim_warn("The wavelength quadrature gives zero flux even though the SED "
                            "has nonzero flux through the bandpass. Try more wavelength nodes "
                            "or a different integrator.")
        return waves, weights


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

    def getQuadrature(self, obj, bandpass, *, flux_factor=None):
        """Return quadrature wavelengths and weights for the monochromatic profiles.

        The wavelenths here are the combined wave list from the SED and bandpass.

        Parameters:
            obj:         The chromatic object supplying wavelength knots and the reference SED.
            bandpass:    The `Bandpass` supplying throughput, wavelength limits, and any knots.
            flux_factor: Additional flux factor for normalization. If it is an
                         `SED`, its wavelength knots and limits also contribute to the grid.
                         [default: None]
        """
        from .sed import SED
        from .utilities import combine_wave_list

        wave_objs = [obj, bandpass]
        if isinstance(flux_factor, SED):
            wave_objs.append(flux_factor)
        waves, _, _ = combine_wave_list(wave_objs)
        if len(waves) < 2:
            raise GalSimIncompatibleValuesError(
                "Cannot use SampleIntegrator when Bandpass and SED are both analytic.",
                integrator=self, bandpass=bandpass, sed=obj.sed)
        weights = self.rule.calculateWeights(waves, bandpass)
        return self._normalize(waves, weights, obj.ref_sed, bandpass, flux_factor)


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

    def getQuadrature(self, obj, bandpass, *, flux_factor=None):
        """Return quadrature wavelengths and weights for the monochromatic profiles.

        The wavelenths here are equally spaced within the bandpass.

        Parameters:
            obj:         The chromatic object supplying the reference SED.
            bandpass:    The `Bandpass` supplying the wavelength limits and throughput.
            flux_factor: Additional flux factor for normalization. [default: None]
        """
        h = (bandpass.red_limit*1.0 - bandpass.blue_limit)/self.N
        if self.use_endpoints:
            waves = bandpass.blue_limit + h * np.arange(self.N + 1)
        else:
            waves = bandpass.blue_limit + h * (np.arange(self.N) + 0.5)
        weights = self.rule.calculateWeights(waves, bandpass)
        return self._normalize(waves, weights, obj.ref_sed, bandpass, flux_factor)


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

    def getQuadrature(self, obj, bandpass, *, flux_factor=None):
        """Return quadrature wavelengths and weights for the monochromatic profiles.

        The wavelengths and weight use standard N-point Gauss-Legendre quadrature.

        Parameters:
            obj:         The chromatic object supplying the reference SED.
            bandpass:    The `Bandpass` supplying the wavelength limits and throughput.
            flux_factor: Additional flux factor for normalization. [default: None]
        """
        nodes, weights = _leggauss(self.N)
        half_width = 0.5 * (bandpass.red_limit - bandpass.blue_limit)
        waves = bandpass.blue_limit + half_width * (1 + nodes)
        weights = half_width * weights * bandpass(waves)
        return self._normalize(waves, weights, obj.ref_sed, bandpass, flux_factor)


class SEDWeightedIntegrator(ChromaticIntegrator):
    """Integrate a chromatic profile using Gaussian quadrature weighted by its SED.

    This is a variant on the Gauss-Legendre integration for cases where the PSF wavelength
    variation is smooth, but there may be sharp features in the bandpass and/or SED.

    Normal G-L integration with N nodes can exactly integrate polynomials up to 2N-1 order.
    This integrator tries to find a set of nodes that exactly integrate the product of
    PSF(x,y,lambda) * S(lambda) * T(lambda), where S is the SED and T is the throughput,
    for polynomial PSFs up to 2N-1 order.

    The S and T functions are ideally sampled well enough to include any sharp features in
    their lookup tables, in which case the order 2N-1 goal should be achieved to numerical
    precision, assuming S and T are uniformly positive. Zeroes or negative values in either
    are allowed, but they may reduce the accuracy of the integral. If S and T are continuous
    functions, then that goal is achieved if they are each describable by a 3rd order
    polynomial, but may not be for more complicated functions.

    This rule can be selected in chromatic draw commands using e.g.
    ``integrator='sedweighted8'``, which uses this with N=8.

    Parameters:
        N:      Total number of monochromatic profiles to evaluate per integral.
    """
    def __init__(self, N):
        self._N = N
        if self._N < 1:
            raise GalSimValueError("N must be positive", N)

    def getQuadrature(self, obj, bandpass, *, flux_factor=None):
        """Return quadrature wavelengths and weights for the monochromatic profiles.

        The weighting uses the absolute value of the product of the object's reference SED,
        the bandpass and (if given) flux factor to find optimal node locations for the
        given observation.

        Parameters:
            obj:         The chromatic object supplying the reference `SED`.
            bandpass:    The `Bandpass` supplying the wavelength limits and throughput.
            flux_factor: Additional scalar or wavelength-dependent flux factor. [default: None]
        """
        return self._quadrature(self._N, obj.ref_sed, bandpass, flux_factor)

    @staticmethod
    @LRU_Cache(maxsize=32)
    def _quadrature(N, ref_sed, bandpass, flux_factor):
        # Do this in a cached staticmethod, since this integration object may be used for
        # multiple objects with different bandpasses, etc. So this LRU cache supplies the
        # caching of the result that we would normally do with a lazy_property or similar.

        # An interpolated chromatic object sends the real SED as a parameter. So the product
        # the SED we want for this.
        if flux_factor is not None:
            ref_sed = ref_sed * flux_factor

        # Sample the SED and throughput to approximate S*T dlambda.
        raw_waves, raw_weights = SEDWeightedIntegrator._spectral_samples(N, ref_sed, bandpass)

        # Find at most N nodes that correctly integrate P |S| |T| for polynomial P through
        # degree 2*N-1. These will be the nodes where P gets evaluated for the integral.
        # We take the absolute value here, since our algorithm requires non-negative weights.
        # We'll account for any negative S or T values next.
        waves, weights = SEDWeightedIntegrator._gaussian_rule(N, raw_waves, np.abs(raw_weights))

        # When integrating, the profile will include the flux density of the SED, so the
        # integrand will be essentially P' = P*S, not just P in the sense we've been using it.
        # We therefore need to divide the weights by S.
        # There is an additional nuance if either S or T have negative values anywhere.
        # This is unusual, but might happen for noisy SEDs in particular.
        # Our weights currently integrate P |S| |T| dlambda.
        # We want weights that correctly integrate P' T dlambda.
        # So we need to multiply the weights by T / (|S| |T|) = sign(T) / |S|.
        # If S vanishes anywhere, the weight is set to zero.
        norms = np.abs(ref_sed(waves))
        weights *= np.sign(bandpass(waves))
        weights = np.divide(weights, norms, out=np.zeros_like(weights), where=norms != 0)

        return ChromaticIntegrator._normalize(waves, weights, ref_sed, bandpass, flux_factor=None)

    @staticmethod
    def _spectral_samples(N, ref_sed, bandpass):
        from .utilities import combine_wave_list

        # Find the wavelengths where the sed and/or bandpass have potentially discontinuous
        # derivatives. If either one has no wave_list, then we assume it is relatively smooth.
        # We technically don't know, since you could define an analytic SED or Bandpass with
        # discontinuities, but normally anything like that will use a tabulated function rather
        # than an analytic one, so it's a reasonable assumption here.
        edges, blue, red = combine_wave_list(ref_sed, bandpass)
        if len(edges) == 0:
            edges = np.array([blue, red])

        # The goal here is to find wavelengths and weights that exactly integrate P S T dlambda
        # when P is any polynomial of order 2N-1.
        # When S or T is tabulated, they could have either linear or spline variation between
        # the nodes. If both are spline, the product could be up to order 6 between the nodes.
        # The product with a 2N-1 polynomial can thus be up to order 2N+5.
        # Normal Gauss-Legendre integration needs N+3 samples in this interval to exactly
        # integrate it, so we generate N+3 Gauss-Legendre nodes and weights in each interval.
        # The final waves array will have (len(edges)-1) * (N+3) values.
        waves, weights = gauss_legendre_quadrature(edges, N+3)

        # Multiply by S(lambda) * T(lambda) so the weights integrate S*T dlambda.
        return waves, weights * ref_sed(waves) * bandpass(waves)

    @staticmethod
    def _gaussian_rule(N, waves, weights):
        # First handle two trivial cases:

        # If there are no non-zero weights, then the whole integral is zero.
        # We can just return a single wavelength and weight to do the integral.
        nonzero = weights != 0
        if not np.any(nonzero):
            return waves[:1], weights[:1]

        # If there are fewer non-zero weights than the requested number of nodes,
        # then we can just use all of them.
        waves, weights = waves[nonzero], weights[nonzero]
        if len(waves) <= N:
            return waves, weights

        # Now the more typical case.
        # We currently have more samples than we want (often a lot more), which we will
        # refer to as the "old rule".
        #
        # We want to find N new nodes and weights that match the old rule for any polynomial
        # up to order 2N-1.
        # I.e. we want to find N pairs u_i, W_i such that
        #
        #     Sum_i W_i (u_i)^k = Sum_j w_j v_j^k   for all 0 <= k <= 2N-1
        #
        # where w_j, v_j are the current weights and locations (waves).
        #
        # This amounts to 2N equations for 2N unknowns. However, the equations are non-linear,
        # so solving for (u_i, W_i) is not a simple matrix inversion.
        #
        # Fortunately, there are standard methods to solve this using a property of Gaussian
        # quadrature that makes this tractable.
        #
        # Namely, the N nodes {u_i} are the N roots of the degree N polynomial orthogonal
        # to all lower-degree polynomials with respect to the sample weights.
        #
        # cf. https://dlmf.nist.gov/3.5.v for some discussion of the math behind this.
        # And then a little lower on the same page, there is discussion of the
        # linear algebra steps that we'll use below to solve it: https://dlmf.nist.gov/3.5.vi
        #
        # To make this concrete, take N=8. Then the node locations u_i can define an 8th
        # order polynomial:
        #
        #     p(t) = Prod_i (t - u_i)
        #
        # No matter what weights we choose at these nodes, this polynomial will integrate to
        # 0 using the new integration rule.
        #
        # For any polynomial q(t) with order < 8, the product pq will have order <= 15, so
        # it should also integrate exactly with the new rule, and by construction, it will
        # also give 0 with the new rule.
        #
        # This must also be true for the old rule. I.e.
        #
        #     Sum_j w_j p(v_j) q(v_j) = 0
        #
        # This is what we mean by orthogonal with respect to the sample weights.

        # Our first step in solving this is to convert the wavelengths to a [-1,1] range,
        # since that is the natural range for the Legendre polynomials we'll be using.
        # This keeps high powers of wavelength from blowing up and losing precision.
        blue, red = waves[0], waves[-1]
        t = 2 * (waves - blue) / (red - blue) - 1

        # Construct a matrix L with the first N Legendre polynomials (i.e. from 0 to N-1)
        # at each of our renormalized sample locations, t.
        # Column k holds the degree-k Legendre polynomial evaluated at every sample t_j.
        L = np.polynomial.legendre.legvander(t, N - 1)

        # Now make the orthonormal version of L with respect to our integration weights.
        # I.e. the inner product <p,q> is sum_i w_i p_i q_i / sum_i w_i.
        # So multiply each row of L by a_j = sqrt(w_j / sum_j w_j)
        # Then do a QR decomposition to get Q, the orthonormal component.
        # The columns of Q are a_j q_k(t_j) where q_k are the orthonormal polynomials:
        # <q_k q_l> = delta(k,l)
        sumw = np.sum(weights)
        Q, _ = np.linalg.qr(np.sqrt(weights / sumw)[:, None] * L)

        # As described in the NIST page, the zeros of p are the eigenvalues of the NxN
        # symmetric tridiagonal Jacobi matrix given in their equation 3.5.31.
        # J(i, k) is the weighted inner product <q_i, t*q_k>.
        J = Q.T @ (t[:, None] * Q)

        # Its eigenvalues are the Gaussian nodes, u_i.
        u, vectors = np.linalg.eigh(J)

        # The first Legendre polynomial is just 1, so the first row of vectors
        # gives the component of each eigenvector along the constant basis polynomial.
        # Squaring these components gives the relative weight for each node.
        # Multiply by sumw to get the full integration weight we want.
        weights = sumw * vectors[0]**2

        # Restore the normalized u values back to wavelengths in nm.
        waves = blue + 0.5 * (red - blue) * (1 + u)

        return waves, weights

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
    by the suffix. Similarly, ``'sedweighted8'`` selects an `SEDWeightedIntegrator` with N=8.
    Without a suffix, the node budget is 12 for ``'gausslegendre'`` or 8 for ``'sedweighted'``
    at the default ``integration_relerr``. Each decade tighter adds two nodes and each decade
    looser removes two, rounding up to a whole node with a minimum budget of 4.

    Parameters:
        integrator:     An existing `ChromaticIntegrator` or one of the rule names above.
        obj:            The chromatic object whose wavelengths are to be integrated.
        bandpass:       The bandpass through which to integrate the object.

    Returns:
        A `ChromaticIntegrator`. An integrator supplied directly is returned as given.
    """
    from .gsparams import GSParams
    from .utilities import combine_wave_list

    if isinstance(integrator, str):
        # GaussLegendre or SEDWeighted
        match = re.fullmatch(r'(gausslegendre|sedweighted)([0-9]*)', integrator)
        if match:
            name, suffix = match.groups()
            if name == 'sedweighted':
                rule, default_n = SEDWeightedIntegrator, 8
            else:
                rule, default_n = GaussLegendreIntegrator, 12
            if suffix:
                return rule(N=int(suffix))
            decades = (np.log10(GSParams.default.integration_relerr) -
                       np.log10(obj.gsparams.integration_relerr))
            return rule(max(4, default_n + int(np.ceil(2 * decades))))

        # Sample or Uniform:
        if integrator in _INTEGRATION_RULES:
            rule = _INTEGRATION_RULES[integrator]
            waves, _, _ = combine_wave_list(obj, bandpass)
            if len(waves) > 0:
                return SampleIntegrator(rule)
            else:
                return UniformIntegrator(rule)

        # Other strings are invalid.
        raise GalSimValueError("Unrecognized integration rule", integrator,
                               (*_INTEGRATION_RULES, 'gausslegendre<N>', 'sedweighted<N>'))
    if not isinstance(integrator, ChromaticIntegrator):
        raise TypeError("Invalid type passed in for integrator!")
    return integrator


_leggauss = LRU_Cache(np.polynomial.legendre.leggauss)


def gauss_legendre_quadrature(edges, n=8):
    """Return Gauss-Legendre nodes and weights for each interval between successive edges.

    Parameters:
        edges:  An increasing array of interval boundaries.
        n:      Number of nodes per interval. [default: 8]

    Returns:
        Two one-dimensional arrays of nodes and weights in interval order.
    """
    # The gl_nodes are normalized for the range [-1,1]. Apply them to each interval.
    gl_nodes, gl_weights = _leggauss(n)
    half_width = 0.5 * np.diff(edges)[:, None]
    waves = edges[:-1, None] + half_width * (1 + gl_nodes)

    # Again, gl_weights are for an integral from -1..1.  We need to multiply them by
    # half_width to get the right dlambda for the interval.
    return waves.ravel(), (half_width * gl_weights).ravel()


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
