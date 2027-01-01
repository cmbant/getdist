import logging
import warnings
from functools import lru_cache
from itertools import pairwise
from math import comb

import numpy as np
from scipy import fftpack
from scipy.optimize import brentq, fsolve, minimize

from getdist.types import GetDistError


class KDEError(GetDistError):
    """Error while estimating a KDE bandwidth."""


from getdist.convolve import dct2d

"""
Code to find optimal bandwidths for basic kernel density estimators in 1 and 2D
Adapted from Matlab code by Zdravko Botev
Extended to include correlation estimation and numerical AMISE minimization in 2D case
Antony Lewis, 2015-03

Original code notice:

Copyright (c) 2007, Zdravko Botev
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

    * Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.
    * Redistributions in binary form must reproduce the above copyright
      notice, this list of conditions and the following disclaimer in
      the documentation and/or other materials provided with the distribution
    * Neither the name of The University of Queensland nor the names
      of its contributors may be used to endorse or promote products derived
      from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
"""

rootpi = np.sqrt(np.pi)
pisquared = np.pi**2

_kde_lmax_bandwidth = 7
_kde_consts_1d = np.array(
    [
        (1 + 0.5 ** (j + 0.5)) / 3 * np.prod(np.arange(1, 2 * j, 2)) / (rootpi / np.sqrt(2.0))
        for j in range(_kde_lmax_bandwidth - 1, 1, -1)
    ]
)


def _bandwidth_fixed_point(h, N, I, logI, a2):
    if h <= 0:
        return h - 1

    f = 2 * np.pi ** (2 * _kde_lmax_bandwidth) * np.dot(a2, np.exp(_kde_lmax_bandwidth * logI - I * (pisquared * h**2)))
    for j, const in zip(range(_kde_lmax_bandwidth - 1, 1, -1), _kde_consts_1d):
        try:
            t_j = (const / N / f) ** (2 / (3.0 + 2 * j))
        except:
            print(f, h, N, j)
            raise
        f = 2 * np.pi ** (2 * j) * np.dot(a2, np.exp(j * logI - I * (pisquared * t_j)))
        if not f:
            raise KDEError("zero f in _bandwidth_fixed_point (non-convergence)")
    return h - (2 * N * rootpi * f) ** (-1.0 / 5)


def multiplicative_bias_variance_factor(order, dim=1):
    """
    Integral of the square of the effective (Gaussian) kernel for an estimator with multiplicative bias correction,
    for unit kernel covariance. The variance of the density estimate integrates to this/(N_eff det(kernel cov)^{1/2}).
    For small fluctuations the effective kernel is 1-(1-K)^{order+1} in harmonic space (2K - K^2 for order=1).

    :param order: multiplicative bias correction order (0 is basic Parzen kernel)
    :param dim: number of dimensions
    """
    coeffs = [(-1) ** (i + 1) * comb(order + 1, i) for i in range(1, order + 2)]
    return sum(
        c1 * c2 * (2 * np.pi * (i + j)) ** (-dim / 2)
        for i, c1 in enumerate(coeffs, 1)
        for j, c2 in enumerate(coeffs, 1)
    )


def _normalized(density):
    density = np.maximum(density, 0)
    return density / np.sum(density)


def optimize_bandwidth_scale(bins, smooth, variance, dim=1, max_scale=None, iterations=1):
    """
    Get scaling of an approximate bandwidth to minimize the estimated mean integrated squared error (MISE) for any
    density estimator, given how it acts on binned samples. The bias is estimated from the change when the estimator is
    applied to a (noise-free) pilot density, for which we use the density estimate with the current best bandwidth.
    Since it uses the actual estimator, this includes the effect of boundaries and bias corrections at all orders.

    :param bins: array of binned sample weights
    :param smooth: function smooth(bins, scale) giving the expected number in each bin with bandwidth scaled by scale
    :param variance: integrated variance of the density estimate for scale=1 (for density normalized to sum to one)
    :param dim: number of dimensions
    :param max_scale: maximum value of the scaling to use
    :param iterations: number of times to update the pilot density
    :return: optimal scaling
    """
    step = np.log(3.2 / 0.45) / 10
    scales = np.exp(step * np.arange(-4, 7))
    if max_scale is not None:
        scales = scales[scales <= max_scale]
        if len(scales) < 3:
            return min(1.0, max_scale)

    def error(index, pilot, cache):
        if index not in cache:
            x = scales[index]
            cache[index] = np.sum((_normalized(smooth(pilot, x)) - pilot) ** 2) + variance / x**dim
            if not np.isfinite(cache[index]):
                raise KDEError("bandwidth optimization failed")
        return cache[index]

    scale = 1.0
    for _ in range(iterations):
        args = _normalized(smooth(bins, scale)), {}
        # go downhill from the current value
        i = int(np.argmin(np.abs(np.log(scales / scale))))
        for direction in (1, -1):
            while 0 <= i + direction < len(scales) and error(i + direction, *args) < error(i, *args):
                i += direction
        scale = scales[i]
        if 0 < i < len(scales) - 1:
            # quadratic interpolation (in uniformly-spaced log scale)
            left, mid, right = error(i - 1, *args), error(i, *args), error(i + 1, *args)
            if left + right > 2 * mid:
                scale *= np.exp(step * (left - right) / (left + right - 2 * mid) / 2)
    return scale


def optimize_bandwidth_matrix(
    bins, smooth, variance, rx, ry, corr, max_width, min_width=0.8, max_corr=1, sweeps=2, slope=0
):
    """
    Optimize shape and scale of a 2D bandwidth matrix, minimizing the estimated mean integrated squared error as for
    :func:`optimize_bandwidth_scale`, starting from an approximate solution that is also used for the pilot density.

    :param bins: 2D array of binned sample weights
    :param smooth: function smooth(bins, rx, ry, corr) giving the expected number in each bin
    :param variance: integrated variance of the density estimate for kernel with unit determinant
    :param rx: starting x width, in units of the bin width
    :param ry: starting y width, in units of the bin width
    :param corr: starting correlation
    :param max_width: maximum value of rx and ry
    :param min_width: smallest width of the kernel in any direction
    :param max_corr: maximum absolute value of the correlation (after undoing any shear)
    :param sweeps: maximum number of times to update each parameter in turn
    :param slope: if bins are in sheared coordinates (x, y - slope*x), slope in units of the bin widths
    :return: rx, ry, corr
    """
    pilot = _normalized(smooth(bins, rx, ry, corr))

    # use log scale, log axis ratio and Fisher-transformed correlation, so steps are equivalent when swapping or flipping axes
    def widths(p):
        return np.exp(p[0] + p[1]), np.exp(p[0] - p[1]), np.tanh(p[2])

    def error(p):
        x, y, c = widths(p)
        det = x * y * np.sqrt(1 - c**2)
        major_axis = np.sqrt((x**2 + y**2 + np.sqrt((x**2 - y**2) ** 2 + (2 * c * x * y) ** 2)) / 2)
        unsheared_corr = (c * y + slope * x) / np.sqrt(y**2 + 2 * slope * c * x * y + (slope * x) ** 2)
        if max(x, y) > max_width or det / major_axis < min_width or abs(unsheared_corr) > max_corr + 1e-8:
            return np.inf
        return np.sum((_normalized(smooth(pilot, x, y, c)) - pilot) ** 2) + variance / det

    params = np.array([np.log(rx * ry) / 2, np.log(rx / ry) / 2, np.arctanh(corr)])
    best = start = error(params)
    if not np.isfinite(start):
        return rx, ry, corr
    steps = np.array([0.15, 0.25, 0.3])
    for _ in range(sweeps):
        last = best
        for i in (2, 1, 0):
            offset = np.zeros(3)
            offset[i] = steps[i]
            left, right = error(params - offset), error(params + offset)
            mid = best
            trials = {-1.0: left, 1.0: right}
            if np.isfinite(left + right) and left + right > 2 * mid:
                shift = np.clip((left - right) / (left + right - 2 * mid) / 2, -2, 2)
                if abs(shift) > 0.1:
                    trials[shift] = error(params + shift * offset)
            shift = min(trials, key=trials.get)
            if trials[shift] < best:
                best = trials[shift]
                params = params + shift * offset
        steps = steps * 0.6
        if best > last * 0.99:
            break
    return widths(params)


@lru_cache
def boundary_difference_variance_factors(order, dim=1, ratio=1.5):
    """
    Variance of the difference between two density estimates from the same samples: one with linear boundary correction
    and multiplicative bias correction, and one with just normalization by the kernel overlap with the allowed region,
    using a kernel wider by a factor of ratio. For unit total probability and unit kernel covariance, the
    variance/N_eff integrates to interior + edge*p, where p is the density normal to the edge (at the edge).

    :param order: multiplicative bias correction order
    :param dim: number of dimensions
    :param ratio: ratio of the kernel widths
    :return: interior, edge factors
    """
    h = 8  # kernel width in grid units
    size = 2 * (round(2.5 * h * (order + 2)) + round(2.5 * h * ratio))
    mid = size // 2
    offsets = np.arange(size) - np.arange(size)[:, None]
    mask = np.ones(size)
    mask[0] = 0.5

    def get_kernel(width):
        kernel = np.exp(-((offsets / width) ** 2) / 2) * (np.abs(offsets) <= round(2.5 * width))
        kernel /= np.sum(kernel[mid])
        moments = [(kernel * offsets**k).dot(mask) for k in range(3)]
        # only include the one edge
        for moment, value in zip(moments, (1, 0, moments[2][mid])):
            moment[mid:] = value
        return kernel, moments

    # Linear response to noise normal to the edge, for each Gaussian variance parallel to the edge
    kernel, (a0, a1, a2) = get_kernel(h)
    linear = (kernel * a2[:, None] - kernel * offsets * a1[:, None]) / (a0 * a2 - a1**2)[:, None]
    kernel /= a0[:, None]
    terms = [linear]  # indexed by the variance minus one
    for _ in range(order):
        new = [term - (kernel * mask).dot(last) for last, term in pairwise(terms)]
        terms = [terms[0] + kernel, *new, -(kernel * mask).dot(terms[-1])]
    wide_kernel, moments = get_kernel(h * ratio)
    terms = [(term, i + 1) for i, term in enumerate(terms)] + [(-wide_kernel / moments[0][:, None], ratio**2)]
    variance = sum(
        (term1 * term2).dot(mask) * (2 * np.pi * (var1 + var2)) ** (-(dim - 1) / 2)
        for term1, var1 in terms
        for term2, var2 in terms
    )
    return variance[mid] * h, np.sum(((variance - variance[mid]) * mask)[:mid])


def fit_truncated_gaussian(bins, mask, max_iterations=50, max_log_range=8):
    """
    Maximum likelihood fit of a Gaussian (exponential of a general quadratic, so not necessarily with a maximum) to
    1D or 2D binned samples, where the samples are restricted to the region where mask is non-zero.

    :param bins: 1D or 2D array of binned sample weights
    :param mask: array of relative size of each bin that is allowed by the prior
    :param max_iterations: maximum number of Newton iterations
    :param max_log_range: lower limit on the log of the returned density
    :return: array of the density of the fit at each bin (relative to the maximum in the allowed region), and the score
             test statistic (per degree of freedom) for additional cubic terms. Multiplied by the effective number of
             samples, the statistic has expected value of about one if the samples are consistent with the fit.
    """
    shape = bins.shape
    bins, mask = np.atleast_2d(bins), np.atleast_2d(mask)
    bins = bins / np.sum(bins)
    powers = []
    for axis, size in enumerate(bins.shape):
        x = np.arange(size)
        marge = np.sum(bins, axis=1 - axis)
        mean = marge.dot(x)
        var = marge.dot((x - mean) ** 2)
        if size > 1 and not var > 0:
            raise KDEError("No variance in samples for truncated Gaussian fit")
        powers.append(((x - mean) / np.sqrt(var or 1)) ** np.arange(7)[:, None])
    ypow, xpow = powers
    # powers of x and y, first for the num_fit terms that are fitted, then cubic terms used to test the fit
    if shape != bins.shape:
        terms = [(1, 0), (2, 0), (3, 0)]
        coeffs = np.array([0, -0.5])
    else:
        terms = [(1, 0), (2, 0), (0, 1), (0, 2), (1, 1), (3, 0), (2, 1), (1, 2), (0, 3)]
        coeffs = np.array([0, -0.5, 0, -0.5, 0])
    num_fit = len(coeffs)
    nx, ny = np.array(terms).T
    nx2, ny2 = nx[:, None] + nx, ny[:, None] + ny

    def get_moments(density, step=1):
        return ypow[:, ::step].dot(density).dot(xpow[:, ::step].T)

    def get_log_density(c, step=1):
        quad = np.zeros((3, 3))
        quad[ny[:num_fit], nx[:num_fit]] = c
        log_density = ypow[:3, ::step].T.dot(quad).dot(xpow[:3, ::step])
        grid_mask = mask[::step, ::step]
        offset = np.max(log_density[grid_mask > 0], initial=-np.inf)
        density = np.exp(np.minimum(log_density - offset, 0)) * grid_mask
        norm = np.sum(density)
        return log_density - offset, density / norm, c.dot(target[:num_fit]) - offset - np.log(norm)

    target = get_moments(bins)[ny, nx]

    def maximize_likelihood(c, step=1, tolerance=1e-6):
        # Newton iterations with line search
        _, density, loglike = get_log_density(c, step)
        for _ in range(max_iterations):
            moments = get_moments(density, step)
            mean = moments[ny, nx]
            cov = moments[ny2, nx2] - np.outer(mean, mean)
            all_grad = target - mean
            grad = all_grad[:num_fit]
            try:
                delta = np.linalg.solve(cov[:num_fit, :num_fit], grad)
                misfit = all_grad.dot(np.linalg.solve(cov, all_grad)) / (len(terms) - num_fit)
            except np.linalg.LinAlgError as e:
                raise KDEError("Truncated Gaussian fit failed") from e
            improvement = grad.dot(delta)
            if not np.isfinite(improvement):
                break
            if improvement < tolerance:
                # include last step, so that the result does not depend on the starting point (converges quadratically)
                return c + delta, get_log_density(c + delta, step)[0], misfit
            scale = 1.0
            while scale > 1e-4:
                new = get_log_density(c + scale * delta, step)
                if new[2] > loglike + 1e-4 * scale * improvement:
                    break
                scale /= 2
            else:
                break
            c = c + scale * delta
            _, density, loglike = new
        raise KDEError("Truncated Gaussian fit did not converge")

    if min(bins.shape) > 128:
        # quickly get a good starting point using only a subset of the bins to integrate the density
        try:
            coeffs = maximize_likelihood(coeffs, min(bins.shape) // 64, 1e-4)[0]
        except KDEError:
            pass
    _, log_density, misfit = maximize_likelihood(coeffs)
    return np.exp(np.clip(log_density, -max_log_range, 0)).reshape(shape), misfit


def shrink_to_model(density, model, widths, variance, misfit=0, threshold=3, misfit_threshold=4, tail_density=0.05):
    """
    Combine a density estimate with a less noisy, but more model dependent, estimate. The model is used if the
    difference is consistent with the expected sampling noise, and the samples are consistent with the assumptions of
    the model. There is very little effect if either is clearly not the case.

    The model is also not used far into the tails, where multiplying by a steep fit amplifies the noise from samples
    that are further out (which would otherwise make e.g. 95% contours less accurate).

    :param density: array of density values
    :param model: array of values of the model-dependent density estimate
    :param widths: relative sizes of the bins
    :param variance: expected sum of the squared difference (times the widths) due to sampling noise only, for
                     densities that are normalized to sum to one
    :param misfit: statistic for testing the model, with expected value of about one if it is correct
    :param threshold: ratio of the squared difference to variance at which to give the two estimates equal weight
    :param misfit_threshold: value of misfit at which to give the two estimates equal weight
    :param tail_density: density relative to the peak at which to halve the weight of the model
    :return: array of the combined density, normalized to sum to one (accounting for the widths)
    """
    density = density / np.sum(density * widths)
    model = model / np.sum(model * widths)
    diff = model - density
    ratio = (np.sum(diff**2 * widths) / (variance * threshold)) ** 2 + (misfit / misfit_threshold) ** 2
    if not np.isfinite(ratio):
        raise KDEError("Cannot compare density with model")
    density += diff * model / (model + tail_density * np.max(model)) / (1 + ratio)
    return density / np.sum(density * widths)


def bin_samples(samples, range_min=None, range_max=None, nbins=2046, edge_fac=0.1):
    mx = np.max(samples)
    mn = np.min(samples)
    delta = mx - mn
    if range_min is None:
        range_min = mn - delta * edge_fac
    if range_max is None:
        range_max = mx + delta * edge_fac
    R = range_max - range_min
    dx = R / (nbins - 1)
    bins = (samples - range_min) / dx
    return bins.astype(int), R


def gaussian_kde_bandwidth(samples, Neff=None, range_min=None, range_max=None, nbins=2046):
    if Neff is None:
        Neff = np.count_nonzero(np.diff(samples)) + 1
    bins, R = bin_samples(samples, range_min, range_max, nbins)
    data = np.bincount(bins, minlength=nbins)
    h = gaussian_kde_bandwidth_binned(data, Neff)
    if h is None:
        return None
    else:
        return h * R


def gaussian_kde_bandwidth_binned(data, Neff, a=None):
    """
    Return optimal standard kernel bandwidth assuming data is binned from Neff independent samples
    Return value is the bandwidth in units of the range of data (i.e. multiply by max(data)-min(data)),
    or None if failed

    Uses Improved Sheather-Jones algorithm from
    Kernel density estimation via diffusion: Z. I. Botev, J. F. Grotowski, and D. P. Kroese (2010)
    Annals of Statistics, Volume 38, Number 5, pages 2916-2957.
    https://arxiv.org/abs/1011.2602
    """
    I = np.arange(1, data.size) ** 2
    logI = np.log(I)
    if a is None:
        a = fftpack.dct(data / np.sum(data))
    a2 = (a[1:] / 2) ** 2
    try:
        n_scaling = Neff ** (-1.0 / 5)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            hfrac = 0.53 * n_scaling
            hfrac = fsolve(_bandwidth_fixed_point, hfrac, (Neff, I, logI, a2), xtol=hfrac / 20, factor=1)[0]
        if hfrac < 0.019 * n_scaling:
            # may be finding second solution, check with brent
            try:
                hfrac = brentq(_bandwidth_fixed_point, 0.019 * n_scaling, 0.5, (Neff, I, logI, a2), xtol=hfrac / 20)
            except Exception:
                # Could get sign error for the bounds in brentq, in which case small answer may be correct
                # or the method has failed (e.g. flat distribution between two bounds)
                pass
        return hfrac
    except Exception as e:
        logging.warning(f"1D auto bandwidth failed. Using fallback: {e}")
        return None


# 2D functions

K = np.array(
    [1 / np.sqrt(2 * np.pi)] + [(-1) ** j * np.prod(np.arange(1, 2 * j, 2)) / np.sqrt(2 * np.pi) for j in range(1, 5)]
)
Kodd = np.array([1] + [np.prod(np.arange(1, 2 * j, 2)) / 2.0 ** (j + 1) / np.sqrt(np.pi) for j in range(1, 9)])


class KernelOptimizer2D:
    def __init__(self, data, Neff, correlation, do_correlation=True, fallback_t=None):
        size = data.shape[0]
        if size != data.shape[1]:
            raise ValueError("KernelOptimizer2D only handles square arrays currently")
        self.a2 = dct2d(data / np.sum(data))[1:, 1:] ** 2
        self.I = np.arange(1, size, dtype=np.float64) ** 2
        self.logI = np.log(self.I)
        self.do_correlation = do_correlation
        if do_correlation:
            self.aFFT = np.fft.fft2(data[:, :] / np.sum(data))
            self.aFFT = self.aFFT.real**2 + self.aFFT.imag**2
        self.N = Neff
        self.corr = correlation
        try:
            # t is the bandwidth squared (used for estimating moments), calculated using fixed point
            self.t_star = brentq(self._bandwidth_fixed_point_2D, 0, 0.1, xtol=0.001**2)
            # noinspection PyTypeChecker
            if fallback_t and self.t_star > 0.01 and self.t_star > 2 * fallback_t:
                # For 2D distributions with boundaries, fixed point can overestimate significantly
                logging.debug("KernelOptimizer2D Using fallback (t* > 2*t_gallback)")
                self.t_star = fallback_t
        except Exception:
            if fallback_t is not None:
                # Note the fallback result actually appears to be better in some cases,
                # e.g. Gaussian with four cuts
                logging.debug(f"2D kernel density optimizer using fallback plugin width {np.sqrt(fallback_t)}")
                self.t_star = fallback_t
            else:
                raise

    def _bandwidth_fixed_point_2D(self, t):
        sum_func = self.func2d([0, 2], t) + self.func2d([2, 0], t) + 2 * self.func2d([1, 1], t)
        time = (2 * np.pi * self.N * sum_func) ** (-1.0 / 3)
        return (t - time) / time

    def psi(self, s, time):
        w = -self.I * (pisquared * time)
        wx = np.exp(w + self.logI * s[0])
        wy = np.exp(w + self.logI * s[1])
        return (-1) ** np.sum(s) * wy.dot(self.a2).dot(wx.T) * np.pi ** (2 * np.sum(s)) / 4

    def func2d(self, s, t):
        sums = np.sum(s)
        if sums <= 4:
            sum_func = self.func2d([s[0] + 1, s[1]], t) + self.func2d([s[0], s[1] + 1], t)
            const = (1 + 0.5 ** (sums + 1)) / 3
            time = (-2 * const * K[s[0]] * K[s[1]] / self.N / sum_func) ** (1.0 / (2 + sums))
            return self.psi(s, time)
        else:
            return self.psi(s, t)

    def func2d_odd(self, s, t):
        sums = np.sum(s)
        if sums <= 8:
            sum_func = self.func2d_odd([s[0] + 2, s[1]], t) + self.func2d_odd([s[0], s[1] + 2], t)
            const = 8 * (1 - 2.0 ** (-sums - 1)) / 3.0
            # recall time is h^2
            time = (const * self.p00 * Kodd[s[0]] * Kodd[s[1]] / self.N**2 / sum_func**2) ** (1.0 / (3 + sums))
            return self.psi_odd(s, time)
        else:
            return self.psi_odd(s, t)

    def psi_odd(self, s, time):
        f = np.fft.fftfreq(self.aFFT.shape[0], d=1.0 / self.aFFT.shape[0])
        w = np.exp(-(f**2) * (4 * pisquared * time))
        wx = w * f ** s[0]
        wy = w * f ** s[1]
        return wy.dot(self.aFFT).dot(wx.T) * (2 * np.pi) ** (np.sum(s))

    def AMISE(self, cov, corr=None):
        hx = cov[0]
        hy = cov[1]
        if corr is not None:
            c = corr
        else:
            c = cov[2]
        var = 1.0 / (4 * np.pi * hx * hy * np.sqrt(1 - c**2) * self.N)
        bias = 0.25 * (
            hx**4 * self.p[4, 0]
            + hy**4 * self.p[0, 4]
            + 2 * hx**2 * hy**2 * self.p[2, 2] * (2 * c**2 + 1)
            + 4 * c * hx * hy * (hx**2 * self.p[3, 1] + hy**2 * self.p[1, 3])
        )
        if bias < 0:
            raise KDEError("bias not positive definite")
        return var + bias

    def get_h(self, do_correlation=None):
        if do_correlation is None:
            do_correlation = self.do_correlation
        p = np.zeros((5, 5))
        fixed = False
        tpsi = self.t_star
        if fixed:
            p_02 = self.psi([0, 2], tpsi)
            p_20 = self.psi([2, 0], tpsi)
            p_11 = self.psi([1, 1], tpsi)
        else:
            p_02 = self.func2d([0, 2], tpsi)
            p_20 = self.func2d([2, 0], tpsi)
            p_11 = self.func2d([1, 1], tpsi)
        h_x = (p_02 ** (3.0 / 4) / (4 * np.pi * self.N * p_20 ** (3.0 / 4) * (p_11 + np.sqrt(p_20 * p_02)))) ** (
            1.0 / 6
        )
        h_y = (p_20 ** (3.0 / 4) / (4 * np.pi * self.N * p_02 ** (3.0 / 4) * (p_11 + np.sqrt(p_20 * p_02)))) ** (
            1.0 / 6
        )
        corr = 0
        if not do_correlation:
            return h_x, h_y, corr

        p[0, 4] = p_02
        p[4, 0] = p_20
        p[2, 2] = p_11

        # p[0, 0] = self.psi([0, 0], tpsi)
        # self.p00 = p[0, 0]
        # p[1, 3] = self.psi_odd([1, 3], tpsi)
        # p[3, 1] = self.psi_odd([3, 1], tpsi)

        p[0, 0] = self.func2d([0, 0], tpsi)
        self.p00 = p[0, 0]
        p[1, 3] = self.func2d_odd([1, 3], tpsi)
        p[3, 1] = self.func2d_odd([3, 1], tpsi)

        self.p = p
        AMISE = self.AMISE(np.array([h_x, h_y, 0]))
        if self.corr:
            try:
                res = minimize(
                    self.AMISE,
                    np.array([h_x, h_y]) / np.sqrt(1 - abs(self.corr)),
                    (self.corr,),
                    method="TNC",
                    bounds=[(0.001, 0.3), (0.001, 0.3)],
                )
                if res.success:
                    AMISEcorr = self.AMISE(res.x, self.corr)
                    if AMISEcorr < AMISE:
                        h_x, h_y = res.x
                        corr = self.corr
                        AMISE = AMISEcorr

            except:
                logging.debug("AMISE fixed correlation optimization failed")
        try:
            res = minimize(
                self.AMISE,
                np.array([h_x, h_y, self.corr]),
                (None,),
                method="TNC",
                bounds=[(0.001, 0.3), (0.001, 0.3), (-0.99, 0.99)],
            )
            if res.success:
                AMISEopt = self.AMISE(res.x)
                if AMISEopt < AMISE * 0.9:
                    h_x, h_y, corr = res.x
        except:
            logging.debug("AMISE optimization failed")
        return h_x, h_y, corr

    def get_hdiag(self):
        return self.get_h(do_correlation=False)
