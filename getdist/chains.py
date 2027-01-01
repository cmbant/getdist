import os
import pickle
import re
from collections import namedtuple
from collections.abc import Sequence
from copy import deepcopy
from typing import Any
from warnings import warn

import numpy as np

from getdist import cobaya_interface
from getdist.convolve import autoConvolve
from getdist.paramnames import ParamInfo, ParamNames, escapeLatex

# whether to write to terminal chain names and burn in details when loaded from file
print_load_details = True

_int_types = (int, np.integer)
ParamConfidenceData = namedtuple("ParamConfidenceData", ("paramVec", "norm", "indexes", "cumsum"))


class WeightedSampleError(Exception):
    """
    An exception that is raised when a WeightedSamples error occurs
    """


class ParamError(WeightedSampleError):
    """
    An Exception that indicates a bad parameter.
    """


def print_load_line(message):
    if print_load_details:
        print(message)


def last_modified(files):
    """
    Returns the latest "last modified" time for the given list of files. Ignores files that do not exist.

    :param files: An iterable of file names.
    :return: The latest "last modified" time
    """
    return max(os.path.getmtime(fname) for fname in files if os.path.exists(fname))


def _kde_pair_weight(diff2, dim):
    # Contribution of a pair of samples to -h^{d+1} d(var f)/dh of a Gaussian KDE, relative to coincident samples,
    # where diff2 = r^2/h^2 is the squared separation in units of the kernel width. This integrates to zero, so
    # correlations on scales much larger than h do not contribute.
    return (1 - diff2 / (2 * dim)) * np.exp(-diff2 / 4)


def _correlation_length(corr, min_corr=0.05):
    # sum autocorrelation up to first point below threshold (or all of it if never below)
    below = np.flatnonzero(~(corr > min_corr * corr[0]))
    return corr[0] + 2 * np.sum(corr[1 : below[0] if len(below) else None])


def slice_or_none(x, start=None, end=None):
    return x[start:end] if hasattr(x, "__getitem__") else None


def findChainFileRoot(chain_dir, root, search_subdirectories=True):
    """
    Finds chain files with name root somewhere under chain_dir directory tree.
    root can also be a relative path relative to chain_dir, or have leading directories as needed to make unique

    :param chain_dir: root directory of hierarchy of directories to look in
    :param root: root name for the chain
    :param search_subdirectories: recursively look in subdirectories under chain_dir
    :return: full path and root if found, otherwise None
    """
    root = root.replace("/", os.sep).replace("\\", os.sep)
    file_root = os.path.join(chain_dir, root)
    if hasChainFiles(file_root):
        return file_root
    if search_subdirectories:
        for base, dirs, files in os.walk(chain_dir):
            for _dir in dirs:
                file_root = os.path.join(base, _dir, root)
                if hasChainFiles(file_root):
                    return file_root
    return None


def chainFiles(root, chain_indices=None, ext=".txt", separator="_", first_chain=0, last_chain=-1, chain_exclude=None):
    """
    Creates a list of file names for samples given a root name and optional filters

    :param root: Root name for files (no extension)
    :param chain_indices: If True, include only the indexes in the list; if False, include all indexes.
    :param ext: extension for files
    :param separator: separator character used to indicate chain number (usually _ or .)
    :param first_chain: The first index to include.
    :param last_chain: The last index to include.
    :param chain_exclude: A list of indexes to exclude, None to include all
    :return: The list of file names
    """

    folder = os.path.dirname(root)
    if not os.path.isdir(folder or "."):
        return []
    if root.endswith((os.sep, "/")):
        reg_exp = re.compile("(?P<num>[0-9]+)?" + re.escape(ext))
    else:
        basename = os.path.basename(root)
        reg_exp = re.compile(re.escape(basename) + "(" + re.escape(separator) + "(?P<num>[0-9]+))?" + re.escape(ext))
    files = []
    for f in sorted(os.listdir(folder or ".")):
        if match := reg_exp.fullmatch(f):
            index = int(match.group("num") or 0)
            if (
                (chain_indices is None or index in chain_indices)
                and (chain_exclude is None or index not in chain_exclude)
                and index >= first_chain
                and (last_chain < 0 or index <= last_chain)
            ):
                files.append(os.path.join(folder, f))
    return files


def hasChainFiles(file_root, ext=".txt"):
    return any(chainFiles(file_root, ext=ext, separator=sep, last_chain=1) for sep in ["_", "."])


def loadNumpyTxt(fname, skiprows=None):
    """
    Utility routine to loads numpy array from file.

    :param fname: The file to load
    :param skiprows: The number of rows to skip at the begging of the file
    :return: numpy array of the data values
    """

    try:
        return np.atleast_2d(np.loadtxt(fname, skiprows=skiprows or 0))
    except ValueError:
        print(f"Error reading {fname}")
        raise


def getSignalToNoise(C, noise=None, R=None, eigs_only=False):
    """
    Returns w, M, where w is the eigenvalues of the signal to noise (small y better constrained)

    :param C: covariance matrix
    :param noise: noise matrix
    :param R: rotation matrix, defaults to inverse of Cholesky root of the noise matrix
    :param eigs_only: only return eigenvalues
    :return: eigenvalues and matrix
    """
    if R is None:
        if noise is None:
            raise WeightedSampleError("Must give noise or rotation R")
        R = np.linalg.inv(np.linalg.cholesky(noise))

    M = np.dot(R, C).dot(R.T)
    if eigs_only:
        return np.linalg.eigvalsh(M)
    else:
        w, U = np.linalg.eigh(M)
        U = np.dot(U.T, R)
        return w, U


def covToCorr(cov, copy=True):
    """
    Convert covariance matrix to correlation matrix

    :param cov: The covariance matrix to work on
    :param copy: True if we shouldn't modify the input matrix, False otherwise.
    :return: correlation matrix
    """
    if copy:
        cov = cov.copy()
    for i, di in enumerate(np.sqrt(cov.diagonal())):
        if di:
            cov[i, :] /= di
            cov[:, i] /= di
    return cov


class ParSamples:
    """
    An object used as a container for named parameter sample arrays
    """


# noinspection PyAttributeOutsideInit
class WeightedSamples:
    """
    WeightedSamples is the base class for a set of weighted parameter samples

    :ivar weights:  array of weights for each sample (default: array of 1)
    :ivar loglikes: array of -log(posterior) for each sample (default: array of 0).
                    Note: this is the negative log posterior (likelihood × prior), not just the likelihood.
    :ivar samples: n_samples x n_parameters numpy array of parameter values
    :ivar n: number of parameters
    :ivar numrows: number of samples positions (rows in the samples array)
    :ivar name_tag: name tag for the samples
    """

    weights: np.ndarray | None
    loglikes: np.ndarray | None
    samples: np.ndarray
    norm: Any
    n: Any
    numrows: Any
    paramNames: ParamNames | None

    def __init__(
        self,
        filename=None,
        ignore_rows=0,
        samples=None,
        weights=None,
        loglikes=None,
        name_tag=None,
        label=None,
        files_are_chains=True,
        min_weight_ratio=1e-30,
    ):
        """
        :param filename: A filename of a plain text file to load from
        :param ignore_rows:
            - if int >=1: The number of rows to skip at the file in the beginning of the file
            - if float <1: The fraction of rows to skip at the beginning of the file
        :param samples: array of parameter values for each sample, passed to :func:`setSamples`
        :param weights: array of weights
        :param loglikes: array of -log(posterior).
        :param name_tag: The name of this instance.
        :param label: latex label for these samples
        :param files_are_chains: use False if the samples file (filename) does not start with two columns giving
                                 weights and -log(posterior)
        :param min_weight_ratio: remove samples with weight less than min_weight_ratio times the maximum weight
        """

        self.precision = "%.8e"
        self.min_weight_ratio = min_weight_ratio
        self.files_are_chains = files_are_chains
        ignore_rows = float(ignore_rows)
        if filename:
            cols = loadNumpyTxt(filename, skiprows=int(ignore_rows))
            if 0 < ignore_rows < 1:
                cols = cols[round(len(cols) * ignore_rows) :]
            if not len(cols):
                raise WeightedSampleError(f"Empty chain: {filename}")
            self.setColData(cols, are_chains=files_are_chains)
            self.name_tag = name_tag or os.path.basename(filename)
        else:
            if 0 < ignore_rows < 1 and samples is not None:
                # a list or tuple is a list of parameter vectors
                num = len(samples[0]) if isinstance(samples, (list, tuple)) else len(samples)
                ignore_rows = round(num * ignore_rows)
            ignore_rows = int(ignore_rows)
            if ignore_rows and isinstance(samples, (list, tuple)):
                samples = [x[ignore_rows:] for x in samples]
            else:
                samples = slice_or_none(samples, ignore_rows)
            self.setSamples(
                samples,
                slice_or_none(weights, ignore_rows),
                slice_or_none(loglikes, ignore_rows),
            )
            self.name_tag = name_tag
            if samples is not None and int(ignore_rows) and print_load_details:
                print(f"Removed {ignore_rows} lines as burn in")
        self.label = label
        self.needs_update = True

    def setColData(self, coldata, are_chains=True):
        """
        Set the samples given an array loaded from file

        :param coldata: The array with columns of [weights, -log(Likelihoods)] and sample parameter values
        :param are_chains: True if coldata starts with two columns giving weight and -log(Likelihood)
        """
        if are_chains:
            self.setSamples(coldata[:, 2:], coldata[:, 0], coldata[:, 1])
        else:
            self.setSamples(coldata)

    def getLabel(self):
        """
        Return the latex label for the samples

        :return: the label
        """
        return self.label or escapeLatex(self.getName())

    def getName(self):
        """
        Returns the name tag of these samples.

        :return: The name tag
        """
        return self.name_tag

    def setSamples(self, samples, weights=None, loglikes=None, min_weight_ratio=None):
        """
        Sets the samples from numpy arrays

        :param samples: The sample values, n_samples x n_parameters numpy array, or can be a list of parameter vectors
        :param weights: Array of weights for each sample. Defaults to 1 for all samples if unspecified.
        :param loglikes: Array of -log(posterior) values for each sample.
        :param min_weight_ratio: remove samples with weight less than min_weight_ratio of the maximum
        """
        self.weights = weights
        self.loglikes = loglikes
        self.samples = samples
        if samples is not None:
            if isinstance(samples, (list, tuple)):
                samples = np.hstack([x.reshape(-1, 1) for x in samples])
            elif len(samples.shape) == 1:
                samples = np.atleast_2d(samples).transpose()
            self.samples = samples
            self.n = self.samples.shape[1]
            self.numrows = self.samples.shape[0]
            if min_weight_ratio is None:
                min_weight_ratio = self.min_weight_ratio
            if min_weight_ratio is not None and min_weight_ratio >= 0:
                self.setMinWeightRatio(min_weight_ratio)
        self._weightsChanged()

    def changeSamples(self, samples):
        """
        Sets the samples without changing weights and loglikes.

        :param samples: The samples to set
        """
        self.setSamples(samples, self.weights, self.loglikes)

    def _weightsChanged(self):
        if self.weights is not None:
            self.norm = np.sum(self.weights)
        elif self.samples is not None:
            self.weights = np.ones(self.numrows)
            self.norm = np.float64(self.numrows)
        self.means = None
        self.mean_loglike = None
        self.diffs = None
        self.fullcov = None
        self.correlationMatrix = None
        self.vars = None
        self.sddev = None
        self.needs_update = True

    def _makeParamvec(self, par):
        if isinstance(par, _int_types):
            if 0 <= par < self.n:
                return self.samples[:, par]
            elif par == -1:
                if self.loglikes is None:
                    raise WeightedSampleError("Samples do not have logLikes (par=-1)")
                return self.loglikes
            elif par == -2:
                return self.weights
            else:
                raise WeightedSampleError(f"Parameter {par} does not exist")
        return par

    def getCov(self, nparam=None, pars=None):
        """
        Get covariance matrix of the parameters. By default, uses all parameters, or can limit to max number or list.

        :param nparam: if specified, only use the first nparam parameters
        :param pars: if specified, a list of parameter indices (0,1,2..) to include
        :return: covariance matrix.
        """
        if self.fullcov is None:
            self._setCov()
        if pars is not None:
            return self.fullcov[np.ix_(pars, pars)]
        else:
            return self.fullcov[:nparam, :nparam]

    def _setCov(self):
        """
        Calculate and save the full covariance.

        :return: The full covariance matrix
        """
        self.fullcov = self.cov()
        return self.fullcov

    def getCorrelationMatrix(self):
        """
        Get the correlation matrix of all parameters

        :return: The correlation matrix
        """
        if self.correlationMatrix is None:
            self.correlationMatrix = covToCorr(self.getCov())
        return self.correlationMatrix

    def setMeans(self):
        """
        Calculates and saves the means of the samples

        :return: numpy array of parameter means
        """
        self.means = self.weights.dot(self.samples) / self.norm
        if self.loglikes is not None:
            self.mean_loglike = self.weights.dot(self.loglikes) / self.norm
        else:
            self.mean_loglike = None
        return self.means

    def getMeans(self, pars=None):
        """
        Gets the parameter means, from saved array if previously calculated.

        :param pars: optional list of parameter indices to return means for
        :return: numpy array of parameter means
        """
        if self.means is None:
            self.setMeans()
        if pars is None:
            return self.means
        else:
            return np.array([self.means[i] for i in pars])

    def getVars(self):
        """
        Get the parameter variances

        :return: A numpy array of variances.
        """
        if self.means is None:
            self.setMeans()
        self.vars = np.empty(self.n)
        for i in range(self.n):
            self.vars[i] = self.weights.dot((self.samples[:, i] - self.means[i]) ** 2) / self.norm
        self.sddev = np.sqrt(self.vars)
        return self.vars

    def setDiffs(self):
        """
        saves self.diffs array of parameter differences from the y, e.g. to later calculate variances etc.

        :return: array of differences
        """
        self.diffs = self.mean_diffs()
        return self.diffs

    def getAutocorrelation(self, paramVec, maxOff=None, weight_units=True, normalized=True):
        """
        Gets auto-correlation of an array of parameter values (e.g. for correlated samples from MCMC)

        By default, uses weight units (i.e. standard units for separate samples from original chain).
        If samples are made from multiple chains, neglects edge effects.

        :param paramVec: an array of parameter values, or the int index of the parameter in stored samples to use
        :param maxOff: maximum autocorrelation distance to return
        :param weight_units: False to get result in sample point (row) units; weight_units=False gives standard
                             definition for raw chains
        :param normalized: Set to False to get covariance
                          (note even if normalized, corr[0]<>1 in general unless weights are unity).
        :return: zero-based array giving auto-correlations
        """
        if maxOff is None:
            maxOff = self.numrows - 1
        d = self.mean_diff(paramVec) * self.weights
        corr = autoConvolve(d, n=maxOff + 1, normalize=True)
        if normalized:
            corr /= self.var(paramVec)
        if weight_units:
            return corr * d.size / self.get_norm()
        else:
            return corr

    def getCorrelationLength(self, j, weight_units=True, min_corr=0.05, corr=None):
        """
        Gets the auto-correlation length for parameter j

        :param j: The index of the parameter to use
        :param weight_units: False to get result in sample point (row) units; weight_units=False gives standard
                             definition for raw chains
        :param min_corr: specifies a minimum value of the autocorrelation to use, e.g. where sampling noise is
                         typically as large as the calculation
        :param corr: The auto-correlation array to use, calculated internally by default
                     using :func:`getAutocorrelation`
        :return: the auto-correlation length
        """
        if corr is None:
            corr = self.getAutocorrelation(j, self.numrows // 10, weight_units=weight_units)
        return _correlation_length(corr, min_corr)

    def getEffectiveSamples(self, j=0, min_corr=0.05):
        """
        Gets effective number of samples N_eff so that the error on mean of parameter j is sigma_j/N_eff

        :param j: The index of the param to use.
        :param min_corr: the minimum value of the auto-correlation to use when estimating the correlation length
        """
        return self.get_norm() / self.getCorrelationLength(j, min_corr=min_corr)

    def _getMaxOffsetKDE(self, paramVec, min_corr=0.05):
        # Maximum offset for estimating KDE effective samples, a bit more than the correlation length.
        # If correlation does not decay the samples may just be independent but ordered (e.g. sets of samples joined
        # together), so then only use nearby points rather than risk massively over-smoothing.
        d = self._makeParamvec(paramVec)
        limits = np.percentile(d, [1, 99])
        if limits[1] > limits[0]:
            # avoid being dominated by any outliers
            d = np.clip(d, *limits)
        corr = self.getAutocorrelation(d, self.numrows // 10, weight_units=False)
        if np.all(corr > min_corr * corr[0]):
            length = corr[0]
        else:
            length = self.getCorrelationLength(d, min_corr=min_corr, corr=corr)
        return int(length * 1.5) + 4

    def _kdePairStride(self):
        # Contributions do not need to be very accurate, so for speed can use subset of the pairs from long chains.
        # Use odd step so not aligned with samplers that alternate between updating different parameters.
        return 2 * (self.numrows // 200000) + 1

    def _effectiveSamplesKDE(self, pair_diff2, dim, uncorr_mean, maxoff, min_corr):
        # Effective number of samples from the h-derivative of the variance of a dim-dimensional Gaussian-kernel KDE.
        # pair_diff2(k, stride) returns the squared separations of samples i and i+k in units of the kernel width squared,
        # both a set of sample indices, starting at 0 with step stride; uncorr_mean is the mean pair weight expected
        # for uncorrelated samples.
        weights = self.weights
        norm = self.get_norm()
        diag = np.dot(weights, weights)
        N_uncorr = norm**2 / diag
        maxoff = min(maxoff, self.numrows // 10)  # can get problems otherwise if weights are all very large
        stride = self._kdePairStride()
        # The sum converges long before the correlation length, after that only adds noise (~ 1/sqrt(N) for each term)
        threshold = max(min_corr, N_uncorr**-0.5) * diag

        total = 0.0
        last_k, last = 0, 0.0
        k = 1
        while k <= maxoff:
            pair_weights = weights[k::stride] * weights[:-k:stride]
            term = np.dot(_kde_pair_weight(pair_diff2(k, stride), dim) - uncorr_mean, pair_weights)
            term *= (self.numrows - k) / pair_weights.size
            # sum over all offsets since the last one calculated, using linear interpolation
            step = k - last_k
            total += term if step == 1 else (step * (last + term) + term - last) / 2
            if term < threshold:
                break
            last_k, last = k, term
            if k == maxoff:
                break
            # does not need to be accurate, so for speed only sample larger offsets
            k = min(maxoff, k + 1 if k < 6 else int(k * 1.3))
        return norm**2 / (diag + 2 * max(0.0, total))

    def getEffectiveSamplesGaussianKDE(self, paramVec, h=0.2, scale=None, maxoff=None, min_corr=0.01):
        r"""
        Estimate an effective sample number for use in the leading term for the MISE
        (mean integrated squared error) of a Gaussian-kernel KDE (Kernel Density Estimate). This is used for
        optimizing the kernel bandwidth.

        The optimal bandwidth only depends on how the variance changes with the kernel width h: covariance due to
        correlations on scales much larger than h is nearly independent of h, so has no effect on the best choice of
        bandwidth (even though it increases the error). The effective number is therefore defined from the derivative
        of the variance, so that for :math:`d` dimensions

        .. math::

            \frac{{\rm d}}{{\rm d} h} \int {\rm var} \hat{f} = -\frac{d R(K)}{N_{\rm eff} h^{d+1}}

        as for :math:`N_{\rm eff}` independent samples. For a Gaussian kernel, samples i and j separated by r then
        contribute with weight :math:`w_i w_j (1-r^2/2dh^2)e^{-r^2/4h^2}`, less the value for uncorrelated samples.

        The result depends on h, so for a consistent bandwidth it should be evaluated using a value for h that is close
        to the bandwidth it is used to calculate. In the limit h -> 0 (but still >0) it just includes duplicates
        due to MCMC rejection.

        If self.sampler is 'nested' or 'uncorrelated' return result for uncorrelated samples.

        :param paramVec: parameter array, or int index of parameter to use
        :param h: kernel width, in units of scale
        :param scale: a scale parameter to determine kernel width, by default the parameter standard deviation
        :param maxoff: maximum value of auto-correlation length to use
        :param min_corr: stop at the separation where the contribution relative to zero separation is smaller than this
                         (or smaller than sampling noise)
        :return: An effective sample number for the leading term for the MISE of a Gaussian KDE.
        """
        if getattr(self, "sampler", "") in ["nested", "uncorrelated"]:
            return self.get_norm() ** 2 / np.dot(self.weights, self.weights)
        d = self._makeParamvec(paramVec)
        kernel_std = (scale or self.std(d)) * h
        dmin = np.min(d)
        delta = np.max(d) - dmin
        diag = np.dot(self.weights, self.weights)
        if not kernel_std > 0 or not delta > 0:
            return self.get_norm() ** 2 / diag
        if maxoff is None:
            maxoff = self._getMaxOffsetKDE(d)

        # Average over all pairs from histogram, since nearly all pairs of samples are uncorrelated.
        # If range is very large (e.g. outliers) use periodic bins: as the pair weight integrates to zero, on average
        # there is no contribution from samples that are actually widely separated.
        bins_per_std = 5
        winw = 8 * bins_per_std
        nbins = int(min(delta / kernel_std * bins_per_std + winw, 2**14)) + 2
        indices = np.mod((d - dmin) / kernel_std * bins_per_std + 0.5, nbins).astype(int) % nbins
        bins = np.bincount(indices, weights=self.weights, minlength=nbins)
        window = _kde_pair_weight((np.arange(-winw, winw + 1) / bins_per_std) ** 2, 1)
        pair_sum = np.dot(bins, np.convolve(np.pad(bins, winw, mode="wrap"), window, "valid"))
        norm2 = self.get_norm() ** 2
        uncorr_mean = (pair_sum - diag) / (norm2 - diag) if norm2 > diag else 0

        def pair_diff2(k, stride):
            return ((d[k::stride] - d[:-k:stride]) / kernel_std) ** 2

        return self._effectiveSamplesKDE(pair_diff2, 1, uncorr_mean, maxoff, min_corr)

    def getEffectiveSamplesGaussianKDE_2d(self, i, j, h=0.3, maxoff=None, min_corr=0.01, scales=None):
        """
        Estimate an effective sample number for use in the leading term for the 2D MISE.
        See :meth:`getEffectiveSamplesGaussianKDE`; here the kernel is assumed to have the same correlation as the samples.
        If self.sampler is 'nested' or 'uncorrelated' return result for uncorrelated samples.

        :param i: parameter array, or int index of first parameter to use
        :param j: parameter array, or int index of second parameter to use
        :param h: kernel width, in units of scales
        :param maxoff: maximum value of auto-correlation length to use
        :param min_corr: stop at the separation where the contribution relative to zero separation is smaller than this
                         (or smaller than sampling noise)
        :param scales: scale parameters for i and j to determine kernel width, by default the standard deviations
        :return: An effective sample number for the leading term for the MISE of a Gaussian KDE.
        """
        if getattr(self, "sampler", "") in ["nested", "uncorrelated"]:
            return self.get_norm() ** 2 / np.dot(self.weights, self.weights)
        d1 = self._makeParamvec(i)
        d2 = self._makeParamvec(j)
        cov = self.cov([d1, d2])
        if abs(cov[0, 1]) > np.sqrt(cov[0, 0] * cov[1, 1]) * 0.999:
            # totally correlated, fall back to 1D
            return self.getEffectiveSamplesGaussianKDE(i, h=h, min_corr=min_corr, scale=scales[0] if scales else None)
        if maxoff is None:
            maxoff = max(self._getMaxOffsetKDE(d1), self._getMaxOffsetKDE(d2))
        # transform to uncorrelated parameters in units of the kernel width
        if scales is not None:
            rescale = np.asarray(scales) / np.sqrt(np.diag(cov))
            cov *= np.outer(rescale, rescale)
        L = np.linalg.cholesky(cov) * h
        d1 = d1 / L[0, 0]
        d2 = (d2 - L[1, 0] * d1) / L[1, 1]

        def pair_diff2(k, stride=1):
            return (d1[k::stride] - d1[:-k:stride]) ** 2 + (d2[k::stride] - d2[:-k:stride]) ** 2

        # get expected value for uncorrelated samples from a set of widely-separated offsets
        uncorr = pairs = 0
        stride = self._kdePairStride()
        for k in np.unique(np.linspace(self.numrows // 4, self.numrows // 2, 10, dtype=int)):
            if k > 0:
                pair_weights = self.weights[k::stride] * self.weights[:-k:stride]
                uncorr += np.dot(_kde_pair_weight(pair_diff2(k, stride), 2), pair_weights)
                pairs += np.sum(pair_weights)
        return self._effectiveSamplesKDE(pair_diff2, 2, uncorr / pairs if pairs else 0, maxoff, min_corr)

    def weighted_sum(self, paramVec, where=None):
        """
        Calculates the weighted sum of a parameter vector, sum_i w_i p_i

        :param paramVec: array of parameter values or int index of parameter to use
        :param where: if specified, a filter for the samples to use
                      (where x>=5 would mean only process samples with x>=5).
        :return: weighted sum
        """
        assert self.weights is not None
        paramVec = self._makeParamvec(paramVec)
        if where is None:
            return self.weights.dot(paramVec)
        return np.dot(paramVec[where], self.weights[where])

    def get_norm(self, where=None):
        """
        gets the normalization, the sum of the sample weights: sum_i w_i

        :param where: if specified, a filter for the samples to use
                      (where x>=5 would mean only process samples with x>=5).
        :return: normalization
        """
        assert self.weights is not None
        if where is None:
            if self.norm is None:
                self.norm = np.sum(self.weights)
            return self.norm
        else:
            return np.sum(self.weights[where])

    def mean(self, paramVec, where=None):
        """
        Get the mean of the given parameter vector.

        :param paramVec: array of parameter values or int index of parameter to use
        :param where: if specified, a filter for the samples to use
                      (where x>=5 would mean only process samples with x>=5).
        :return: parameter mean
        """
        if isinstance(paramVec, (list, tuple)):
            return np.array([self.weighted_sum(p, where) for p in paramVec]) / self.get_norm(where)
        else:
            return self.weighted_sum(paramVec, where) / self.get_norm(where)

    def var(self, paramVec, where=None):
        """
        Get the variance of the given parameter vector.

        :param paramVec: array of parameter values or int index of parameter to use
        :param where: if specified, a filter for the samples to use
                      (where x>=5 would mean only process samples with x>=5).
        :return: parameter variance
        """
        if isinstance(paramVec, (list, tuple)):
            return np.array([self.var(p, where) for p in paramVec])
        if where is not None:
            return np.dot(self.mean_diff(paramVec, where) ** 2, self.weights[where]) / self.get_norm(where)
        else:
            return np.dot(self.mean_diff(paramVec) ** 2, self.weights) / self.get_norm()

    def std(self, paramVec, where=None):
        """
        Get the standard deviation of the given parameter vector.

        :param paramVec: array of parameter values or int index of parameter to use
        :param where: if specified, a filter for the samples to use
                     (where x>=5 would mean only process samples with x>=5).
        :return: parameter standard deviation.
        """
        return np.sqrt(self.var(paramVec, where))

    def cov(self, pars=None, where=None):
        """
        Get parameter covariance

        :param pars: if specified, a list of parameter vectors or int indices to use
        :param where: if specified, a filter for the samples to use
                      (where x>=5 would mean only process samples with x>=5).
        :return: The covariance matrix
        """
        diffs = self.mean_diffs(pars, where)
        if pars is None:
            pars = list(range(self.n))
        n = len(pars)
        cov = np.empty((n, n))
        if where is not None:
            weights = self.weights[where]
        else:
            weights = self.weights
        for i, diff in enumerate(diffs):
            weightdiff = diff * weights
            for j in range(i, n):
                cov[i, j] = weightdiff.dot(diffs[j])
                cov[j, i] = cov[i, j]
        cov /= self.get_norm(where)
        return cov

    def corr(self, pars=None):
        """
        Get the correlation matrix

        :param pars: If specified, list of parameter vectors or int indices to use
        :return: The correlation matrix.
        """
        return covToCorr(self.cov(pars))

    def mean_diff(self, paramVec, where=None):
        """
        Calculates an array of differences between a parameter vector and the mean parameter value

        :param paramVec: array of parameter values or int index of parameter to use
        :param where: if specified, a filter for the samples to use
                      (where x>=5 would mean only process samples with x>=5).
        :return: array of p_i - mean(p_i)
        """
        if isinstance(paramVec, _int_types) and paramVec >= 0 and where is None:
            if self.diffs is not None:
                return self.diffs[paramVec]
            return self.samples[:, paramVec] - self.getMeans()[paramVec]
        paramVec = self._makeParamvec(paramVec)
        if where is None:
            return paramVec - self.mean(paramVec)
        else:
            return paramVec[where] - self.mean(paramVec, where)

    def mean_diffs(self, pars: None | int | Sequence = None, where=None) -> Sequence:
        """
        Calculates a list of parameter vectors giving distances from parameter means

        :param pars: if specified, list of parameter vectors or int parameter indices to use
        :param where: if specified, a filter for the samples to use
                      (where x>=5 would mean only process samples with x>=5).
        :return: list of arrays p_i-mean(p-i) for each parameter
        """
        if pars is None:
            pars = self.n
        if isinstance(pars, _int_types) and pars >= 0 and where is None:
            means = self.getMeans()
            return [self.samples[:, i] - means[i] for i in range(pars)]
        elif isinstance(pars, _int_types) and pars >= 0 and where is not None:
            return [self.mean_diff(i, where) for i in range(pars)]
        else:
            return [self.mean_diff(i, where) for i in pars]

    def twoTailLimits(self, paramVec, confidence):
        """
        Calculates two-tail equal-area confidence limit by counting samples in the tails

        :param paramVec: array of parameter values or int index of parameter to use
        :param confidence: confidence limit to calculate, e.g. 0.95 for 95% confidence
        :return: min, max values for the confidence interval
        """
        limits = np.array([(1 - confidence) / 2, 1 - (1 - confidence) / 2])
        return self.confidence(paramVec, limits)

    def initParamConfidenceData(self, paramVec, start=0, end=None, weights=None):
        """
        Initialize cache of data for calculating confidence intervals

        :param paramVec: array of parameter values or int index of parameter to use
        :param start: The sample start index to use
        :param end: The sample end index to use, use None to go all the way to the end of the vector
        :param weights: A numpy array of weights for each sample, defaults to self.weights
        :return: :class:`~.chains.ParamConfidenceData` instance
        """
        if weights is None:
            weights = self.weights
        paramVec = self._makeParamvec(paramVec)[start:end]
        indices = paramVec.argsort()
        return ParamConfidenceData(
            paramVec=paramVec,
            norm=np.sum(weights[start:end]),
            indexes=indices,
            cumsum=np.cumsum(weights[start + indices]),
        )

    def confidence(self, paramVec, limfrac, upper=False, start=0, end=None, weights=None) -> np.ndarray:
        """
        Calculate sample confidence limits, not using kernel densities just counting samples in the tails

        :param paramVec: array of parameter values or int index of parameter to use
        :param limfrac: fraction of samples in the tail,
                        e.g. 0.05 for a 95% one-tail limit, or 0.025 for a 95% two-tail limit
        :param upper: True to get upper limit, False for lower limit
        :param start: Start index for the vector to use
        :param end: The end index, use None to go all the way to the end of the vector.
        :param weights:  numpy array of weights for each sample, by default self.weights
        :return: confidence limit (parameter value when limfac of samples are further in the tail)
        """
        if isinstance(paramVec, ParamConfidenceData):
            d = paramVec
        else:
            d = self.initParamConfidenceData(paramVec, start, end, weights)

        if not upper:
            target = d.norm * limfrac
        else:
            target = d.norm * (1 - limfrac)
        ix = np.searchsorted(d.cumsum, target)
        assert d.indexes.shape[0]
        return d.paramVec[d.indexes[np.minimum(ix, d.indexes.shape[0] - 1)]]

    def getSignalToNoise(self, params, noise=None, R=None, eigs_only=False):
        """
        Returns w, M, where w is the eigenvalues of the signal to noise (small y better constrained)

        :param params: list of parameters indices to use
        :param noise: noise matrix
        :param R: rotation matrix, defaults to inverse of Cholesky root of the noise matrix
        :param eigs_only: only return eigenvalues
        :return: w, M, where w is the eigenvalues of the signal to noise (small y better constrained)
        """
        C = self.cov(params)
        return getSignalToNoise(C, noise, R, eigs_only)

    def thin_indices(self, factor, weights=None):
        """
        Indices to make single weight 1 samples. Assumes integer weights.

        :param factor: The factor to thin by, should be int.
        :param weights: The weights to thin, None if this should use the weights stored in the object.
        :return: array of indices of samples to keep
        """
        if weights is None:
            weights = self.weights
        return WeightedSamples.thin_indices_single_samples(factor, weights)

    @staticmethod
    def thin_indices_and_weights(factor, weights):
        """
        Returns indices and new weights for use when thinning samples.

        :param factor: thin factor
        :param weights: initial weight (counts) per sample point
        :return: (unique index, counts) tuple of sample index values to keep and new weights
        """
        thin_ix = WeightedSamples.thin_indices_single_samples(factor, weights)
        return np.unique(thin_ix, return_counts=True)

    @staticmethod
    def thin_indices_single_samples(factor, weights):
        norm1 = np.sum(weights)
        weights = weights.astype(int)
        norm = np.sum(weights)

        if abs(norm - norm1) > 1e-4:
            raise WeightedSampleError("Can only thin with integer weights")
        if factor != int(factor):
            raise WeightedSampleError("Thin factor must be integer")
        factor = int(factor)
        if factor >= np.max(weights):
            cumsum = np.cumsum(weights) // factor
            # noinspection PyTupleAssignmentBalance
            _, thin_ix = np.unique(cumsum, return_index=True)
        else:
            # sample where the total weight first reaches each multiple of factor
            thin_ix = np.searchsorted(np.cumsum(weights), factor * np.arange(1, norm // factor + 1))

        return thin_ix

    def random_single_samples_indices(
        self, random_state=None, thin: float | None = None, max_samples: int | None = None
    ):
        """
        Returns an array of sample indices that give a list of weight-one samples, by randomly
        selecting samples depending on the sample weights

        :param random_state: random seed or Generator
        :param thin: additional thinning factor (>1 to get fewer samples)
        :param max_samples: optional parameter to thin to get a specified mean maximum number of samples
        :return: array of sample indices
        """
        if max_samples is None:
            thin = thin or 1
        else:
            if thin is not None:
                raise WeightedSampleError("Cannot set thin and max_samples")
            thin = max(1, self.norm / np.max(self.weights) / max_samples)
        random_state = np.random.default_rng(random_state)
        max_weight = np.max(self.weights)
        rand = random_state.random(self.numrows)
        return np.nonzero(rand <= self.weights / (max_weight * thin))[0]

    def thin(self, factor: int):
        """
        Thin the samples by the given factor, giving set of samples with unit weight

        :param factor: The factor to thin by
        """
        thin_ix = self.thin_indices(factor)
        self.setSamples(
            self.samples[thin_ix, :],
            loglikes=None if self.loglikes is None else self.loglikes[thin_ix],
            min_weight_ratio=-1,
        )

    def weighted_thin(self, factor: int):
        """
        Thin the samples by the given factor, preserving the weights (not all set to 1).

        :param factor: The (integer) factor to thin by
        """
        unique, counts = self.thin_indices_and_weights(factor, self.weights)
        self.setSamples(
            self.samples[unique, :],
            loglikes=None if self.loglikes is None else self.loglikes[unique],
            weights=counts,
            min_weight_ratio=-1,
        )

    def filter(self, where):
        """
        Filter the stored samples to keep only samples matching filter

        :param where: list of sample indices to keep, or boolean array filter (e.g. x>5 to keep only samples where x>5)
        """
        self.setSamples(
            self.samples[where, :],
            self.weights[where],
            None if self.loglikes is None else self.loglikes[where],
            min_weight_ratio=-1,
        )

    def reweightAddingLogLikes(self, logLikes):
        """
        Importance sample the samples, by adding logLike (array of -log(likelihood values)) to the currently
        stored likelihoods, and re-weighting accordingly, e.g. for adding a new data constraint.

        :param logLikes: array of -log(likelihood) for each sample to adjust
        """
        scale = np.min(logLikes)
        if self.loglikes is not None:
            self.loglikes = self.loglikes + logLikes
        # not in place, as arrays may be shared with the caller
        self.weights = self.weights * np.exp(-(logLikes - scale))
        self._weightsChanged()

    def cool(self, cool: float):
        """
        Cools the samples, i.e. multiplies log likelihoods by cool factor and re-weights accordingly

        :param cool: cool factor
        """
        if self.loglikes is None:
            raise WeightedSampleError("Samples have no likelihood values, required to cool")
        MaxL = np.min(self.loglikes)
        newL = self.loglikes * cool
        self.weights = self.weights * np.exp(-(newL - self.loglikes) - (MaxL * (1 - cool)))
        self.loglikes = newL
        self._weightsChanged()

    def deleteZeros(self):
        """
        Removes samples with zero weight

        """
        self.filter(self.weights > 0)

    def setMinWeightRatio(self, min_weight_ratio=1e-30):
        """
        Removes samples with weight less than min_weight_ratio times the maximum weight

        :param min_weight_ratio: minimum ratio to max to exclude
        """
        if self.weights is not None and min_weight_ratio >= 0:
            max_weight = np.max(self.weights)
            min_weight = np.min(self.weights)
            if min_weight < max_weight * min_weight_ratio:
                self.filter(self.weights > max_weight * min_weight_ratio)

    def _getFixedParams(self):
        fixed = []
        values = []
        for i in range(self.samples.shape[1]):
            if np.isclose(self.samples[0, i], self.samples[-1, i], equal_nan=True):
                mean = np.average(self.samples[:, i])
                if np.allclose(self.samples[:, i], mean, rtol=1e-12, atol=0, equal_nan=True):
                    fixed.append(i)
                    values.append(mean)
        return fixed, values

    def deleteFixedParams(self):
        """
        Removes parameters that do not vary (are the same in all samples).
        This includes parameters that are all NaN.

        :return: tuple (list of fixed parameter indices that were removed, fixed values)
        """
        fixed, values = self._getFixedParams()
        self.changeSamples(np.delete(self.samples, fixed, 1))
        return fixed, values

    def removeBurn(self, remove=0.3):
        """
        removes burn in from the start of the samples

        :param remove: fraction of samples to remove, or if int >1, the number of sample rows to remove
        """
        if remove >= 1:
            ix = int(remove)
        else:
            ix = round(self.numrows * remove)
        if self.weights is not None:
            self.weights = self.weights[ix:]
        if self.loglikes is not None:
            self.loglikes = self.loglikes[ix:]
        self.changeSamples(self.samples[ix:, :])

    def saveAsText(self, root, chain_index=None, make_dirs=False):
        """
        Saves the samples as text files

        :param root: The root name to use
        :param chain_index: Optional index to be used for the samples' filename, zero based, e.g. for saving
                            one of multiple chains
        :param make_dirs: True if this should create the directories if necessary.
        """
        if self.loglikes is not None:
            loglikes = self.loglikes
        else:
            loglikes = np.zeros(self.numrows)
        if make_dirs and not os.path.exists(os.path.dirname(root)):
            os.makedirs(os.path.dirname(root))
        root = root.removesuffix(".txt")
        # noinspection PyTypeChecker
        np.savetxt(
            root + ("" if chain_index is None else "_" + str(chain_index + 1)) + ".txt",
            np.hstack((self.weights.reshape(-1, 1), loglikes.reshape(-1, 1), self.samples)),
            fmt=self.precision,
        )

    def __getitem__(self, item):
        return self._makeParamvec(item)


# noinspection PyAttributeOutsideInit
class Chains(WeightedSamples):
    """
    Holds one or more sets of weighted samples, for example a set of MCMC chains.
    Inherits from :class:`~.chains.WeightedSamples`, also adding parameter names and labels

    :ivar paramNames: a :class:`~.paramnames.ParamNames` instance holding the parameter names and labels
    """

    def __init__(
        self,
        root=None,
        jobItem=None,
        paramNamesFile=None,
        names=None,
        labels=None,
        renames=None,
        sampler=None,
        **kwargs,
    ):
        """

        :param root: optional root name for files
        :param jobItem: optional jobItem for parameter grid item. Should have jobItem.chainRoot and jobItem.batchPath
        :param paramNamesFile: optional filename of a .paramnames files that holds parameter names
        :param names: optional list of names for the parameters
        :param labels: optional list of latex labels for the parameters
        :param renames: optional dictionary of parameter aliases
        :param sampler: string describing the type of samples (default :mcmc); if "nested" or "uncorrelated"
              the effective number of samples is calculated using uncorrelated approximation
        :param kwargs: extra options for :class:`~.chains.WeightedSamples`'s constructor

        """

        self.chains = None
        self.chain_offsets = None
        super().__init__(**kwargs)
        self.jobItem = jobItem
        self.ignore_lines = float(kwargs.get("ignore_rows", 0))
        self.root = root
        if not paramNamesFile and root:
            if os.path.exists(root + ".paramnames"):
                paramNamesFile = root + ".paramnames"
            else:
                paramNamesFile = cobaya_interface.cobaya_params_file(root)
        self.setParamNames(paramNamesFile or names)
        if labels is not None:
            self.paramNames.setLabels(labels)
        if renames is not None:
            self.updateRenames(renames)
        # Sampler that generated the chain -- assume "mcmc"
        if isinstance(sampler, str):
            self.setSampler(sampler)
        else:
            self.sampler = "mcmc"

    def setSampler(self, sampler):
        sampler = sampler.lower()
        if sampler not in ["mcmc", "nested", "uncorrelated"]:
            warn(f"Unknown sampler type {sampler}. Assuming MCMC.")
            sampler = "mcmc"
        self.sampler = sampler

    def setParamNames(self, names=None):
        """
        Sets the names of the params.

        :param names: Either a :class:`~.paramnames.ParamNames` object, the name of a .paramnames file to load, a list
                      of name strings, otherwise use default names (param1, param2...).
        """
        self.paramNames = None
        if isinstance(names, ParamNames):
            self.paramNames = deepcopy(names)
        elif isinstance(names, str):
            self.paramNames = ParamNames(names)
        elif names is not None:
            self.paramNames = ParamNames(names=names)
        elif self.samples is not None:
            self.paramNames = ParamNames(default=self.n)
        if self.paramNames:
            self._getParamIndices()
        self.needs_update = True

    def filter(self, where):
        """
        Filter the stored samples to keep only samples matching filter

        :param where: list of sample indices to keep, or boolean array filter (e.g. x>5 to keep only samples where x>5)
        """

        if self.chains is None:
            self._updateChainOffsets(where)
            super().filter(where)
        else:
            raise ValueError("chains are separated, makeSingle first or call filter on individual chains")

    def setSamples(self, samples, weights=None, loglikes=None, min_weight_ratio=None):
        super().setSamples(samples, weights, loglikes, min_weight_ratio)
        if samples is not None and self.chain_offsets is not None and self.chain_offsets[-1] != self.numrows:
            # replaced by samples not corresponding to the original chains
            self.chain_offsets = None

    def removeBurn(self, remove=0.3):
        """
        removes burn in from the start of the samples

        :param remove: fraction of samples to remove, or if int >1, the number of sample rows to remove
        """
        if self.samples is not None:
            self._updateChainOffsets(slice(int(remove) if remove >= 1 else round(self.numrows * remove), None))
        super().removeBurn(remove)

    def _updateChainOffsets(self, where):
        # update chain_offsets to be able to correctly split back into separate chains if needed after
        # keeping samples selected by where (boolean array or indices)
        if self.chain_offsets is None:
            return
        if self.chain_offsets[-1] != len(self.samples):
            # samples have been replaced
            self.chain_offsets = None
            return
        rows = np.arange(self.chain_offsets[-1])[where]
        if np.all(rows[1:] >= rows[:-1]):
            self.chain_offsets = np.searchsorted(rows, self.chain_offsets)
        else:
            # samples no longer ordered by chain
            self.chain_offsets = None

    def thin(self, factor: int):
        """
        Thin the samples by the given factor, giving set of samples with unit weight

        :param factor: The factor to thin by
        """
        if self.samples is None:
            raise ValueError("chains are separated, makeSingle first or call thin on individual chains")
        thin_ix = self.thin_indices(factor)
        self._updateChainOffsets(thin_ix)
        super().thin(factor)

    def weighted_thin(self, factor: int):
        """
        Thin the samples by the given factor, giving (in general) non-unit integer weights.
        This function also preserves separate chains.

        :param factor: The (integer) factor to thin by
        """
        if not self.chains and self.chain_offsets is None:
            return super().weighted_thin(factor)
        has_chains = self.chains
        chains = self.getSeparateChains()
        for chain in chains:
            chain.weighted_thin(factor)
        self.chains = chains
        if not has_chains:
            self.makeSingle()
        self.needs_update = True

    def getParamNames(self):
        """
        Get :class:`~.paramnames.ParamNames` object with names for the parameters

        :return: :class:`~.paramnames.ParamNames` object giving parameter names and labels
        """
        return self.paramNames

    def _getParamIndices(self):
        """
        Gets the indices of the params.

        :return: A dict mapping the param name to the parameter index.
        """
        if self.samples is not None and len(self.paramNames.names) != self.n:
            raise WeightedSampleError(
                f"paramNames size ({len(self.paramNames.names)}) does not match number of "
                f"parameters in samples ({self.n})"
            )
        index = {}
        for i, name in enumerate(self.paramNames.names):
            index[name.name] = i
        self.index = index
        return self.index

    def _parAndNumber(self, name):
        """
        Get index and ParamInfo for a name or index

        :param name: name or parameter index
        :return: index, ParamInfo instance
        """
        if isinstance(name, ParamInfo):
            name = name.name
        if isinstance(name, str):
            name = self.index.get(name, None)
            if name is None:
                return None, None
        if isinstance(name, _int_types):
            return name, self.paramNames.names[name]
        raise ParamError(f"Unknown parameter type {name}")

    def getRenames(self):
        """
        Gets dictionary of renames known to each parameter.
        """
        return self.paramNames.getRenames()

    def updateRenames(self, renames):
        """
        Updates the renames known to each parameter with the given dictionary of renames.
        """
        self.paramNames.updateRenames(renames)

    def setParams(self, obj):
        """
        Adds array variables obj.name1, obj.name2 etc., where
        obj.name1 is the vector of samples with name 'name1'

        if a parameter name is of the form aa.bb.cc, it makes subobjects so that you can reference obj.aa.bb.cc.
        If aa.bb and aa are both parameter names, then aa becomes obj.aa.value.

        :param obj: The object instance to add the parameter vectors variables
        :return: The obj after alterations.
        """
        for second in [False, True]:
            for i, name in enumerate(self.paramNames.names):
                path = name.name.split(".")
                ob = obj
                for p in path[:-1]:
                    if not hasattr(ob, p):
                        setattr(ob, p, ParSamples())
                    ob = getattr(ob, p)
                if second:
                    if isinstance(getattr(ob, path[-1], None), ParSamples):
                        getattr(ob, path[-1]).value = self.samples[:, i]
                    else:
                        setattr(ob, path[-1], self.samples[:, i])

        return obj

    def getParams(self):
        """
        Creates a :class:`~.chains.ParSamples` object, with variables giving vectors for all the parameters,
        for example samples.getParams().name1 would be the vector of samples with name 'name1'

        :return: A :class:`~.chains.ParSamples` object containing all the parameter vectors, with attributes
                given by the parameter names
        """
        pars = ParSamples()
        self.setParams(pars)
        return pars

    def getParamSampleDict(self, ix, want_derived=True):
        """
        Returns a dictionary of parameter values for sample number ix

        :param ix: sample index
        :param want_derived: include derived parameters
        :return: dictionary of parameter values
        """
        res = {}
        res["weight"] = self.weights[ix]
        if self.loglikes is not None:
            res["loglike"] = self.loglikes[ix]
        for i, name in enumerate(self.paramNames.names):
            if want_derived or not name.isDerived:
                res[name.name] = self.samples[ix, i]
        return res

    def _makeParamvec(self, par):
        if self.needs_update:
            self.updateBaseStatistics()
        if isinstance(par, ParamInfo):
            par = par.name
        if isinstance(par, str):
            index = self.index.get(par)
            if index is not None:
                return self.samples[:, index]
            if par == "weight":
                return self.weights
            elif par == "loglike":
                return self.loglikes
            else:
                raise ParamError(f"Unknown parameter {par}")
        return super()._makeParamvec(par)

    def updateChainBaseStatistics(self):
        # old name, use updateBaseStatistics
        return self.updateBaseStatistics()

    def updateBaseStatistics(self):
        """
        Updates basic computed statistics for this chain, e.g. after any changes to the samples or weights

        :return: self after updating statistics.
        """
        self.setMeans()
        self.getVars()
        self.mean_mult = self.norm / self.numrows
        self.max_mult = np.max(self.weights)
        self._getParamIndices()
        self.needs_update = False
        return self

    def addDerived(self, paramVec, name, **kwargs):
        """
        Adds a new parameter

        :param paramVec: The vector of parameter values to add.
        :param name: The name for the new parameter
        :param kwargs: arguments for paramnames' :func:`.paramnames.ParamList.addDerived`
        :return: The added parameter's :class:`~.paramnames.ParamInfo` object
        """
        if self.paramNames.parWithName(name):
            raise ValueError(f"Parameter with name {name} already exists")
        self.changeSamples(np.c_[self.samples, paramVec])
        return self.paramNames.addDerived(name, **kwargs)

    def loadChains(self, root, files_or_samples: Sequence, weights=None, loglikes=None, ignore_lines=None):
        """
        Loads chains from files.

        :param root: Root name
        :param files_or_samples: list of file names or list of arrays of samples, or single array of samples
        :param weights: if loading from arrays of samples, corresponding list of arrays of weights
        :param loglikes: if loading from arrays of samples, corresponding list of arrays of -log(posterior)
        :param ignore_lines: Amount of lines at the start of the file to ignore, None not to ignore any
        :return: True if loaded successfully, False if none loaded
        """
        self.chains = []
        self.chain_offsets = None
        self.samples = None
        self.weights = None
        self.loglikes = None
        if ignore_lines is None:
            ignore_lines = self.ignore_lines
        WSkwargs = {"ignore_rows": ignore_lines, "min_weight_ratio": self.min_weight_ratio}
        if hasattr(files_or_samples, "__len__") and not len(files_or_samples) or files_or_samples is None:
            raise ValueError("files_or_samples empty in loadChains")
        if isinstance(files_or_samples, str) or isinstance(files_or_samples[0], str):
            # From files
            if weights is not None or loglikes is not None:
                raise ValueError("weights and loglikes not needed reading from file")
            if isinstance(files_or_samples, str):
                files_or_samples = [files_or_samples]
            self.name_tag = self.name_tag or os.path.basename(root)
            for fname in files_or_samples:
                print_load_line(fname)
                try:
                    self.chains.append(
                        WeightedSamples(fname, files_are_chains=getattr(self, "files_are_chains", True), **WSkwargs)
                    )
                except WeightedSampleError:
                    print_load_line(f"Ignored file {fname} (likely empty)")
            nchains = len(self.chains)
            if not nchains:
                raise WeightedSampleError("loadChains - no chains found for " + root)
        else:
            # From arrays
            def array_dimension(a):
                # Dimension for numpy or list/tuple arrays, not very safe (does not work if string elements)
                d = 0
                while True:
                    try:
                        a = a[0]
                        d += 1
                    except (TypeError, IndexError):
                        return d

            dim = array_dimension(files_or_samples)
            if dim in [1, 2]:
                self.chains = None
                self.setSamples(
                    slice_or_none(files_or_samples, ignore_lines),
                    slice_or_none(weights, ignore_lines),
                    slice_or_none(loglikes, ignore_lines),
                    self.min_weight_ratio,
                )
                if self.paramNames is None:
                    self.paramNames = ParamNames(default=self.n)
                nchains = 1
            elif dim == 3:
                for i, samples_i in enumerate(files_or_samples):
                    self.chains.append(
                        WeightedSamples(
                            samples=samples_i,
                            loglikes=None if loglikes is None else loglikes[i],
                            weights=None if weights is None else weights[i],
                            **WSkwargs,
                        )
                    )
                if self.paramNames is None:
                    self.paramNames = ParamNames(default=self.chains[0].n)
                nchains = len(self.chains)
            else:
                raise ValueError("samples or files must be an array of samples, or a list of arrays or files")
        self._weightsChanged()
        return nchains > 0

    def getGelmanRubinEigenvalues(self, nparam=None, chainlist=None):
        """
        Assess convergence using var(mean)/mean(var) in the orthogonalized parameters
        c.f. Brooks and Gelman 1997.

        :param nparam: The number of parameters (starting at first), by default uses all of them
        :param chainlist: list of :class:`~.chains.WeightedSamples`, the samples to use.
                          Defaults to all the separate chains in this instance.
        :return: array of  var(mean)/mean(var) for orthogonalized parameters
        """
        if chainlist is None:
            chainlist = self.getSeparateChains()
        nparam = nparam or self.paramNames.numNonDerived()
        meanscov = np.zeros((nparam, nparam))
        means = self.getMeans()[:nparam]
        meancov = np.zeros(meanscov.shape)
        for chain in chainlist:
            diff = chain.getMeans()[:nparam] - means
            meanscov += np.outer(diff, diff)
            meancov += chain.getCov(nparam)
        meanscov /= len(chainlist) - 1
        meancov /= len(chainlist)
        w, U = np.linalg.eigh(meancov)
        if np.min(w) > 0:
            U /= np.sqrt(w)
            D = np.linalg.eigvalsh(np.dot(U.T, meanscov).dot(U))
            return D
        else:
            return None

    def getGelmanRubin(self, nparam=None, chainlist=None):
        """
        Assess the convergence using the maximum var(mean)/mean(var) of orthogonalized parameters
        c.f. Brooks and Gelman 1997.

        :param nparam: The number of parameters, by default uses all
        :param chainlist: list of :class:`~.chains.WeightedSamples`, the samples to use. Defaults to all the
                          separate chains in this instance.
        :return: The worst var(mean)/mean(var) for orthogonalized parameters. Should be <<1 for good convergence.
        """
        return np.max(self.getGelmanRubinEigenvalues(nparam, chainlist))

    def makeSingle(self):
        """
        Combines separate chains into one samples array, so self.samples has all the samples
        and this instance can then be used as a general :class:`~.chains.WeightedSamples` instance.

        :return: self
        """
        if not self.chains:
            raise ValueError("There are no separated chains for makeSingle()")
        self.chain_offsets = np.cumsum(np.array([0] + [chain.samples.shape[0] for chain in self.chains]))
        weights = None if self.chains[0].weights is None else np.hstack([chain.weights for chain in self.chains])
        loglikes = None if self.chains[0].loglikes is None else np.hstack([chain.loglikes for chain in self.chains])
        self.setSamples(np.vstack([chain.samples for chain in self.chains]), weights, loglikes, min_weight_ratio=-1)
        self.chains = None
        self.needs_update = True
        return self

    def getSeparateChains(self) -> list["WeightedSamples"]:
        """
        Gets a list of samples for separate chains.
        If the chains have already been combined, uses the stored sample offsets to reconstruct the array
        (generally no array copying)

        :return: The list of :class:`~.chains.WeightedSamples` for each chain.
        """
        if self.chains is not None:
            return self.chains
        chainlist = []
        if self.chain_offsets is None:
            raise WeightedSampleError("Samples were not combined from separate chains")
        else:
            for off1, off2 in zip(self.chain_offsets[:-1], self.chain_offsets[1:]):
                if off1 == off2:
                    # no samples left, e.g. after filtering
                    continue
                chainlist.append(
                    WeightedSamples(
                        samples=self.samples[off1:off2],
                        weights=self.weights[off1:off2],
                        loglikes=slice_or_none(self.loglikes, off1, off2),
                    )
                )
        return chainlist

    def removeBurnFraction(self, ignore_frac):
        """
        Remove a fraction of the samples as burn in

        :param ignore_frac: fraction of sample points to remove from the start of the samples, or each chain
                            if not combined
        """
        if self.samples is not None:
            if self.chain_offsets is not None:
                # remove from the start of each of the combined chains
                keep = np.zeros(self.numrows, dtype=bool)
                for off1, off2 in zip(self.chain_offsets[:-1], self.chain_offsets[1:]):
                    num = int(ignore_frac) if ignore_frac >= 1 else round((off2 - off1) * ignore_frac)
                    keep[off1 + num : off2] = True
                self.filter(keep)
            else:
                self.removeBurn(ignore_frac)
            self.chains = None
            self.needs_update = True
        else:
            for chain in self.chains:
                chain.removeBurn(ignore_frac)

    def deleteFixedParams(self):
        """
        Delete parameters that are fixed (the same value in all samples).
        This includes parameters that are all NaN.
        """
        if self.samples is not None:
            fixed, values = super().deleteFixedParams()
            self.chains = None
        else:
            # only delete parameters fixed to the same value in all chains
            fixed_values = [dict(zip(*chain._getFixedParams())) for chain in self.chains]
            fixed = [
                i
                for i, value in fixed_values[0].items()
                if all(
                    i in chain_fixed and np.isclose(chain_fixed[i], value, rtol=1e-12, atol=0, equal_nan=True)
                    for chain_fixed in fixed_values[1:]
                )
            ]
            values = [fixed_values[0][i] for i in fixed]
            for chain in self.chains:
                chain.changeSamples(np.delete(chain.samples, fixed, 1))
        if hasattr(self, "ranges"):
            for ix, value in zip(fixed, values):
                self.ranges.setFixed(self.paramNames.names[ix].name, value)
        self.paramNames.deleteIndices(fixed)
        self._getParamIndices()

    def saveAsText(self, root, chain_index=None, make_dirs=False):
        """
        Saves the samples as text files, including parameter names as .paramnames file.

        :param root: The root name to use
        :param chain_index: Optional index to be used for the filename, zero based, e.g. for saving one
                            of multiple chains
        :param make_dirs: True if this should (recursively) create the directory if it doesn't exist
        """
        super().saveAsText(root, chain_index, make_dirs)
        if not chain_index:
            self.saveTextMetadata(root)

    def saveTextMetadata(self, root):
        """
        Saves metadata about the samples to text files with given file root

        :param root: root file name
        """
        self.paramNames.saveAsText(root + ".paramnames")

    def savePickle(self, filename):
        """
        Save the current object to a file in pickle format

        :param filename: The file to write to
        """

        with open(filename, "wb") as output:
            pickle.dump(self, output, pickle.HIGHEST_PROTOCOL)
