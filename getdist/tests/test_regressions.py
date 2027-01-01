import os
import pickle
import tempfile
import unittest
import unittest.mock

import numpy as np

from getdist import IniFile, chains, loadMCSamples
from getdist.chains import WeightedSamples, chainFiles, findChainFileRoot
from getdist.cobaya_interface import get_burn_removed, get_info_params, get_sampler_temperature, get_sampler_type
from getdist.convolve import convolve1D_periodic, convolve2D, convolveFFTn, convolveGaussianDCT
from getdist.covmat import CovMat
from getdist.densities import getContourLevels
from getdist.kde_bandwidth import (
    KDEError,
    boundary_difference_variance_factors,
    fit_truncated_gaussian,
    multiplicative_bias_variance_factor,
    shrink_to_model,
)
from getdist.mcsamples import MCSamples
from getdist.paramnames import ParamInfo
from getdist.types import BestFit, NumberFormatter, ResultTable
from getdist.yaml_tools import yaml_load


class SamplesTest(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(1).normal(size=(1000, 3))
        self.loglikes = self.x[:, 0] ** 2 / 2
        self.names = ["a", "b.c", "d"]
        details = chains.print_load_details
        self.addCleanup(setattr, chains, "print_load_details", details)
        chains.print_load_details = False

    def two_chains(self, loglikes=True):
        logs = [self.loglikes[:500], self.loglikes[500:]] if loglikes else None
        return MCSamples(samples=[self.x[:500], self.x[500:]], loglikes=logs, names=self.names)

    def test_inputs_not_modified(self):
        weights = np.ones(1000)
        settings = {"smooth_scale_1D": 0.3}
        loglikes = self.loglikes.copy()
        samples = MCSamples(samples=self.x, weights=weights, loglikes=loglikes, settings=settings, ignore_rows=0.3)
        self.assertEqual(samples.numrows, 700)
        self.assertEqual(settings, {"smooth_scale_1D": 0.3})
        samples = MCSamples(samples=self.x, weights=weights, loglikes=loglikes)
        samples.reweightAddingLogLikes(self.x[:, 1] ** 2)
        samples.cool(2)
        np.testing.assert_array_equal(weights, 1)
        np.testing.assert_array_equal(loglikes, self.loglikes)

    def test_ignore_rows_fraction(self):
        self.assertEqual(WeightedSamples(samples=self.x, ignore_rows=0.3).numrows, 700)
        self.assertEqual(WeightedSamples(samples=list(self.x.T), ignore_rows=0.3).numrows, 700)
        self.assertEqual(WeightedSamples(samples=self.x, ignore_rows=20).numrows, 980)

    def test_separate_chains_tracked(self):
        self.assertLess(self.two_chains(loglikes=False).getGelmanRubin(), 0.1)

        def lengths(samples):
            return [chain.numrows for chain in samples.getSeparateChains()]

        samples = self.two_chains()
        samples.removeBurnFraction(0.3)
        self.assertEqual(lengths(samples), [350, 350])
        np.testing.assert_array_equal(samples.samples, np.vstack([self.x[150:500], self.x[650:]]))
        samples = self.two_chains()
        samples.filter(np.arange(100, 1000, 10))
        self.assertEqual(lengths(samples), [40, 50])
        samples = self.two_chains()
        samples.filter(self.x[:, 0] > 0)
        self.assertEqual(lengths(samples), [np.sum(self.x[:500, 0] > 0), np.sum(self.x[500:, 0] > 0)])
        samples = self.two_chains()
        samples.thin(5)
        self.assertEqual(sum(lengths(samples)), samples.numrows)

        for remove, expected in [(0.1, [400, 500]), (600, [400])]:
            samples = self.two_chains()
            samples.removeBurn(remove)
            self.assertEqual(lengths(samples), expected)
            samples.filter(samples.samples[:, 0] > 0)
            self.assertEqual(sum(lengths(samples)), samples.numrows)
        # replacing samples, including automatically filtering small weights
        samples = self.two_chains()
        weights = np.ones(150)
        weights[3] = 0
        samples.setSamples(self.x[:150], weights)
        self.assertEqual(samples.numrows, 149)
        self.assertIsNone(samples.chain_offsets)

    def test_params_fixed_in_one_chain(self):
        stuck = self.x[:500].copy()
        stuck[:, 2] = 0.5
        samples = MCSamples(samples=[stuck, self.x[500:]], names=self.names)
        self.assertEqual(samples.paramNames.list(), self.names)
        fixed = self.x.copy()
        fixed[:, 2] = 0.5
        samples = MCSamples(samples=[fixed[:500], fixed[500:]], names=self.names)
        self.assertEqual(samples.paramNames.list(), self.names[:2])
        self.assertEqual(samples.ranges.fixedValue("d"), 0.5)
        fixed[500:, 2] = 1.5
        samples = MCSamples(samples=[fixed[:500], fixed[500:]], names=self.names)
        with np.errstate(all="raise"):
            self.assertIn("---", samples.getConvergeTests())
        # same value in all chains, with statistics not updated after filtering
        repeated = self.x.copy()
        repeated[:, 2] = np.where(np.arange(1000) % 5, 0.5, 2)
        samples = MCSamples(samples=[repeated[:500], repeated[500:]], names=self.names)
        samples.filter(samples.samples[:, 2] == 0.5)
        mean_var = samples.getConvergeTests(what=["MeanVar"])
        self.assertIn("nan", mean_var)
        self.assertNotIn("inf", mean_var)

    def test_statistics(self):
        samples = MCSamples(samples=self.x, weights=np.arange(1.0, 1001), names=self.names)
        np.testing.assert_allclose(samples.getCov(), np.cov(self.x.T, aweights=np.arange(1, 1001), ddof=0))
        where = self.x[:, 0] > 1
        np.testing.assert_allclose(samples.var([0, 1], where), [samples.var(0, where), samples.var(1, where)])
        self.assertTrue(MCSamples(samples=self.x, settings={"use_effective_samples_2D": True}).use_effective_samples_2D)
        self.assertFalse(
            MCSamples(samples=self.x, settings={"use_effective_samples_2D": False}).use_effective_samples_2D
        )
        numeric = MCSamples(samples=self.x, settings={"use_effective_samples_2D": 1})
        self.assertTrue(numeric.use_effective_samples_2D)
        # a trend is one long correlation, not independent samples
        self.assertLess(WeightedSamples(samples=np.linspace(0, 1, 10000)).getEffectiveSamples(0), 20)
        # but should not over-smooth densities of independent samples that happen to be ordered
        blocks = MCSamples(samples=np.r_[self.x[:500, 0] - 3, self.x[500:, 0] + 3], names=["x"])
        self.assertLess(blocks.get1DDensity("x").Prob(0), 0.15)
        self.assertEqual(len(samples.getCorrelatedVariable2DPlots()), 3)
        for num in (5, 8, 15, 25):
            self.assertGreater(MCSamples(samples=np.sort(self.x[:num], axis=0)).get1DDensity(0).P.max(), 0.99)

    def test_thin_indices(self):
        weights = np.random.default_rng(2).integers(0, 9, 500)
        single = np.repeat(np.arange(500), weights)
        for factor in range(1, 8):
            np.testing.assert_array_equal(
                WeightedSamples.thin_indices_single_samples(factor, weights), single[factor - 1 :: factor]
            )

    def test_stats_updated_after_filter(self):
        samples = MCSamples(samples=self.x, loglikes=self.loglikes, names=self.names)
        samples.getMargeStats()
        where = self.x[:, 0] > 1
        samples.filter(where)
        self.assertAlmostEqual(samples.getMargeStats().parWithName("a").mean, np.mean(self.x[where, 0]))
        samples.filter(samples.samples[:, 0] > 1.5)
        self.assertAlmostEqual(samples.getLikeStats().meanLogLike, np.mean(samples.loglikes))

    def test_dominant_weight(self):
        weights = np.ones(1000)
        weights[np.argmin(self.loglikes)] = 1e6
        samples = MCSamples(samples=self.x, loglikes=self.loglikes, weights=weights, names=self.names)
        self.assertAlmostEqual(samples.getLikeStats().parWithName("a").ND_limit_top[0], 0, 2)

    def test_best_sample_and_combine(self):
        samples = MCSamples(samples=self.x, loglikes=self.loglikes, names=self.names, ranges={"f": [1, 1]})
        samples.paramNames.names[2].isDerived = True
        best = samples.getParamBestFitDict(best_sample=True, want_derived=False, want_fixed=False)
        self.assertEqual(set(best), {"weight", "loglike", "a", "b.c"})
        other = MCSamples(samples=self.x[:, ::-1] + 1, names=self.names[::-1])
        combined = samples.getCombinedSamplesWithSamples(other)
        self.assertAlmostEqual(combined.mean("b.c"), np.mean(self.x[:, 1]) + 0.5)
        self.assertNotIn("loglike", other.getParamSampleDict(0))

    def test_pca(self):
        x = self.x + self.x[:, :1]
        text = MCSamples(samples=x, names=self.names).PCA(self.names)
        self.assertNotIn("j", text)

    def test_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            samples = MCSamples(samples=self.x, loglikes=self.loglikes, names=self.names)
            WeightedSamples(samples=self.x).saveAsText(os.path.join(tmp, "plain.txt"))
            self.assertEqual(os.listdir(tmp), ["plain.txt"])
            root = os.path.join(tmp, "a", "b", "chain")
            samples.saveAsText(root, make_dirs=True)
            self.assertEqual(findChainFileRoot(tmp, "b/chain"), root)
            old = os.getcwd()
            try:
                os.chdir(os.path.dirname(root))
                self.assertEqual(len(chainFiles("chain")), 1)
            finally:
                os.chdir(old)

            # cached samples must not remember settings from an earlier load
            loadMCSamples(root, settings={"smooth_scale_1D": 0.9, "limits[a]": "-1 1"})
            loaded = loadMCSamples(root)
            self.assertEqual((loaded.smooth_scale_1D, loaded.ranges.getLower("a")), (-1, None))
            self.assertEqual(loadMCSamples(root, settings={"limits[a]": "-1 1"}).ranges.getLower("a"), -1)
            try:
                os.chdir(tmp)
                loadMCSamples(os.path.join("a", "b", "chain"))
            finally:
                os.chdir(old)
            self.assertEqual(loadMCSamples(root).root, root)
            # including settings without default values
            loadMCSamples(root, no_cache=True)
            self.assertTrue(loadMCSamples(root, settings={"force_twotail": True, "num_bins_ND": 7}).force_twotail)
            samples = loadMCSamples(root)
            self.assertEqual((samples.force_twotail, samples.num_bins_ND), (False, 12))
            # including settings with the same name as methods
            loadMCSamples(root, no_cache=True)
            loadMCSamples(root, settings={"cool": 1})
            samples = loadMCSamples(root)
            self.assertIs(samples.cool.__self__, samples)
            loadMCSamples(root, no_cache=True)  # removes cache file

            thin_file = os.path.join(tmp, "thin.txt")
            samples.writeThinData(thin_file, np.array([10, 20]))
            thinned = np.loadtxt(thin_file)
            np.testing.assert_allclose(thinned[:, 2:], self.x[[10, 20]], rtol=1e-6)
            np.testing.assert_allclose(thinned[:, 1], self.loglikes[[10, 20]], rtol=1e-6)

            np.savetxt(root + ".txt", self.x)
            unweighted = MCSamples(root, files_are_chains=False)
            unweighted.loadChains(root, chainFiles(root))
            self.assertEqual(unweighted.makeSingle().samples.shape, (1000, 3))

    def test_command_line_burn_in(self):
        from getdist.command_line import getdist_command

        with tempfile.TemporaryDirectory() as tmp:
            root = os.path.join(tmp, "chain")
            MCSamples(samples=self.x, loglikes=self.loglikes, names=self.names).saveAsText(root)
            ini = IniFile({"ignore_rows": 100, "no_plots": True, "no_tests": True, "out_dir": tmp})
            ini.saveFile(os.path.join(tmp, "test.ini"))
            self.assertIn("using 900 rows", getdist_command([os.path.join(tmp, "test.ini"), root]))
            args = [os.path.join(tmp, "test.ini"), root, "--ignore_rows", "0.5"]
            self.assertIn("using 500 rows", getdist_command(args))

    def test_range_update(self):
        # cached parameter ranges should be updated if samples, weights or settings change
        x = np.random.default_rng(19).standard_normal((2000, 2))

        def assert_ranges(samples, samples2):
            for param in (0, 1):
                par, par2 = samples._initParamRanges(param), samples2._initParamRanges(param)
                for name in ("range_min", "range_max", "sigma_range"):
                    self.assertEqual(getattr(par, name), getattr(par2, name))

        samples = MCSamples(samples=x, names=["x", "y"], ignore_rows=0)
        before = samples.get1DDensity("x")
        samples.changeSamples(3 * x[:, ::-1])
        self.assertGreater(samples.get1DDensity("x").x[-1], 2 * before.x[-1])
        assert_ranges(
            samples, MCSamples(samples=3 * x[:, ::-1], names=["x", "y"], ignore_rows=0).updateBaseStatistics()
        )
        samples.filter(samples.samples[:, 0] > 0)
        samples.get2DDensity("x", "y")
        new = MCSamples(samples=3 * x[x[:, 1] > 0][:, ::-1], names=["x", "y"], ignore_rows=0)
        assert_ranges(samples, new.updateBaseStatistics())
        samples.reweightAddingLogLikes(samples.samples[:, 0])
        samples.get1DDensity("x")
        new.reweightAddingLogLikes(new.samples[:, 0])
        assert_ranges(samples, new.updateBaseStatistics())
        samples.updateSettings({"range_confidence": 0.1})
        self.assertLess(samples._initParamRanges(0).range_max, new._initParamRanges(0).range_max)


class NumericsTest(unittest.TestCase):
    def test_convolution_modes(self):
        random = np.random.default_rng(4)
        for shape, kernel_shape in (((40, 31), (7, 10)), ((9, 12), (21, 31)), ((33,), (8,)), ((6, 7, 9), (3, 4, 5))):
            x, kernel = random.random(shape), random.random(kernel_shape)
            full = np.zeros(np.add(shape, kernel_shape) - 1)
            for index, value in np.ndenumerate(kernel):
                full[tuple(slice(i, i + n) for i, n in zip(index, shape))] += value * x
            same = tuple(slice((k - 1) // 2, (k - 1) // 2 + n) for n, k in zip(shape, kernel_shape))
            expected = {"full": full, "same": full[same]}
            if np.all(np.greater_equal(shape, kernel_shape)):
                expected["valid"] = full[tuple(slice(k - 1, n) for n, k in zip(shape, kernel_shape))]
            for mode, result in expected.items():
                np.testing.assert_allclose(convolveFFTn(x, kernel, mode), result)

    def test_periodic_convolution(self):
        random = np.random.default_rng(3)
        x = random.random((12, 15))
        for shape in [(5, 7), (21, 31)]:
            kernel = random.random(shape)
            for periodic_x, periodic_y, mode in [
                (True, False, "periodic_x"),
                (False, True, "periodic_y"),
                (True, True, "periodic"),
            ]:
                # periodic axes have first and last (half-weight) bins at the same point
                data = x.copy()
                if periodic_x:
                    data[:, 0] += data[:, -1]
                    data = data[:, :-1]
                if periodic_y:
                    data[0] += data[-1]
                    data = data[:-1]
                expected = np.zeros(x.shape)
                for (i, j), value in np.ndenumerate(data):
                    for (ky, kx), k in np.ndenumerate(kernel):
                        iy, ix = i + ky - shape[0] // 2, j + kx - shape[1] // 2
                        if periodic_y:
                            iy %= data.shape[0]
                        if periodic_x:
                            ix %= data.shape[1]
                        if 0 <= iy < data.shape[0] and 0 <= ix < data.shape[1]:
                            expected[iy, ix] += value * k
                if periodic_x:
                    expected[:, -1] = expected[:, 0]
                if periodic_y:
                    expected[-1] = expected[0]
                np.testing.assert_allclose(convolve2D(x, kernel, mode), expected)
        self.assertEqual(convolveGaussianDCT(np.ones(100), 3.0).shape, (100,))
        # 1D, with kernels narrower and wider than the period
        x = np.random.default_rng(3).normal(size=12)
        wrapped = np.append(x[0] + x[-1], x[1:-1])
        for width in [3, 6, 15, 26]:
            kernel = np.arange(1.0, width + 1)
            expected = [
                sum(kernel[k] * wrapped[(i + width // 2 - k) % 11] for k in range(width)) for i in [*range(11), 0]
            ]
            np.testing.assert_allclose(convolve1D_periodic(x, kernel), expected)

    def test_contour_level_at_maximum(self):
        x = np.linspace(-6, 6, 61)
        for sigma in np.linspace(0.3, 2, 20):
            density = np.exp(-(x**2 + x[:, None] ** 2) / 2 / sigma**2)
            np.testing.assert_allclose(getContourLevels(density, [0]), [1])

    def test_one_periodic_axis_density(self):
        random = np.random.default_rng(4)
        x = np.c_[random.uniform(0, 1, 5000), random.exponential(size=5000)]
        samples = MCSamples(samples=x, names=["x", "y"], ranges={"x": [0, 1, True], "y": [0, None]})
        density = samples.get2DDensity("x", "y")
        # density at the lower limit of y must not leak to the other end
        self.assertLess(np.max(density.P[-10:]), 0.01)


class InterfaceTest(unittest.TestCase):
    def test_bool_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            fname = os.path.join(tmp, "test.ini")
            IniFile({"flags": [True, False]}).saveFile(fname)
            self.assertEqual(IniFile(fname).bool_list("flags"), [True, False])
        self.assertEqual(IniFile().bool_list("flags"), [])

    def test_yaml_is_safe(self):
        text = "a: !!python/object/apply:os.getpid []\nb: !!python/name:os.getpid\nc: !!python/tuple [1, 1e2]\n"
        self.assertEqual(yaml_load(text), {"a": None, "b": None, "c": (1, 100.0)})
        text = "a: !!python/list [1, 2]\nb: !!python/dict {x: 1}\nc: !!python/float 2.5\nd: !!python/long 5\n"
        self.assertEqual(yaml_load(text), {"a": [1, 2], "b": {"x": 1}, "c": 2.5, "d": 5})

    def test_cobaya(self):
        info = {
            "params": {"a": {"prior": [0, 1], "latex": "A"}, "b": None},
            "likelihood": {"l": None},
            "sampler": {"mcmc": None},
            "post": {"skip": 0.3, "add": {"params": {"a": {"latex": "B"}, "c": None}}},
        }
        self.assertEqual(get_sampler_type(info), "mcmc")
        self.assertEqual(get_burn_removed(info), 0.3)
        self.assertEqual(get_info_params(info)["a"], {"prior": [0, 1], "latex": "B"})
        expected = get_info_params({**info, "post": {}})
        for post in [None, {"add": None, "remove": None}, {"add": {"params": None, "likelihood": None}}]:
            self.assertEqual(get_info_params({**info, "post": post}), expected)
        self.assertEqual(info["params"]["a"]["latex"], "A")
        info["sampler"] = {"mcmc": {"temperature": 2}}
        self.assertEqual(get_sampler_temperature(info), 1)
        self.assertEqual(get_sampler_temperature({**info, "post": None}), 2)

    def test_asymmetric_limits_exponent(self):
        # the exponent comes from the limit furthest from zero, so is the same when the sign of a parameter is flipped
        for mean, upper, lower in [(1.13e-6, 7.4e-6, 9.7e-6), (9.3e-5, 2e-5, 3e-5)]:
            res, plus, minus, exponent = NumberFormatter().namesigFigs(mean, upper, -lower, sci=True)
            self.assertEqual(
                NumberFormatter().namesigFigs(-mean, lower, -upper, sci=True),
                ("-" + res, minus.replace("-", "+"), plus.replace("+", "-"), exponent),
            )
        self.assertEqual(NumberFormatter().namesigFigs(1.13e-6, 7.4e-6, -9.7e-6, sci=True), ("1.1", "+7.4", "-9.7", -6))

    def test_tables(self):
        samples = MCSamples(samples=np.random.default_rng(5).normal(size=(500, 2)), names=["a", "b"])
        text = ResultTable(1, samples, numFormatter=NumberFormatter(err_sf=5)).tableTex()
        self.assertNotEqual(text, ResultTable(1, samples).tableTex())
        for mean, err in [(1234, 15), (85, 12.3)]:
            res, plus, minus = NumberFormatter().namesigFigs(mean, err, err, wantSign=False)
            self.assertEqual(NumberFormatter().namesigFigs(-mean, err, err, wantSign=False), ("-" + res, plus, minus))
        with tempfile.TemporaryDirectory() as tmp:
            filename = os.path.join(tmp, "test.minimum")
            with open(filename, "w", encoding="utf-8") as f:
                f.write(" -log(Like) =  10.0\n\n   1   0.5   a   A\n\n")
            self.assertIn("0.5", ResultTable(1, BestFit(filename)).tableTex())
        cov = CovMat(matrix=np.diag([4.0, 9]), paramNames=["a", "b"])
        merged = cov.mergeCovmatWhereNew(CovMat(matrix=np.diag([4.0, 16]), paramNames=["a", "c"]))
        np.testing.assert_allclose(merged.correlation(), np.eye(3))


class EffectiveSamplesKDETest(unittest.TestCase):
    @staticmethod
    def _ar1(n, tau, dim=2):
        noise = np.random.default_rng(10).standard_normal((n, dim))
        rho = np.exp(-1 / tau)
        x = noise.copy()
        for i in range(1, n):
            x[i] = rho * x[i - 1] + np.sqrt(1 - rho**2) * noise[i]
        return x, rho

    def test_correlated(self):
        # for Gaussian samples with auto-correlation rho_k the expected pair weight is
        # u^{1+d/2} with u = h^2/(h^2 + 1 - rho_k)
        n = 40000
        x, rho = self._ar1(n, 20)
        samples = WeightedSamples(samples=x)
        rho_k = rho ** np.arange(1, 1000)
        for h in (0.1, 0.2, 0.4):
            for d in (1, 2):
                terms = (h**2 / (h**2 + 1 - rho_k)) ** (1 + d / 2) - (h**2 / (h**2 + 1)) ** (1 + d / 2)
                expected = n / (1 + 2 * np.sum(terms))
                if d == 1:
                    N_eff = samples.getEffectiveSamplesGaussianKDE(0, h=h)
                else:
                    N_eff = samples.getEffectiveSamplesGaussianKDE_2d(0, 1, h=h)
                self.assertAlmostEqual(N_eff / expected, 1, delta=0.15, msg=f"h={h}, d={d}")
        # not much affected by correlations on scales larger than the kernel, unlike error on the mean
        self.assertGreater(samples.getEffectiveSamplesGaussianKDE(0, h=0.1), 10 * samples.getEffectiveSamples(0))

    def test_duplicates(self):
        n = 5000
        x = np.random.default_rng(5).standard_normal((n, 2))
        weighted = WeightedSamples(samples=x, weights=np.ones(n) * 4)
        repeated = WeightedSamples(samples=np.repeat(x, 4, axis=0))
        for samples in (weighted, repeated):
            self.assertAlmostEqual(samples.getEffectiveSamplesGaussianKDE(0) / n, 1, delta=0.05)
            self.assertAlmostEqual(samples.getEffectiveSamplesGaussianKDE_2d(0, 1) / n, 1, delta=0.05)
        # if parameters change separately, only repeated in 2D if neither changes
        separate = np.repeat(x, 4, axis=0)
        separate[2:, 1] = separate[:-2, 1].copy()
        samples = WeightedSamples(samples=separate)
        self.assertAlmostEqual(samples.getEffectiveSamplesGaussianKDE(1) / n, 1, delta=0.05)
        self.assertGreater(samples.getEffectiveSamplesGaussianKDE_2d(0, 1), 1.3 * n)

    def test_edge_cases(self):
        for n in (2, 5, 30):
            x = np.random.default_rng(n).standard_normal((n, 2))
            samples = WeightedSamples(samples=x)
            for N_eff in (samples.getEffectiveSamplesGaussianKDE(0), samples.getEffectiveSamplesGaussianKDE_2d(0, 1)):
                self.assertTrue(0 < N_eff <= n * (1 + 1e-8))
        for const in (1, 0.1):
            samples = WeightedSamples(samples=np.full((5000, 1), const))
            self.assertAlmostEqual(samples.getEffectiveSamplesGaussianKDE(0), 5000)
        # an outlier should not affect the correlations of the other samples
        x = self._ar1(20000, 30)[0]
        N_eff = WeightedSamples(samples=x).getEffectiveSamplesGaussianKDE(0, scale=1)
        self.assertLess(N_eff, 7000)
        for outlier in (1e3, 1e5, 1e10):
            x[100, 0] = outlier
            samples = WeightedSamples(samples=x)
            self.assertAlmostEqual(samples.getEffectiveSamplesGaussianKDE(0, scale=1) / N_eff, 1, delta=0.05)
        # correlated weights with independent samples
        weights = np.exp(self._ar1(20000, 300)[0][:, 0])
        samples = WeightedSamples(samples=np.random.default_rng(3).standard_normal((20000, 2)), weights=weights)
        N_uncorr = np.sum(weights) ** 2 / np.sum(weights**2)
        self.assertAlmostEqual(samples.getEffectiveSamplesGaussianKDE(0) / N_uncorr, 1, delta=0.1)
        self.assertAlmostEqual(samples.getEffectiveSamplesGaussianKDE_2d(0, 1) / N_uncorr, 1, delta=0.1)

    def test_separated_modes(self):
        # correlations within each mode should determine the bandwidth, whatever the distance between them
        n = 20000
        x = self._ar1(n, 30)[0]
        mode = np.sign(self._ar1(n, 200)[0][:, 1:])
        for separation in (5, 20):
            samples = MCSamples(samples=x + separation * mode, names=["x", "y"], ignore_rows=0)
            parx, pary = (samples._initParamRanges(i) for i in range(2))
            N_eff = samples._get1DNeff(parx, 0), samples._get1DNeff(pary, 1)
            self.assertGreater(min(N_eff), 2500)
            density = samples.get2DDensity("x", "y")
            density.normalize()
            # should not be over-smoothed, so both peaks have close to correct height
            for sign in (-1, 1):
                height = np.mean(mode == sign) / (2 * np.pi)
                self.assertAlmostEqual(density.Prob(sign * separation, sign * separation) / height, 1, delta=0.2)

    def test_auto_bandwidth(self):
        n = 20000
        x, _ = self._ar1(n, 50, 1)
        samples = MCSamples(samples=x, names=["x"], ignore_rows=0)
        par = samples._initParamRanges(0)
        N_eff = samples._get1DNeff(par, 0)
        self.assertLess(N_eff, n / 4)
        self.assertGreater(N_eff, 5 * samples.getEffectiveSamples(0))
        # bandwidth used should be consistent with N_eff
        bins, _, binmin, binmax = samples._binSamples(samples.samples[:, 0], par, 1024)
        samples.getAutoBandwidth1D(np.bincount(bins, minlength=1024), par, 0, 0)
        consistent = samples.getEffectiveSamplesGaussianKDE(0, h=par.kde_h * (binmax - binmin), scale=1)
        self.assertAlmostEqual(N_eff / consistent, 1, delta=0.1)


class OptimizeBandwidthTest(unittest.TestCase):
    def test_variance_factor(self):
        k = np.linspace(0, 12, 20001)
        for order in range(3):
            kernel2 = (1 - (1 - np.exp(-(k**2) / 2)) ** (order + 1)) ** 2
            for dim, measure in ((1, 1 / np.pi), (2, k / (2 * np.pi))):
                expected = np.sum(kernel2 * measure) * k[1] - (kernel2[0] / np.pi * k[1] / 2 if dim == 1 else 0)
                self.assertAlmostEqual(multiplicative_bias_variance_factor(order, dim), expected, 6)

    def test_near_optimal(self):
        # default bandwidth should be close to the one that minimizes the actual average error
        x = np.linspace(-6, 6, 1000)
        scales = [0.6, 0.8, 1, 1.25, 1.6]

        def pdf(means, sigmas, weights):
            norm = np.sqrt(2 * np.pi)
            return sum(w * np.exp(-((x - m) ** 2) / 2 / s**2) / s / norm for m, s, w in zip(means, sigmas, weights))

        for params in (([0], [1], [1]), ([0, 1], [1, 0.4], [0.6, 0.4]), ([0, 1.5, 3], [1, 1, 1], [0.4, 0.2, 0.4])):
            true = pdf(*params)
            means, sigmas, weights = params
            errors = np.zeros(len(scales))
            rng = np.random.default_rng(3)
            for _ in range(12):
                mode = rng.choice(len(means), 3000, p=weights)
                values = np.array(means)[mode] + np.array(sigmas)[mode] * rng.standard_normal(3000)
                samples = MCSamples(samples=values, names=["x"], ignore_rows=0)
                for i, scale in enumerate(scales):
                    density = samples.get1DDensityGridData("x", smooth_scale_1D=-scale)
                    density.normalize()
                    errors[i] += np.sum((density.Prob(x) - true) ** 2)
            self.assertLess(errors[2], 1.1 * np.min(errors))

    def test_boundaries(self):
        x = np.abs(np.random.default_rng(6).standard_normal((3000, 2)))
        samples = MCSamples(samples=x, names=["x", "y"], ranges={"x": [0, None], "y": [0, None]}, ignore_rows=0)
        density = samples.get1DDensity("x")
        density.normalize()
        self.assertAlmostEqual(density.Prob(0.0), np.sqrt(2 / np.pi), delta=0.08)
        density = samples.get2DDensity("x", "y")
        density.normalize()
        self.assertAlmostEqual(density.Prob(0.3, 0.3), 2 / np.pi * np.exp(-0.09), delta=0.08)

    def test_flat(self):
        # wide optimal smoothing for uniform distributions should not be restricted to less than the rule of thumb
        x = np.random.default_rng(7).uniform(size=(2000, 2))
        samples = MCSamples(samples=x, names=["x", "y"], ranges={"x": [0, 1], "y": [0, 1]}, ignore_rows=0)
        density = samples.get1DDensity("x")
        self.assertGreater(np.min(density.P), 0.85)
        density = samples.get2DDensity("x", "y")
        self.assertGreater(np.min(density.P), 0.65)

    def test_matrix(self):
        # modes with different correlations, so correlation of all the samples is a poor choice for the kernel shape
        rng = np.random.default_rng(8)
        x = rng.standard_normal((6000, 2)) * 0.6
        x[:3000] += [1, -1]
        x[3000:] += [-1, 1]
        grid = np.linspace(-3.5, 3.5, 80)
        xgrid, ygrid = np.meshgrid(grid, grid)
        true = sum(np.exp(-((xgrid - m) ** 2 + (ygrid + m) ** 2) / 0.72) for m in (-1, 1)) / 2 / (2 * np.pi * 0.36)

        def bandwidth_and_density(params):
            samples = MCSamples(samples=x, names=["x", "y"], ignore_rows=0)
            matrices = []
            optimize = samples._optimizeBandwidth2D
            samples._optimizeBandwidth2D = lambda *args, **kwargs: (
                matrices.append(optimize(*args, **kwargs)) or matrices[-1]
            )
            density = samples.get2DDensity(*params)
            density.normalize()
            return matrices[0], density

        (hx, hy, corr), density = bandwidth_and_density(("x", "y"))
        self.assertLess(abs(corr), 0.4)
        P = np.array([density.Prob(grid, np.full_like(grid, y)) for y in grid])
        self.assertLess(np.sum((P - true) ** 2) / np.sum(true**2), 0.004)
        # should not depend much on the order of the parameters
        np.testing.assert_allclose(bandwidth_and_density(("y", "x"))[0], (hy, hx, corr), atol=0.1)

    def test_tight_correlation(self):
        # optimization uses sheared parameters, leaving a parameter with limits unchanged
        rng = np.random.default_rng(13)
        x = rng.standard_normal((6000, 2))
        x[:, 1] = 0.99 * x[:, 0] + np.sqrt(1 - 0.99**2) * x[:, 1]
        for x_min in (None, 0):
            x = x[x[:, 0] > (-np.inf if x_min is None else x_min)]
            samples = MCSamples(samples=x, names=["x", "y"], ranges={"x": [x_min, None]}, ignore_rows=0)
            for names in (("x", "y"), ("y", "x")):
                density = samples.get2DDensityGridData(*names)
                density.normalize()
                X, Y = np.meshgrid(density.x, density.y)
                if x_min is not None and names[0] == "y":
                    X = Y
                    Y = np.meshgrid(density.x, density.y)[0]
                true = np.exp(-(X**2 + Y**2 - 2 * 0.99 * X * Y) / 2 / (1 - 0.99**2))
                if x_min is not None:
                    true[X < x_min] = 0
                true /= density.integrate(true)
                self.assertLess(np.sum((density.P - true) ** 2) / np.sum(true**2), 0.01)

    def test_max_correlation(self):
        # kernel correlation limited by setting, even where that is far from optimal
        x = np.random.default_rng(14).standard_normal((3000, 2))
        x[:, 1] += 2 * x[:, 0]
        for max_corr in (0, 0.3, 0.85):
            samples = MCSamples(samples=x, names=["x", "y"], ignore_rows=0, settings={"max_corr_2D": max_corr})
            with unittest.mock.patch.object(samples, "_smooth2DBins", wraps=samples._smooth2DBins) as smooth:
                samples.get2DDensity("x", "y")
            corrs = [call.args[5] for call in smooth.call_args_list]
            self.assertLessEqual(np.max(np.abs(corrs)), max_corr + 1e-6)

        # tighter correlation than allowed for the kernel should not give extra smoothing across the degeneracy
        rng = np.random.default_rng(16)
        x = rng.standard_normal((5000, 2))
        for rho in (0.9985, -0.9985):
            y = rho * x[:, 0] + np.sqrt(1 - rho**2) * x[:, 1]
            samples = MCSamples(samples=np.c_[x[:, 0], y], names=["x", "y"], ignore_rows=0)
            density = samples.get2DDensity("x", "y")
            density.normalize()
            X, Y = np.meshgrid(density.x, density.y)
            true = np.exp(-(X**2 + Y**2 - 2 * rho * X * Y) / 2 / (1 - rho**2))
            true /= density.integrate(true)
            self.assertLess(np.sum((density.P - true) ** 2) / np.sum(true**2), 0.008)

    def test_narrow_peak(self):
        # minimum kernel width should not limit the resolution of features that are wider than the bins
        rng = np.random.default_rng(17)
        x = np.r_[rng.normal(0, 0.05, (25000, 2)), rng.normal(3, 1, (25000, 2))]
        samples = MCSamples(samples=x, names=["x", "y"], ignore_rows=0)
        density = samples.get2DDensity("x", "y")
        density.normalize()
        self.assertAlmostEqual(density.Prob(0, 0) * 4 * np.pi * 0.05**2, 1, delta=0.13)

    def test_edge_moments(self):
        # direct calculation for limits should agree with convolutions used for general mask functions
        x = np.random.default_rng(15).standard_normal((3000, 2))
        x[:, 1] += x[:, 0]
        ranges = {"none": [None, None], "lower": [-0.5, None], "upper": [None, 1], "both": [-1, 1.2]}
        for xrange in ranges.values():
            for yrange in ranges.values():
                keep = np.ones(len(x), dtype=bool)
                for col, (low, high) in enumerate((xrange, yrange)):
                    keep &= (x[:, col] > (-np.inf if low is None else low)) & (
                        x[:, col] < (np.inf if high is None else high)
                    )
                samples = MCSamples(samples=x[keep], names=["x", "y"], ranges={"x": xrange, "y": yrange}, ignore_rows=0)
                for scale in (0.15, 0.6):
                    for order in (0, 1):
                        kwargs = {
                            "smooth_scale_2D": scale,
                            "fine_bins_2D": 64,
                            "boundary_correction_order": order,
                        }
                        direct = samples.get2DDensityGridData("x", "y", **kwargs)
                        general = samples.get2DDensityGridData("x", "y", mask_function=lambda *_args: None, **kwargs)
                        np.testing.assert_allclose(direct.P, general.P, atol=1e-7)

    def test_mask_function(self):
        x = np.random.default_rng(9).standard_normal((4000, 2))
        x = x[x[:, 0] > x[:, 1]]
        calls = []

        def mask_function(minx, miny, stepx, stepy, mask):
            calls.append(1)
            xs = minx + np.arange(mask.shape[1]) * stepx
            ys = miny + np.arange(mask.shape[0]) * stepy
            mask[xs[np.newaxis, :] < ys[:, np.newaxis]] = 0

        samples = MCSamples(samples=x, names=["x", "y"], ignore_rows=0)
        density = samples.get2DDensityGridData("x", "y", mask_function=mask_function)
        self.assertLessEqual(len(calls), 3)
        density.normalize()
        self.assertAlmostEqual(density.Prob(0.3, 0.0), np.exp(-0.045) / np.pi, delta=0.05)
        self.assertAlmostEqual(density.Prob(-1.0, 1.0), 0)


class BoundaryShrinkageTest(unittest.TestCase):
    def test_truncated_gaussian_fit(self):
        x, y = np.linspace(0, 3, 60), np.linspace(-4, 4, 80)
        mask = np.ones((80, 60))
        mask[:, 0] = 0.5
        for mean in (-1, 0, 1):
            true = np.exp(-((x - mean) ** 2) / 2)
            fit, misfit = fit_truncated_gaussian(true * mask[0], mask[0])
            np.testing.assert_allclose(fit, true / np.max(true), atol=1e-4)
            self.assertLess(misfit, 1e-6)
            true = np.exp(-((x - mean) ** 2 + y[:, None] ** 2 - (x - mean) * y[:, None]) / 1.5)
            fit, misfit = fit_truncated_gaussian(true * mask, mask)
            np.testing.assert_allclose(fit, true / np.max(true), atol=1e-3)
            self.assertLess(misfit, 1e-6)
        with self.assertRaises(KDEError):
            fit_truncated_gaussian(np.eye(1, 20)[0], np.ones(20))

    def test_misfit_statistic(self):
        # should have unit mean for samples from a truncated Gaussian, much larger if clearly a different shape
        rng = np.random.default_rng(5)
        num, size = 1000, 60
        mask = np.ones(size)
        mask[0] = 0.5
        grid = np.linspace(0, 4, size)
        gauss = np.exp(-(grid**2) / 2) * mask
        mixture = (np.exp(-(grid**2) / 2) + np.exp(-((grid / 0.3) ** 2) / 2) / 0.3) * mask
        gauss2D = gauss[:, None] * np.exp(-((np.linspace(-4, 4, 50) - grid[:, None] / 2) ** 2) / 2)

        def get_mean(prob, mask):
            bins = rng.multinomial(num, prob.ravel() / np.sum(prob), 200).reshape((-1, *prob.shape))
            return num * np.mean([fit_truncated_gaussian(x.astype(float), mask)[1] for x in bins])

        self.assertAlmostEqual(get_mean(gauss, mask), 1, delta=0.35)
        self.assertAlmostEqual(get_mean(gauss2D, mask[:, None] * np.ones(50)), 1, delta=0.2)
        self.assertGreater(get_mean(mixture, mask), 3)

    def test_variance_factors(self):
        # compare with scatter between the estimates for uniform noise near an edge
        rng = np.random.default_rng(2)
        interior, edge = boundary_difference_variance_factors(1)
        num, size, h, N_eff = 200, 400, 20, 1e6
        par = ParamInfo(name="x")
        par.has_limits_bot = par.has_limits = True
        par.has_limits_top = True
        par.periodic = False
        widths = MCSamples._getEdgeWeights(par, size)
        mean = widths / np.sum(widths)
        total = 0
        for _ in range(num):
            bins = np.maximum(mean + np.sqrt(mean / N_eff) * rng.standard_normal(size), 0)
            diff = MCSamples._smooth1DBins(bins, par, h, 1, 1)[0] - MCSamples._smooth1DBins(bins, par, 1.5 * h, 0, 0)[0]
            total += np.sum(widths * diff**2) / num
        self.assertAlmostEqual(total / ((interior / h + 2 * edge / (size - 1)) / N_eff), 1, delta=0.15)
        # calculation should also be fast for high orders
        self.assertGreater(boundary_difference_variance_factors(8)[0], interior)

    def test_shrink_to_model(self):
        x = np.linspace(0, 5, 100)
        widths = np.ones(100)
        model = np.exp(-(x**2) / 2)
        density = model * (1 + 0.1 * np.cos(4 * x))
        density /= np.sum(density)
        # close to model if consistent, except in the tails
        ratio = shrink_to_model(density, model, widths, 1) / model
        self.assertLess(np.ptp(ratio[x < 1]) / ratio[0], 0.03)
        np.testing.assert_allclose(ratio[x > 4], (density / model)[x > 4], rtol=0.03)
        # unchanged if difference is not consistent with noise, or samples not consistent with the model
        np.testing.assert_allclose(shrink_to_model(density, model, widths, 1e-8), density, rtol=1e-3)
        np.testing.assert_allclose(shrink_to_model(density, model, widths, 1, misfit=100), density, rtol=1e-3)

    def test_shrinkage(self):
        rng = np.random.default_rng(10)
        grid = np.linspace(0, 4, 100)
        normals = np.abs(rng.standard_normal((10, 3000)))
        rayleigh = np.sqrt(rng.chisquare(2, (10, 3000)))

        def get_error(x, pdf, shrink):
            samples = MCSamples(samples=x, names=["x"], ranges={"x": [0, None]}, ignore_rows=0)
            density = samples.get1DDensityGridData("x", boundary_gaussian_shrinkage=shrink)
            density.normalize()
            return np.sum((density.Prob(grid) - pdf) ** 2)

        def get_ratio(sets, pdf):
            return sum(get_error(x, pdf, True) for x in sets) / sum(get_error(x, pdf, False) for x in sets)

        # less noise when consistent with truncated Gaussian, little effect if not
        self.assertLess(get_ratio(normals, np.sqrt(2 / np.pi) * np.exp(-(grid**2) / 2)), 0.8)
        self.assertLess(get_ratio(rayleigh, grid * np.exp(-(grid**2) / 2)), 1.1)

    def test_mean_likes(self):
        # shrunk density can be non-zero where there are no samples within the kernel width
        x = np.random.default_rng(18).exponential(size=30000)
        samples = MCSamples(samples=x, loglikes=x, names=["x"], ranges={"x": [0, None]}, ignore_rows=0)
        for shrink in (True, False):
            density = samples.get1DDensityGridData("x", meanlikes=True, boundary_gaussian_shrinkage=shrink)
            near = density.x < 4
            np.testing.assert_allclose(density.likes[near], np.exp(-density.x[near]), atol=0.05)
            self.assertTrue(np.all(np.isfinite(density.likes)))

    def test_old_pickle(self):
        # instances pickled by earlier versions do not have the setting
        x = np.abs(np.random.default_rng(12).standard_normal(1000))
        samples = MCSamples(samples=x, names=["x"], ranges={"x": [0, None]}, ignore_rows=0)
        del samples.boundary_gaussian_shrinkage
        samples = pickle.loads(pickle.dumps(samples))
        self.assertAlmostEqual(samples.get1DDensity("x").Prob(0.0), 1, delta=0.1)

    def test_shrinkage_2D(self):
        x = np.random.default_rng(11).standard_normal((4000, 2))
        x[:, 0] = np.abs(x[:, 0])
        samples = MCSamples(samples=x, names=["x", "y"], ranges={"x": [0, None]}, ignore_rows=0)
        errors = []
        for shrink in (True, False):
            density = samples.get2DDensityGridData("x", "y", boundary_gaussian_shrinkage=shrink)
            density.normalize()
            X, Y = np.meshgrid(density.x, density.y)
            errors.append(np.sum((density.P - np.exp(-(X**2 + Y**2) / 2) / np.pi) ** 2))
        self.assertLess(errors[0], 0.8 * errors[1])
