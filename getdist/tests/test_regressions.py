import os
import tempfile
import unittest

import numpy as np

from getdist import IniFile, chains, loadMCSamples
from getdist.chains import WeightedSamples, chainFiles, findChainFileRoot
from getdist.cobaya_interface import get_burn_removed, get_info_params, get_sampler_temperature, get_sampler_type
from getdist.convolve import convolve1D_periodic, convolve2D, convolveGaussianDCT
from getdist.covmat import CovMat
from getdist.densities import getContourLevels
from getdist.mcsamples import MCSamples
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


class NumericsTest(unittest.TestCase):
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
