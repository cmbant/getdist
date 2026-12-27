import io
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rcParams
from matplotlib.colors import to_rgb

from getdist import IniFile, loadMCSamples, plots
from getdist.densities import Density2D, getContourLevels
from getdist.gaussian_mixtures import GaussianND
from getdist.mcsamples import MCSamples
from getdist.parampriors import ParamBounds
from getdist.styles.planck import style_name as planck
from getdist.styles.tab10 import style_name as tab10
from getdist.tests.test_distributions import Gaussian1D, Gaussian2D, Test2DDistributions


class GetDistFileTest(unittest.TestCase):
    """test reading files, convergence routines and getdist script"""

    def setUp(self):
        random_state = np.random.default_rng(10)
        # Simulate some chain files
        prob = Test2DDistributions().bimodal[0]
        self.tempdir = os.path.join(tempfile.gettempdir(), "getdist_tests")
        if not os.path.exists(self.tempdir):
            os.mkdir(self.tempdir)
        self.root = os.path.join(self.tempdir, "testchain")
        for n in range(3):
            mcsamples = prob.MCSamples(4000, logLikes=True, random_state=random_state)
            mcsamples.saveAsText(self.root, chain_index=n)

    def tearDown(self):
        os.chdir(tempfile.gettempdir())
        shutil.rmtree(self.tempdir)

    def testFileLoad(self):
        samples = loadMCSamples(self.root)
        self.assertEqual(samples.samples.size, 24_000, "Inconsistent chain size")
        samples = loadMCSamples(self.root, chain_exclude=[1, 2])
        self.assertEqual(samples.samples.size, 8000, "Inconsistent chain size")

    def testFileLoadPlot(self):
        samples = loadMCSamples(self.root, settings={"ignore_rows": 0.1})
        g = plots.get_single_plotter(chain_dir=self.tempdir, analysis_settings={"ignore_rows": 0.1})
        self.assertEqual(g.samples_for_root("testchain").numrows, samples.numrows, "Inconsistent chain loading")
        self.assertEqual(
            g.samples_for_root("testchain").getTable().tableTex(),
            samples.getTable().tableTex(),
            "Inconsistent load result",
        )
        samples.getConvergeTests(0.95)
        self.assertAlmostEqual(
            0.00052997, samples.GelmanRubin, 4, "Gelman Rubin error, got " + str(samples.GelmanRubin)
        )

        g = plots.get_single_plotter()
        g.plot_3d(samples, ["x", "y", "x"])
        g.export(self.root + "_plot.pdf")

        g = plots.get_single_plotter(
            chain_dir=self.tempdir, analysis_settings={"ignore_rows": 0.1, "contours": [0.68, 0.95, 0.99]}
        )
        g.settings.num_plot_contours = 3
        g.plot_2d("testchain", ["x", "y"])

    def testGetDist(self):
        from getdist.command_line import getdist_command

        os.chdir(self.tempdir)
        res = getdist_command([self.root])
        # Note this can fail if your local analysis defaults changes the default ignore_rows
        self.assertTrue("-Ln(mean like)  = 2.31" in res, res)
        fname = "testchain_pars.ini"
        getdist_command(["--make_param_file", fname])
        ini = IniFile(fname)
        ini.params["no_plots"] = False
        ini.params["plot_2D_num"] = 1
        ini.params["plot1"] = "x y"
        ini.params["num_3D_plots"] = 1
        ini.params["3D_plot1"] = "x y x"
        ini.params["triangle_params"] = "*[xy]*"

        ini.saveFile(fname)
        res = getdist_command([fname, self.root])
        self.assertTrue("-Ln(mean like)  = 2.31" in res)

        def check_run():
            for f in [".py", "_2D.py", "_3D.py", "_tri.py"]:
                pyname = self.root + f
                self.assertTrue(os.path.isfile(pyname))
                subprocess.check_output([sys.executable, pyname])
                pdf = self.root + f.replace("py", "pdf")
                self.assertTrue(os.path.isfile(pdf))
                os.remove(pdf)
                os.remove(pyname)

        check_run()


class GetDistPriorTest(unittest.TestCase):
    """Check prior complements by rendering analytic densities and plotting sample roots."""

    def tearDown(self):
        plt.close("all")

    def density(self, function, mask=None):
        x = np.linspace(-3, 3, 121)
        xx, yy = np.meshgrid(x, x)
        return Density2D(x, x, function(xx, yy), mask=None if mask is None else mask(xx, yy))

    def draw_density(self, density, **kwargs):
        g = plots.get_single_plotter(width_inch=4)
        g.add_2d_density_contours(
            density, inverse=True, contour_levels=kwargs.pop("contour_levels", [0.6, 0.2]), **kwargs
        )
        ax = g.get_axes()
        ax.set_facecolor("#80c0ff")
        ax.set_xlim(-5, 5)
        ax.set_ylim(-5, 5)
        return g, ax

    def assert_pixel(self, ax, x, y, color, alpha=1):
        ax.figure.canvas.draw()
        pixels = np.asarray(ax.figure.canvas.buffer_rgba())
        xp, yp = ax.transData.transform((x, y))
        actual = pixels[pixels.shape[0] - 1 - int(yp), int(xp), :3]
        expected = 255 * (alpha * np.array(to_rgb(color)) + (1 - alpha) * np.array(ax.get_facecolor()[:3]))
        np.testing.assert_allclose(actual, expected, atol=1)

    def test_inverse_shading_and_limits(self):
        density = self.density(lambda x, y: np.exp(-(x**2 + y**2) / 2))
        original = density.P.copy()
        g, ax = self.draw_density(density)
        self.assert_pixel(ax, 0, 0, "#80c0ff")
        self.assert_pixel(ax, 1.5, 0, "0.92")
        self.assert_pixel(ax, 2.5, 0, "0.8")
        self.assert_pixel(ax, 4, 0, "0.8")
        ax.set_xlim(8, -8)
        ax.set_ylim(8, -8)
        g.fig.set_size_inches(5, 4)
        self.assert_pixel(ax, 7, 0, "0.8")
        self.assert_pixel(ax, 0, 0, "#80c0ff")
        np.testing.assert_array_equal(density.P, original)
        for fmt in ("pdf", "svg"):
            output = io.BytesIO()
            g.fig.savefig(output, format=fmt)
            data = output.getvalue()
            self.assertGreater(len(data), 1000)
            if fmt == "svg":
                self.assertNotIn(b"<image", data)

    def test_inverse_topology(self):
        examples = [
            (lambda x, y: np.exp(-((np.hypot(x, y) - 1.4) ** 2) / 0.1), None, [(1.4, 0)], [(0, 0)]),
            (
                lambda x, y: np.exp(-((x - 1.5) ** 2 + y**2) / 0.1) + np.exp(-((x + 1.5) ** 2 + y**2) / 0.1),
                None,
                [(1.5, 0), (-1.5, 0)],
                [(0, 0)],
            ),
            (
                lambda x, y: np.exp(-(x**2 + y**2) / 2),
                lambda x, y: (abs(x) < 0.25) & (abs(y) < 0.25),
                [(0, 0.5)],
                [(0, 0)],
            ),
        ]
        for function, mask, clear, shaded in examples:
            with self.subTest(function=function):
                _, ax = self.draw_density(self.density(function, mask))
                for x, y in clear:
                    self.assert_pixel(ax, x, y, "#80c0ff")
                for x, y in shaded:
                    self.assert_pixel(ax, x, y, "0.8")

    def test_inverse_flat_density(self):
        density = self.density(lambda x, y: np.ones_like(x))
        _, ax = self.draw_density(density, contour_levels=None)
        self.assert_pixel(ax, 0, 0, "#80c0ff")
        self.assert_pixel(ax, 2.8, 0, "#80c0ff")
        self.assert_pixel(ax, 4, 0, "0.8")

    def test_inverse_colors_and_levels(self):
        _, ax = self.draw_density(
            self.density(lambda x, y: np.exp(-(x**2 + y**2) / 2)),
            contour_levels=[0.8, 0.5, 0.2],
            cols=["0.5", "0.7", "0.9"],
            alpha=0.5,
        )
        self.assert_pixel(ax, 0, 0, "#80c0ff")
        self.assert_pixel(ax, 1, 0, "0.9", alpha=0.5)
        self.assert_pixel(ax, 1.5, 0, "0.7", alpha=0.5)
        self.assert_pixel(ax, 2.5, 0, "0.5", alpha=0.5)

    def mixtures(self):
        names = ["x", "y", "z"]
        posterior = GaussianND([0, 0, 0], np.diag([1, 1.5, 2]), names=names, label="Posterior")
        other = GaussianND([0.5, 0.2, -0.2], np.eye(3), names=names, label="Other")
        prior = GaussianND([0, 0, 0], np.eye(3) * 20, names=names)
        return posterior, other, prior

    def test_prior_preserves_posterior(self):
        posterior, other, prior = self.mixtures()
        args = {"colors": ["red", "blue"], "ls": ["--", ":"]}
        baseline = plots.get_single_plotter()
        expected_bounds = baseline.plot_2d([posterior, other], "x", "y", **args)
        expected_limits = baseline.get_axes().axis()
        expected_data = baseline.get_axes().dataLim.get_points().copy()
        g = plots.get_single_plotter()
        prior_args = {"color": "0.7", "alpha": 0.4}
        bounds = g.plot_2d([posterior, other], "x", "y", prior=prior, prior_args=prior_args, **args)
        self.assertEqual(bounds, expected_bounds)
        np.testing.assert_allclose(g.get_axes().axis(), expected_limits)
        np.testing.assert_allclose(g.get_axes().dataLim.get_points(), expected_data)
        self.assertEqual(prior_args, {"color": "0.7", "alpha": 0.4})
        self.assertEqual([p.get_color() for p in g.contours_added], ["red", "blue"])
        self.assertEqual([p.get_linestyle() for p in g.contours_added], ["--", ":"])
        self.assertEqual([t.get_text() for t in g.legend.get_texts()], ["Posterior", "Other", "Prior"])
        g.fig.canvas.draw()
        self.assertTrue(g.fig.bbox.contains(*g.legend.get_window_extent().get_points()[0]))
        self.assertTrue(g.fig.bbox.contains(*g.legend.get_window_extent().get_points()[1]))
        g.add_legend(["A", "B"], label_order=-1)
        self.assertEqual([t.get_text() for t in g.legend.get_texts()], ["B", "A", "Prior"])
        g.new_plot()
        g.plot_2d(posterior, "x", "y", prior=prior, prior_label=None, lims=[-2, 3, -1, 4])
        np.testing.assert_allclose(g.get_axes().axis(), [-2, 3, -1, 4])
        self.assertEqual(len(g.fig.legends), 0)
        g.new_plot()
        g.settings.line_labels = False
        g.plot_2d(posterior, "x", "y", prior=prior)
        self.assertEqual(len(g.fig.legends), 0)

    def test_prior_grids(self):
        posterior, other, prior = self.mixtures()
        calls = [
            lambda g, **kw: g.plots_2d(posterior, param_pairs=[["x", "y"], ["x", "z"]], **kw),
            lambda g, **kw: g.triangle_plot(posterior, ["x", "y", "z"], **kw),
            lambda g, **kw: g.triangle_plot(posterior, ["x", "y", "z"], upper_roots=[other], **kw),
            lambda g, **kw: g.rectangle_plot(["x", "y"], ["z"], roots=posterior, **kw),
        ]
        for call in calls:
            with self.subTest(call=call):
                baseline = plots.get_subplot_plotter()
                call(baseline, filled=True)
                limits = [ax.axis() for ax in baseline.fig.axes]
                lines = [len(ax.lines) for ax in baseline.fig.axes]
                g = plots.get_subplot_plotter()
                call(g, filled=True, prior=prior, prior_label="Input prior")
                np.testing.assert_allclose([ax.axis() for ax in g.fig.axes], limits)
                self.assertEqual([len(ax.lines) for ax in g.fig.axes], lines)
                self.assertEqual([t.get_text() for t in g.legend.get_texts()].count("Input prior"), 1)
                self.assertEqual(len(g.fig.legends), 1)
                g.fig.canvas.draw()

    def test_prior_only(self):
        _, _, prior = self.mixtures()
        calls = [
            lambda g: g.plot_2d([], "x", "y", prior=prior),
            lambda g: g.plots_2d(None, param_pairs=[["x", "y"], ["x", "z"]], prior=prior),
            lambda g: g.triangle_plot([], ["x", "y", "z"], prior=prior),
            lambda g: g.rectangle_plot(["x", "y"], ["z"], prior=prior),
        ]
        for call in calls:
            with self.subTest(call=call):
                g = plots.get_subplot_plotter()
                call(g)
                self.assertEqual([t.get_text() for t in g.legend.get_texts()], ["Prior"])
                self.assertTrue(all(not ax.lines for ax in g.fig.axes))
                g.fig.canvas.draw()

    def test_prior_chain_roots(self):
        random = np.random.default_rng(23)
        prior = MCSamples(
            samples=random.uniform(-4, 4, (2000, 2)),
            weights=random.uniform(0.5, 2, 2000),
            names=["x", "y"],
            ranges={"x": [-4, 4], "y": [-4, 4]},
        )
        posterior = GaussianND([0, 0], np.eye(2), names=["x", "y"], label="Posterior")
        with tempfile.TemporaryDirectory() as directory:
            prior.saveAsText(os.path.join(directory, "prior"))
            for root in (prior, "prior"):
                g = plots.get_single_plotter(chain_dir=directory)
                g.plot_2d(posterior, "x", "y", prior=root)
                self.assertEqual([t.get_text() for t in g.legend.get_texts()], ["Posterior", "Prior"])
                g.fig.canvas.draw()

    def test_prior_rejects_scatter_triangle(self):
        posterior, _, prior = self.mixtures()
        g = plots.get_subplot_plotter()
        with self.assertRaisesRegex(plots.GetDistPlotError, "plot_3d_with_param"):
            g.triangle_plot(posterior, ["x", "y"], plot_3d_with_param="z", prior=prior)


class GetDistTest(unittest.TestCase):
    """test some getdist routines and plotting"""

    def setUp(self):
        self.testdists = Test2DDistributions()

    def testBestFit(self):
        samples = self.testdists.bimodal[0].MCSamples(12000, logLikes=True, random_state=10)
        bestSample = samples.getParamBestFitDict(best_sample=True)
        self.assertAlmostEqual(bestSample["loglike"], 1.708, 2)

    def testTables(self):
        self.samples = self.testdists.bimodal[0].MCSamples(12000, logLikes=True, random_state=10)
        self.assertEqual(
            str(self.samples.getLatex(limit=2)),
            "(['x', 'y'], ['0.0^{+2.1}_{-2.1}', '0.0^{+1.3}_{-1.3}'])",
            "MCSamples.getLatex error",
        )
        table = self.samples.getTable(columns=1, limit=1, paramList=["x"])
        self.assertTrue(r"0.0\pm 1.2" in table.tableTex(), "Table tex error")

    def testPCA(self):
        samples = self.testdists.bending.MCSamples(12000, logLikes=True, random_state=10)
        self.assertTrue("e-value: 0.10" in samples.PCA(["x", "y"]))

    def testLimits(self):
        samples = self.testdists.cut_correlated.MCSamples(12000, logLikes=False, random_state=10)
        stats = samples.getMargeStats()
        lims = stats.parWithName("x").limits
        self.assertAlmostEqual(lims[0].lower, 0.2077, 3)
        self.assertAlmostEqual(lims[1].lower, 0.0574, 3)
        self.assertTrue(lims[2].onetail_lower)

        # check some analytics (note not very accurate actually)
        samples = Gaussian1D(0, 1, xmax=1).MCSamples(1500000, logLikes=False, random_state=10)
        stats = samples.getMargeStats()
        lims = stats.parWithName("x").limits
        self.assertAlmostEqual(lims[0].lower, -0.78828, 2)
        self.assertAlmostEqual(lims[0].upper, 0.7954, 2)
        self.assertAlmostEqual(lims[1].lower, -1.730, 2)

    def testContourLevelsAtEdges(self):
        # For f(x, y) = 2x on the unit square, the mass above height h is 1 - h**2 / 4.
        density = np.tile(np.linspace(0, 2, 1001), (2, 1))
        self.assertAlmostEqual(getContourLevels(density, [0.5])[0], np.sqrt(2), delta=0.002)

    def testDensitySymmetries(self):
        # check flipping samples gives flipped density
        samps = Gaussian1D(0, 1, xmin=-1, xmax=3).MCSamples(12000, random_state=10)
        d = samps.get1DDensity("x")
        samps.samples[:, 0] *= -1
        samps = MCSamples(samples=samps.samples, names=["x"], ranges={"x": [-3, 1]})
        d2 = samps.get1DDensity("x")
        self.assertTrue(np.allclose(d.P, d2.P[::-1]))

        samps = Gaussian2D([0, 0], np.diagflat([1, 2]), xmin=-1, xmax=2, ymin=0, ymax=3).MCSamples(
            12000, random_state=10
        )
        d = samps.get2DDensity("x", "y")
        samps.samples[:, 0] *= -1
        samps = MCSamples(samples=samps.samples, names=["x", "y"], ranges={"x": [-2, 1], "y": [0, 3]})
        d2 = samps.get2DDensity("x", "y")
        self.assertTrue(np.allclose(d.P, d2.P[:, ::-1]))
        samps.samples[:, 0] *= -1
        samps.samples[:, 1] *= -1
        samps = MCSamples(samples=samps.samples, names=["x", "y"], ranges={"x": [-1, 2], "y": [-3, 0]})
        d2 = samps.get2DDensity("x", "y")
        self.assertTrue(np.allclose(d.P, d2.P[::-1, ::], atol=1e-5))

    def testNDDensity(self):
        # test that getRawNDDensity is close to get2DDensity (Note
        # that RawND has no smoothing and this is not expected to be
        # machine-precision accurate)

        samps = Gaussian2D([0, 0], np.diagflat([1, 1]), xmin=-2, xmax=2, ymin=-2, ymax=2).MCSamples(
            1000000, random_state=10
        )
        # not too much bins to get enough stat on RawNDDensity
        d2D = samps.get2DDensity("x", "y", fine_bins_2D=10, smooth_scale_2D=1, boundary_correction_order=1)
        dND = samps.getRawNDDensity(["x", "y"], num_bins_ND=10, boundary_correction_order=1)

        self.assertTrue(np.allclose(d2D.P, dND.P, atol=1e-5))

    def testPeriodic(self):
        # Test density calculation with periodic parameters and 1D periodic behavior
        n_samples = 1000
        np.random.seed(42)

        # Create angle parameter (periodic) and radius parameter (non-periodic)
        angle = np.random.normal(0, 1, n_samples) % (2 * np.pi)
        radius = np.abs(np.random.normal(2, 0.5, n_samples))

        samples = np.column_stack([angle, radius])
        names = ["angle", "radius"]
        labels = [r"\theta", "r"]

        mcsamples = MCSamples(
            samples=samples, names=names, labels=labels, ranges={"angle": [0, 2 * np.pi, "periodic"], "radius": [0, 5]}
        )

        # Test 2D density calculation
        density = mcsamples.get2DDensity("angle", "radius", fine_bins_2D=32)

        # Basic checks
        self.assertEqual(density.P.shape, (32, 32))
        self.assertGreater(np.max(density.P), 0)
        self.assertGreater(density.norm_integral(), 0)

        # Periodic edges equal checks (merge from former test)
        d64x = mcsamples.get2DDensity("angle", "radius", fine_bins_2D=64)
        self.assertTrue(np.allclose(d64x.P[:, 0], d64x.P[:, -1], atol=5e-3, rtol=5e-3))
        d64y = mcsamples.get2DDensity("radius", "angle", fine_bins_2D=64)
        self.assertTrue(np.allclose(d64y.P[0, :], d64y.P[-1, :], atol=5e-3, rtol=5e-3))

        # Test that periodic parameter is properly detected
        angle_param = mcsamples.paramNames.parWithName("angle")
        radius_param = mcsamples.paramNames.parWithName("radius")
        self.assertTrue(angle_param.periodic)
        self.assertFalse(radius_param.periodic)

        # Also test 1D density of the periodic angle variable
        d1 = mcsamples.get1DDensity("angle", fine_bins=64)
        # Basic checks
        self.assertEqual(d1.P.shape, (64,))
        self.assertGreater(np.max(d1.P), 0)
        self.assertGreater(d1.norm_integral(), 0)
        # Periodic edges should match for 1D as well
        self.assertTrue(np.allclose(d1.P[0], d1.P[-1], atol=5e-3, rtol=5e-3))

    def testLoads(self):
        # test initiating from multiple chain arrays
        samps = []
        for i in range(3):
            samps.append(
                Gaussian2D([1.5, -2], np.diagflat([1, 2])).MCSamples(1001 + i * 10, names=["x", "y"], random_state=10)
            )
        fromChains = MCSamples(samples=[s.samples for s in samps], names=["x", "y"])
        mean = np.sum([s.norm * s.mean("x") for s in samps]) / np.sum([s.norm for s in samps])
        meanChains = fromChains.mean("x")
        self.assertAlmostEqual(mean, meanChains)
        self.assertAlmostEqual(mean, float(np.mean(fromChains["x"])))

    def testMixtureMoments(self):
        from getdist.gaussian_mixtures import Mixture1D, MixtureND

        means, covs, weights = [[0, 0], [1, 2]], [[[1, 0.8], [0.8, 1]], [[1, -0.5], [-0.5, 2]]], [0.8, 0.2]
        mixture = MixtureND(means, covs, weights, names=["a", "b"])
        np.testing.assert_allclose(mixture.total_mean, [0.2, 0.4])
        # weighted covariances, plus 0.8 * 0.2 * outer(d, d) with d = [1, 2] the separation of the means
        np.testing.assert_allclose(mixture.total_cov, [[1.16, 0.86], [0.86, 1.84]])
        np.testing.assert_allclose(Mixture1D([-3, 3], [1, 1]).total_cov, [[10]])
        cond = mixture.conditionalMixture(["b"], [1.5])
        marge = mixture.marginalizedMixture(["b"])
        for a in [-1, 0.3, 2]:
            self.assertAlmostEqual(mixture.pdf([a, 1.5]), marge.pdf([1.5]) * cond.pdf([a]))

        unused = MixtureND([[0, 0], [5, 60]], [np.eye(2)] * 2, [1, 0], names=["a", "b"])
        np.testing.assert_allclose(unused.conditionalMixture(["b"], [60]).weights, [1, 0])

        limited = MixtureND(means, covs, weights, names=["a", "b"], lims=[[-1, 3], [None, None]])
        self.assertEqual((limited.getLower("a"), limited.getUpper("a")), (-1, 3))
        density = limited.density1D("b", no_limit_marge=True)
        np.testing.assert_allclose(density.P, mixture.density1D("b").P)

    def testMixtures(self):
        from getdist.gaussian_mixtures import GaussianND, Mixture2D

        cov1 = [[0.001**2, 0.0006 * 0.05], [0.0006 * 0.05, 0.05**2]]
        cov2 = [[0.01**2, -0.005 * 0.03], [-0.005 * 0.03, 0.03**2]]
        mean1 = [0.02, 0.2]
        mean2 = [0.023, 0.09]
        mixture = Mixture2D(
            [mean1, mean2], [cov1, cov2], names=["zobs", "t"], labels=[r"z_{\rm obs}", "t"], label="Model"
        )
        tester = 0.03
        cond = mixture.conditionalMixture(["zobs"], [tester])
        marge = mixture.marginalizedMixture(["zobs"])
        # test P(x,y) = P(y)P(x|y)
        self.assertAlmostEqual(mixture.pdf([tester, 0.15]), marge.pdf([tester]) * cond.pdf([0.15]))

        samples = mixture.MCSamples(3000, label="Samples", random_state=10)
        g = plots.get_subplot_plotter()
        g.triangle_plot([samples, mixture], filled=False)
        g.new_plot()
        g.plot_1d(cond, "t")

        s1 = 0.0003
        covariance = [[s1**2, 0.6 * s1 * 0.05, 0], [0.6 * s1 * 0.05, 0.05**2, 0.2**2], [0, 0.2**2, 2**2]]
        mean = [0.017, 1, -2]
        gauss = GaussianND(mean, covariance)
        g = plots.get_subplot_plotter()
        g.triangle_plot(gauss, filled=True)

    def testPlots(self):
        self.samples = self.testdists.bimodal[0].MCSamples(12000, logLikes=True, random_state=10)
        g = plots.get_single_plotter(auto_close=True)
        samples = self.samples
        p = samples.getParams()
        samples.addDerived(p.x + (5 + p.y) ** 2, name="z")
        samples.addDerived(p.x, name="x.yx", label="forPattern")
        samples.addDerived(p.y, name="x.2", label="x_2")
        samples.updateBaseStatistics()

        g.plot_1d(samples, "x")
        g.new_plot()
        g.plot_1d(samples, "y", normalized=True, marker=0.1, marker_color="b")
        g.new_plot()
        g.plot_2d(samples, "x", "y")
        g.new_plot()
        g.plot_2d(samples, "x", "y", filled=True)
        g.new_plot()
        g.plot_2d(samples, "x", "y", shaded=True)
        g.new_plot()
        g.plot_2d_scatter(samples, "x", "y", color="red", colors=["blue"])
        g.new_plot()
        g.plot_3d(samples, ["x", "y", "z"])

        g = plots.get_subplot_plotter(width_inch=8.5, auto_close=True)
        g.plots_1d(samples, ["x", "y"], share_y=True)
        g.new_plot()
        g.triangle_plot(samples, ["x", "y", "z"])
        self.assertTrue(g.get_axes_for_params("x", "z") == g.subplots[2, 0])
        self.assertTrue(g.get_axes_for_params("z", "x", ordered=False) == g.subplots[2, 0])
        self.assertTrue(g.get_axes_for_params("x") == g.subplots[0, 0])
        self.assertTrue(g.get_axes_for_params("x", "p", "q") is None)
        self.assertTrue(g.get_axes(ax=("x", "z")) == g.subplots[2, 0])
        self.assertTrue(g.get_axes(ax=(2, 0)) == g.subplots[2, 0])

        g.new_plot()
        g.triangle_plot(samples, ["x", "y"], plot_3d_with_param="z")
        g.new_plot()
        g.rectangle_plot(["x", "y"], ["z"], roots=samples, filled=True)
        prob2 = self.testdists.bimodal[1]
        samples2 = prob2.MCSamples(12000, random_state=10)
        g.new_plot()
        g.triangle_plot([samples, samples2], ["x", "y"])
        g.new_plot()
        g.plots_2d([samples, samples2], param_pairs=[["x", "y"], ["x", "z"]])
        g.new_plot()
        g.plots_2d([samples, samples2], "x", ["z", "y"])
        g.new_plot()
        g.plot_2d(
            [samples, samples2], "x", "y", filled=True, colors=["green", ("#F7BAA6", "#E03424")], lims=[-4, 7, -5, 5]
        )
        g.new_plot()
        self.assertEqual([name.name for name in samples.paramNames.parsWithNames("x.*")], ["x.yx", "x.2"])
        g.triangle_plot(samples, "x.*")
        samples.updateSettings({"contours": "0.68 0.95 0.99"})
        g.settings.num_plot_contours = 3
        g.plot_2d(samples, "x", "y", filled=True)
        g.add_y_bands(0.2, 1.5)
        g.add_x_bands(-0.1, 1.2, color="red")
        g.new_plot()
        omm = np.arange(0.1, 0.7, 0.01)
        g.add_bands(omm, 0.589 * omm ** (-0.25), 0.03 * omm ** (-0.25), nbands=3)

        g = plots.get_subplot_plotter()
        import copy

        for upper in [False, True]:
            g.triangle_plot(
                [samples, samples2],
                ["x", "y", "z"],
                filled=True,
                upper_roots=[copy.deepcopy(samples)],
                upper_kwargs={"contour_colors": ["green"]},
                legend_labels=["1", "2", "3"],
                upper_label_right=upper,
            )
            for i in range(3):
                for j in range(i):
                    self.assertTrue(g.subplots[i, j].get_xlim() == g.subplots[j, i].get_ylim())
                    self.assertTrue(g.subplots[i, j].get_ylim() == g.subplots[j, i].get_xlim())
                    self.assertTrue(g.subplots[i, j].get_xlim() == g.subplots[j, j].get_xlim())

    def test_styles(self):
        tmp = rcParams.copy()
        plots.set_active_style(tab10)
        g = plots.get_single_plotter()
        self.assertEqual(g.settings.line_styles.name, "tab10")
        plots.set_active_style(planck)
        g = plots.get_single_plotter()
        self.assertTrue(g.settings.prob_y_ticks)
        plots.set_active_style(tab10)
        g = plots.get_single_plotter()
        self.assertEqual(g.settings.line_styles.name, "tab10")
        plots.set_active_style()
        g = plots.get_single_plotter()
        self.assertFalse(g.settings.prob_y_ticks)
        g = plots.get_single_plotter(style="tab10")
        self.assertEqual(g.settings.line_styles.name, "tab10")
        plots.set_active_style("planck")
        plots.set_active_style()
        self.assertDictEqual(tmp, rcParams)


class UtilTest(unittest.TestCase):
    """test bounded and unbounded tick assignment"""

    def _plot_with_params(self, scale, x, off, prune, default=False):
        from getdist.matplotlib_ext import BoundedMaxNLocator

        fig, axs = plt.subplots(1, 1, figsize=(x, 1))
        axs.plot([off - scale, off + scale], [0, 1])
        axs.set_yticks([])
        if not default:
            axs.xaxis.set_major_locator(BoundedMaxNLocator(prune=prune))
        axs.xaxis.get_major_formatter().useOffset = False
        fig.suptitle(
            "{}: scale {:g}, size {:g}, offset {:g}".format("Default" if default else "Bounded", scale, x, off),
            fontsize=6,
        )
        return fig, axs

    def test_one_locator(self):
        self._plot_with_params(0.01, 1, 0.05, True)
        plt.draw()

    def test_y(self):
        from getdist.matplotlib_ext import BoundedMaxNLocator

        _fig, ax = plt.subplots(1, 1, figsize=(3, 3))
        ax.plot([0, 1], [0, 1])
        ax.yaxis.set_major_locator(BoundedMaxNLocator(prune=True))

        def check_ticks(bounds, expected):
            ax.set_ylim(bounds)
            ticks = ax.get_yticks()
            if len(ticks) != len(expected) or not np.allclose(ticks, expected):
                raise self.failureException(f"Wrong ticks {ticks} for bounds {bounds}")

        check_ticks([0.0253, 0.02915], [0.026, 0.027, 0.028])

    def test_specifics(self):
        testdists = Test2DDistributions()
        samples = testdists.bimodal[0].MCSamples(1000, logLikes=True, random_state=10)
        g = plots.get_subplot_plotter(auto_close=True)
        g.settings.prob_label = r"$P$"
        g.settings.prob_y_ticks = True
        g.plot_1d(samples, "x", _no_finish=True)
        ax = g.get_axes()
        self.assertTrue(np.allclose(ax.get_yticks(), [0, 0.5, 1]), "Wrong probability ticks")

        def check_ticks(bounds, expected):
            ax.set_xlim(bounds)
            ticks = ax.get_xticks()
            if len(ticks) != len(expected) or not np.allclose(ticks, expected):
                raise self.failureException(f"Wrong ticks {ticks} for bounds {bounds}")

        check_ticks([-5.2, 5.2], [-4, -2, 0, 2, 4])
        check_ticks([0, 8.2], [0, 2, 4, 6, 8])
        check_ticks([0.0219, 0.02232], [0.022, 0.0222])
        check_ticks([-0.009, 0.009], [-0.008, 0.0, 0.008])
        g.make_figure(nx=2, ny=1, sharey=True)
        ax = g.get_axes()
        g._set_main_axis_properties(ax.xaxis, True)
        ax.set_yticks([])
        check_ticks([-0.009, 0.009], [-0.006, 0.0, 0.006])
        check_ticks([1, 1.0004], [1.0001, 1.0003])

    def test_locator(self):
        import matplotlib.backends.backend_pdf

        # Set TMPSMALL env variable to save the output PDF for inspection
        local = os.environ.get("TMPSMALL")
        temp = os.path.join(local or tempfile.gettempdir(), "output.pdf")
        pdf = matplotlib.backends.backend_pdf.PdfPages(temp)
        fails = []
        for x in np.arange(1, 5, 0.5):
            for scale in [1e-4, 0.9e-2, 1e-1, 1, 14, 3000]:
                for off in [scale / 3, 1, 7.4 * scale]:
                    for prune in [True, False]:
                        fig, ax = self._plot_with_params(scale, x, off, prune)
                        pdf.savefig(fig, bbox_inches="tight")
                        if not len(ax.get_xticks()) or x >= 2 > len(ax.get_xticks()) and scale > 1e-4:
                            fails.append([scale, x, off, prune])
                        plt.close(fig)
                    if local:
                        fig, ax = self._plot_with_params(scale, x, off, True, True)
                        pdf.savefig(fig, bbox_inches="tight")
                        plt.close(fig)
        pdf.close()
        if not local:
            os.remove(temp)

        self.assertFalse(len(fails), f"Too few ticks for {fails}")


class CobayaTest(unittest.TestCase):
    def setUp(self):
        self.tempdir = os.path.join(tempfile.gettempdir(), "getdist_tests")
        if not os.path.exists(self.tempdir):
            os.mkdir(self.tempdir)
        os.chdir(self.tempdir)
        path = os.path.join(os.path.dirname(__file__), "..", "..", "..")
        self.path = os.path.normpath(os.path.join(path, "getdist_testchains", "cobaya"))

    def tearDown(self):
        os.chdir(tempfile.gettempdir())
        shutil.rmtree(self.tempdir)

    def test_chains(self):
        if os.path.exists(self.path):
            root = os.path.join(self.path, "DES_shear")
            samples = loadMCSamples(root, settings={"ignore_rows": 0.3}, no_cache=True)
            self.assertAlmostEqual(samples.mean("ombh2"), 0.02764592190482377, 6)
            pars = samples.getParamSampleDict(10)
            self.assertAlmostEqual(0.06, pars["mnu"], 6)
            self.assertAlmostEqual(samples.getUpper("ns"), 1.07, 6)
            self.assertAlmostEqual(samples.getLower("ns"), 0.87, 6)
            self.assertEqual(samples.getLower("DES_DzS2"), None)
            self.assertAlmostEqual(0, pars["omk"])
            from getdist.command_line import getdist_command

            res = getdist_command([root])
            self.assertTrue("-log(Like) = 95.49" in res, res)

    def test_planck_chains(self):
        if os.path.exists(self.path):
            root = os.path.join(self.path, "compare_devel_drag")
            samples = loadMCSamples(root, settings={"ignore_rows": 0.3}, no_cache=True)
            self.assertAlmostEqual(samples.mean("ombh2"), 0.0223749, 6)
            self.assertAlmostEqual(samples.getUpper("H0"), 100, 6)
            self.assertEqual(samples.getLower("sigma8"), None)
            samples.saveAsText(r"planck_test")
            ranges = ParamBounds("planck_test.ranges")
            for par in samples.paramNames.names:
                self.assertEqual(samples.getUpper(par.name), ranges.getUpper(par.name))
