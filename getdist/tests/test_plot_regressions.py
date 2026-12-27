import os
import tempfile
import unittest
import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from getdist import plots
from getdist.mcsamples import MCSamples


class PlotRegressionTest(unittest.TestCase):
    def setUp(self):
        random = np.random.default_rng(1)
        self.names = ["a1", "a2", "b1", "b2"]
        self.s1, self.s2 = (
            MCSamples(samples=random.normal(size=(1000, 4)) + i, names=self.names, label=f"s{i + 1}") for i in range(2)
        )
        self.addCleanup(plt.close, "all")

    def test_glob_lists(self):
        g = plots.get_subplot_plotter()
        for roots in [[self.s1], [self.s1, self.s2]]:
            for params, expected in [
                (["a*"], self.names[:2]),
                (["a*", "b*"], self.names),
                (["b1", "a?"], ["b1", "a1", "a2"]),
            ]:
                self.assertEqual([p.name for p in g.get_param_array(roots, params)], expected)

    def test_inputs_and_settings_not_modified(self):
        g = plots.get_single_plotter()
        g.settings.plot_args = {"alpha": 0.5}
        g.plot_1d([self.s1, self.s2], "a1")
        self.assertEqual(g.settings.plot_args, {"alpha": 0.5})
        lines = g.fig.axes[0].lines
        self.assertNotEqual(lines[0].get_color(), lines[1].get_color())

        g = plots.get_subplot_plotter()
        line_args = [{"color": "red"}]
        for color in ["blue", "green"]:
            g.triangle_plot(
                [self.s1],
                ["a1", "a2"],
                line_args=line_args,
                upper_roots=[self.s2],
                upper_kwargs={"contour_colors": [color]},
                markers={"a1": 0},
                marker_args=[{"color": "k"}],
            )
        self.assertEqual(line_args, [{"color": "red"}])

    def test_normalized(self):
        g = plots.get_single_plotter()

        def peak(**kwargs):
            g.new_plot()
            g.plot_1d(self.s1, "a1", **kwargs)
            return np.max(g.fig.axes[0].lines[0].get_ydata())

        self.assertLess(peak(normalized=True), 0.6)
        self.assertAlmostEqual(peak(), 1, 2)
        g.settings.norm_1d_density = True
        self.assertLess(peak(), 0.6)

    def test_ticks(self):
        g = plots.get_single_plotter()
        with warnings.catch_warnings():
            warnings.simplefilter("error", matplotlib.MatplotlibDeprecationWarning)
            g.plot_2d(self.s1, "a1", "a2", lims=[3, -3, -3, 3])
            g.fig.canvas.draw()
        self.assertGreater(len(g.fig.axes[0].get_xticks()), 1)

    def test_same_root_name_and_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            roots = [os.path.join(tmp, folder, "chain") for folder in ("a", "b")]
            for root, samples in zip(roots, [self.s1, self.s2]):
                samples.saveAsText(root, make_dirs=True)
            analyser = plots.MCSampleAnalysis([])
            for i, root in enumerate(roots):
                analyser.add_root(root)
                self.assertAlmostEqual(analyser.samples_for_root("chain").mean("a1"), i, 0)
            g = plots.get_single_plotter()
            g.plot_1d(self.s1, "a1")
            g.export(os.path.join(tmp, "fig.png"), tag="v2")
            self.assertTrue(os.path.exists(os.path.join(tmp, "fig_v2.png")))

    def test_missing_scatter_param(self):
        # must not silently plot some other parameter
        other = MCSamples(samples=self.s1.samples, names=["a1", "a2", "y", "z"])
        with self.assertRaises(plots.GetDistPlotError):
            plots.get_subplot_plotter().triangle_plot([self.s1, other], ["a1", "y"], plot_3d_with_param="a2")

    def test_tuple_roots(self):
        g = plots.get_subplot_plotter()
        g.triangle_plot((self.s1,), ["a1", "a2"], upper_roots=(self.s2,), upper_kwargs={"show_1d": False})
        self.assertEqual([t.get_text() for t in g.legend.get_texts()], ["s1", "s2"])
