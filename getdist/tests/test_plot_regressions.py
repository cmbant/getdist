import os
import tempfile
import unittest
import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import proj3d

from getdist import plots
from getdist.gui.plot_settings import parse_plot_settings
from getdist.mcsamples import MCSamples
from getdist.paramnames import ParamNamesError


class PlotSettingsTest(unittest.TestCase):
    def test_parse(self):
        defaults = plots.GetDistPlotSettings()
        unchanged = {key: str(value) for key, value in vars(defaults).items()}
        self.assertEqual(parse_plot_settings(unchanged, defaults), {})
        self.assertEqual(parse_plot_settings({"linewidth": "", "not_a_setting": ""}, defaults), {})
        for key, text, value in [
            ("linewidth", "2.5", 2.5),
            ("colorbar_label_rotation", "-45", -45),
            ("subplot_size_ratio", "0.5", 0.5),
            ("scaling_max_axis_size", "None", None),
            ("axes_fontsize", "large", "large"),
            ("axis_tick_x_rotation", "auto", "auto"),
            ("line_labels", "False", False),
            ("solid_colors", "['k', ('r', 'b')]", ["k", ("r", "b")]),
            ("line_styles", "tab10", "tab10"),
            ("prob_label", "$P/P_{max}$", "$P/P_{max}$"),
            ("legend_loc", "upper left", "upper left"),
            ("plot_args", "{'color': 'r'}", {"color": "r"}),
        ]:
            self.assertEqual(parse_plot_settings({key: text}, defaults), {key: value})
        for key, text in [
            ("linewidth", "abc"),
            ("linewidth", "1/2"),
            ("linewidth", "[1, 2]"),
            ("axes_fontsize", "big"),
            ("axis_tick_x_rotation", "vertical"),
            ("axis_tick_x_rotation", "None"),
            ("colorbar_tick_rotation", "auto"),
            ("subplot_size_ratio", "1/2"),
            ("fig_width_inch", "'4'"),
            ("solid_colors", "['k']*3"),
            ("plot_args", "dict(color='r')"),
            ("not_a_setting", "1"),
        ]:
            with self.assertRaises(ValueError):
                parse_plot_settings({"legend_fontsize": "10", key: text}, defaults)
        self.assertEqual(parse_plot_settings({"linewidth": "1/2"}, defaults, eval), {"linewidth": 0.5})
        for text in ["1/0", "len"]:
            with self.assertRaises(ValueError):
                parse_plot_settings({"linewidth": text}, defaults, eval)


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

        # parameters only in later roots, and with other names there
        other = MCSamples(samples=self.s1.samples, names=["a1", "c1", "c2", "alt"], renames={"alt": "b1"})
        roots = [self.s1, other]
        for params, expected in [
            (["a1", "c*"], ["a1", "c1", "c2"]),
            (["b1", "*"], ["b1", "a1", "a2", "b2", "c1", "c2"]),
        ]:
            self.assertEqual([p.name for p in g.get_param_array(roots, params)], expected)

        # single pattern, and parameters related through the names in another root
        self.assertEqual([p.name for p in g.get_param_array(roots, "c*")], ["c1", "c2"])
        # any sequence or iterable of names
        for params in [("a1", "a2"), np.array(["a1", "a2"]), {"a1": 0, "a2": 1}.keys(), {"a1": 0, "a2": 1}]:
            self.assertEqual([p.name for p in g.get_param_array(self.s1, params)], ["a1", "a2"])
        self.assertEqual([p.name for p in g.get_param_array(self.s1, (p for p in ["a1", "a2"]))], ["a1", "a2"])
        for params in [None, "", [], iter([])]:
            self.assertEqual([p.name for p in g.get_param_array(self.s1, params)], self.names)
        self.assertEqual([p.name for p in g.get_param_array(roots, "c1")], ["c1"])
        with self.assertRaises(ParamNamesError):
            g.get_param_array(roots, "missing")
        x = self.s1.samples[:, :1]
        roots = [MCSamples(samples=x, names=[a], renames={a: b}) for a, b in [("a", "m"), ("x", "m"), ("y", "x")]]
        self.assertEqual([p.name for p in g.get_param_array(roots, ["y", "*"])], ["y"])

    def test_densities_cached_on_first_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.s1.saveAsText(os.path.join(tmp, "chain"))
            analyser = plots.get_single_plotter(chain_dir=tmp).sample_analyser
            self.assertIs(analyser.get_density("chain", "a1"), analyser.get_density("chain", "a1"))
            # name without path refers to samples already loaded
            self.assertIs(analyser.add_root("chain"), analyser.samples_for_root("chain"))

    def test_renamed_params_and_markers(self):
        other = MCSamples(samples=self.s2.samples[:, :2], names=["x1", "x2"], renames={"x1": "a1", "x2": "a2"})
        g = plots.get_subplot_plotter()
        g.triangle_plot([self.s1, other], ["a1", "a2"])
        self.assertIs(g.get_axes_for_params("a1"), g.subplots[0, 0])
        self.assertIs(g.get_axes_for_params("a1", "a2"), g.subplots[1, 0])

        # new plots on the same axes
        g = plots.get_single_plotter()
        g.plot_1d(self.s1, "a1")
        g.plot_2d([self.s1, other], "a1", "a2")
        self.assertIsNotNone(g.get_axes_for_params("a1", "a2"))
        g.plot_2d([self.s1, self.s2], "b1", "a2")
        self.assertIsNotNone(g.get_axes_for_params("b1", "a2"))
        g.plot_1d([self.s1, self.s2], "b2")
        self.assertIsNotNone(g.get_axes_for_params("b2"))

        # patterns do not repeat renamed parameters
        for roots in [[self.s1, other], [other, self.s1]]:
            for params in [["a1", "*"], ["*", "a1"], ["*"]]:
                self.assertEqual(len(g.get_param_array(roots, params)), 4)

    @unittest.skipUnless(
        issubclass(matplotlib.contour.ContourSet, matplotlib.collections.Collection),
        "contours are not single collections in older matplotlib",
    )
    def test_triangle_3d_contour_colors(self):
        to_hex = matplotlib.colors.to_hex
        s3 = MCSamples(samples=self.s1.samples + 4, names=self.names)
        colors = ["#000000", "#ff0000", "#0000ff"]
        for args in [
            {},
            {"filled": True},
            {"contour_colors": colors},
            {"contour_colors": colors, "filled": True},
            {"contour_args": [{"color": color} for color in colors]},
            {"line_args": [{"color": color} for color in colors]},
            {"line_args": [{"color": color} for color in ["#008000", "#800080", "#ffa500"]]},
            {"line_args": {"lw": 2}, "filled": True},
            {"line_args": [{"color": "#008000"}, {"ls": "--"}], "filled": True},
        ]:
            g = plots.get_subplot_plotter()
            g.triangle_plot([self.s1, self.s2, s3], ["a1", "a2"], plot_3d_with_param="b1", **args)
            # colors of highest density contour for each root, compared to those of the 1D plots
            contours = [c for c in g.subplots[1, 0].collections if isinstance(c, matplotlib.contour.ContourSet)]
            if args.get("filled"):
                contours = [c for c in contours if c.filled]
            contour_colors = [to_hex((c.get_facecolor() if c.filled else c.get_edgecolor())[-1]) for c in contours]
            line_colors = [to_hex(line.get_color()) for line in g.subplots[0, 0].lines]
            self.assertEqual(contour_colors, line_colors[1:], args)
        # specified colors for each contour level
        g = plots.get_subplot_plotter()
        g.settings.solid_colors = [("#aaaaff", "#0000aa"), ("#ffaaaa", "#aa0000"), ("#aaffaa", "#00aa00")]
        g.triangle_plot([self.s1, self.s2, s3], ["a1", "a2"], plot_3d_with_param="b1", filled=True)
        contours = [c for c in g.subplots[1, 0].collections if getattr(c, "filled", False)]
        self.assertEqual(
            [[to_hex(color) for color in c.get_facecolor()] for c in contours],
            [["#ffaaaa", "#aa0000"], ["#aaaaff", "#0000aa"]],
        )
        # no contours
        g.triangle_plot(self.s1, ["a1", "a2"], plot_3d_with_param="b1", filled=True)
        # more settings than roots
        args = {"contour_args": [{"filled": True}] * 3, "line_args": [{}] * 40}
        g.triangle_plot([self.s1, self.s2], ["a1", "a2"], plot_3d_with_param="b1", **args)

    def test_plot_4d_dist(self):
        sizes = []
        for dist in [10, 12, 20]:
            g = plots.get_single_plotter()
            g.plot_4d(self.s1, self.names, dist=dist)
            g.fig.canvas.draw()
            ax = g.subplots[0, 0]
            # projected length of one edge of the axes box
            (x0, x1), (y0, y1), (z0, _) = ax.get_xlim(), ax.get_ylim(), ax.get_zlim()
            xs, ys, _ = proj3d.proj_transform([x0, x1], [y0, y1], [z0, z0], ax.get_proj())
            sizes.append(np.hypot(xs[1] - xs[0], ys[1] - ys[0]))
        self.assertGreater(sizes[0], sizes[1] * 1.1)
        self.assertGreater(sizes[1], sizes[2] * 1.3)

    def test_legend_offset(self):
        g = plots.get_single_plotter()
        g.plot_2d([self.s1, self.s2], "a1", "a2", colors=["red", "blue"])
        legend = g.add_legend(["B"], line_offset=1)
        self.assertEqual(matplotlib.colors.to_hex(legend.get_lines()[0].get_color()), "#0000ff")
        g = plots.get_single_plotter()
        g.plot_2d_scatter([self.s1, self.s2], "a1", "a2", line_offset=1)
        self.assertEqual(len(g.add_legend(["B"], line_offset=1).get_texts()), 1)
        g = plots.get_single_plotter()
        g.plot_2d_scatter([self.s1, self.s2, self.s1], "a1", "a2", line_offset=1, colors=["green", "purple"])
        for labels in [["B"], ["B", "C"]]:
            legend = g.add_legend(labels, line_offset=1)
            self.assertEqual(matplotlib.colors.to_hex(legend.get_lines()[0].get_color()), "#008000")
        self.assertEqual(len(legend.get_lines()), 2)
        # root without one of the parameters in the first plot
        other = MCSamples(samples=self.s1.samples[:, :2], names=["a1", "b1"], label="other")
        for offset in [0, 1]:
            g = plots.get_subplot_plotter()
            pairs = [["a1", "a2"], ["a1", "b1"]]
            g.plots_2d([self.s1, other], param_pairs=pairs, line_offset=offset, colors=["green", "purple"])
            colors = [matplotlib.colors.to_hex(line.get_color()) for line in g.legend.get_lines()]
            self.assertEqual(colors, ["#008000", "#800080"])
        g = plots.get_single_plotter()
        g.settings.legend_colored_text = True
        g.plot_2d([other, self.s1, self.s2], "a1", "a2", colors=["red", "green", "blue"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            legend = g.add_legend(["other", "A", "B"])
        self.assertEqual([(t.get_text(), t.get_color()) for t in legend.get_texts()], [("A", "green"), ("B", "blue")])
        # repeated plot indices
        for offsets in [(0, 0), (1, 1), (2, 1)]:
            g = plots.get_single_plotter()
            for samples, offset, color in zip([self.s1, self.s2], offsets, ["red", "green"]):
                g.plot_2d(samples, "a1", "a2", line_offset=offset, colors=[color])
            legend = g.add_legend(["A", "B"], line_offset=min(offsets))
            colors = [matplotlib.colors.to_hex(line.get_color()) for line in legend.get_lines()]
            self.assertEqual(colors, ["#ff0000", "#008000"])
        # gap in the plot indices
        g = plots.get_single_plotter()
        g.plot_2d(self.s1, "a1", "a2", colors=["green"])
        g.plot_2d(self.s2, "a1", "a2", line_offset=2, colors=["purple"])
        legend = g.add_legend(["B"], line_offset=2)
        self.assertEqual([matplotlib.colors.to_hex(line.get_color()) for line in legend.get_lines()], ["#800080"])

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

        # curves with different scales should not be clipped
        narrow = MCSamples(samples=self.s1.samples * [1, 0.2, 1, 1], names=self.names)
        g = plots.get_subplot_plotter()
        g.settings.norm_1d_density = True
        g.plots_1d(narrow, ["a1", "a2"], share_y=True, normalized=None)
        for ax in g.fig.axes:
            self.assertGreater(ax.get_ylim()[1], np.max(ax.lines[0].get_ydata()))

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
