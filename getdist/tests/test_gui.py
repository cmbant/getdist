"""
Tests of the Qt GUI, skipped if PySide6 is not installed (pip install "getdist[GUI]"). Run with

    python -m unittest getdist.tests.test_gui

By default no windows are shown. Set QT_QPA_PLATFORM to use the real display (cocoa on Mac, windows, xcb or wayland).
The settings saved by the normal GUI are not read or changed.
"""

import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
import unittest.mock

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

import getdist
from getdist import plots

has_pyside = importlib.util.find_spec("PySide6") is not None

run_gui_script = """
import sys
from PySide6.QtCore import QSettings, QTimer
from getdist.gui import mainwindow

settings_file = sys.argv.pop()
show = mainwindow.MainWindow.show

def show_then_close(self):
    show(self)
    QTimer.singleShot(200, self.close)

mainwindow.MainWindow.getSettings = lambda self: QSettings(settings_file, QSettings.IniFormat)
if "--check_start" not in sys.argv:
    mainwindow.MainWindow.show = show_then_close
mainwindow.run_gui()
"""


@unittest.skipUnless(has_pyside, "PySide6 not installed")
class GuiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # restore everything that could affect other tests in the same process
        for key in ["QT_QPA_PLATFORM", "MPLBACKEND"]:
            cls.addClassCleanup(cls._restore_env, key, os.environ.get(key))
        cls.addClassCleanup(plt.switch_backend, "Agg")
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

        from PySide6.QtWidgets import QApplication

        from getdist.gui import mainwindow

        cls.mainwindow = mainwindow
        cls.app = QApplication.instance() or QApplication(["GetDist GUI"])
        # on Linux without a display, matplotlib only allows this once the application exists
        plt.switch_backend("QtAgg")

        temp_dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp_dir.cleanup)
        cls.chain_dir = os.path.join(temp_dir.name, "chains")
        os.mkdir(cls.chain_dir)
        random = np.random.default_rng(1)
        for root in ["chain_a", "chain_b"]:
            file_root = os.path.join(cls.chain_dir, root)
            for i in range(2):
                x = random.normal(size=(1000, 4))
                np.savetxt(f"{file_root}_{i + 1}.txt", np.column_stack((np.ones(1000), np.sum(x**2, axis=1) / 2, x)))
            with open(file_root + ".paramnames", "w", encoding="utf-8") as f:
                f.write("x\tx\ny\ty\nz\tz\nd*\td\n")

    @staticmethod
    def _restore_env(key, value):
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value

    def setUp(self):
        from PySide6.QtCore import QSettings

        settings_dir = tempfile.TemporaryDirectory()
        self.addCleanup(settings_dir.cleanup)
        self.settings_file = os.path.join(settings_dir.name, "settings.ini")
        self.errors = []
        for name, value in [
            ("getSettings", lambda _: QSettings(self.settings_file, QSettings.IniFormat)),
            # would otherwise wait for the message box to be closed
            ("warning", lambda _, title, message: self.errors.append((title, message))),
        ]:
            patch = unittest.mock.patch.object(self.mainwindow.MainWindow, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        rc_params = matplotlib.rcParams.copy()
        self.addCleanup(dict.update, matplotlib.rcParams, rc_params)
        self.addCleanup(plots.set_active_style, plots.set_active_style())
        self.addCleanup(plt.close, "all")
        self.window = self.new_window()

    def new_window(self):
        window = self.mainwindow.MainWindow(self.app)
        self.addCleanup(self.close, window)
        window.show()
        self.app.processEvents()
        return window

    def close(self, window):
        import shiboken6

        self.mainwindow.logging.getLogger().removeHandler(window.log_handler)
        if shiboken6.isValid(window):
            window.close()
        self.app.processEvents()

    def open_chains(self):
        self.window.resize(1000, 700)
        self.assertTrue(self.window.openDirectory(self.chain_dir))
        for root in ["chain_a", "chain_b"]:
            self.window.newRootItem(root)
        self.assertEqual(self.window.checkedRootNames(), ["chain_a", "chain_b"])
        self.assertEqual(self.window.getXParams(fulllist=True), ["x", "y", "z", "d"])

    def select(self, x="", y=""):
        from PySide6.QtCore import Qt

        for checklist, names in [(self.window.listParametersX, x), (self.window.listParametersY, y)]:
            for i in range(checklist.count()):
                item = checklist.item(i)
                item.setCheckState(Qt.Checked if item.text() in names.split() else Qt.Unchecked)

    def make_plot(self):
        """Make plot in the first tab, then run its script in the script tab"""
        window = self.window
        window.tabWidget.setCurrentIndex(0)
        window.script = ""
        window.plotData()
        self.app.processEvents()
        self.assertEqual(self.errors, [])
        self.assertIs(window.canvas.figure, window.plotter.fig)
        n_axes = len(window.plotter.fig.axes)
        self.assertGreater(n_axes, 0)
        window.clearScript()
        window.plotter_script = None
        window.tabWidget.setCurrentIndex(1)
        self.assertIn("g.export()", window.textWidget.toPlainText())
        window.plotData2()
        self.app.processEvents()
        self.assertEqual(self.errors, [])
        self.assertEqual(len(window.plotter_script.fig.axes), n_axes)

    def test_plot_types(self):
        self.open_chains()
        window = self.window
        for name, x, y, button, triangle in [
            ("1D", "x y", "", window.toggleFilled, False),
            ("2D filled", "x", "y", window.toggleFilled, False),
            ("2D lines", "x", "y z", window.toggleLine, False),
            ("rectangle", "x y", "z d", window.toggleFilled, False),
            ("triangle", "x y z", "", window.toggleFilled, True),
            ("colored scatter", "x", "y", window.toggleColor, False),
            ("4D", "x", "y", window.toggleZ, False),
        ]:
            with self.subTest(name):
                self.select(x, y)
                button.setChecked(True)
                window.trianglePlot.setChecked(triangle)
                window.comboBoxColor.setCurrentText("d")
                window.comboBoxZ.setCurrentText("z")
                self.make_plot()

    def test_rendering(self):
        # plots must be drawn at the full resolution of the screen; also run with scaled displays by test_high_dpi
        from PySide6.QtWidgets import QLabel

        window = self.window
        ratio = window.devicePixelRatio()
        if self.app.platformName() == "offscreen":
            self.assertEqual(ratio, float(os.environ.get("QT_SCALE_FACTOR", "1")))
        self.open_chains()
        self.select("x y")
        window.trianglePlot.setChecked(True)
        self.make_plot()
        canvas = window.canvas
        self.assertEqual(canvas.device_pixel_ratio, ratio)
        self.assertAlmostEqual(canvas.figure.dpi, window.logicalDpiX() * ratio)
        for pixels, size in zip(canvas.get_width_height(physical=True), [canvas.width(), canvas.height()]):
            self.assertAlmostEqual(pixels, size * ratio, delta=2)
        pixmap = window.scrollArea.findChild(QLabel).pixmap()
        self.assertEqual(pixmap.devicePixelRatio(), ratio)
        figure = window.plotter_script.fig
        # saved with tight bounding box, so not exactly the figure size
        self.assertAlmostEqual(pixmap.width() / (figure.get_figwidth() * window.logicalDpiX() * ratio), 1, delta=0.15)

    def run_python(self, *args, **env):
        return subprocess.Popen(
            [sys.executable, *args],
            env={**os.environ, "QT_QPA_PLATFORM": "offscreen", **env},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

    def check_processes(self, processes):
        for name, process in processes.items():
            with self.subTest(name):
                try:
                    output = process.communicate(timeout=120)[0]
                except subprocess.TimeoutExpired:
                    process.kill()
                    output = "Timed out\n" + process.communicate()[0]
                self.assertEqual(process.returncode, 0, output)

    def test_high_dpi(self):
        # the scale has to be set before Qt starts
        test = "getdist.tests.test_gui.GuiTest.test_rendering"
        self.check_processes(
            {scale: self.run_python("-m", "unittest", test, QT_SCALE_FACTOR=scale) for scale in ["1.5", "2"]}
        )

    def test_run_gui(self):
        check_settings, check_file = self.settings_file + "_check", self.settings_file + "_started"
        self.check_processes(
            {
                "run_gui": self.run_python("-c", run_gui_script, self.settings_file),
                "check_start": self.run_python("-c", run_gui_script, "--check_start", check_file, check_settings),
            }
        )
        with open(self.settings_file, encoding="utf-8") as f:
            self.assertIn("size=", f.read())
        with open(check_file, encoding="utf-8") as f:
            self.assertEqual(f.read(), getdist.__version__)
        self.assertFalse(os.path.exists(check_settings))

    def test_dialogs(self):
        from PySide6.QtWidgets import QDialog

        self.open_chains()
        window = self.window
        self.select("x y")
        window.plotData()
        for show, name in [
            (window.showMargeStats, "DialogMargeStats"),
            (window.showLikeStats, "DialogLikeStats"),
            (window.showConvergeStats, "DialogConvergeStats"),
            (window.showPCA, "DialogPCA"),
            (window.showSettings, "DialogSettings"),
            (window.showPlotSettings, "DialogPlotSettings"),
            (window.showConfigSettings, "DialogConfigSettings"),
        ]:
            with self.subTest(name):
                show()
                self.app.processEvents()
                self.assertEqual(self.errors, [])
                self.assertIn(name, [type(d).__name__ for d in window.findChildren(QDialog) if d.isVisible()])

        window.plotSettingsChanged({**window.plotSettingDlg.getDict(), "linewidth": "3"})
        self.assertEqual(window.custom_plot_settings, {"linewidth": 3})
        self.assertIn("g.settings.linewidth = 3", window.script)
        window.settingDlg.ini.params["smooth_scale_1D"] = "0.5"
        window.settingsChanged()
        self.assertIn("'smooth_scale_1D': '0.5'", window.script)
        self.assertEqual(self.errors, [])

    def test_export(self):
        self.open_chains()
        self.select("x", "y")
        self.window.plotData()
        with tempfile.TemporaryDirectory() as path:
            for name in ["plot.pdf", "plot.png"]:
                filename = os.path.join(path, name)
                with unittest.mock.patch.object(
                    self.mainwindow.QFileDialog, "getSaveFileName", return_value=(filename, "")
                ):
                    self.window.export()
                self.assertGreater(os.path.getsize(filename), 1000)
        self.assertEqual(self.errors, [])

    def test_saved_settings(self):
        self.open_chains()
        self.window.resize(600, 500)
        size = self.window.size()
        self.window.close()
        self.app.processEvents()
        window = self.new_window()
        self.assertEqual(window.rootdirname, self.chain_dir)
        self.assertEqual(window.getDirectories(), [self.chain_dir])
        for new, old in [(window.width(), size.width()), (window.height(), size.height())]:
            self.assertAlmostEqual(new, old, delta=2)


if __name__ == "__main__":
    unittest.main()
