getdist.plots
==================================

.. currentmodule:: getdist.plots

This module is used for making plots from samples. The :func:`~.plots.get_single_plotter` and :func:`~get_subplot_plotter` functions are used to make a plotter instance,
which is then used to make and export plots.

Many plotter functions take a **roots** argument, which is either a root name for
some chain files, or an in-memory :class:`~.mcsamples.MCSamples` instance. You can also make comparison plots by giving a list of either of these.

Parameter are referenced simply by name (as specified in the .paramnames file when loading from file, or set in the :class:`~.mcsamples.MCSamples` instance).
For functions that takes lists of parameters, these can be just lists of names.
You can also use glob patterns to match specific subsets of parameters (e.g. *x\** to match all parameters with names starting with *x*).

Prior contour complements
-------------------------

Pass ``prior=prior_samples`` to :meth:`GetDistPlotter.plot_2d`, :meth:`GetDistPlotter.plots_2d`,
:meth:`GetDistPlotter.triangle_plot`, or :meth:`GetDistPlotter.rectangle_plot` to show a sampled prior
behind the posterior contours. The prior can be a chain root name, an :class:`~getdist.mcsamples.MCSamples`
instance, or a supported Gaussian mixture, just like a posterior root.

For the usual 68% and 95% contours, the prior's 68% region stays transparent, the region between 68%
and 95% is light gray, and the region outside 95% is darker gray. These are complements of marginalized
credible regions, rather than exact boundaries of the prior's support. Contour probabilities follow the
prior samples' analysis settings and ``settings.num_plot_contours``. Repeated density thresholds, as can
occur for a flat prior, are drawn as a single boundary.

The prior does not expand automatic posterior axis limits. Shading covers the visible axes, including
areas outside the prior density grid, and follows subsequent limit changes. An empty posterior list
(``roots=[]`` or ``None``) uses the prior to determine parameters and limits. Triangle plots shade both
lower and upper 2D panels; their diagonal curves contain only the posterior roots and are empty in a
prior-only plot. Prior overlays cannot be combined with ``plot_3d_with_param``.

Use ``prior_args`` for prior contour arguments such as ``color``, ``cols``, ``alpha``, ``zorder``,
``contour_levels`` or ``mask_function``. The defaults are base gray ``"0.8"``, alpha 1, and zorder 0.5,
with paler shades toward the interior. An explicit ``cols`` sequence is ordered from the darkest exterior
inward; the innermost region always remains transparent. ``contour_levels`` specifies density thresholds,
as in :meth:`GetDistPlotter.add_2d_contours`, rather than enclosed probabilities. The posterior's
``mask_function`` is also used for the prior unless overridden in ``prior_args``.

A gray legend entry labelled ``Prior`` is added once per figure. Set ``prior_label`` to customize it,
or use ``prior_label=None`` to omit it. Posterior ``legend_labels`` and ``label_order`` continue to refer
only to posterior entries, with the prior appended afterward. Set ``settings.line_labels=False`` to
suppress automatic legends. Starting a new plot clears the prior legend entry.

.. plot::
   :include-source:

   import numpy as np
   from getdist import plots
   from getdist.gaussian_mixtures import GaussianND

   posterior = GaussianND([0, 0], np.eye(2), names=["x", "y"], label="Posterior")
   prior = GaussianND([0, 0], np.array([[2, 0.8], [0.8, 2]]), names=["x", "y"])
   g = plots.get_single_plotter(width_inch=4)
   g.plot_2d(posterior, ["x", "y"], filled=True, prior=prior)

The same arguments work on grids::

   g = plots.get_subplot_plotter()
   g.triangle_plot(posterior, ["x", "y"], filled=True, prior=prior,
                   prior_args={"color": "0.7", "alpha": 0.8}, prior_label="Input prior")

For low-level plotting, use ``inverse=True`` with :meth:`GetDistPlotter.add_2d_contours`
or :meth:`GetDistPlotter.add_2d_density_contours`. This implies filled contours and returns the density's
bounds as usual; callers of these low-level methods manage their own plot limits and legends.

.. autosummary::
   :toctree: _summaries
   :nosignatures:

   get_single_plotter
   get_subplot_plotter
   GetDistPlotter
   GetDistPlotSettings

.. automodule:: getdist.plots
   :members:
   :exclude-members: makeList, getSinglePlotter, getSubplotPlotter, getPlotter, RootInfo
