"""Parsing of plot settings entered as text, shared by the GUIs"""

import ast
import re
from numbers import Number

from matplotlib.font_manager import font_scalings

# settings that default to None, but can be set to any text
_text_settings = ("prob_label", "param_names_for_labels")

# settings that default to None, but should be numbers
_number_settings = ("fig_width_inch", "subplot_size_ratio", "colorbar_tick_rotation", "title_limit_fontsize")


def _parse_setting(key, text, default, evaluate):
    if isinstance(default, str):
        return text
    is_number = key in _number_settings or isinstance(default, Number) and not isinstance(default, bool)
    if is_number and (
        text in font_scalings
        and ("fontsize" in key or key == "axes_labelsize")
        or text in ("auto", "default")
        and key == "axis_tick_x_rotation"
    ):
        return text
    try:
        value = evaluate(text)
    except Exception as e:
        # allow names without quotes, e.g. for colormaps
        if key in _text_settings or default is not None and not is_number and re.match(r"^\w+$", text):
            return text
        raise ValueError(f"Invalid value for {key}: {text}") from e
    can_be_none = default is None or "rotation" not in key
    if is_number and not isinstance(value, Number) and not (value is None and can_be_none):
        raise ValueError(f"{key} should be a number: {text}")
    return value


def parse_plot_settings(values, defaults, evaluate=ast.literal_eval):
    """
    Get the values of plot settings that differ from the defaults.

    :param values: dictionary of the text entered for each setting. Empty text gives the default value.
    :param defaults: :class:`~getdist.plots.GetDistPlotSettings` instance with the default settings
    :param evaluate: function to convert text to a value, by default only allowing literal values, not expressions
    :return: dictionary of changed settings. Raises ValueError if any setting is not valid.
    """
    custom = {}
    for key, text in values.items():
        if not text:
            continue
        if not hasattr(defaults, key):
            raise ValueError(f"Unknown plot setting: {key}")
        default = getattr(defaults, key)
        if text != str(default):
            custom[key] = _parse_setting(key, text, default, evaluate)
    return custom
