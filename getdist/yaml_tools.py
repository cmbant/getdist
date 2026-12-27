# JT 2017-19

import logging
import re

try:
    # noinspection PyPackageRequirements
    import yaml
except ModuleNotFoundError:
    raise ModuleNotFoundError("You need to install 'PyYAML' in order to load Cobaya samples.")


# Exceptions
class InputSyntaxError(Exception):
    """Syntax error in YAML input."""


# Better loader for YAML
# 1. Matches 1e2 as 100 (no need for dot, or sign after e),
#    from https://stackoverflow.com/a/30462009
# 2. Safe loader: does not construct arbitrary Python objects, as files may come from anyone
def yaml_load(text_stream, Loader=yaml.SafeLoader, file_name=None):
    class ScientificLoader(Loader):
        pass

    ScientificLoader.add_implicit_resolver(
        "tag:yaml.org,2002:float",
        re.compile(
            """^(?:
            [-+]?[0-9][0-9_]*\\.[0-9_]*(?:[eE][-+]?[0-9]+)?
            |[-+]?[0-9][0-9_]*[eE][-+]?[0-9]+
            |\\.[0-9_]+(?:[eE][-+][0-9]+)?
            |[-+]?[0-9][0-9_]*(?::[0-5]?[0-9])+\\.[0-9_]*
            |[-+]?\\.(?:inf|Inf|INF)
            |\\.(?:nan|NaN|NAN))$""",
            re.VERBOSE,
        ),
        list("-+0123456789."),
    )

    # Ignore python objects, except for simple types
    def dummy_object_loader(_loader, suffix, _node):
        if not suffix.startswith("name:"):
            logging.warning("Ignoring python object in yaml, using None: %s", suffix)

    ScientificLoader.add_multi_constructor("tag:yaml.org,2002:python/", dummy_object_loader)
    for tag, constructor in {
        "tuple": lambda loader, node: tuple(loader.construct_sequence(node, deep=True)),
        "list": lambda loader, node: loader.construct_sequence(node, deep=True),
        "dict": lambda loader, node: loader.construct_mapping(node, deep=True),
        "str": yaml.SafeLoader.construct_scalar,
        "unicode": yaml.SafeLoader.construct_scalar,
        "int": yaml.SafeLoader.construct_yaml_int,
        "long": yaml.SafeLoader.construct_yaml_int,
        "float": yaml.SafeLoader.construct_yaml_float,
        "bool": yaml.SafeLoader.construct_yaml_bool,
    }.items():
        ScientificLoader.add_constructor("tag:yaml.org,2002:python/" + tag, constructor)
    try:
        return yaml.load(text_stream, ScientificLoader)
    # Redefining the general exception to give more user-friendly information
    except yaml.YAMLError as exception:
        errstr = "Error in your input file " + ("'" + file_name + "'" if file_name else "")
        if hasattr(exception, "problem_mark"):
            line = 1 + exception.problem_mark.line
            column = 1 + exception.problem_mark.column
            signal = " --> "
            signal_right = "    <---- "
            sep = "|"
            context = 4
            lines = text_stream.split("\n")
            pre = (("\n" + " " * len(signal) + sep).join([""] + lines[max(line - 1 - context, 0) : line - 1])) + "\n"
            errorline = signal + sep + lines[line - 1] + signal_right + f"column {column}"
            post = (
                ("\n" + " " * len(signal) + sep).join(
                    [""] + lines[line + 1 - 1 : min(line + 1 + context - 1, len(lines))]
                )
            ) + "\n"
            raise InputSyntaxError(
                errstr
                + f" at line {line}, column {column}."
                + pre
                + errorline
                + post
                + "Maybe inconsistent indentation, '=' instead of ':', "
                "no space after ':', or a missing ':' on an empty group?"
            )
        else:
            raise InputSyntaxError(errstr)


def yaml_load_file(input_file):
    """Wrapper to load a yaml file."""
    with open(input_file, encoding="utf-8-sig") as f:
        lines = "".join(f.readlines())
    return yaml_load(lines, file_name=input_file)
