"""EvalLab: evaluation reports you can defend."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("evallab")
except PackageNotFoundError:  # source checkout without installed metadata
    __version__ = "1.0.1"
