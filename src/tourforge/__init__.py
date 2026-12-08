"""tourforge: fast travelling salesman heuristics with Numba kernels and TSPLIB support."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("tourforge")
except PackageNotFoundError:  # running from a source tree without installation
    __version__ = "0.0.0"

from tourforge.instance import (
    Instance,
    InstanceError,
    load,
    random_clustered,
    random_uniform,
    read_tour,
    validate_tour,
    write_tour,
)
from tourforge.solver import Result, exact, solve, warmup

__all__ = [
    "Instance",
    "InstanceError",
    "Result",
    "__version__",
    "exact",
    "load",
    "random_clustered",
    "random_uniform",
    "read_tour",
    "solve",
    "validate_tour",
    "warmup",
    "write_tour",
]
