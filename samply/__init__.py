import importlib.metadata

from . import datasets, domains, strategies
from .domains import (
    Ball,
    Box,
    Domain,
    Grassmannian,
    Simplex,
    Sphere,
    Stiefel,
    Transformed,
)
from .strategies import (
    cvt,
    grid,
    halton,
    latinized_cvt,
    lhs,
    poisson_disk,
    sobol,
    uniform,
)

__all__ = [
    "Ball",
    "Box",
    "Domain",
    "Grassmannian",
    "Simplex",
    "Sphere",
    "Stiefel",
    "Transformed",
    "cvt",
    "datasets",
    "domains",
    "grid",
    "halton",
    "latinized_cvt",
    "lhs",
    "poisson_disk",
    "sobol",
    "strategies",
    "uniform",
]

try:
    __version__ = importlib.metadata.version("samply")
except importlib.metadata.PackageNotFoundError:  # pragma: no cover
    # Running from a source tree without installed metadata
    __version__ = "0+unknown"
