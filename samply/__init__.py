import importlib.metadata

from . import (
    ball,
    datasets,
    directional,
    domains,
    hypercube,
    shape,
    strategies,
    subspace,
)
from .domains import Ball, Box, Domain, Sphere
from .nullspace import nullspace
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
    "Sphere",
    "cvt",
    "grid",
    "halton",
    "latinized_cvt",
    "lhs",
    "poisson_disk",
    "sobol",
    "uniform",
    "ball",
    "datasets",
    "directional",
    "domains",
    "hypercube",
    "shape",
    "strategies",
    "subspace",
    "nullspace",
]

try:
    __version__ = importlib.metadata.version("samply")
except importlib.metadata.PackageNotFoundError:  # pragma: no cover
    # Running from a source tree without installed metadata
    __version__ = "0+unknown"
