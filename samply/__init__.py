import importlib.metadata

from . import ball, directional, hypercube, shape, subspace
from .nullspace import nullspace

__all__ = ["ball", "directional", "hypercube", "shape", "subspace", "nullspace"]

try:
    __version__ = importlib.metadata.version("samply")
except importlib.metadata.PackageNotFoundError:  # pragma: no cover
    # Running from a source tree without installed metadata
    __version__ = "0+unknown"
