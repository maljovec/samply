import numpy as np
import numpy.typing as npt

import samply.directional

# TODO: Decouple all of these shapes from the underlying uniform distribution.
# For some of these, this means do a D-1 distribution of points and then
# mapping it into these shapes. e.g., the S curve in 2D could be generated
# from a CVT sampling in 1D and then adding the noise to make the manifold...
# I don't think this is right or generalizable.


def _shell_radii(
    low: float, high: float, dimensionality: int, count: int
) -> npt.NDArray[np.float64]:
    """Draw radii so points are uniform in volume between ``low`` and ``high``."""
    u = np.random.uniform(size=(count, 1))
    return (low**dimensionality + u * (high**dimensionality - low**dimensionality)) ** (
        1.0 / dimensionality
    )


def shell(count: int = 1, dimensionality: int = 2) -> npt.NDArray[np.float64]:
    """Sample points uniformly by volume from a spherical shell in the unit cube.

    The shell is centered at 0.5 with inner radius 0.25 and outer radius 0.5,
    and radii are drawn so the points are uniform in the shell's volume.
    """
    directions = samply.directional._random_directions(count, dimensionality)
    r = _shell_radii(0.5, 1.0, dimensionality, count)
    X = ((r * directions) + 1) / 2.0
    return X


def concentric_shells(
    count: int = 1, dimensionality: int = 2, levels: int = 2, gap_ratio: float = 0.4
) -> npt.NDArray[np.float64]:
    """Sample points from ``levels`` concentric spherical shells in the unit cube.

    Each point picks a shell at random, and radii are drawn so the points are
    uniform in the volume of their shell.
    """
    a = np.random.choice(a=range(levels), size=count)
    width = 1 / (levels * (gap_ratio + 1))
    gap = width * gap_ratio
    low = gap
    r = np.zeros((count, 1))
    for i in range(levels):
        high = low + width
        mask = np.where(a == i)[0]
        r[mask] = _shell_radii(low, high, dimensionality, len(mask))
        low = high + gap

    directions = samply.directional._random_directions(count, dimensionality)
    X = ((r * directions) + 1) / 2.0
    return X


def cross(count: int = 1, dimensionality: int = 2) -> npt.NDArray[np.float64]:
    sgn = np.random.choice(a=[False, True], size=(count, dimensionality - 1))
    low = 0.2
    high = 0.8
    x = np.random.uniform(low=low, high=high, size=(count, 1))
    y = x + np.random.uniform(low=-0.1, high=0.1, size=(count, dimensionality - 1))
    y[sgn] = 1 - y[sgn]
    X = np.hstack((x, y))
    return X


def curve(count: int = 1, dimensionality: int = 2) -> npt.NDArray[np.float64]:
    low = 0.05
    high = 0.95
    x = np.random.uniform(low=low, high=high, size=(count, 1))
    y = (
        x
        + 0.5 * np.sin(2 * np.pi * x)
        + np.random.uniform(low=-0.1, high=0.1, size=(count, dimensionality - 1))
    )
    X = np.hstack((x, y))
    return X


def stripes(count: int = 1, dimensionality: int = 2) -> npt.NDArray[np.float64]:
    b = np.random.choice(a=[-0.5, 0.0, 0.5], size=(count, 1))
    low = 0.0
    high = 0.5
    x = np.random.uniform(low=low, high=high, size=(count, 1))
    mask = np.where(b < 0)[0]
    low = 0.6
    high = 0.8
    x[mask] = np.random.uniform(low=low, high=high, size=(len(mask), 1))
    mask = np.where(b > 0)[0]
    low = 0.2
    high = 0.5
    x[mask] = np.random.uniform(low=low, high=high, size=(len(mask), 1))
    eps = np.random.uniform(low=-0.05, high=0.05, size=(count, dimensionality - 1))
    y = np.clip(x + eps + b, 0, 1)
    X = np.hstack((x, y))
    return X
