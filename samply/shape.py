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

    Pick this for a test set with a hole in the middle, such as data whose
    structure is a sphere rather than a blob. In higher dimensions most of the
    shell's volume, and so most of its points, lies near its outer radius.

    Parameters
    ----------
    count : int
        The number of points to sample.
    dimensionality : int
        The dimensionality of the space.

    Returns
    -------
    npt.NDArray[np.float64]
        A ``(count, dimensionality)`` array of points in the unit hypercube.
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

    The shells are separated by gaps, and the innermost shell surrounds a hole
    of the same width at the center; the outermost shell reaches the faces of
    the unit hypercube. Since every shell gets the same share of points, the
    inner, smaller shells are more densely filled. Pick this for nested
    clusters that no straight line or plane can separate, such as a test set
    for clustering or classification.

    Parameters
    ----------
    count : int
        The number of points to sample.
    dimensionality : int
        The dimensionality of the space.
    levels : int
        The number of shells.
    gap_ratio : float
        The width of each gap, including the hole at the center, as a fraction
        of the width of a shell.

    Returns
    -------
    npt.NDArray[np.float64]
        A ``(count, dimensionality)`` array of points in the unit hypercube.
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
    """Sample points near the diagonals of the unit hypercube.

    The first coordinate of each point is uniform in ``[0.2, 0.8]``. Every
    other coordinate equals it plus uniform noise in ``[-0.1, 0.1]``, and is
    then reflected to one minus itself with probability one half, independently
    of the others, so the points lie in thin bands along the diagonals through
    the center of the unit hypercube: an X in 2-D. Pick this for a
    non-manifold test shape whose branches meet at a single point.

    Parameters
    ----------
    count : int
        The number of points to sample.
    dimensionality : int
        The dimensionality of the space.

    Returns
    -------
    npt.NDArray[np.float64]
        A ``(count, dimensionality)`` array of points.
    """
    sgn = np.random.choice(a=[False, True], size=(count, dimensionality - 1))
    low = 0.2
    high = 0.8
    x = np.random.uniform(low=low, high=high, size=(count, 1))
    y = x + np.random.uniform(low=-0.1, high=0.1, size=(count, dimensionality - 1))
    y[sgn] = 1 - y[sgn]
    X = np.hstack((x, y))
    return X


def curve(count: int = 1, dimensionality: int = 2) -> npt.NDArray[np.float64]:
    """Sample points near a sine-shaped curve.

    The first coordinate of each point is uniform in ``[0.05, 0.95]``, and
    every other coordinate is ``x + 0.5 * sin(2 * pi * x)`` of that first
    coordinate ``x``, plus independent uniform noise in ``[-0.1, 0.1]``. The
    points lie in a thin band around a curve that bends back and forth inside
    the unit hypercube. Pick this for a nonlinear test shape that a straight
    line fits poorly.

    Parameters
    ----------
    count : int
        The number of points to sample.
    dimensionality : int
        The dimensionality of the space.

    Returns
    -------
    npt.NDArray[np.float64]
        A ``(count, dimensionality)`` array of points.
    """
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
    """Sample points from three parallel diagonal stripes in the unit hypercube.

    Each point picks one of three stripes at random. Every coordinate after
    the first equals the first plus the stripe's offset (-0.5, 0 or 0.5) and
    independent uniform noise in ``[-0.05, 0.05]``, clipped to ``[0, 1]``. The
    stripes are parallel to the main diagonal and cover different stretches of
    the first coordinate. Pick this for separate, parallel clusters, such as a
    test set for clustering or classification.

    Parameters
    ----------
    count : int
        The number of points to sample.
    dimensionality : int
        The dimensionality of the space.

    Returns
    -------
    npt.NDArray[np.float64]
        A ``(count, dimensionality)`` array of points.
    """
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
