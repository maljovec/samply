"""Synthetic test data: fixed shapes and clusters in the unit hypercube.

These are not designs for covering a domain, like the strategies in
:mod:`samply.strategies`, but test sets with known structure, built for
topology and clustering experiments: blobs, holes, nested shells, branches
that meet, curves and parallel stripes. Every point lies in the unit
hypercube, and every function takes ``rng`` as the strategies do.
"""

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from samply.domains import Sphere
from samply.strategies import RNG, _check_count


def _check_dimension(dimension: int, minimum: int = 1) -> int:
    if isinstance(dimension, bool) or not isinstance(dimension, int | np.integer):
        raise TypeError("dimension must be an integer.")
    if dimension < minimum:
        raise ValueError(f"dimension must be at least {minimum}.")
    return int(dimension)


def _shell_radii(
    low: float, high: float, dimension: int, count: int, rng: np.random.Generator
) -> npt.NDArray[np.float64]:
    """Draw radii so points are uniform in volume between ``low`` and ``high``."""
    u = rng.random((count, 1))
    return (low**dimension + u * (high**dimension - low**dimension)) ** (1 / dimension)


def normal(count: int, dimension: int, *, rng: RNG = None) -> npt.NDArray[np.float64]:
    """Sample points from a normal distribution centered in the unit hypercube.

    Each coordinate is drawn independently from a normal distribution with
    mean 0.5 and standard deviation 0.15, then clipped to ``[0, 1]``, so the
    rare draws outside the hypercube land on its faces. Pick this to
    concentrate points around the center while still reaching toward the
    edges; for several centers, see :func:`multimodal`.

    Parameters
    ----------
    count : int
        The number of points to sample.
    dimension : int
        The number of coordinates of each point.
    rng : int, numpy.random.Generator or None
        The source of randomness, or a seed for one. The same seed gives the
        same points.

    Returns
    -------
    npt.NDArray[np.float64]
        A ``(count, dimension)`` array of points in the unit hypercube.
    """
    dimension = _check_dimension(dimension)
    generator = np.random.default_rng(rng)
    points = generator.normal(0.5, 0.15, size=(_check_count(count), dimension))
    return np.clip(points, 0, 1)


def multimodal(
    count: int,
    dimension: int,
    *,
    means: Sequence[Sequence[float] | npt.NDArray[np.floating]] | None = None,
    covariances: Sequence[Sequence[Sequence[float]] | npt.NDArray[np.floating]]
    | None = None,
    rng: RNG = None,
) -> npt.NDArray[np.float64]:
    """Sample points from a mixture of normal distributions in the unit hypercube.

    Each point picks one of the normal distributions at random, with equal
    probability, and is drawn from it, then clipped to ``[0, 1]``. Pick this
    for data with several clusters of different sizes and spreads, such as a
    test set for clustering or for adaptive sampling. By default there are
    three clusters centered on the main diagonal: a wide one at the center and
    two tight ones at one third and two thirds of the way along it.

    Parameters
    ----------
    count : int
        The number of points to sample.
    dimension : int
        The number of coordinates of each point.
    means : sequence of array_like, optional
        The center of each normal distribution, each of length ``dimension``.
        Defaults to 0.5, 2/3 and 1/3 in every coordinate.
    covariances : sequence of array_like, optional
        The ``(dimension, dimension)`` covariance matrix of each normal
        distribution, one per mean. Defaults to 0.0125, 0.001 and 0.001 times
        the identity.
    rng : int, numpy.random.Generator or None
        The source of randomness, or a seed for one. The same seed gives the
        same points.

    Returns
    -------
    npt.NDArray[np.float64]
        A ``(count, dimension)`` array of points in the unit hypercube.

    Raises
    ------
    ValueError
        If there are fewer covariance matrices than means.
    """
    dimension = _check_dimension(dimension)
    count = _check_count(count)
    if means is None:
        means = [np.full(dimension, c) for c in (0.5, 2 / 3, 1 / 3)]
    if covariances is None:
        covariances = [s * np.eye(dimension) for s in (0.0125, 0.001, 0.001)]
    if len(covariances) < len(means):
        raise ValueError(
            f"multimodal needs one covariance matrix per mean, but got "
            f"{len(covariances)} for {len(means)} means."
        )
    generator = np.random.default_rng(rng)
    points = np.zeros((count, dimension))
    clusters = generator.integers(len(means), size=count)
    for i, (mean, covariance) in enumerate(zip(means, covariances, strict=False)):
        members = clusters == i
        points[members] = generator.multivariate_normal(
            mean, covariance, size=members.sum()
        )
    return np.clip(points, 0, 1)


def shell(count: int, dimension: int, *, rng: RNG = None) -> npt.NDArray[np.float64]:
    """Sample points uniformly by volume from a spherical shell in the unit cube.

    The shell is centered at 0.5 with inner radius 0.25 and outer radius 0.5,
    and radii are drawn so the points are uniform in the shell's volume. Pick
    this for a test set with a hole in the middle, such as data whose
    structure is a sphere rather than a blob. In higher dimensions most of the
    shell's volume, and so most of its points, lies near its outer radius.

    Parameters
    ----------
    count : int
        The number of points to sample.
    dimension : int
        The number of coordinates of each point.
    rng : int, numpy.random.Generator or None
        The source of randomness, or a seed for one. The same seed gives the
        same points.

    Returns
    -------
    npt.NDArray[np.float64]
        A ``(count, dimension)`` array of points in the unit hypercube.
    """
    dimension = _check_dimension(dimension)
    count = _check_count(count)
    generator = np.random.default_rng(rng)
    directions = Sphere(dimension).uniform(count, generator)
    radii = _shell_radii(0.5, 1.0, dimension, count, generator)
    return (radii * directions + 1) / 2


def concentric_shells(
    count: int,
    dimension: int,
    *,
    levels: int = 2,
    gap_ratio: float = 0.4,
    rng: RNG = None,
) -> npt.NDArray[np.float64]:
    """Sample points from ``levels`` concentric spherical shells in the unit cube.

    Each point picks a shell at random, and radii are drawn so the points are
    uniform in the volume of their shell. The shells are separated by gaps,
    and the innermost shell surrounds a hole of the same width at the center;
    the outermost shell reaches the faces of the unit hypercube. Since every
    shell gets the same share of points, the inner, smaller shells are more
    densely filled. Pick this for nested clusters that no straight line or
    plane can separate, such as a test set for clustering or classification.

    Parameters
    ----------
    count : int
        The number of points to sample.
    dimension : int
        The number of coordinates of each point.
    levels : int
        The number of shells.
    gap_ratio : float
        The width of each gap, including the hole at the center, as a fraction
        of the width of a shell.
    rng : int, numpy.random.Generator or None
        The source of randomness, or a seed for one. The same seed gives the
        same points.

    Returns
    -------
    npt.NDArray[np.float64]
        A ``(count, dimension)`` array of points in the unit hypercube.
    """
    dimension = _check_dimension(dimension)
    count = _check_count(count)
    generator = np.random.default_rng(rng)
    shells = generator.integers(levels, size=count)
    width = 1 / (levels * (gap_ratio + 1))
    gap = width * gap_ratio
    radii = np.zeros((count, 1))
    low = gap
    for i in range(levels):
        members = shells == i
        radii[members] = _shell_radii(
            low, low + width, dimension, int(members.sum()), generator
        )
        low += width + gap
    directions = Sphere(dimension).uniform(count, generator)
    return (radii * directions + 1) / 2


def cross(count: int, dimension: int, *, rng: RNG = None) -> npt.NDArray[np.float64]:
    """Sample points near the diagonals of the unit hypercube.

    The first coordinate of each point is uniform in ``[0.2, 0.8]``. Every
    other coordinate equals it plus uniform noise in ``[-0.1, 0.1]``, and is
    then reflected to one minus itself with probability one half,
    independently of the others, so the points lie in thin bands along the
    diagonals through the center of the unit hypercube: an X in 2-D. Pick this
    for a non-manifold test shape whose branches meet at a single point.

    Parameters
    ----------
    count : int
        The number of points to sample.
    dimension : int
        The number of coordinates of each point, at least 2.
    rng : int, numpy.random.Generator or None
        The source of randomness, or a seed for one. The same seed gives the
        same points.

    Returns
    -------
    npt.NDArray[np.float64]
        A ``(count, dimension)`` array of points in the unit hypercube.
    """
    dimension = _check_dimension(dimension, 2)
    count = _check_count(count)
    generator = np.random.default_rng(rng)
    x = generator.uniform(0.2, 0.8, size=(count, 1))
    y = x + generator.uniform(-0.1, 0.1, size=(count, dimension - 1))
    reflected = generator.random((count, dimension - 1)) < 0.5
    y[reflected] = 1 - y[reflected]
    return np.hstack((x, y))


def curve(count: int, dimension: int, *, rng: RNG = None) -> npt.NDArray[np.float64]:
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
    dimension : int
        The number of coordinates of each point, at least 2.
    rng : int, numpy.random.Generator or None
        The source of randomness, or a seed for one. The same seed gives the
        same points.

    Returns
    -------
    npt.NDArray[np.float64]
        A ``(count, dimension)`` array of points in the unit hypercube.
    """
    dimension = _check_dimension(dimension, 2)
    count = _check_count(count)
    generator = np.random.default_rng(rng)
    x = generator.uniform(0.05, 0.95, size=(count, 1))
    noise = generator.uniform(-0.1, 0.1, size=(count, dimension - 1))
    return np.hstack((x, x + 0.5 * np.sin(2 * np.pi * x) + noise))


def stripes(count: int, dimension: int, *, rng: RNG = None) -> npt.NDArray[np.float64]:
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
    dimension : int
        The number of coordinates of each point, at least 2.
    rng : int, numpy.random.Generator or None
        The source of randomness, or a seed for one. The same seed gives the
        same points.

    Returns
    -------
    npt.NDArray[np.float64]
        A ``(count, dimension)`` array of points in the unit hypercube.
    """
    dimension = _check_dimension(dimension, 2)
    count = _check_count(count)
    generator = np.random.default_rng(rng)
    # Each stripe's offset, and the stretch of the first coordinate it covers
    offsets = np.array([-0.5, 0.0, 0.5])
    lows = np.array([0.6, 0.0, 0.2])
    highs = np.array([0.8, 0.5, 0.5])
    stripe = generator.integers(3, size=count)
    x = generator.uniform(lows[stripe], highs[stripe])[:, None]
    noise = generator.uniform(-0.05, 0.05, size=(count, dimension - 1))
    return np.hstack((x, np.clip(x + noise + offsets[stripe, None], 0, 1)))
