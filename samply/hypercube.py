import logging
import warnings
from collections.abc import Sequence

import ghalton
import numpy as np
import numpy.typing as npt
import pydoe
from sklearn import neighbors

logger = logging.getLogger(__name__)


def uniform(count: int = 1, dimensionality: int = 2) -> npt.NDArray[np.float64]:
    """Sample points uniformly at random from the unit hypercube.

    Each coordinate is drawn independently and uniformly from ``[0, 1)``. This
    is the simplest, cheapest design and the baseline for the others, but
    random points leave visible clumps and gaps; for an even cover, see
    :func:`cvt`, :func:`lhs` or :func:`halton`.

    Parameters
    ----------
    count : int
        The number of points to sample.
    dimensionality : int
        The dimensionality of the hypercube.

    Returns
    -------
    npt.NDArray[np.float64]
        A ``(count, dimensionality)`` array of points in the unit hypercube.
    """
    return np.random.uniform(size=(count, dimensionality))


def grid(count: int = 1, dimensionality: int = 2) -> npt.NDArray[np.float64]:
    """Place points on a regular grid over the unit hypercube.

    The grid has the same number of evenly spaced values along every axis,
    including 0 and 1, so it covers the faces and corners of the hypercube.
    Pick this for a deterministic, evenly spaced design in a few dimensions,
    such as a parameter sweep. Use a ``count`` that is a perfect
    ``dimensionality``-th power (100 in 2-D, 1000 in 3-D) to get a complete
    grid. The number of points a grid needs grows exponentially with the
    dimensionality, and every point shares its coordinates with many others;
    in higher dimensions, see :func:`lhs` or :func:`halton` instead.

    Parameters
    ----------
    count : int
        The number of points to sample.
    dimensionality : int
        The dimensionality of the hypercube.

    Returns
    -------
    npt.NDArray[np.float64]
        A ``(count, dimensionality)`` array of grid points.
    """
    numPoints = np.ceil(count ** (1.0 / dimensionality)).astype("int")
    temp = np.meshgrid(
        *[np.linspace(0, 1, numPoints)[:] for i in range(dimensionality)]
    )
    return np.vstack([axis.ravel() for axis in temp]).T[:count]


def normal(count: int = 1, dimensionality: int = 2) -> npt.NDArray[np.float64]:
    """Sample points from a normal distribution centered in the unit hypercube.

    Each coordinate is drawn independently from a normal distribution with
    mean 0.5 and standard deviation 0.15, then clipped to ``[0, 1]``, so the
    rare draws outside the hypercube land on its faces. Pick this to
    concentrate samples around the center of the domain while still reaching
    toward its edges; for several centers, see :func:`multimodal`.

    Parameters
    ----------
    count : int
        The number of points to sample.
    dimensionality : int
        The dimensionality of the hypercube.

    Returns
    -------
    npt.NDArray[np.float64]
        A ``(count, dimensionality)`` array of points in the unit hypercube.
    """
    return np.clip(
        np.random.normal(loc=0.5, scale=0.15, size=(count, dimensionality)),
        0,
        1,
    )


def cvt(
    count: int = 1,
    dimensionality: int = 2,
    max_iterations: int = 1000000,
    epsilon: float = 1e-6,
    verbose: bool | None = None,
    update_size: int = 10000,
) -> npt.NDArray[np.float64]:
    """Sample a centroidal Voronoi tessellation of the unit hypercube.

    Generators start uniformly at random and are moved toward random query
    points until the sum of squared moves of the most recently moved generator
    falls below ``epsilon**2``, or ``max_iterations`` is reached.

    In a centroidal Voronoi tessellation each point sits at the center of mass
    of the region of the hypercube closer to it than to any other point, so the
    points are spread evenly, with no clumps or gaps. Pick this for a
    well-spaced design when a moderate number of points is worth some
    computation; it is much slower than the other samplers, especially for
    many points or a tight ``epsilon``.

    Parameters
    ----------
    count : int
        The number of points to sample.
    dimensionality : int
        The dimensionality of the hypercube.
    max_iterations : int
        The maximum number of moves, one per random query point.
    epsilon : float
        The convergence tolerance on the size of a move. With ``epsilon`` 0
        every one of the ``max_iterations`` moves is made.
    verbose : bool, optional
        Deprecated and ignored. Progress, and at the end the largest distance
        from a point to its nearest neighbor, are logged at DEBUG on the
        ``samply.hypercube`` logger instead.
    update_size : int
        How many random query points to draw at a time. The nearest point to
        each query in a batch is found when the batch is drawn.

    Returns
    -------
    npt.NDArray[np.float64]
        A ``(count, dimensionality)`` array; empty when ``count`` is 0.
    """
    if verbose is not None:
        warnings.warn(
            "verbose is deprecated; set the samply logger to DEBUG to see progress",
            DeprecationWarning,
            stacklevel=2,
        )
    if count == 0:
        return np.empty((0, dimensionality))

    points = np.random.uniform(0, 1, size=(count, dimensionality))
    nn = neighbors.NearestNeighbors(n_neighbors=1)
    nn.fit(points)

    ji = np.ones(count)
    error = np.ones(count)
    maxErrorId = -1
    maxError = 0.0

    query_points = np.random.uniform(0, 1, size=(update_size, dimensionality))
    sites = nn.kneighbors(query_points, return_distance=False)

    for i in range(max_iterations):
        if i % update_size == 0 and i > 0:
            logger.debug("Iter %d err = %g", i, np.sqrt(maxError))

        p = query_points[i % update_size]
        closest = sites[i % update_size]

        px = np.array(points[closest])
        points[closest] = (ji[closest] * px + p) / (ji[closest] + 1)
        sumdiff = np.sum((px - points[closest]) ** 2)

        if i % update_size == 0:
            nn.fit(points)
            query_points = np.random.uniform(0, 1, size=(update_size, dimensionality))
            sites = nn.kneighbors(query_points, return_distance=False)

        ji[closest] = ji[closest] + 1

        if epsilon > 0:
            error[closest] = sumdiff

            # Approximation of the max error without the need to
            # traverse all of the points
            if maxErrorId == closest:
                maxError = error[closest]
            elif error[closest] > maxError:
                maxErrorId = closest
                maxError = error[closest]

            if maxError < epsilon**2:
                logger.debug("Converged at %d err = %g", i, np.sqrt(maxError))
                break

    # The maximin distance costs a neighbor search, so skip it unless logged
    if logger.isEnabledFor(logging.DEBUG):
        nn = neighbors.NearestNeighbors(n_neighbors=2)
        nn.fit(points)
        distances, _ = nn.kneighbors(points, return_distance=True)
        maximinDist = np.max(distances[:, 1])

        logger.debug("maximin distance = %g", maximinDist)
    return points


def lhs(count: int = 1, dimensionality: int = 2) -> npt.NDArray[np.float64]:
    """Sample a Latin hypercube design in the unit hypercube.

    Each axis is divided into ``count`` equal intervals, and every interval of
    every axis holds exactly one point, at a random position within it; the
    intervals are matched up across axes at random. Every one-dimensional
    projection of the design is therefore evenly spread, however many
    dimensions there are. Pick this for a small number of runs over many input
    variables, as in computer experiments and sensitivity studies, where each
    variable's full range should be covered.

    Parameters
    ----------
    count : int
        The number of points to sample.
    dimensionality : int
        The dimensionality of the hypercube.

    Returns
    -------
    npt.NDArray[np.float64]
        A ``(count, dimensionality)`` array of points in the unit hypercube.
    """
    return pydoe.lhs(dimensionality, count)


def halton(
    count: int = 1, dimensionality: int = 2, seed: int = 0
) -> npt.NDArray[np.float64]:
    """Take the first points of a generalized Halton sequence.

    The Halton sequence is a deterministic, low-discrepancy sequence: its
    points cover the unit hypercube more evenly than random points, and every
    prefix of it is itself evenly spread. Each coordinate reverses the digits
    of the point's index in a different prime base. The generalized sequence
    also permutes those digits, which breaks up the correlations the plain
    sequence shows between coordinates with large bases in higher dimensions.
    Pick this for quasi-Monte Carlo integration or for an even cover that can
    be extended by asking for more points.

    Parameters
    ----------
    count : int
        The number of points to take.
    dimensionality : int
        The dimensionality of the hypercube.
    seed : int
        Selects the digit permutations. The same ``seed`` always gives the
        same points, independent of NumPy's random state.

    Returns
    -------
    npt.NDArray[np.float64]
        A ``(count, dimensionality)`` array of points in the unit hypercube.
    """
    sequencer = ghalton.GeneralizedHalton(dimensionality, seed)
    return np.array(sequencer.get(count), dtype=float).reshape(count, dimensionality)


# def distinct_mixture(count, dimensionality):
#     a = np.random.choice(a=[0, 1, 2], size=count)
#     cov = 0.00125 * np.eye(dimensionality)
#     means = []
#     means.append(0.25 * np.ones(dimensionality))
#     means.append(0.5 * np.ones(dimensionality))
#     means.append(0.75 * np.ones(dimensionality))
#     covs = [0.00125 * np.eye(dimensionality)]*3

#     # Set every other dimension to 0.25
#     mean[1::2] = 0.25
#     X[mask] = np.clip(
#         np.random.multivariate_normal(mean, cov, size=len(mask)), 0, 1
#     )
#     return X


def multimodal(
    count: int,
    dimensionality: int,
    means: Sequence[Sequence[float] | npt.NDArray[np.floating]] | None = None,
    covariances: Sequence[Sequence[Sequence[float]] | npt.NDArray[np.floating]]
    | None = None,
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
    dimensionality : int
        The dimensionality of the hypercube.
    means : sequence of array_like, optional
        The center of each normal distribution, each of length
        ``dimensionality``. Defaults to 0.5, 2/3 and 1/3 in every coordinate.
    covariances : sequence of array_like, optional
        The ``(dimensionality, dimensionality)`` covariance matrix of each
        normal distribution, one per mean. Defaults to 0.0125, 0.001 and 0.001
        times the identity.

    Returns
    -------
    npt.NDArray[np.float64]
        A ``(count, dimensionality)`` array of points in the unit hypercube.
    """
    if means is None:
        means = []
        means.append(0.5 * np.ones(dimensionality))
        means.append(2.0 / 3.0 * np.ones(dimensionality))
        means.append(1.0 / 3.0 * np.ones(dimensionality))

    if covariances is None:
        covariances = []
        covariances.append(0.0125 * np.eye(dimensionality))
        covariances.append(0.001 * np.eye(dimensionality))
        covariances.append(0.001 * np.eye(dimensionality))

    X = np.zeros((count, dimensionality))
    a = np.random.choice(a=range(len(means)), size=count)
    for i in range(len(means)):
        mean = means[i]
        cov = covariances[i]
        mask = np.where(a == i)[0]
        X[mask] = np.clip(
            np.random.multivariate_normal(mean, cov, size=len(mask)), 0, 1
        )
    return X
