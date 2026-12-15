import logging
import warnings

import numpy as np
import numpy.typing as npt
from sklearn import neighbors

logger = logging.getLogger(__name__)


def uniform(count: int = 1, dimensionality: int = 2) -> npt.NDArray[np.float64]:
    """Sample unit vectors uniformly at random from the unit sphere.

    Every direction is equally likely: each sample is a normally distributed
    vector scaled to unit length, so the points cover the surface of the unit
    ball with no preferred direction. Pick this for random directions, such as
    random search or perturbation directions; for directions that are spread
    evenly rather than at random, see :func:`cvt`, and for directions
    orthogonal to a given vector, see
    :func:`samply.subspace.orthogonal_directional`.

    In higher dimensions, two random directions are almost always nearly
    orthogonal.

    Parameters
    ----------
    count : int
        The number of directions to sample.
    dimensionality : int
        The dimensionality of the space.

    Returns
    -------
    npt.NDArray[np.float64]
        A ``(count, dimensionality)`` array of unit vectors. In one dimension
        there are only two directions, so the result holds ``count`` distinct
        directions drawn from ``[-1]`` and ``[1]`` in random order.

    Raises
    ------
    ValueError
        If ``dimensionality`` is 1 and ``count`` is greater than 2.
    """
    if dimensionality == 1:
        if count > 2:
            raise ValueError(
                "There are only two directions in 1-D, so count must be at most 2."
            )
        return np.random.permutation(np.array([[-1.0], [1.0]]))[:count]

    samples = np.zeros((count, dimensionality))
    for i in range(count):
        X = np.random.normal(0, 1, dimensionality)
        X /= np.linalg.norm(X)
        samples[i, :] = X

    return samples


def _random_directions(count: int, dimensionality: int) -> npt.NDArray[np.float64]:
    """Draw ``count`` random unit vectors, repeats allowed.

    Unlike :func:`uniform`, this supports any ``count`` in one dimension by
    drawing a random sign for each sample.
    """
    if dimensionality == 1:
        return np.random.choice([-1.0, 1.0], size=(count, 1))
    return uniform(count, dimensionality)


def cvt(
    count: int = 1,
    dimensionality: int = 2,
    max_iterations: int = 1000000,
    epsilon: float = 1e-6,
    verbose: bool | None = None,
    update_size: int = 10000,
) -> npt.NDArray[np.float64]:
    """Sample a centroidal Voronoi tessellation of the unit sphere.

    In a centroidal Voronoi tessellation of the sphere each direction sits at
    the center of mass of the patch of the sphere closer to it than to any
    other direction, projected back onto the sphere, so the directions are
    spread evenly, with no clumps or gaps. Pick this for a well-spaced set of
    directions, such as search directions or viewpoints, when a moderate number
    of them is worth some computation; it is much slower than :func:`uniform`,
    especially for many directions or a tight ``epsilon``.

    Generators start from :func:`uniform` and are refined in rounds of
    ``update_size`` random query directions: each query goes to its nearest
    generator, and each generator moves to the mean of itself and its queries,
    projected back onto the sphere. Rounds stop once every generator's sum of
    squared moves in a round falls below ``epsilon**2``, or after
    ``max_iterations`` query directions in all.

    Parameters
    ----------
    count : int
        The number of directions to sample.
    dimensionality : int
        The dimensionality of the space.
    max_iterations : int
        The maximum number of random query directions, over all rounds.
    epsilon : float
        The convergence tolerance on the size of a move. With ``epsilon`` 0
        every one of the ``max_iterations`` query directions is used.
    verbose : bool, optional
        Deprecated and ignored. Progress, and at the end the largest distance
        from a direction to its nearest neighbor, are logged at DEBUG on the
        ``samply.directional`` logger instead.
    update_size : int
        How many random query directions each round draws.

    Returns
    -------
    npt.NDArray[np.float64]
        A ``(count, dimensionality)`` array of unit vectors; empty when
        ``count`` is 0.
    """
    if verbose is not None:
        warnings.warn(
            "verbose is deprecated; set the samply logger to DEBUG to see progress",
            DeprecationWarning,
            stacklevel=2,
        )
    if count == 0:
        return np.empty((0, dimensionality))

    points = uniform(count, dimensionality)
    nn = neighbors.NearestNeighbors(n_neighbors=1)

    # Each round is one step of a probabilistic Lloyd iteration: generators
    # move to the centroids of their current Voronoi regions, estimated from
    # this round's queries alone. A running mean over every query ever
    # assigned would anchor generators to regions they left long ago and
    # shrink each step like 1/n, freezing them before they spread evenly.
    moves = np.zeros(count)
    i = 0
    while i < max_iterations:
        if i > 0:
            logger.debug("Iter %d err = %g", i, np.sqrt(np.max(moves)))

        size = min(update_size, max_iterations - i)
        query_points = np.random.normal(size=(size, dimensionality))
        query_points /= np.linalg.norm(query_points, axis=1, keepdims=True)
        nn.fit(points)
        sites = nn.kneighbors(query_points, return_distance=False)[:, 0]

        sums = points.copy()
        np.add.at(sums, sites, query_points)
        norms = np.linalg.norm(sums, axis=1)
        new_points = points.copy()
        moved = norms > 0
        new_points[moved] = sums[moved] / norms[moved, None]
        moves = np.sum((new_points - points) ** 2, axis=1)
        points = new_points
        i += size

        if epsilon > 0 and np.max(moves) < epsilon**2:
            logger.debug("Converged at %d err = %g", i, np.sqrt(np.max(moves)))
            break

    # The maximin distance costs a neighbor search, so skip it unless logged
    if logger.isEnabledFor(logging.DEBUG):
        nn = neighbors.NearestNeighbors(n_neighbors=2)
        nn.fit(points)
        distances, _ = nn.kneighbors(points, return_distance=True)
        maximinDist = np.max(distances[:, 1])

        logger.debug("maximin distance = %g", maximinDist)
    return points
