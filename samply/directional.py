import numpy as np
import numpy.typing as npt
from sklearn import neighbors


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
    verbose: bool = False,
    update_size: int = 10000,
) -> npt.NDArray[np.float64]:
    """Sample a centroidal Voronoi tessellation of the unit sphere.

    Generators start from :func:`uniform` and are moved toward random query
    directions until the sum of squared moves of the most recently moved
    generator falls below ``epsilon**2``, or ``max_iterations`` is reached.

    Returns
    -------
    npt.NDArray[np.float64]
        A ``(count, dimensionality)`` array of unit vectors; empty when
        ``count`` is 0.
    """
    if count == 0:
        return np.empty((0, dimensionality))

    points = uniform(count, dimensionality)
    nn = neighbors.NearestNeighbors(n_neighbors=1)
    nn.fit(points)

    ji = np.ones(count)
    error = np.ones(count)
    maxErrorId = -1
    maxError = 0.0

    query_points = _random_directions(update_size, dimensionality)
    sites = nn.kneighbors(query_points, return_distance=False)

    for i in range(max_iterations):
        if verbose and i % update_size == 0 and i > 0:
            print("Iter {} err = {}".format(i, np.sqrt(maxError)))

        p = query_points[i % update_size]
        closest = sites[i % update_size]

        px = np.array(points[closest])
        points[closest] = (ji[closest] * px + p) / (ji[closest] + 1)
        sumdiff = np.sum((px - points[closest]) ** 2)

        if i % update_size == 0:
            nn.fit(points)
            query_points = _random_directions(update_size, dimensionality)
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
                if verbose:
                    print("Converged at {} err = {}".format(i, np.sqrt(maxError)))
                break

    if verbose:
        nn = neighbors.NearestNeighbors(n_neighbors=2)
        nn.fit(points)
        distances, _ = nn.kneighbors(points, return_distance=True)
        maximinDist = np.max(distances[:, 1])

        print("maximin distance = {}".format(maximinDist))
    return points / np.expand_dims(np.linalg.norm(points, axis=1), axis=1)
