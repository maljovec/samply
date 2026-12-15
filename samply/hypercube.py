from collections.abc import Sequence

import ghalton
import numpy as np
import numpy.typing as npt
import pydoe
from sklearn import neighbors


def uniform(count: int = 1, dimensionality: int = 2) -> npt.NDArray[np.float64]:
    return np.random.uniform(size=(count, dimensionality))


def grid(count: int = 1, dimensionality: int = 2) -> npt.NDArray[np.float64]:
    numPoints = np.ceil(count ** (1.0 / dimensionality)).astype("int")
    temp = np.meshgrid(
        *[np.linspace(0, 1, numPoints)[:] for i in range(dimensionality)]
    )
    return np.vstack([axis.ravel() for axis in temp]).T[:count]


def normal(count: int = 1, dimensionality: int = 2) -> npt.NDArray[np.float64]:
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
    verbose: bool = False,
    update_size: int = 10000,
) -> npt.NDArray[np.float64]:
    """Sample a centroidal Voronoi tessellation of the unit hypercube.

    Generators start uniformly at random and are moved toward random query
    points until the sum of squared moves of the most recently moved generator
    falls below ``epsilon**2``, or ``max_iterations`` is reached.

    Returns
    -------
    npt.NDArray[np.float64]
        A ``(count, dimensionality)`` array; empty when ``count`` is 0.
    """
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
        if verbose and i % update_size == 0 and i > 0:
            print("Iter {} err = {}".format(i, np.sqrt(maxError)))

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
                if verbose:
                    print("Converged at {} err = {}".format(i, np.sqrt(maxError)))
                break

    if verbose:
        nn = neighbors.NearestNeighbors(n_neighbors=2)
        nn.fit(points)
        distances, _ = nn.kneighbors(points, return_distance=True)
        maximinDist = np.max(distances[:, 1])

        print("maximin distance = {}".format(maximinDist))
    return points


def lhs(count: int = 1, dimensionality: int = 2) -> npt.NDArray[np.float64]:
    return pydoe.lhs(dimensionality, count)


def halton(
    count: int = 1, dimensionality: int = 2, seed: int = 0
) -> npt.NDArray[np.float64]:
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
    """ """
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
