import logging
import math
import warnings

import numpy as np
import numpy.typing as npt
from scipy.special import betaincinv
from scipy.stats import qmc
from sklearn import neighbors

from samply import _poisson_disk

logger = logging.getLogger(__name__)

# The cvt samplers draw a round's random queries this many at a time
_QUERY_CHUNK = 1_000_000


def uniform(count: int = 1, dimensionality: int = 2) -> npt.NDArray[np.float64]:
    """Sample points uniformly at random from the solid unit ball.

    Every region of the ball centered at the origin with radius 1 is equally
    likely to hold a point, in proportion to its volume. Each point is a
    normally distributed vector in ``dimensionality + 2`` dimensions, scaled
    to unit length, with its last two coordinates dropped. Pick this for random
    points inside a sphere rather than on it (see
    :func:`samply.directional.uniform`); for points restricted to a subspace,
    see :func:`samply.subspace.orthogonal_ball`. For points that are spread
    evenly rather than at random, see :func:`poisson_disk`, :func:`cvt` or
    :func:`sobol`.

    Most of a high-dimensional ball's volume lies near its surface, so in
    higher dimensions nearly every point is close to distance 1 from the
    center.

    Parameters
    ----------
    count : int
        The number of points to sample.
    dimensionality : int
        The dimensionality of the ball.

    Returns
    -------
    npt.NDArray[np.float64]
        A ``(count, dimensionality)`` array of points with norms at most 1.
    """
    samples = np.random.normal(size=(count, dimensionality + 2))
    samples /= np.linalg.norm(samples, axis=1, keepdims=True)
    return samples[:, :dimensionality]


def cvt(
    count: int = 1,
    dimensionality: int = 2,
    max_iterations: int | None = None,
    epsilon: float = 1e-6,
    verbose: bool | None = None,
    update_size: int | None = None,
) -> npt.NDArray[np.float64]:
    """Sample a centroidal Voronoi tessellation of the unit ball.

    In a centroidal Voronoi tessellation each point sits at the center of mass
    of the region of the ball closer to it than to any other point, so the
    points are spread evenly, with no clumps or gaps. Pick this for a
    well-spaced design inside a sphere when a moderate number of points is
    worth some computation; it is much slower than :func:`uniform`,
    especially for many points or a tight ``epsilon``.

    Each point sits at the center of its region, away from the surface of the
    ball. In higher dimensions, where most of the volume lies near the
    surface, the points are spaced evenly but pulled in from where most of the
    ball is; see :func:`poisson_disk` or :func:`sobol` for points that reach
    the surface.

    Generators start from :func:`uniform` and are refined in rounds of
    ``update_size`` random query points: each query goes to its nearest
    generator, and each generator moves to the mean of itself and its queries.
    Rounds stop once every generator's sum of squared moves in a round falls
    below ``epsilon**2``, or after ``max_iterations`` query points in all.

    Parameters
    ----------
    count : int
        The number of points to sample.
    dimensionality : int
        The dimensionality of the ball.
    max_iterations : int, optional
        The maximum number of random query points, over all rounds. Defaults
        to 50 rounds, and at least 1,000,000 query points.
    epsilon : float
        The convergence tolerance on the size of a move. With ``epsilon`` 0
        every one of the ``max_iterations`` query points is used.
    verbose : bool, optional
        Deprecated and ignored. Progress, and at the end the largest distance
        from a point to its nearest neighbor, are logged at DEBUG on the
        ``samply.ball`` logger instead.
    update_size : int, optional
        How many random query points each round draws. Defaults to 50 per
        point, and at least 10,000, so that each point's region holds enough
        queries to find its center of mass however many points there are.

    Returns
    -------
    npt.NDArray[np.float64]
        A ``(count, dimensionality)`` array of points with norms at most 1;
        empty when ``count`` is 0.
    """
    if verbose is not None:
        warnings.warn(
            "verbose is deprecated; set the samply logger to DEBUG to see progress",
            DeprecationWarning,
            stacklevel=2,
        )
    if count == 0:
        return np.empty((0, dimensionality))
    if update_size is None:
        update_size = max(10_000, 50 * count)
    if max_iterations is None:
        max_iterations = max(1_000_000, 50 * update_size)

    points = uniform(count, dimensionality)
    nn = neighbors.NearestNeighbors(n_neighbors=1)

    # Each round is one step of a probabilistic Lloyd iteration: generators
    # move to the centroids of their current Voronoi regions, estimated from
    # this round's queries alone. The ball is convex, so every mean of points
    # in it stays in it.
    moves = np.zeros(count)
    i = 0
    while i < max_iterations:
        if i > 0:
            logger.debug("Iter %d err = %g", i, np.sqrt(np.max(moves)))

        size = min(update_size, max_iterations - i)
        nn.fit(points)
        sums = points.copy()
        assigned = np.zeros(count)
        for start in range(0, size, _QUERY_CHUNK):
            query_points = uniform(min(_QUERY_CHUNK, size - start), dimensionality)
            sites = nn.kneighbors(query_points, return_distance=False)[:, 0]
            np.add.at(sums, sites, query_points)
            assigned += np.bincount(sites, minlength=count)
        new_points = sums / (1 + assigned)[:, None]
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
        logger.debug("maximin distance = %g", np.max(distances[:, 1]))
    return points


def poisson_disk(
    count: int = 1, dimensionality: int = 2, oversampling: int = 5
) -> npt.NDArray[np.float64]:
    """Sample a Poisson disk set in the unit ball by sample elimination.

    The points are random, but no two of them are close together: like
    :func:`cvt`, they have no clumps or gaps, yet unlike it they keep no
    regular structure, and they reach the surface of the ball. Pick this for
    an even, random-looking cover of a ball, in any number of dimensions.

    This is the weighted sample elimination of
    :func:`samply.hypercube.poisson_disk`, in the ball: it draws
    ``oversampling * count`` points from :func:`uniform` and repeatedly
    removes the one whose neighbors crowd it most until ``count`` remain.
    Distances are straight lines, and do not wrap: a point near the surface has
    fewer neighbors than one inside, so the surface is a little more crowded
    than the interior.

    Parameters
    ----------
    count : int
        The number of points to sample.
    dimensionality : int
        The dimensionality of the ball.
    oversampling : int
        How many random points to start from for each point returned; more
        spaces the points better, at more cost. The paper recommends at least
        3 and uses 5.

    Returns
    -------
    npt.NDArray[np.float64]
        A ``(count, dimensionality)`` array of points with norms at most 1.
    """
    candidates = uniform(oversampling * count, dimensionality)
    if count == 0 or oversampling <= 1:
        return candidates
    volume = np.pi ** (dimensionality / 2) / math.gamma(dimensionality / 2 + 1)
    return _poisson_disk.eliminate(
        candidates, count, dimensionality, volume, wrap=False
    )


def sobol(
    count: int = 1, dimensionality: int = 2, seed: int = 0
) -> npt.NDArray[np.float64]:
    """Map the first points of a scrambled Sobol' sequence into the unit ball.

    The points are those of :func:`samply.hypercube.sobol`, carried into the
    ball by a map that preserves volume, so they cover it more evenly than
    random points, with no clumps or gaps, and every prefix of them is itself
    evenly spread. Pick this for quasi-Monte Carlo integration over a ball, or
    for a cheap, even cover of one; for points spaced farther apart, at more
    cost, see :func:`poisson_disk` or :func:`cvt`. Drawing points in the
    hypercube around the ball and keeping those inside would waste most of
    them in higher dimensions, since the ball fills only 0.25% of that
    hypercube in 10-D.

    A point ``u`` of the hypercube becomes the point at distance
    ``u[0] ** (1 / dimensionality)`` from the center in the direction given
    by the other coordinates, in hyperspherical coordinates: for ``j`` from 1
    to ``dimensionality - 2``, ``u[j]`` sets the cosine of the ``j``-th polar
    angle to ``2 * B - 1``, where ``B`` is the inverse of the regularized
    incomplete beta function with both parameters ``(dimensionality - j) /
    2`` at ``u[j]``, and the last coordinate sets the final angle to ``2 * pi
    * u[-1]``. Each of these is the inverse of the coordinate's cumulative
    distribution under uniform sampling, so uniform points in the hypercube
    become uniform points in the ball. In 2-D this is ``sqrt(u[0])`` and the
    angle ``2 * pi * u[1]``; in 1-D the point is ``2 * u[0] - 1``.

    The map preserves volume but not distances: it distorts the hypercube,
    most near the center of the ball, and points on either side of the seam
    where the last angle wraps around come from opposite faces of the
    hypercube. The points keep the Sobol' sequence's evenness only
    approximately, and its guarantees on discrepancy do not carry over
    exactly. As with :func:`samply.hypercube.sobol`, they are most evenly
    spread when ``count`` is a power of 2, and SciPy warns about other counts.

    Parameters
    ----------
    count : int
        The number of points to take; best a power of 2.
    dimensionality : int
        The dimensionality of the ball.
    seed : int
        Selects the scrambling. The same ``seed`` always gives the same
        points, independent of NumPy's random state.

    Returns
    -------
    npt.NDArray[np.float64]
        A ``(count, dimensionality)`` array of points with norms at most 1.
    """
    u = qmc.Sobol(dimensionality, scramble=True, rng=seed).random(count)
    if dimensionality == 1:
        return 2 * u - 1

    # Build the direction one coordinate at a time: in an m-dimensional
    # space, the first coordinate of a random direction, mapped from [-1, 1]
    # to [0, 1], follows a beta distribution with both parameters (m - 1) / 2,
    # and the rest is a random direction in m - 1 dimensions, scaled down
    direction = np.empty((count, dimensionality))
    scale = np.ones(count)
    for j in range(1, dimensionality - 1):
        a = (dimensionality - j) / 2
        cosine = 2 * betaincinv(a, a, u[:, j]) - 1
        direction[:, j - 1] = scale * cosine
        scale = scale * np.sqrt(1 - cosine**2)
    angle = 2 * np.pi * u[:, -1]
    direction[:, -2] = scale * np.cos(angle)
    direction[:, -1] = scale * np.sin(angle)
    return u[:, :1] ** (1 / dimensionality) * direction
