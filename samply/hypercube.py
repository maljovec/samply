import logging
import warnings
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
from scipy import sparse
from scipy.spatial import KDTree
from scipy.stats import qmc
from sklearn import neighbors

logger = logging.getLogger(__name__)

# The cvt samplers draw a round's random queries this many at a time
_QUERY_CHUNK = 1_000_000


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
    # Taking the ceiling of the root overshoots perfect powers whose root
    # lands just above an integer, such as 3125 in 5-D
    numPoints = round(count ** (1.0 / dimensionality))
    while numPoints**dimensionality < count:
        numPoints += 1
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
    max_iterations: int | None = None,
    epsilon: float = 1e-6,
    verbose: bool | None = None,
    update_size: int | None = None,
) -> npt.NDArray[np.float64]:
    """Sample a centroidal Voronoi tessellation of the unit hypercube.

    In a centroidal Voronoi tessellation each point sits at the center of mass
    of the region of the hypercube closer to it than to any other point, so the
    points are spread evenly, with no clumps or gaps. Pick this for a
    well-spaced design when a moderate number of points is worth some
    computation; it is much slower than the other samplers, especially for
    many points or a tight ``epsilon``.

    Each point sits at the center of its region, away from the faces and
    corners of the hypercube. In five or more dimensions, where most of the
    volume lies near them, the points are spaced evenly but cover the
    hypercube less evenly than random points, by discrepancy; see
    :func:`halton` or :func:`lhs` for an even cover there.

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
        The dimensionality of the hypercube.
    max_iterations : int, optional
        The maximum number of random query points, over all rounds. Defaults
        to 50 rounds, and at least 1,000,000 query points.
    epsilon : float
        The convergence tolerance on the size of a move. With ``epsilon`` 0
        every one of the ``max_iterations`` query points is used.
    verbose : bool, optional
        Deprecated and ignored. Progress, and at the end the largest distance
        from a point to its nearest neighbor, are logged at DEBUG on the
        ``samply.hypercube`` logger instead.
    update_size : int, optional
        How many random query points each round draws. Defaults to 50 per
        point, and at least 10,000, so that each point's region holds enough
        queries to find its center of mass however many points there are.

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
    if update_size is None:
        update_size = max(10_000, 50 * count)
    if max_iterations is None:
        max_iterations = max(1_000_000, 50 * update_size)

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
    # Seed from NumPy's global random state, so np.random.seed still makes
    # the design reproducible
    rng = np.random.default_rng(np.random.randint(2**32, dtype=np.uint32))
    return qmc.LatinHypercube(dimensionality, rng=rng).random(count)


def latinized_cvt(count: int = 1, dimensionality: int = 2) -> npt.NDArray[np.float64]:
    """Sample a centroidal Voronoi tessellation, then make it a Latin hypercube.

    The points start as a :func:`cvt` of the unit hypercube. Then, in each
    coordinate, the point with the i-th smallest value moves to the center of
    the i-th of ``count`` equal intervals, so every one-dimensional projection
    is evenly spread, as in :func:`lhs`. This is the Latinized CVT of V. Saka,
    M. Gunzburger and J. Burkardt ("Latinized, improved LHS, and CVT point
    sets in hypercubes", International Journal of Numerical Analysis and
    Modeling 4(3-4), 2007). The points stay well apart, though less so than a
    plain :func:`cvt` in low dimensions, and unlike :func:`cvt` they keep
    covering the hypercube evenly in five or more dimensions, where a plain
    CVT pulls its points away from the faces. Pick this for a design that
    needs both even spacing and evenly covered inputs, as in computer
    experiments.

    It costs the same as :func:`cvt`.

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
    points = cvt(count, dimensionality)
    ranks = np.argsort(np.argsort(points, axis=0), axis=0)
    return (ranks + 0.5) / count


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
    return qmc.Halton(dimensionality, scramble=True, rng=seed).random(count)


def sobol(
    count: int = 1, dimensionality: int = 2, seed: int = 0
) -> npt.NDArray[np.float64]:
    """Take the first points of a scrambled Sobol' sequence.

    Like :func:`halton`, the Sobol' sequence is a deterministic,
    low-discrepancy sequence that covers the unit hypercube more evenly than
    random points. It is built from binary digits in every coordinate rather
    than a different prime base for each, and at a power of 2 points it is
    somewhat more even than :func:`halton` in any dimension; it is the usual
    first choice for quasi-Monte Carlo integration. Scrambling randomizes the
    digits, keeping the sequence's evenness while removing its regular
    patterns. Pick this for integration or an even cover when ``count`` can be
    a power of 2, and :func:`halton` when it cannot.

    Sobol' points are most evenly spread when ``count`` is a power of 2 (64,
    128, 256, ...); other counts lose part of that balance, and SciPy warns
    about them.

    Parameters
    ----------
    count : int
        The number of points to take; best a power of 2.
    dimensionality : int
        The dimensionality of the hypercube.
    seed : int
        Selects the scrambling. The same ``seed`` always gives the same
        points, independent of NumPy's random state.

    Returns
    -------
    npt.NDArray[np.float64]
        A ``(count, dimensionality)`` array of points in the unit hypercube.
    """
    return qmc.Sobol(dimensionality, scramble=True, rng=seed).random(count)


# poisson_disk stores each pair of neighbors' weight only up to this many
# pairs, and computes distances this many values at a time
_MAX_STORED_PAIRS = 2_000_000
_BLOCK = 2**20


def _max_poisson_disk_radius(count: int, dimensionality: int) -> float:
    """The largest Poisson disk radius ``count`` points can have in the unit
    hypercube: Equations 2 and 3 of Yuksel (2015)."""
    if dimensionality == 2:
        return np.sqrt(1 / (2 * np.sqrt(3) * count))
    if dimensionality == 3:
        return (1 / (4 * np.sqrt(2) * count)) ** (1 / 3)
    # Elsewhere, assume hyperspheres could fill the hypercube without overlap,
    # where a hypersphere of radius r has volume C_d r^d.
    c = 2.0 if dimensionality % 2 else np.pi
    for d in range(4 - dimensionality % 2, dimensionality + 1, 2):
        c *= 2 * np.pi / d
    return (1 / (c * count)) ** (1 / dimensionality)


def poisson_disk(
    count: int = 1, dimensionality: int = 2, oversampling: int = 5
) -> npt.NDArray[np.float64]:
    """Sample a Poisson disk set in the unit hypercube by sample elimination.

    The points are random, but no two of them are close together: like
    :func:`cvt`, they have no clumps or gaps, yet unlike it they keep no
    regular structure, and they reach the faces of the hypercube. Pick this
    for an even, random-looking cover, as in rendering or for scattering
    objects, in any number of dimensions.

    This is weighted sample elimination (Cem Yuksel, "Sample Elimination for
    Generating Poisson Disk Sample Sets", Computer Graphics Forum 34(2), 2015,
    https://doi.org/10.1111/cgf.12538). It draws ``oversampling * count``
    uniform random points, weighs each by how crowded its neighbors are, and
    repeatedly removes the most crowded point until ``count`` remain.
    Distances wrap around the faces of the hypercube, as if it were tiled, so
    the faces are no more crowded than the interior. The cost grows with the
    number of neighbors each point has, which in higher dimensions is most of
    the others.

    Parameters
    ----------
    count : int
        The number of points to sample.
    dimensionality : int
        The dimensionality of the hypercube.
    oversampling : int
        How many random points to start from for each point returned; more
        spaces the points better, at more cost. The paper recommends at least
        3 and uses 5.

    Returns
    -------
    npt.NDArray[np.float64]
        A ``(count, dimensionality)`` array of points in the unit hypercube.
    """
    candidates = uniform(oversampling * count, dimensionality)
    if count == 0 or oversampling <= 1:
        return candidates

    # Equations 1, 4 and 5 of the paper, with its defaults. Weight limiting
    # (beta) relies on r_max, which is only exact in 2-D and 3-D; elsewhere it
    # is overestimated, and limiting lets close pairs survive.
    alpha, gamma = 8, 1.5
    beta = 0.65 if dimensionality in (2, 3) else 0.0
    r_max = _max_poisson_disk_radius(count, dimensionality)
    r_min = r_max * (1 - (1 / oversampling) ** gamma) * beta

    def weigh(offsets):
        # Distances wrap around the faces of the hypercube, as the tree's do.
        # Clipping at 2 r_max gives pairs farther apart than that no weight.
        offsets = np.abs(offsets)
        distances = np.linalg.norm(np.minimum(offsets, 1 - offsets), axis=-1)
        distances = np.clip(distances, 2 * r_min, 2 * r_max)
        return (1 - distances / (2 * r_max)) ** alpha

    size = len(candidates)
    tree = KDTree(candidates, boxsize=1)
    # count_neighbors counts each pair both ways, and each point with itself
    pairs = (tree.count_neighbors(tree, 2 * r_max) - size) // 2
    if pairs <= _MAX_STORED_PAIRS:
        # Few enough neighbors, as in low dimensions, to store each pair's
        # weight and update only a removed point's neighbors
        rows, cols = tree.query_pairs(2 * r_max, output_type="ndarray").T
        weights = np.empty(len(rows))
        for start in range(0, len(rows), _BLOCK):
            block = slice(start, start + _BLOCK)
            weights[block] = weigh(candidates[rows[block]] - candidates[cols[block]])
        neighbors = sparse.csr_array(
            (
                np.concatenate((weights, weights)),
                (np.r_[rows, cols], np.r_[cols, rows]),
            ),
            shape=(size, size),
        )
        totals = neighbors.sum(axis=1)

        def remove(j):
            start, end = neighbors.indptr[j], neighbors.indptr[j + 1]
            totals[neighbors.indices[start:end]] -= neighbors.data[start:end]

    else:
        # Most pairs are neighbors, as in higher dimensions, so storing them
        # would take memory quadratic in the number of candidates; recompute
        # a removed point's weights against every candidate instead
        totals = np.empty(size)
        rows_per_block = max(1, _BLOCK // (size * dimensionality))
        for start in range(0, size, rows_per_block):
            block = candidates[start : start + rows_per_block, None, :]
            totals[start : start + rows_per_block] = weigh(block - candidates).sum(1)
        # Each point counted itself, at the smallest distance, 2 r_min
        totals -= weigh(np.zeros(dimensionality))

        def remove(j):
            totals[:] -= weigh(candidates - candidates[j])

    # Remove the most crowded point, and its weight from its neighbors'
    keep = np.ones(size, dtype=bool)
    for _ in range(size - count):
        j = int(np.argmax(totals))
        keep[j] = False
        remove(j)
        totals[j] = -np.inf
    return candidates[keep]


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

    Raises
    ------
    ValueError
        If there are fewer covariance matrices than means.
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

    if len(covariances) < len(means):
        raise ValueError(
            f"multimodal needs one covariance matrix per mean, but got "
            f"{len(covariances)} for {len(means)} means."
        )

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
