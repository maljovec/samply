"""The strategies samply places points by, for any domain in :mod:`samply.domains`.

Every strategy is called as ``strategy(count, domain, *, rng=None, ...)``, and
only asks the domain the questions in :class:`samply.domains.Domain`. A
strategy that needs something a domain cannot answer raises a ``TypeError``
naming what is missing.
"""

import logging
import operator

import numpy as np
import numpy.typing as npt
from scipy.spatial import KDTree

from samply import _poisson_disk
from samply.domains import Domain

logger = logging.getLogger(__name__)

RNG = int | np.random.Generator | None

# cvt draws a round's random queries this many at a time
_QUERY_CHUNK = 1_000_000


def _check_count(count: int) -> int:
    if isinstance(count, bool):
        raise TypeError("count must be an integer.")
    count = operator.index(count)
    if count < 0:
        raise ValueError("count must be at least 0.")
    return count


def _check_density(density: None) -> None:
    if density is not None:
        raise NotImplementedError("Only uniform density is supported so far.")


def _require(domain: Domain, strategy: str, *members: str) -> None:
    for member in members:
        if not hasattr(domain, member):
            raise TypeError(
                f"{strategy} needs a domain with {member!r}, "
                f"which {type(domain).__name__} does not have."
            )


def uniform(
    count: int, domain: Domain, *, density: None = None, rng: RNG = None
) -> npt.NDArray[np.float64]:
    """Sample points independently and uniformly at random from a domain.

    Every region of the domain of the same size is equally likely to hold a
    point. This is the simplest strategy and the baseline for the others, but
    random points clump together in some places and leave holes in others.

    Parameters
    ----------
    count : int
        The number of points to sample.
    domain : Domain
        Where the points may lie, such as :class:`~samply.domains.Box`.
    density : None
        Reserved for densities other than uniform, which are not supported
        yet.
    rng : int, numpy.random.Generator or None
        The source of randomness, or a seed for one. The same seed gives the
        same points.

    Returns
    -------
    npt.NDArray[np.float64]
        A ``(count, domain.dimension)`` array of points.

    Raises
    ------
    ValueError
        If ``count`` is negative.
    TypeError
        If ``domain`` cannot draw uniform points.
    NotImplementedError
        If ``density`` is given.
    """
    count = _check_count(count)
    _check_density(density)
    _require(domain, "uniform", "uniform")
    return domain.uniform(count, np.random.default_rng(rng))


def poisson_disk(
    count: int,
    domain: Domain,
    *,
    oversampling: int = 5,
    density: None = None,
    rng: RNG = None,
) -> npt.NDArray[np.float64]:
    """Sample a Poisson disk set: random points, no two of them close together.

    Like :func:`cvt`, the points have no clumps or gaps, yet unlike it they
    keep no regular structure, and they reach the domain's boundary. Pick this
    for an even, random-looking cover, in any number of dimensions.

    This is weighted sample elimination (Cem Yuksel, "Sample Elimination for
    Generating Poisson Disk Sample Sets", Computer Graphics Forum 34(2), 2015,
    https://doi.org/10.1111/cgf.12538). It draws ``oversampling * count``
    uniform random points, weighs each by how crowded its neighbors are, and
    repeatedly removes the most crowded point until ``count`` remain.
    Distances are straight lines between the domain's embedded points
    (``domain.embed``), wrapping around in a periodic domain. A point near a
    boundary has fewer neighbors than one inside, so the boundary of a
    domain that has one, such as a non-periodic :class:`~samply.domains.Box`
    or a :class:`~samply.domains.Ball`, is a little more crowded than the
    interior. The cost grows with the number of neighbors each point has,
    which in higher dimensions is most of the others.

    A domain of intrinsic dimension 0, such as the two directions of
    ``Sphere(1)``, has no room to spread points out, so its points are drawn
    as by :func:`uniform`.

    Parameters
    ----------
    count : int
        The number of points to sample.
    domain : Domain
        Where the points may lie, such as :class:`~samply.domains.Box`.
    oversampling : int
        How many random points to start from for each point returned; more
        spaces the points better, at more cost. The paper recommends at least
        3 and uses 5.
    density : None
        Reserved for densities other than uniform, which are not supported
        yet.
    rng : int, numpy.random.Generator or None
        The source of randomness, or a seed for one. The same seed gives the
        same points.

    Returns
    -------
    npt.NDArray[np.float64]
        A ``(count, domain.dimension)`` array of points.

    Raises
    ------
    ValueError
        If ``count`` is negative or ``oversampling`` is less than 1.
    TypeError
        If ``domain`` lacks a member this strategy needs.
    NotImplementedError
        If ``density`` is given.
    """
    count = _check_count(count)
    if operator.index(oversampling) < 1:
        raise ValueError("oversampling must be at least 1.")
    _check_density(density)
    _require(domain, "poisson_disk", "uniform", "embed", "manifold_dimension", "volume")
    generator = np.random.default_rng(rng)
    if count == 0 or oversampling == 1 or domain.manifold_dimension == 0:
        return domain.uniform(count, generator)
    candidates = domain.uniform(oversampling * count, generator)
    keep = _poisson_disk.eliminate(
        domain.embed(candidates),
        count,
        domain.manifold_dimension,
        domain.volume,
        getattr(domain, "period", None),
    )
    return candidates[keep]


def cvt(
    count: int,
    domain: Domain,
    *,
    max_iterations: int | None = None,
    epsilon: float = 1e-6,
    update_size: int | None = None,
    density: None = None,
    rng: RNG = None,
) -> npt.NDArray[np.float64]:
    """Sample a centroidal Voronoi tessellation of a domain.

    In a centroidal Voronoi tessellation each point sits at the center of mass
    of the region of the domain closer to it than to any other point, so the
    points are spread evenly, with no clumps or gaps. Pick this for a
    well-spaced design when a moderate number of points is worth some
    computation; it is much slower than :func:`uniform` or
    :func:`poisson_disk`, especially for many points or a tight ``epsilon``.

    Each point sits at the center of its region, away from the domain's
    boundary, if it has one. In five or more dimensions, where most of the
    volume of a :class:`~samply.domains.Box` or :class:`~samply.domains.Ball`
    lies near its boundary, the points are spaced evenly but pulled in from
    where most of the domain is; see :func:`poisson_disk` for points that
    reach the boundary.

    Generators start from :func:`uniform` and are refined in rounds of
    ``update_size`` random query points: each query goes to its nearest
    generator, and each generator moves to the mean of itself and its queries,
    taken in the domain's embedded coordinates (``domain.embed``) and carried
    back into the domain (``domain.project``). In a periodic domain, distances
    and means wrap around. Rounds stop once every generator's squared move in
    a round falls below ``epsilon**2``, or after ``max_iterations`` query
    points in all. Progress is logged at DEBUG on the ``samply.strategies``
    logger.

    Parameters
    ----------
    count : int
        The number of points to sample.
    domain : Domain
        Where the points may lie, such as :class:`~samply.domains.Box`.
    max_iterations : int, optional
        The maximum number of random query points, over all rounds. Defaults
        to 50 rounds, and at least 1,000,000 query points.
    epsilon : float
        The convergence tolerance on the size of a move. With ``epsilon`` 0
        every one of the ``max_iterations`` query points is used.
    update_size : int, optional
        How many random query points each round draws. Defaults to 50 per
        point, and at least 10,000, so that each point's region holds enough
        queries to find its center of mass however many points there are.
    density : None
        Reserved for densities other than uniform, which are not supported
        yet.
    rng : int, numpy.random.Generator or None
        The source of randomness, or a seed for one. The same seed gives the
        same points.

    Returns
    -------
    npt.NDArray[np.float64]
        A ``(count, domain.dimension)`` array of points.

    Raises
    ------
    ValueError
        If ``count`` is negative.
    TypeError
        If ``domain`` lacks a member this strategy needs.
    NotImplementedError
        If ``density`` is given.
    """
    count = _check_count(count)
    _check_density(density)
    _require(domain, "cvt", "uniform", "embed", "project")
    generator = np.random.default_rng(rng)
    points = domain.uniform(count, generator)
    if count == 0:
        return points
    if update_size is None:
        update_size = max(10_000, 50 * count)
    if max_iterations is None:
        max_iterations = max(1_000_000, 50 * update_size)
    period = getattr(domain, "period", None)

    def wrap(offsets):
        if period is None:
            return offsets
        return offsets - period * np.round(offsets / period)

    # Each round is one step of a probabilistic Lloyd iteration: generators
    # move to the centroids of their current Voronoi regions, estimated from
    # this round's queries alone. A running mean over every query ever
    # assigned would anchor generators to regions they left long ago and
    # shrink each step like 1/n, freezing them before they spread evenly.
    sites = domain.embed(points)
    moves = np.zeros(count)
    i = 0
    while i < max_iterations:
        if i > 0:
            logger.debug("Iter %d err = %g", i, np.sqrt(np.max(moves)))

        size = min(update_size, max_iterations - i)
        tree = KDTree(sites, boxsize=period)
        offsets = np.zeros_like(sites)
        assigned = np.zeros(count)
        for start in range(0, size, _QUERY_CHUNK):
            queries = domain.embed(
                domain.uniform(min(_QUERY_CHUNK, size - start), generator)
            )
            nearest = tree.query(queries, workers=-1)[1]
            np.add.at(offsets, nearest, wrap(queries - sites[nearest]))
            assigned += np.bincount(nearest, minlength=count)
        points = domain.project(sites + offsets / (1 + assigned)[:, None])
        new_sites = domain.embed(points)
        moves = np.sum(wrap(new_sites - sites) ** 2, axis=1)
        sites = new_sites
        i += size

        if epsilon > 0 and np.max(moves) < epsilon**2:
            logger.debug("Converged at %d err = %g", i, np.sqrt(np.max(moves)))
            break
    return points
