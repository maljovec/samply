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
from scipy import sparse
from scipy.spatial import KDTree
from scipy.stats import qmc

from samply import _poisson_disk
from samply.domains import Box, Domain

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
    (``domain.embed``), wrapping around in a periodic domain. The cost grows
    with the number of neighbors each point has, which in higher dimensions
    is most of the others.

    A point near a boundary has fewer neighbors to crowd it than one inside,
    since part of its neighborhood lies outside the domain. In a
    full-dimensional domain with a boundary, such as a non-periodic
    :class:`~samply.domains.Box` or a :class:`~samply.domains.Ball`, each
    point's crowding is divided by the part of its neighborhood inside
    (found with ``domain.project``), so points near the boundary survive no
    more often than the rest, and every point is uniform in any dimension (see
    :doc:`validation`). A domain carried into more dimensions, such as
    ``Ball(3).orthogonal_to(v)``, gets no such correction, and its boundary is
    a little more crowded than its interior.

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
    period = getattr(domain, "period", None)
    embedded = domain.embed(candidates)
    inside = None
    boundary_distance = None
    project = getattr(domain, "project", None)
    if embedded.shape[1] == domain.manifold_dimension and period is None and project:
        # A domain as large as the space it is embedded in, without
        # wraparound, has a boundary

        def inside(points):
            # The nearest point of the domain to a point inside it is itself,
            # up to rounding
            moved = np.abs(domain.embed(project(points)) - points)
            return np.all(moved <= 1e-9 * (1 + np.abs(points)), axis=1)

        distance_to_boundary = getattr(domain, "boundary_distance", None)
        if distance_to_boundary is not None:
            boundary_distance = distance_to_boundary(candidates)

    keep = _poisson_disk.eliminate(
        embedded,
        count,
        domain.manifold_dimension,
        domain.volume,
        period,
        inside,
        boundary_distance,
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

    A domain of intrinsic dimension 0, such as the two directions of
    ``Sphere(1)``, leaves its points nowhere to move, so they are split as
    evenly as possible among the domain's points.

    Each point sits at the center of its region, away from the domain's
    boundary, if it has one. In a :class:`~samply.domains.Box` or
    :class:`~samply.domains.Ball` this pulls the points inward, more so in
    higher dimensions, where most of the volume lies near the boundary: from
    about five dimensions the points are far from uniform and averages over
    them are biased, and from about ten dimensions, with a few hundred
    points, they crowd the middle so much that they lie closer together than
    random points (see :doc:`validation`). Use it in a box or ball in a few
    dimensions; on a :class:`~samply.domains.Sphere` or a periodic box, which
    have no boundary, it spreads points evenly in any dimension. For an even
    cover of a box or ball in more dimensions, see :func:`sobol`.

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
        Only whole rounds are drawn: queries left over from
        ``max_iterations`` are skipped, and a budget smaller than one round is
        spent in a single round.

        For many small CVTs, as for a handful of directions drawn many times,
        a smaller budget is far faster at some cost in spacing:
        ``update_size=max(2_000, 50 * count)`` with ``max_iterations`` 100
        times that takes about a quarter of the time for 8 directions in 3-D,
        with the closest pair about 2% nearer, and about a fifth for 32 in 5-D,
        with it about 10% nearer.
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
    if count and getattr(domain, "manifold_dimension", None) == 0:
        return _deal_out(count, domain, generator)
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
    # Only whole rounds: a last, short round estimates each centroid from too
    # few queries and shakes every generator off it. A budget smaller than one
    # round is spent in one round.
    size = min(update_size, max_iterations)
    rounds = max_iterations // size
    for done in range(rounds):
        if done > 0:
            logger.debug("Iter %d err = %g", done * size, np.sqrt(np.max(moves)))

        nearest_site = _nearest_site_search(sites, period)
        offsets = np.zeros_like(sites)
        assigned = np.zeros(count)
        for start in range(0, size, _QUERY_CHUNK):
            queries = domain.embed(
                domain.uniform(min(_QUERY_CHUNK, size - start), generator)
            )
            nearest = nearest_site(queries)
            # Summing each generator's offsets as one sparse product is many
            # times faster than np.add.at
            members = sparse.csr_array(
                (np.ones(len(queries)), (nearest, np.arange(len(queries)))),
                shape=(count, len(queries)),
            )
            offsets += members @ wrap(queries - sites[nearest])
            assigned += np.bincount(nearest, minlength=count)
        points = domain.project(sites + offsets / (1 + assigned)[:, None])
        new_sites = domain.embed(points)
        moves = np.sum(wrap(new_sites - sites) ** 2, axis=1)
        sites = new_sites

        if epsilon > 0 and np.max(moves) < epsilon**2:
            logger.debug(
                "Converged at %d err = %g", (done + 1) * size, np.sqrt(np.max(moves))
            )
            break
    return points


def _deal_out(count, domain, generator):
    """Spread ``count`` points as evenly as possible over a domain made of
    finitely many points, such as the two directions of ``Sphere(1)``, which
    leaves Lloyd iterations nowhere to move. The domain's points are found by
    drawing from it."""
    draws = domain.uniform(max(1_000, 64 * count), generator)
    distinct = np.unique(draws, axis=0)
    distinct = distinct[generator.permutation(len(distinct))]
    return distinct[np.arange(count) % len(distinct)]


# Below this many generators, or from this many coordinates up, comparing every
# query with every generator in one matrix product beats a KD-tree
_FEW_SITES = 32
_MANY_COORDINATES = 100


def _nearest_site_search(sites, period):
    """A function giving the index of each query's nearest site."""
    count, coordinates = sites.shape
    if period is None and (count <= _FEW_SITES or coordinates >= _MANY_COORDINATES):
        # The nearest site maximizes q.s - |s|^2 / 2
        halves = np.einsum("ij,ij->i", sites, sites) / 2

        def nearest(queries):
            return np.argmax(queries @ sites.T - halves, axis=1)

        return nearest
    tree = KDTree(sites, boxsize=period)
    return lambda queries: tree.query(queries, workers=-1)[1]


def _from_cube(strategy, count, domain, density, rng, engine):
    """Draw ``count`` points of ``engine`` in the hypercube and map them into
    ``domain``."""
    count = _check_count(count)
    _check_density(density)
    _require(domain, strategy, "manifold_dimension", "from_cube")
    if domain.manifold_dimension < 1:
        raise ValueError(
            f"{strategy} needs a domain of intrinsic dimension at least 1, "
            f"but {domain!r} has dimension 0."
        )
    # SciPy turns a seed into a generator just as NumPy does, so the same
    # seed gives the same points as SciPy's own samplers
    sampler = engine(domain.manifold_dimension, rng=np.random.default_rng(rng))
    return domain.from_cube(sampler.random(count))


def _require_box(domain: Domain, strategy: str) -> Box:
    if not isinstance(domain, Box):
        raise TypeError(f"{strategy} only works on a Box, not {type(domain).__name__}.")
    return domain


def lhs(
    count: int, domain: Domain, *, density: None = None, rng: RNG = None
) -> npt.NDArray[np.float64]:
    """Sample a Latin hypercube design, carried into a domain.

    Each axis of the unit hypercube is divided into ``count`` equal
    intervals, and every interval of every axis holds exactly one point, at a
    random position within it; the intervals are matched up across axes at
    random. Every one-dimensional projection of the design is therefore evenly
    spread, however many dimensions there are. Pick this for a small number
    of runs over many input variables, as in computer experiments and
    sensitivity studies, where each variable's full range should be covered.

    In a :class:`~samply.domains.Box` the design is used as it is. Other
    domains carry it in with ``domain.from_cube``, so it stratifies the
    coordinates of that map instead: the distance from the center and the
    angles of a :class:`~samply.domains.Ball`, for example.

    Parameters
    ----------
    count : int
        The number of points to sample.
    domain : Domain
        Where the points may lie; it needs ``from_cube``.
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
        If ``count`` is negative, or ``domain`` has intrinsic dimension 0.
    TypeError
        If ``domain`` has no ``from_cube``.
    NotImplementedError
        If ``density`` is given.
    """
    return _from_cube("lhs", count, domain, density, rng, qmc.LatinHypercube)


def halton(
    count: int, domain: Domain, *, density: None = None, rng: RNG = None
) -> npt.NDArray[np.float64]:
    """Take the first points of a generalized Halton sequence, carried into a
    domain.

    The Halton sequence is a low-discrepancy sequence: its points cover the
    unit hypercube more evenly than random points, and every prefix of it is
    itself evenly spread. Each coordinate reverses the digits of the point's
    index in a different prime base. The generalized sequence also permutes
    those digits at random, which breaks up the correlations the plain
    sequence shows between coordinates with large bases in higher
    dimensions. Pick this for quasi-Monte Carlo integration or for an even
    cover that can be extended by asking for more points, at any ``count``;
    see :func:`sobol` when ``count`` can be a power of 2.

    Domains other than a :class:`~samply.domains.Box` carry the points in
    with ``domain.from_cube``, which keeps volume but not distances, so they
    keep the sequence's evenness only approximately.

    Parameters
    ----------
    count : int
        The number of points to take.
    domain : Domain
        Where the points may lie; it needs ``from_cube``.
    density : None
        Reserved for densities other than uniform, which are not supported
        yet.
    rng : int, numpy.random.Generator or None
        Selects the digit permutations, or a seed for them. The same seed
        gives the same points.

    Returns
    -------
    npt.NDArray[np.float64]
        A ``(count, domain.dimension)`` array of points.

    Raises
    ------
    ValueError
        If ``count`` is negative, or ``domain`` has intrinsic dimension 0.
    TypeError
        If ``domain`` has no ``from_cube``.
    NotImplementedError
        If ``density`` is given.
    """
    return _from_cube("halton", count, domain, density, rng, qmc.Halton)


def sobol(
    count: int, domain: Domain, *, density: None = None, rng: RNG = None
) -> npt.NDArray[np.float64]:
    """Take the first points of a scrambled Sobol' sequence, carried into a
    domain.

    Like :func:`halton`, the Sobol' sequence is a low-discrepancy sequence
    that covers the unit hypercube more evenly than random points. It is
    built from binary digits in every coordinate rather than a different
    prime base for each, and at a power of 2 points it is somewhat more even
    than :func:`halton` in any dimension; it is the usual first choice for
    quasi-Monte Carlo integration. Scrambling randomizes the digits, keeping
    the sequence's evenness while removing its regular patterns.

    Sobol' points are most evenly spread when ``count`` is a power of 2 (64,
    128, 256, ...); other counts lose part of that balance, and SciPy warns
    about them. In fifty or more hypercube coordinates, a few pairs of
    coordinates are poorly balanced, so averages that depend on those pairs
    scatter several times more than over random points, though they stay
    unbiased; :func:`halton` does not show this. Domains other than a
    :class:`~samply.domains.Box` carry the points in with
    ``domain.from_cube``, which keeps volume but not distances, so they keep
    the sequence's evenness only approximately.

    Parameters
    ----------
    count : int
        The number of points to take; best a power of 2.
    domain : Domain
        Where the points may lie; it needs ``from_cube``.
    density : None
        Reserved for densities other than uniform, which are not supported
        yet.
    rng : int, numpy.random.Generator or None
        Selects the scrambling, or a seed for it. The same seed gives the
        same points.

    Returns
    -------
    npt.NDArray[np.float64]
        A ``(count, domain.dimension)`` array of points.

    Raises
    ------
    ValueError
        If ``count`` is negative, or ``domain`` has intrinsic dimension 0.
    TypeError
        If ``domain`` has no ``from_cube``.
    NotImplementedError
        If ``density`` is given.
    """
    return _from_cube("sobol", count, domain, density, rng, qmc.Sobol)


def latinized_cvt(
    count: int, domain: Box, *, density: None = None, rng: RNG = None
) -> npt.NDArray[np.float64]:
    """Sample a centroidal Voronoi tessellation of a box, then make it a Latin
    hypercube.

    The points start as a :func:`cvt` of the box. Then, in each coordinate,
    the point with the i-th smallest value moves to the center of the i-th of
    ``count`` equal intervals, so every one-dimensional projection is evenly
    spread, as in :func:`lhs`. This is the Latinized CVT of V. Saka, M.
    Gunzburger and J. Burkardt ("Latinized, improved LHS, and CVT point sets
    in hypercubes", International Journal of Numerical Analysis and Modeling
    4(3-4), 2007). The points stay well apart, though less so than a plain
    :func:`cvt` in low dimensions, and unlike :func:`cvt` every point is
    uniform in each coordinate, however many dimensions there are. It covers
    the box more evenly than random points up to about twenty dimensions,
    and by fifty no better than them (see :doc:`validation`). Pick this for a
    design that needs both even spacing and evenly covered inputs, as in
    computer experiments. It costs the same as :func:`cvt`.

    Parameters
    ----------
    count : int
        The number of points to sample.
    domain : Box
        The box; the axes of other domains are not independent inputs.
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
        If ``domain`` is not a :class:`~samply.domains.Box`.
    NotImplementedError
        If ``density`` is given.
    """
    _require_box(domain, "latinized_cvt")
    points = cvt(count, domain, density=density, rng=rng)
    ranks = np.argsort(np.argsort(points, axis=0), axis=0)
    return (ranks + 0.5) / len(points)


def grid(
    domain: Box, *, per_axis: int = 8, density: None = None
) -> npt.NDArray[np.float64]:
    """Place points on a regular grid over a box.

    The grid has ``per_axis`` evenly spaced values along every axis,
    ``per_axis ** domain.dimension`` points in all. In a box with faces, the
    values include 0 and 1, so the grid covers its faces and corners; in a
    periodic box, where 0 and 1 are the same place, they stop one step short
    of 1. Pick this for a deterministic, evenly spaced design in a few
    dimensions, such as a parameter sweep. The number of points grows
    exponentially with the dimension, and every point shares its coordinates
    with many others; in higher dimensions, see :func:`lhs` or :func:`sobol`
    instead.

    Parameters
    ----------
    domain : Box
        The box. A grid is only evenly spaced in a box: carried into a ball or
        onto a sphere by polar coordinates, it would bunch into spokes.
    per_axis : int
        The number of values along each axis, at least 1.
    density : None
        Reserved for densities other than uniform, which are not supported
        yet.

    Returns
    -------
    npt.NDArray[np.float64]
        A ``(per_axis ** domain.dimension, domain.dimension)`` array of
        points, with the last coordinate changing fastest.

    Raises
    ------
    ValueError
        If ``per_axis`` is less than 1.
    TypeError
        If ``domain`` is not a :class:`~samply.domains.Box`.
    NotImplementedError
        If ``density`` is given.
    """
    _check_density(density)
    box = _require_box(domain, "grid")
    if isinstance(per_axis, bool) or operator.index(per_axis) < 1:
        raise ValueError("per_axis must be an integer of at least 1.")
    values = np.linspace(0, 1, per_axis, endpoint=not box.periodic)
    axes = np.meshgrid(*[values] * box.dimension, indexing="ij")
    return np.stack([axis.ravel() for axis in axes], axis=1)
