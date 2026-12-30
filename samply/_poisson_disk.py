"""Weighted sample elimination, shared by the Poisson disk samplers.

Cem Yuksel, "Sample Elimination for Generating Poisson Disk Sample Sets",
Computer Graphics Forum 34(2), 2015, https://doi.org/10.1111/cgf.12538
"""

import heapq
from collections.abc import Callable

import numpy as np
import numpy.typing as npt
from scipy import sparse
from scipy.spatial import KDTree
from scipy.stats import qmc

# eliminate stores each pair of neighbors' weight when there are at most this
# many pairs, or when candidates have at most this many neighbors on average,
# as in two or three dimensions, so memory stays linear in their number. It
# computes distances this many values at a time.
MAX_STORED_PAIRS = 2_000_000
MAX_NEIGHBORS = 64
BLOCK = 2**20
# How many candidates estimate how many pairs are neighbors
PAIR_SAMPLE = 512


def max_radius(count: int, dimensionality: int, volume: float = 1.0) -> float:
    """The largest Poisson disk radius ``count`` points can have in a domain of
    this ``dimensionality`` and ``volume``: Equations 2 and 3 of the paper."""
    if dimensionality == 2:
        return np.sqrt(volume / (2 * np.sqrt(3) * count))
    if dimensionality == 3:
        return (volume / (4 * np.sqrt(2) * count)) ** (1 / 3)
    # Elsewhere, assume hyperspheres could fill the domain without overlap,
    # where a hypersphere of radius r has volume C_d r^d.
    c = 2.0 if dimensionality % 2 else np.pi
    for d in range(4 - dimensionality % 2, dimensionality + 1, 2):
        c *= 2 * np.pi / d
    return (volume / (c * count)) ** (1 / dimensionality)


def eliminate(
    candidates: npt.NDArray[np.float64],
    count: int,
    dimensionality: int,
    volume: float,
    period: float | None = None,
    inside: Callable[[npt.NDArray[np.float64]], npt.NDArray[np.bool_]] | None = None,
    boundary_distance: npt.NDArray[np.float64] | None = None,
) -> npt.NDArray[np.bool_]:
    """Which ``count`` of ``candidates`` are least crowded, as a mask.

    The candidates fill a domain of this ``dimensionality`` and ``volume``,
    which may be a surface, such as a sphere, embedded in more dimensions.
    With a ``period``, coordinates lie in ``[0, period)`` and distances wrap
    around, as if the domain were tiled.

    A full-dimensional domain with a boundary passes ``inside``, which says
    which points lie in the domain. Part of a candidate's neighborhood near
    the boundary lies outside, where no candidates can crowd it, so its
    crowding is divided by the part of its neighborhood inside: otherwise
    candidates near the boundary look less crowded than they are, and too
    many of them survive. When ``boundary_distance`` is also given, candidates
    whose whole neighborhood stays inside the domain have coverage 1 and skip
    the estimate.
    """
    # Equations 1, 4 and 5 of the paper, with its defaults. Weight limiting
    # (beta) relies on r_max, which is only exact in one to three dimensions;
    # elsewhere it is a bound, and limiting lets close pairs survive.
    gamma = 1.5  # and alpha = 8, in weigh_distances
    beta = 0.65 if dimensionality <= 3 else 0.0
    size, embedding = candidates.shape
    r_max = max_radius(count, dimensionality, volume)
    if inside is not None and dimensionality > 3:
        # In four or more dimensions, assuming hyperspheres fill the domain
        # overestimates the radius so much that each neighborhood spans most
        # of the domain. Without a boundary that does no harm, since every
        # point sees alike, but a boundary cuts neighborhoods unevenly. There,
        # assume a packing of density 2^(1 - d) instead, which exists in every
        # dimension (the Minkowski-Hlawka theorem), keeping neighborhoods
        # local enough for the coverage below to correct them.
        r_max *= 2.0 ** ((1 - dimensionality) / dimensionality)
    r_min = r_max * (1 - (count / size) ** gamma) * beta

    def weigh_distances(distances):
        # Clipping at 2 r_max gives pairs farther apart than that no weight.
        # This overwrites distances, and raises to the 8th power by squaring
        # three times, which is several times faster than a general power.
        np.clip(distances, 2 * r_min, 2 * r_max, out=distances)
        distances *= -1 / (2 * r_max)
        distances += 1
        for _ in range(3):
            np.square(distances, out=distances)
        return distances

    def weigh(offsets):
        offsets = np.abs(offsets)
        if period is not None:
            offsets = np.minimum(offsets, period - offsets)
        return weigh_distances(np.linalg.norm(offsets, axis=-1))

    coverage = np.ones(size)
    if inside is not None:
        if boundary_distance is None:
            coverage = _coverage(candidates, inside, weigh, 2 * r_max)
        else:
            near = boundary_distance < 2 * r_max
            if np.any(near):
                coverage[near] = _coverage(candidates[near], inside, weigh, 2 * r_max)

    tree = KDTree(candidates, boxsize=period)
    # How many pairs are neighbors only chooses how to weigh them, so estimate
    # it from the first candidates, which are as random as the rest; counting
    # every pair took a third of the time in higher dimensions
    sample = candidates[:PAIR_SAMPLE]
    neighbors_each = tree.query_ball_point(sample, 2 * r_max, return_length=True) - 1
    pairs = int(neighbors_each.mean() * size / 2)
    if pairs <= MAX_STORED_PAIRS or 2 * pairs <= MAX_NEIGHBORS * size:
        # Few enough pairs, as in low dimensions, to store each one's weight
        # and update only a removed point's neighbors
        pairs_found = tree.query_pairs(2 * r_max, output_type="ndarray")
        rows = np.concatenate(pairs_found.T).astype(np.int32)
        cols = np.concatenate(pairs_found[:, ::-1].T).astype(np.int32)
        del pairs_found
        weights = np.empty(len(rows))
        for start in range(0, len(rows), BLOCK):
            block = slice(start, start + BLOCK)
            weights[block] = weigh(candidates[rows[block]] - candidates[cols[block]])
        neighbors = sparse.csr_array((weights, (rows, cols)), shape=(size, size))
        del rows, cols, weights
        totals = neighbors.sum(axis=1) / coverage
        # Each stored weight is scaled by the coverage of the candidate whose
        # total it lowers when its neighbor is removed
        neighbors.data /= coverage[neighbors.indices]

        def remove(j):
            start, end = neighbors.indptr[j], neighbors.indptr[j + 1]
            totals[neighbors.indices[start:end]] -= neighbors.data[start:end]

        if 2 * pairs <= MAX_NEIGHBORS * size:
            return _eliminate_with_heap(totals, count, remove)

    else:
        # Most pairs are neighbors, as in higher dimensions, so storing them
        # would take memory quadratic in the number of candidates; recompute
        # a removed point's weights against every candidate instead
        if period is None:
            # Squared distances as |a|^2 + |b|^2 - 2 a.b take one matrix
            # product, rather than a difference in every coordinate
            squares = np.einsum("ij,ij->i", candidates, candidates)

            def weights_to(points):
                distances = points @ candidates.T
                distances *= -2
                distances += squares
                distances += np.einsum("ij,ij->i", points, points)[:, None]
                np.maximum(distances, 0, out=distances)
                return weigh_distances(np.sqrt(distances, out=distances))

        else:
            # Work in units of the period, so wrapping is a rounding; reuse
            # two buffers, since each removal touches every candidate
            scaled = candidates / period
            offsets, nearest = np.empty_like(scaled), np.empty_like(scaled)

            def weights_to(points):
                weights = np.empty((len(points), size))
                for row, point in enumerate(points / period):
                    # Each coordinate's offset to the nearest copy of the
                    # candidate across the period
                    np.subtract(scaled, point, out=offsets)
                    np.rint(offsets, out=nearest)
                    np.subtract(offsets, nearest, out=offsets)
                    weights[row] = np.einsum("ij,ij->i", offsets, offsets)
                weights *= period**2
                return weigh_distances(np.sqrt(weights, out=weights))

        totals = np.empty(size)
        rows_per_block = max(1, BLOCK // (size * embedding))
        for start in range(0, size, rows_per_block):
            weights = weights_to(candidates[start : start + rows_per_block])
            # A point does not crowd itself
            rows = np.arange(len(weights))
            weights[rows, start + rows] = 0
            totals[start : start + rows_per_block] = weights.sum(1)
        inverse_coverage = 1 / coverage
        totals *= inverse_coverage

        def remove(j):
            weights = weights_to(candidates[j : j + 1])[0]
            weights *= inverse_coverage
            totals[:] -= weights

    # Many weights change with each removal, so search them all for the most
    # crowded point
    keep = np.ones(size, dtype=bool)
    for _ in range(size - count):
        j = int(np.argmax(totals))
        keep[j] = False
        remove(j)
        totals[j] = -np.inf
    return keep


# How many offsets estimate each candidate's coverage
COVERAGE_OFFSETS = 256


def _coverage(candidates, inside, weigh, radius):
    """The weighted fraction of each candidate's neighborhood, the ball of
    this ``radius`` around it, that lies inside the domain."""
    dimension = candidates.shape[1]
    # A fixed, even spread of offsets through the ball, so the same
    # candidates always get the same coverage
    cube = qmc.Sobol(dimension, scramble=True, rng=0).random(COVERAGE_OFFSETS)
    offsets = radius * _ball_from_cube(cube)
    weights = weigh(offsets)
    coverage = np.empty(len(candidates))
    rows_per_block = max(1, BLOCK // (COVERAGE_OFFSETS * dimension))
    for start in range(0, len(candidates), rows_per_block):
        block = candidates[start : start + rows_per_block, None, :] + offsets
        within = inside(block.reshape(-1, dimension)).reshape(block.shape[:2])
        coverage[start : start + rows_per_block] = within @ weights
    # A candidate always covers itself, so its coverage is never zero
    return np.maximum(coverage / weights.sum(), weights.max() / weights.sum())


def _ball_from_cube(cube):
    # Imported here: samply.domains imports nothing from this module, but
    # keeping the map in one place avoids a second copy of it
    from samply.domains import Ball

    return Ball(cube.shape[1]).from_cube(cube)


def _eliminate_with_heap(totals, count, remove):
    """Which points remain after repeatedly removing the one with the largest
    total, where ``remove(j)`` lowers the totals of j's neighbors.

    Totals only fall, so each point's entry in the heap is an upper bound on
    its total. An entry at the top that is out of date goes back with its
    current total; one that is up to date is the largest, with ties going to
    the lowest index, as np.argmax's do. Each point keeps exactly one entry.
    """
    keep = np.ones(len(totals), dtype=bool)
    heap = [(-total, i) for i, total in enumerate(totals.tolist())]
    heapq.heapify(heap)
    for _ in range(len(totals) - count):
        while -heap[0][0] != totals[heap[0][1]]:
            heapq.heapreplace(heap, (-float(totals[heap[0][1]]), heap[0][1]))
        j = heapq.heappop(heap)[1]
        keep[j] = False
        remove(j)
    return keep
