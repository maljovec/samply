"""Weighted sample elimination, shared by the Poisson disk samplers.

Cem Yuksel, "Sample Elimination for Generating Poisson Disk Sample Sets",
Computer Graphics Forum 34(2), 2015, https://doi.org/10.1111/cgf.12538
"""

import heapq

import numpy as np
import numpy.typing as npt
from scipy import sparse
from scipy.spatial import KDTree

# eliminate stores each pair of neighbors' weight when there are at most this
# many pairs, or when candidates have at most this many neighbors on average,
# as in two or three dimensions, so memory stays linear in their number. It
# computes distances this many values at a time.
MAX_STORED_PAIRS = 2_000_000
MAX_NEIGHBORS = 64
BLOCK = 2**20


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
    wrap: bool,
) -> npt.NDArray[np.float64]:
    """Keep the ``count`` least crowded of ``candidates``, in their order.

    The candidates fill a domain of this ``dimensionality`` and ``volume``,
    which may be a surface, such as a sphere, embedded in more dimensions.
    With ``wrap``, the domain is the unit hypercube, and distances wrap around
    its faces as if it were tiled.
    """
    # Equations 1, 4 and 5 of the paper, with its defaults. Weight limiting
    # (beta) relies on r_max, which is only exact in one to three dimensions;
    # elsewhere it is overestimated, and limiting lets close pairs survive.
    alpha, gamma = 8, 1.5
    beta = 0.65 if dimensionality <= 3 else 0.0
    size, embedding = candidates.shape
    r_max = max_radius(count, dimensionality, volume)
    r_min = r_max * (1 - (count / size) ** gamma) * beta

    def weigh(offsets):
        # Clipping at 2 r_max gives pairs farther apart than that no weight
        offsets = np.abs(offsets)
        if wrap:
            offsets = np.minimum(offsets, 1 - offsets)
        distances = np.linalg.norm(offsets, axis=-1)
        distances = np.clip(distances, 2 * r_min, 2 * r_max)
        return (1 - distances / (2 * r_max)) ** alpha

    tree = KDTree(candidates, boxsize=1 if wrap else None)
    # count_neighbors counts each pair both ways, and each point with itself
    pairs = (tree.count_neighbors(tree, 2 * r_max) - size) // 2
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
        totals = neighbors.sum(axis=1)

        def remove(j):
            start, end = neighbors.indptr[j], neighbors.indptr[j + 1]
            totals[neighbors.indices[start:end]] -= neighbors.data[start:end]

        if 2 * pairs <= MAX_NEIGHBORS * size:
            return candidates[_eliminate_with_heap(totals, count, remove)]

    else:
        # Most pairs are neighbors, as in higher dimensions, so storing them
        # would take memory quadratic in the number of candidates; recompute
        # a removed point's weights against every candidate instead
        totals = np.empty(size)
        rows_per_block = max(1, BLOCK // (size * embedding))
        for start in range(0, size, rows_per_block):
            block = candidates[start : start + rows_per_block, None, :]
            totals[start : start + rows_per_block] = weigh(block - candidates).sum(1)
        # Each point counted itself, at the smallest distance, 2 r_min
        totals -= weigh(np.zeros(embedding))

        def remove(j):
            totals[:] -= weigh(candidates - candidates[j])

    # Many weights change with each removal, so search them all for the most
    # crowded point
    keep = np.ones(size, dtype=bool)
    for _ in range(size - count):
        j = int(np.argmax(totals))
        keep[j] = False
        remove(j)
        totals[j] = -np.inf
    return candidates[keep]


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
