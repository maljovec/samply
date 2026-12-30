import logging
import math
import tracemalloc

import numpy as np
import pytest
from scipy.spatial import KDTree
from scipy.spatial.distance import pdist

import samply
from samply import _poisson_disk
from samply.domains import Ball, Box, Simplex, Sphere

DOMAINS = [
    Box(1),
    Box(3),
    Box(2, periodic=True),
    Ball(1),
    Ball(4),
    Sphere(1),
    Sphere(3),
    Ball(3).orthogonal_to([1, 1, 1]),
    Sphere(3).orthogonal_to([0, 0, 1]),
    Box(2).transform([[2, 1], [0, 1]], [1, 1]),
    Simplex(2),
    Simplex(4),
]


def _cvt(count, domain, **kwargs):
    # A smaller query budget than the default keeps the tests quick
    kwargs.setdefault("max_iterations", 100_000)
    return samply.cvt(count, domain, **kwargs)


STRATEGIES = [samply.poisson_disk, _cvt]


def _periodic_closest_pair(points):
    offsets = np.abs(points[:, None, :] - points[None, :, :])
    distances = np.linalg.norm(np.minimum(offsets, 1 - offsets), axis=2)
    np.fill_diagonal(distances, np.inf)
    return distances.min()


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("domain", DOMAINS, ids=repr)
@pytest.mark.parametrize("count", [0, 1, 7])
def test_strategies_return_count_points_of_the_domain(strategy, domain, count):
    points = strategy(count, domain, rng=0)
    assert points.shape == (count, domain.dimension)
    assert points.dtype == np.float64
    np.testing.assert_allclose(domain.project(domain.embed(points)), points, atol=1e-12)


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("domain", DOMAINS, ids=repr)
def test_strategies_follow_their_rng(strategy, domain):
    np.testing.assert_array_equal(
        strategy(10, domain, rng=5), strategy(10, domain, rng=5)
    )


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize(
    ("domain", "factor"),
    [(Box(2), 4), (Box(3), 2), (Box(5), 1.5), (Ball(2), 4), (Ball(5), 1.5)]
    + [(Sphere(2), 4), (Sphere(3), 2)],
    ids=repr,
)
def test_strategies_keep_points_farther_apart_than_uniform(strategy, domain, factor):
    spaced = strategy(64, domain, rng=0)
    random = samply.uniform(64, domain, rng=0)
    assert np.min(pdist(spaced)) > factor * np.min(pdist(random))


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_strategies_wrap_around_a_periodic_box(strategy):
    # Spaced in the flat torus, points keep apart across opposite faces too
    points = strategy(64, Box(2, periodic=True), rng=0)
    assert _periodic_closest_pair(points) > 0.05


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_strategies_reserve_density(strategy):
    with pytest.raises(NotImplementedError):
        strategy(5, Box(2), density=lambda x: 1.0)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_strategies_reject_negative_counts(strategy):
    with pytest.raises(ValueError):
        strategy(-1, Box(2))


class _Unembeddable:
    dimension = manifold_dimension = 1
    volume = 1.0
    period = None

    def uniform(self, count, rng):
        return rng.random((count, 1))


class _Unprojectable(_Unembeddable):
    def embed(self, points):
        return points


@pytest.mark.parametrize(
    ("strategy", "domain", "missing"),
    [
        (samply.poisson_disk, _Unembeddable(), "embed"),
        (samply.cvt, _Unprojectable(), "project"),
    ],
)
def test_strategies_name_what_a_domain_is_missing(strategy, domain, missing):
    with pytest.raises(TypeError, match=f"{strategy.__name__}.*'{missing}'"):
        strategy(5, domain)


@pytest.mark.parametrize("oversampling", [0, -1])
def test_poisson_disk_rejects_oversampling_below_one(oversampling):
    with pytest.raises(ValueError):
        samply.poisson_disk(5, Box(2), oversampling=oversampling)


def test_poisson_disk_without_oversampling_is_uniform():
    np.testing.assert_array_equal(
        samply.poisson_disk(20, Ball(3), oversampling=1, rng=3),
        samply.uniform(20, Ball(3), rng=3),
    )


def test_poisson_disk_draws_a_zero_dimensional_domain_as_uniform():
    np.testing.assert_array_equal(
        samply.poisson_disk(6, Sphere(1), rng=4), samply.uniform(6, Sphere(1), rng=4)
    )


def test_poisson_disk_reaches_most_of_the_largest_radius_in_2d():
    # Figure 6 of the paper: about 70% of r_max with 5 times as many inputs
    points = samply.poisson_disk(1000, Box(2, periodic=True), rng=0)
    radius = _periodic_closest_pair(points) / 2
    assert radius / _poisson_disk.max_radius(1000, 2) > 0.6


def test_poisson_disk_measures_a_sphere_by_its_surface():
    # Fit to the circle's length, 40 directions are about 9 degrees apart;
    # fit to the disk's area, they would be much closer
    points = samply.poisson_disk(40, Sphere(2), rng=0)
    angles = np.degrees(np.arccos(np.clip(points @ points.T, -1, 1)))
    np.fill_diagonal(angles, np.inf)
    assert angles.min() > 5


def test_cvt_spreads_points_evenly_in_the_square():
    # 16 generators of a CVT of the square settle near a 4 by 4 grid
    points = samply.cvt(16, Box(2), rng=0)
    distances = np.sort(np.linalg.norm(points[:, None] - points, axis=2), axis=1)
    np.testing.assert_allclose(distances[:, 1], 0.25, rtol=0.25)


def test_cvt_spreads_directions_evenly_on_the_circle():
    points = samply.cvt(12, Sphere(2), rng=0)
    angles = np.sort(np.arctan2(points[:, 1], points[:, 0]))
    gaps = np.diff(np.append(angles, angles[0] + 2 * np.pi))
    np.testing.assert_allclose(gaps, 2 * np.pi / 12, rtol=0.1)


def test_cvt_averages_across_the_seam_of_a_periodic_box():
    # A generator whose region straddles the seam stays near it, rather than
    # being pulled to the middle by the queries on its far side
    points = samply.cvt(1, Box(1, periodic=True), rng=0)
    assert points.shape == (1, 1)
    points = samply.cvt(2, Box(1, periodic=True), rng=0)
    gap = abs(points[0, 0] - points[1, 0])
    assert min(gap, 1 - gap) == pytest.approx(0.5, abs=0.02)


def test_cvt_stops_after_max_iterations():
    calls = []

    class Counted(Box):
        def uniform(self, count, rng):
            calls.append(count)
            return super().uniform(count, rng)

    # Only whole rounds: the 500 queries left over would make a short round
    samply.cvt(5, Counted(2), max_iterations=2_500, update_size=1_000, epsilon=0)
    assert calls == [5, 1_000, 1_000]


def test_cvt_spends_a_budget_smaller_than_a_round_in_one_round():
    calls = []

    class Counted(Box):
        def uniform(self, count, rng):
            calls.append(count)
            return super().uniform(count, rng)

    samply.cvt(5, Counted(2), max_iterations=300, update_size=1_000, epsilon=0)
    assert calls == [5, 300]


def test_cvt_keeps_many_directions_apart():
    # A last round of only 1,600 queries for 256 generators used to shake
    # every one off its centroid, leaving the closest pair about 7 degrees
    # apart; whole rounds keep it near 10
    points = samply.cvt(256, Sphere(3), rng=0)
    chords = KDTree(points).query(points, 2)[0][:, 1]
    assert np.degrees(2 * np.arcsin(chords.min() / 2)) > 8.5


@pytest.mark.parametrize(
    "sites",
    [
        np.random.default_rng(0).normal(size=(8, 3)),
        np.random.default_rng(1).normal(size=(40, 120)),
        np.random.default_rng(2).normal(size=(300, 3)),
    ],
    ids=["few sites", "many coordinates", "kd-tree"],
)
def test_nearest_site_search_finds_the_nearest_site(sites):
    queries = np.random.default_rng(3).normal(size=(2_000, sites.shape[1]))
    found = samply.strategies._nearest_site_search(sites, None)(queries)
    np.testing.assert_array_equal(found, KDTree(sites).query(queries)[1])


def test_cvt_draws_queries_in_chunks_without_changing_points(monkeypatch):
    whole = samply.cvt(8, Ball(2), max_iterations=30_000, rng=1)
    monkeypatch.setattr(samply.strategies, "_QUERY_CHUNK", 7_000)
    chunked = samply.cvt(8, Ball(2), max_iterations=30_000, rng=1)
    # The queries are the same random numbers either way; only how they are
    # summed changes
    np.testing.assert_allclose(chunked, whole, atol=1e-12)


def test_cvt_logs_its_progress(caplog):
    with caplog.at_level(logging.DEBUG, logger="samply.strategies"):
        samply.cvt(4, Box(2), epsilon=0.1, rng=0)
    assert "Iter 10000" in caplog.text
    assert "Converged" in caplog.text


# Sample elimination's radius and its ways of finding the most crowded point


def test_max_poisson_disk_radius_in_2d_and_3d():
    # Equation 2 of the paper
    np.testing.assert_allclose(
        _poisson_disk.max_radius(100, 2), math.sqrt(1 / (2 * math.sqrt(3) * 100))
    )
    np.testing.assert_allclose(
        _poisson_disk.max_radius(100, 3), (1 / (4 * math.sqrt(2) * 100)) ** (1 / 3)
    )


@pytest.mark.parametrize("dimension", [1, 4, 5, 6, 7, 10, 20])
def test_max_poisson_disk_radius_fills_the_volume_with_hyperspheres(dimension):
    # Equation 3 of the paper: count hyperspheres of this radius have the
    # domain's volume
    radius = _poisson_disk.max_radius(100, dimension)
    ball = math.pi ** (dimension / 2) / math.gamma(dimension / 2 + 1)
    np.testing.assert_allclose(100 * ball * radius**dimension, 1)


def test_poisson_disk_is_unchanged_without_a_boundary(monkeypatch):
    # The sphere has no boundary, so elimination needs neither the coverage
    # nor the tighter neighborhood a box gets
    def no_boundary(*args, **kwargs):
        raise AssertionError("coverage computed for a domain without a boundary")

    monkeypatch.setattr(_poisson_disk, "_coverage", no_boundary)
    samply.poisson_disk(100, Sphere(6), rng=0)
    samply.poisson_disk(100, Box(6, periodic=True), rng=0)


def test_coverage_is_smaller_near_a_boundary():
    # Half of a neighborhood centered on a face of the box lies outside it,
    # and three quarters of one centered on an edge of the square
    def inside(points):
        return np.all((points >= 0) & (points <= 1), axis=1)

    def weigh(offsets):
        return np.ones(offsets.shape[:-1])

    coverage = _poisson_disk._coverage(
        np.array([[0.5, 0.5], [0.0, 0.5], [0.0, 0.0]]), inside, weigh, 0.1
    )
    np.testing.assert_allclose(coverage, [1.0, 0.5, 0.25], atol=0.02)


def test_poisson_disk_corrects_a_transformed_box_for_its_boundary():
    # A long, thin box: without the correction its long faces would crowd
    domain = Box(2).transform(np.diag([4.0, 0.5]))
    points = np.concatenate([samply.poisson_disk(400, domain, rng=s) for s in range(5)])
    near_faces = np.mean((points[:, 1] < 0.05) | (points[:, 1] > 0.45))
    assert near_faces < 0.25


@pytest.mark.parametrize(
    ("count", "domain"),
    [
        (300, Box(2, periodic=True)),
        (300, Box(3, periodic=True)),
        (200, Box(6, periodic=True)),
        (200, Sphere(6)),
    ],
    ids=repr,
)
def test_poisson_disk_is_the_same_without_storing_pairs(count, domain, monkeypatch):
    # Both ways of weighing neighbors add the same weights, but in a different
    # order, so rounding can break a near-tie differently and keep a few
    # different points, equally well spaced
    def closest(points):
        if domain.period:
            return _periodic_closest_pair(points)
        return np.min(pdist(points))

    stored = samply.poisson_disk(count, domain, rng=1)
    monkeypatch.setattr(_poisson_disk, "MAX_STORED_PAIRS", 0)
    monkeypatch.setattr(_poisson_disk, "MAX_NEIGHBORS", 0)
    recomputed = samply.poisson_disk(count, domain, rng=1)
    shared = (stored[:, None, :] == recomputed[None, :, :]).all(axis=-1).any(axis=1)
    assert shared.mean() > 0.75
    assert closest(recomputed) == pytest.approx(closest(stored), rel=0.1)


def test_poisson_disk_memory_does_not_grow_with_pairs():
    # In 10-D nearly every pair of the 5000 candidates are neighbors; storing
    # them took over 1.5 GB
    tracemalloc.start()
    samply.poisson_disk(1000, Box(10, periodic=True), rng=0)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 100e6


@pytest.mark.parametrize(
    ("count", "domain"),
    [(2000, Box(2, periodic=True)), (1000, Box(3, periodic=True)), (1000, Sphere(3))],
    ids=repr,
)
def test_poisson_disk_is_the_same_with_a_heap(count, domain, monkeypatch):
    # With few neighbors per candidate, the most crowded one comes from a
    # heap rather than a search of every candidate
    heap = samply.poisson_disk(count, domain, rng=2)
    monkeypatch.setattr(_poisson_disk, "MAX_NEIGHBORS", 0)
    np.testing.assert_array_equal(samply.poisson_disk(count, domain, rng=2), heap)


# How CVT refines its generators


def test_cvt_stops_only_once_every_generator_settles():
    # Every query lands on the first generator, so the second never moves. The
    # rounds must keep going until the first one settles too. Each move is
    # along (-1, 1), so its plain sum is 0 while its sum of squares is not.
    generators = np.array([[0.9, 0.1], [1.0, 0.0]])
    query = np.array([0.1, 0.9])

    class Rigged(Box):
        def uniform(self, count, rng):
            if count == len(generators):
                return generators.copy()
            return np.tile(query, (count, 1))

    epsilon = 1e-6
    points = samply.cvt(
        2, Rigged(2), max_iterations=1000, epsilon=epsilon, update_size=10
    )
    expected = generators[0]
    while True:
        moved = (expected + 10 * query) / 11
        settled = np.sum((moved - expected) ** 2) < epsilon**2
        expected = moved
        if settled:
            break
    np.testing.assert_allclose(points, [expected, generators[1]])


@pytest.mark.parametrize("domain", [Box(2), Ball(2), Sphere(3)], ids=repr)
def test_cvt_puts_each_point_at_its_regions_centroid(domain):
    points = samply.cvt(20, domain, rng=0)
    queries = domain.uniform(200_000, np.random.default_rng(1))
    sites = KDTree(points).query(queries)[1]
    centroids = np.zeros_like(points)
    np.add.at(centroids, sites, queries)
    centroids = domain.project(centroids / np.bincount(sites, minlength=20)[:, None])
    assert np.max(np.linalg.norm(points - centroids, axis=1)) <= 0.05


@pytest.mark.parametrize("domain", [Box(2), Sphere(3)], ids=repr)
def test_cvt_spaces_many_points_evenly(domain):
    # A fixed 10,000 queries a round left the closest pair at about half the
    # mean nearest-neighbor distance; 50 queries per point make it 0.7+
    points = samply.cvt(2000, domain, rng=0)
    distances = KDTree(points).query(points, 2)[0][:, 1]
    assert distances.min() / distances.mean() > 0.65


def test_poisson_disk_needs_no_project_to_space_points():
    # Without project, a domain gets no boundary correction, but its points
    # are still spaced
    points = samply.poisson_disk(20, _Unprojectable(), rng=0)  # ty: ignore[invalid-argument-type]
    assert points.shape == (20, 1)
    assert np.min(pdist(points)) > np.min(pdist(samply.uniform(20, Box(1), rng=0)))


@pytest.mark.parametrize(("count", "counts"), [(2, [1, 1]), (5, [2, 3]), (1, [0, 1])])
def test_cvt_splits_points_between_the_two_directions_of_a_line(count, counts):
    points = samply.cvt(count, Sphere(1), rng=0)
    assert points.shape == (count, 1)
    split = sorted([int(np.sum(points == -1)), int(np.sum(points == 1))])
    assert split == counts


def test_cvt_splits_the_two_directions_the_same_way_for_a_seed():
    np.testing.assert_array_equal(
        samply.cvt(7, Sphere(1), rng=3), samply.cvt(7, Sphere(1), rng=3)
    )


@pytest.mark.parametrize(
    ("domain", "count"),
    [(Box(2), 500), (Ball(2), 500), (Simplex(3), 500)],
    ids=repr,
)
def test_poisson_disk_skips_coverage_for_interior_candidates(
    domain, count, monkeypatch
):
    seen: list[int] = []
    real_coverage = _poisson_disk._coverage

    def recorded(candidates, inside, weigh, radius):
        seen.append(len(candidates))
        return real_coverage(candidates, inside, weigh, radius)

    monkeypatch.setattr(_poisson_disk, "_coverage", recorded)
    skipped = samply.poisson_disk(count, domain, rng=0)
    assert len(seen) == 1
    assert 0 < seen[0] < 5 * count

    class WithoutBoundaryDistance:
        @property
        def dimension(self) -> int:
            return domain.dimension

        @property
        def manifold_dimension(self) -> int:
            return domain.manifold_dimension

        @property
        def volume(self) -> float:
            return domain.volume

        @property
        def period(self) -> float | None:
            return domain.period

        def uniform(self, count: int, rng: np.random.Generator):
            return domain.uniform(count, rng)

        def embed(self, points):
            return domain.embed(points)

        def project(self, points):
            return domain.project(points)

    seen.clear()
    full = samply.poisson_disk(count, WithoutBoundaryDistance(), rng=0)
    assert seen == [5 * count]
    shared = (skipped[:, None, :] == full[None, :, :]).all(axis=-1).any(axis=1)
    assert shared.mean() > 0.95
    assert np.min(pdist(skipped)) == pytest.approx(np.min(pdist(full)), rel=0.05)


def test_poisson_disk_skips_coverage_when_all_candidates_are_interior(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("coverage computed when no candidate is near boundary")

    monkeypatch.setattr(_poisson_disk, "_coverage", unexpected)
    candidates = np.random.default_rng(0).uniform(0.4, 0.6, size=(250, 2))
    distances = Box(2).boundary_distance(candidates)

    def inside(points):
        return np.all((points >= 0) & (points <= 1), axis=1)

    keep = _poisson_disk.eliminate(
        candidates, 50, 2, 1.0, inside=inside, boundary_distance=distances
    )
    assert int(keep.sum()) == 50
