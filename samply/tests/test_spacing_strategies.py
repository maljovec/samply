import logging

import numpy as np
import pytest
from scipy.spatial.distance import pdist

import samply
from samply import _poisson_disk
from samply.domains import Ball, Box, Sphere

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
    np.testing.assert_allclose(domain.project(points), points)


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

    samply.cvt(5, Counted(2), max_iterations=2_500, update_size=1_000, epsilon=0)
    assert calls == [5, 1_000, 1_000, 500]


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
