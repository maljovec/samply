"""Tests for the evenly spread samplers in samply.ball (samply#75)."""

import logging
import warnings

import numpy as np
import pytest
from scipy.spatial.distance import pdist
from scipy.stats import kstest
from sklearn.neighbors import NearestNeighbors

import samply


def _poisson_disk(count, dimensionality, seed):
    np.random.seed(seed)
    return samply.ball.poisson_disk(count, dimensionality)


def _cvt(count, dimensionality, seed):
    np.random.seed(seed)
    return samply.ball.cvt(count, dimensionality)


def _sobol(count, dimensionality, seed):
    return samply.ball.sobol(count, dimensionality, seed=seed)


def _uniform(count, dimensionality, seed):
    np.random.seed(seed)
    return samply.ball.uniform(count, dimensionality)


SAMPLERS = [_poisson_disk, _cvt, _sobol]


def _largest_gap(points, seed):
    """The farthest any of many random probes in the ball is from a point."""
    np.random.seed(1000 + seed)
    probes = samply.ball.uniform(20000, points.shape[1])
    nn = NearestNeighbors(n_neighbors=1).fit(points)
    return nn.kneighbors(probes)[0].max()


def _measures(sampler, count, dimensionality):
    seeds = range(3)
    samples = [sampler(count, dimensionality, seed) for seed in seeds]
    closest = np.mean([np.min(pdist(x)) for x in samples])
    gap = np.mean([_largest_gap(x, s) for x, s in zip(samples, seeds, strict=True)])
    return closest, gap


@pytest.mark.parametrize("sampler", SAMPLERS)
@pytest.mark.parametrize(
    ("count", "dimensionality"), [(1, 1), (64, 1), (1, 2), (64, 2), (64, 3), (32, 7)]
)
def test_samples_lie_in_the_ball(sampler, count, dimensionality):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # Sobol' wants powers of 2
        samples = sampler(count, dimensionality, 0)

    assert samples.shape == (count, dimensionality)
    assert samples.dtype == np.float64
    assert np.all(np.linalg.norm(samples, axis=1) <= 1)


@pytest.mark.parametrize("sampler", SAMPLERS)
@pytest.mark.parametrize("dimensionality", [1, 3])
def test_no_samples(sampler, dimensionality):
    assert sampler(0, dimensionality, 0).shape == (0, dimensionality)


@pytest.mark.parametrize("sampler", SAMPLERS)
@pytest.mark.parametrize(("count", "dimensionality"), [(64, 2), (64, 3), (64, 5)])
def test_samples_are_better_spaced_than_uniform(sampler, count, dimensionality):
    closest, gap = _measures(sampler, count, dimensionality)
    random_closest, random_gap = _measures(_uniform, count, dimensionality)

    assert closest > random_closest
    assert gap < random_gap


@pytest.mark.parametrize("sampler", [_poisson_disk, _cvt])
def test_random_samplers_follow_numpys_random_seed(sampler):
    np.testing.assert_array_equal(sampler(32, 3, 0), sampler(32, 3, 0))


def test_poisson_disk_without_oversampling_is_uniform():
    np.random.seed(0)
    samples = samply.ball.poisson_disk(20, 3, oversampling=1)
    np.random.seed(0)
    np.testing.assert_array_equal(samples, samply.ball.uniform(20, 3))


def test_sobol_depends_only_on_its_seed():
    np.random.seed(0)
    first = samply.ball.sobol(64, 4, seed=3)
    np.random.seed(1)
    second = samply.ball.sobol(64, 4, seed=3)

    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, samply.ball.sobol(64, 4, seed=4))


def test_sobol_prefixes_are_prefixes():
    np.testing.assert_array_equal(
        samply.ball.sobol(16, 3), samply.ball.sobol(128, 3)[:16]
    )


@pytest.mark.parametrize("dimensionality", [1, 2, 3, 5, 10])
def test_sobol_is_uniform_in_radius_and_direction(dimensionality):
    samples = samply.ball.sobol(4096, dimensionality)
    radii = np.linalg.norm(samples, axis=1)

    # In a uniformly filled ball, the fraction of points within radius r is
    # r^d, and each coordinate of the direction has mean 0 and variance 1 / d
    assert kstest(radii**dimensionality, "uniform").pvalue > 0.05
    directions = samples / radii[:, None]
    np.testing.assert_allclose(directions.mean(axis=0), 0, atol=0.05)
    np.testing.assert_allclose(
        (directions**2).mean(axis=0), 1 / dimensionality, atol=0.02
    )


@pytest.mark.parametrize("dimensionality", [2, 3, 5])
def test_sobol_integrates_better_than_uniform(dimensionality):
    # The mean of the squared first coordinate over the ball is 1 / (d + 2)
    def error(points):
        return abs(np.mean(points[:, 0] ** 2) - 1 / (dimensionality + 2))

    sobol = np.mean([error(_sobol(1024, dimensionality, s)) for s in range(5)])
    random = np.mean([error(_uniform(1024, dimensionality, s)) for s in range(5)])

    assert sobol < random / 3


def test_cvt_stops_only_once_every_generator_settles(monkeypatch, caplog):
    # Every query lands on the first generator, so the second never moves. The
    # rounds must keep going until the first one settles too.
    generators = np.array([[0.9, 0.1], [1.0, 0.0]])
    query = np.array([0.1, 0.9])

    def fake_uniform(count=1, dimensionality=2):
        if count == len(generators):
            return generators.copy()
        return np.tile(query, (count, 1))

    monkeypatch.setattr(samply.ball, "uniform", fake_uniform)
    caplog.set_level(logging.DEBUG, logger="samply")
    epsilon = 1e-6
    samples = samply.ball.cvt(
        2, 2, max_iterations=1000, epsilon=epsilon, update_size=10
    )

    expected = generators[0]
    rounds = 0
    while True:
        moved = (expected + 10 * query) / 11
        rounds += 1
        settled = np.sum((moved - expected) ** 2) < epsilon**2
        expected = moved
        if settled:
            break
    np.testing.assert_allclose(samples, [expected, generators[1]])
    messages = [record.getMessage() for record in caplog.records]
    assert any(m.startswith(f"Converged at {10 * rounds} ") for m in messages)
