"""Tests for samply.hypercube.poisson_disk (samply#3)."""

import math
import tracemalloc

import numpy as np
import pytest
from scipy.spatial.distance import pdist

import samply
from samply import _poisson_disk
from samply._poisson_disk import max_radius


def _closest_pair(points, periodic=False):
    offsets = np.abs(points[:, None, :] - points[None, :, :])
    if periodic:
        offsets = np.minimum(offsets, 1 - offsets)
    distances = np.linalg.norm(offsets, axis=2)
    np.fill_diagonal(distances, np.inf)
    return distances.min()


@pytest.mark.parametrize(
    ("count", "dimensionality"), [(0, 2), (1, 2), (10, 1), (100, 2), (50, 4)]
)
def test_poisson_disk_returns_count_points_in_the_hypercube(count, dimensionality):
    np.random.seed(0)
    samples = samply.hypercube.poisson_disk(count, dimensionality)

    assert samples.shape == (count, dimensionality)
    assert samples.dtype == np.float64
    assert np.all((samples >= 0) & (samples < 1))


def test_poisson_disk_follows_numpys_random_seed():
    np.random.seed(0)
    first = samply.hypercube.poisson_disk(50, 2)
    np.random.seed(0)
    np.testing.assert_array_equal(samply.hypercube.poisson_disk(50, 2), first)


def test_poisson_disk_reaches_most_of_the_largest_radius_in_2d():
    # Figure 6 of the paper: about 70% of r_max with 5 times as many inputs
    np.random.seed(0)
    samples = samply.hypercube.poisson_disk(1000, 2)

    radius = _closest_pair(samples, periodic=True) / 2
    assert radius / max_radius(1000, 2) > 0.6


@pytest.mark.parametrize(("dimensionality", "factor"), [(2, 10), (3, 4), (5, 2)])
def test_poisson_disk_keeps_points_apart(dimensionality, factor):
    np.random.seed(0)
    samples = samply.hypercube.poisson_disk(256, dimensionality)
    np.random.seed(0)
    random = samply.hypercube.uniform(256, dimensionality)

    assert np.min(pdist(samples)) > factor * np.min(pdist(random))


def test_poisson_disk_without_oversampling_is_uniform():
    np.random.seed(0)
    samples = samply.hypercube.poisson_disk(20, 3, oversampling=1)
    np.random.seed(0)
    np.testing.assert_array_equal(samples, samply.hypercube.uniform(20, 3))


def test_max_poisson_disk_radius_in_2d_and_3d():
    # Equation 2 of the paper
    np.testing.assert_allclose(
        max_radius(100, 2), math.sqrt(1 / (2 * math.sqrt(3) * 100))
    )
    np.testing.assert_allclose(
        max_radius(100, 3), (1 / (4 * math.sqrt(2) * 100)) ** (1 / 3)
    )


@pytest.mark.parametrize("dimensionality", [1, 4, 5, 6, 7, 10, 20])
def test_max_poisson_disk_radius_fills_the_hypercube_with_hyperspheres(
    dimensionality,
):
    # Equation 3 of the paper: count hyperspheres of this radius have the
    # hypercube's volume
    radius = max_radius(100, dimensionality)
    ball = math.pi ** (dimensionality / 2) / math.gamma(dimensionality / 2 + 1)
    np.testing.assert_allclose(100 * ball * radius**dimensionality, 1)


@pytest.mark.parametrize(("count", "dimensionality"), [(300, 2), (300, 3), (200, 6)])
def test_poisson_disk_is_the_same_without_storing_pairs(
    count, dimensionality, monkeypatch
):
    np.random.seed(1)
    stored = samply.hypercube.poisson_disk(count, dimensionality)
    monkeypatch.setattr(_poisson_disk, "MAX_STORED_PAIRS", 0)
    monkeypatch.setattr(_poisson_disk, "MAX_NEIGHBORS", 0)
    np.random.seed(1)
    recomputed = samply.hypercube.poisson_disk(count, dimensionality)

    np.testing.assert_array_equal(recomputed, stored)


def test_poisson_disk_memory_does_not_grow_with_pairs():
    # In 10-D nearly every pair of the 5000 candidates are neighbors; storing
    # them took over 1.5 GB
    tracemalloc.start()
    np.random.seed(0)
    samply.hypercube.poisson_disk(1000, 10)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()

    assert peak < 100e6


@pytest.mark.parametrize(
    ("sampler", "count", "dimensionality"),
    [
        (samply.hypercube.poisson_disk, 2000, 2),
        (samply.hypercube.poisson_disk, 1000, 3),
        (samply.directional.poisson_disk, 1000, 3),
    ],
)
def test_poisson_disk_is_the_same_with_a_heap(
    sampler, count, dimensionality, monkeypatch
):
    # With few neighbors per candidate, the most crowded one comes from a
    # heap rather than a search of every candidate
    np.random.seed(2)
    heap = sampler(count, dimensionality)
    monkeypatch.setattr(_poisson_disk, "MAX_NEIGHBORS", 0)
    np.random.seed(2)
    searched = sampler(count, dimensionality)

    np.testing.assert_array_equal(heap, searched)
