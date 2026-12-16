"""Tests for samply.directional.poisson_disk (samply#60)."""

import numpy as np
import pytest
from scipy.spatial.distance import pdist

import samply


def _smallest_angle(directions):
    chord = np.min(pdist(directions))
    return np.degrees(2 * np.arcsin(chord / 2))


@pytest.mark.parametrize(
    ("count", "dimensionality"), [(0, 3), (1, 2), (40, 2), (200, 3), (50, 10)]
)
def test_poisson_disk_returns_count_unit_vectors(count, dimensionality):
    np.random.seed(0)
    samples = samply.directional.poisson_disk(count, dimensionality)

    assert samples.shape == (count, dimensionality)
    assert samples.dtype == np.float64
    np.testing.assert_allclose(np.linalg.norm(samples, axis=1), 1)


@pytest.mark.parametrize("count", [1, 2])
def test_poisson_disk_in_1d_gives_distinct_directions(count):
    np.random.seed(0)
    samples = samply.directional.poisson_disk(count, 1)

    assert len(np.unique(samples)) == count
    assert set(samples[:, 0]) <= {-1.0, 1.0}


def test_poisson_disk_in_1d_has_only_two_directions():
    with pytest.raises(ValueError, match="only two directions"):
        samply.directional.poisson_disk(3, 1)


def test_poisson_disk_follows_numpys_random_seed():
    np.random.seed(0)
    first = samply.directional.poisson_disk(50, 3)
    np.random.seed(0)
    np.testing.assert_array_equal(samply.directional.poisson_disk(50, 3), first)


@pytest.mark.parametrize(
    ("count", "dimensionality", "factor"), [(40, 2, 8), (200, 3, 10), (200, 5, 3)]
)
def test_poisson_disk_keeps_directions_apart(count, dimensionality, factor):
    np.random.seed(0)
    samples = samply.directional.poisson_disk(count, dimensionality)
    np.random.seed(0)
    random = samply.directional.uniform(count, dimensionality)

    assert _smallest_angle(samples) > factor * _smallest_angle(random)


def test_poisson_disk_without_oversampling_is_uniform():
    np.random.seed(0)
    samples = samply.directional.poisson_disk(20, 3, oversampling=1)
    np.random.seed(0)
    np.testing.assert_array_equal(samples, samply.directional.uniform(20, 3))
