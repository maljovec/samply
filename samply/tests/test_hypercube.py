"""Tests for samply.hypercube"""

import numpy as np
import pytest
from sklearn import neighbors

import samply


def _in_unit_hypercube(samples, count, dimensionality):
    assert samples.shape == (count, dimensionality)
    assert np.min(samples) >= 0
    assert np.max(samples) <= 1


@pytest.mark.parametrize(("count", "dimensionality"), [(10, 2), (1000, 2), (1000, 3)])
def test_cvt_puts_each_point_at_its_regions_centroid(count, dimensionality):
    np.random.seed(0)
    points = samply.hypercube.cvt(count, dimensionality)

    query_points = samply.hypercube.uniform(100000, dimensionality)
    nn = neighbors.NearestNeighbors(n_neighbors=1).fit(points)
    sites = nn.kneighbors(query_points, return_distance=False)[:, 0]
    centroids = np.zeros((count, dimensionality))
    np.add.at(centroids, sites, query_points)
    centroids /= np.bincount(sites, minlength=count)[:, None]
    assert np.max(np.linalg.norm(points - centroids, axis=1)) <= 0.1


@pytest.mark.parametrize(
    "sampler",
    [samply.hypercube.lhs, samply.hypercube.halton, samply.hypercube.multimodal],
)
def test_sampler_stays_in_the_hypercube(sampler):
    np.random.seed(0)
    _in_unit_hypercube(sampler(10, 2), 10, 2)


def test_grid_spans_the_hypercube():
    samples = samply.hypercube.grid(100, 2)

    _in_unit_hypercube(samples, 100, 2)
    np.testing.assert_array_equal(samples[0], [0, 0])
    np.testing.assert_array_equal(samples[-1], [1, 1])


def test_normal_is_centered_with_its_spread():
    np.random.seed(0)
    samples = samply.hypercube.normal(100000, 2)

    _in_unit_hypercube(samples, 100000, 2)
    np.testing.assert_allclose(np.mean(samples, axis=0), 0.5, atol=1e-3)
    np.testing.assert_allclose(np.std(samples, axis=0), 0.15, atol=1e-3)
