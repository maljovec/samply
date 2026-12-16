"""Tests for samply.directional"""

import numpy as np
from scipy.stats import kstest, uniform
from sklearn import neighbors

import samply


def test_uniform_2d_gives_unit_vectors_at_uniform_angles():
    np.random.seed(0)
    samples = samply.directional.uniform(10000, 2)

    np.testing.assert_allclose(np.linalg.norm(samples, axis=1), 1, atol=1e-6)
    thetas = np.arctan2(samples[:, 1], samples[:, 0]) / (2 * np.pi) + 0.5
    assert kstest(thetas, uniform.cdf).pvalue >= 0.05


def test_cvt_2d_puts_each_direction_at_its_regions_centroid():
    np.random.seed(0)
    count, dimensionality = 20, 2
    points = samply.directional.cvt(count, dimensionality)
    np.testing.assert_allclose(np.linalg.norm(points, axis=1), 1, atol=1e-6)

    query_points = samply.ball.uniform(100000, dimensionality)
    nn = neighbors.NearestNeighbors(n_neighbors=1).fit(points)
    sites = nn.kneighbors(query_points, return_distance=False)[:, 0]
    centroids = np.zeros((count, dimensionality))
    np.add.at(centroids, sites, query_points)
    centroids /= np.bincount(sites, minlength=count)[:, None]
    # The centroid constrained to the sphere is the projection of the
    # unconstrained one onto it
    centroids /= np.linalg.norm(centroids, axis=1)[:, None]
    assert np.max(np.linalg.norm(points - centroids, axis=1)) <= 0.1
