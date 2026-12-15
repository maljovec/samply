"""Tests that samply.hypercube.cvt spreads points evenly (samply#40)."""

import numpy as np
from sklearn import neighbors

import samply


def _closest_pair_over_mean(points):
    nn = neighbors.NearestNeighbors(n_neighbors=2).fit(points)
    distances = nn.kneighbors(points, return_distance=True)[0][:, 1]
    return distances.min() / distances.mean()


def test_cvt_spreads_points_evenly_in_the_square():
    np.random.seed(0)
    samples = samply.hypercube.cvt(100, 2)

    # A running mean over every query left the closest pair at about 0.67 of
    # the mean nearest-neighbor distance; one centroid step per round brings
    # it to about 0.85.
    assert _closest_pair_over_mean(samples) > 0.8


def test_cvt_stays_in_the_hypercube():
    np.random.seed(0)
    samples = samply.hypercube.cvt(50, 3, max_iterations=20000, update_size=1000)

    assert samples.shape == (50, 3)
    assert samples.dtype == np.float64
    assert np.all((samples >= 0) & (samples <= 1))


def test_cvt_stops_only_once_every_generator_settles(monkeypatch):
    # Every query lands on the first generator, so the second never moves. The
    # rounds must keep going until the first one settles too. Each move is
    # along (-1, 1), so its plain sum is 0 while its sum of squares is not.
    generators = np.array([[0.9, 0.1], [1.0, 0.0]])
    query = np.array([0.1, 0.9])

    def fake_uniform(count=1, dimensionality=2):
        if count == len(generators):
            return generators.copy()
        return np.tile(query, (count, 1))

    monkeypatch.setattr(samply.hypercube, "uniform", fake_uniform)
    epsilon = 1e-6
    samples = samply.hypercube.cvt(
        2, 2, max_iterations=1000, epsilon=epsilon, update_size=10
    )

    expected = generators[0]
    while True:
        moved = (expected + 10 * query) / 11
        settled = np.sum((moved - expected) ** 2) < epsilon**2
        expected = moved
        if settled:
            break
    np.testing.assert_allclose(samples, [expected, generators[1]])
