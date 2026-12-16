"""Tests that the cvt samplers draw enough queries for many points (samply#63)."""

import numpy as np
import pytest
from sklearn import neighbors

import samply

SAMPLERS = [samply.hypercube.cvt, samply.directional.cvt, samply.ball.cvt]


def _closest_pair_over_mean(points):
    nn = neighbors.NearestNeighbors(n_neighbors=2).fit(points)
    distances = nn.kneighbors(points, return_distance=True)[0][:, 1]
    return distances.min() / distances.mean()


@pytest.mark.parametrize(
    ("cvt", "dimensionality"),
    [(samply.hypercube.cvt, 2), (samply.directional.cvt, 3)],
)
def test_cvt_spaces_many_points_evenly(cvt, dimensionality):
    np.random.seed(0)
    samples = cvt(2000, dimensionality)

    # A fixed 10,000 queries a round left the closest pair at about half the
    # mean nearest-neighbor distance here; 50 queries per point make it 0.7+.
    assert _closest_pair_over_mean(samples) > 0.65


@pytest.mark.parametrize("cvt", SAMPLERS)
def test_cvt_defaults_are_unchanged_for_few_points(cvt):
    np.random.seed(0)
    defaults = cvt(100, 3)
    np.random.seed(0)
    before = cvt(100, 3, max_iterations=1_000_000, update_size=10_000)

    np.testing.assert_array_equal(defaults, before)


@pytest.mark.parametrize("cvt", SAMPLERS)
def test_cvt_draws_queries_in_chunks_without_changing_samples(cvt, monkeypatch):
    np.random.seed(0)
    whole = cvt(30, 3, max_iterations=20_000, update_size=5_000)
    monkeypatch.setattr(samply.hypercube, "_QUERY_CHUNK", 777)
    monkeypatch.setattr(samply.directional, "_QUERY_CHUNK", 777)
    monkeypatch.setattr(samply.ball, "_QUERY_CHUNK", 777)
    np.random.seed(0)
    chunked = cvt(30, 3, max_iterations=20_000, update_size=5_000)

    np.testing.assert_array_equal(chunked, whole)
