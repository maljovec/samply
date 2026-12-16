"""Tests for samply.hypercube.latinized_cvt (samply#56)."""

import numpy as np
import pytest
from scipy.spatial.distance import pdist
from scipy.stats import qmc

import samply


@pytest.mark.parametrize(
    ("count", "dimensionality"), [(1, 1), (1, 3), (10, 2), (64, 5)]
)
def test_latinized_cvt_puts_one_point_at_each_interval_center(count, dimensionality):
    np.random.seed(0)
    samples = samply.hypercube.latinized_cvt(count, dimensionality)

    assert samples.shape == (count, dimensionality)
    centers = (np.arange(count) + 0.5) / count
    for axis in samples.T:
        np.testing.assert_allclose(np.sort(axis), centers)


def test_latinized_cvt_with_no_points_is_empty():
    samples = samply.hypercube.latinized_cvt(0, 3)

    assert samples.shape == (0, 3)


def test_latinized_cvt_keeps_the_cvts_order():
    # Latinizing moves each point only within its coordinates' rank order
    np.random.seed(0)
    points = samply.hypercube.cvt(50, 3)
    np.random.seed(0)
    samples = samply.hypercube.latinized_cvt(50, 3)

    for before, after in zip(points.T, samples.T, strict=True):
        np.testing.assert_array_equal(np.argsort(before), np.argsort(after))


def _average(sampler, dimensionality, measure):
    values = []
    for seed in range(3):
        np.random.seed(seed)
        values.append(measure(sampler(256, dimensionality)))
    return np.mean(values)


@pytest.mark.parametrize("dimensionality", [5, 10])
def test_latinized_cvt_covers_evenly_where_cvt_does_not(dimensionality):
    latinized = _average(
        samply.hypercube.latinized_cvt, dimensionality, qmc.discrepancy
    )

    assert latinized < _average(
        samply.hypercube.uniform, dimensionality, qmc.discrepancy
    )
    assert (
        latinized < _average(samply.hypercube.cvt, dimensionality, qmc.discrepancy) / 5
    )
    assert latinized < _average(samply.hypercube.lhs, dimensionality, qmc.discrepancy)


def test_latinized_cvt_keeps_points_apart_in_2d():
    def closest(points):
        return np.min(pdist(points))

    latinized = _average(samply.hypercube.latinized_cvt, 2, closest)

    assert latinized > 3 * _average(samply.hypercube.lhs, 2, closest)
