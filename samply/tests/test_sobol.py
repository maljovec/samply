"""Tests for samply.hypercube.sobol (samply#55)."""

import warnings

import numpy as np
import pytest
from scipy.stats import qmc

import samply


@pytest.mark.parametrize(("count", "dimensionality"), [(1, 1), (64, 2), (256, 7)])
def test_sobol_stays_in_the_hypercube(count, dimensionality):
    samples = samply.hypercube.sobol(count, dimensionality)

    assert samples.shape == (count, dimensionality)
    assert samples.dtype == np.float64
    assert np.all((samples >= 0) & (samples < 1))


def test_sobol_depends_only_on_its_seed():
    np.random.seed(0)
    first = samply.hypercube.sobol(64, 4, seed=3)
    np.random.seed(1)
    second = samply.hypercube.sobol(64, 4, seed=3)

    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, samply.hypercube.sobol(64, 4, seed=4))


def test_sobol_prefixes_are_prefixes():
    np.testing.assert_array_equal(
        samply.hypercube.sobol(16, 3), samply.hypercube.sobol(128, 3)[:16]
    )


def test_sobol_puts_one_point_in_each_interval_at_powers_of_2():
    # Each coordinate of the first 2^k points has exactly one point in each
    # interval [i / 2^k, (i + 1) / 2^k)
    samples = samply.hypercube.sobol(64, 5)

    for axis in samples.T:
        np.testing.assert_array_equal(np.sort(np.floor(axis * 64)), range(64))


@pytest.mark.parametrize("dimensionality", [2, 5, 10])
def test_sobol_is_more_even_than_halton(dimensionality):
    sobol = np.mean(
        [
            qmc.discrepancy(samply.hypercube.sobol(256, dimensionality, seed=s))
            for s in range(5)
        ]
    )
    halton = np.mean(
        [
            qmc.discrepancy(samply.hypercube.halton(256, dimensionality, seed=s))
            for s in range(5)
        ]
    )

    assert sobol < halton


def test_sobol_warns_away_from_powers_of_2():
    with pytest.warns(UserWarning, match="power of 2"):
        samply.hypercube.sobol(100, 2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        samply.hypercube.sobol(128, 2)
