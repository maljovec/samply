"""Tests that samply.hypercube.lhs and halton keep their documented behavior
on top of scipy.stats.qmc (samply#8)."""

import numpy as np
import pytest
from scipy.stats import qmc

import samply


@pytest.mark.parametrize(("count", "dimensionality"), [(1, 1), (10, 2), (37, 6)])
def test_lhs_puts_one_point_in_every_interval(count, dimensionality):
    np.random.seed(0)
    samples = samply.hypercube.lhs(count, dimensionality)

    assert samples.shape == (count, dimensionality)
    for axis in samples.T:
        np.testing.assert_array_equal(np.sort(np.floor(axis * count)), range(count))


def test_lhs_follows_numpys_random_seed():
    np.random.seed(0)
    first = samply.hypercube.lhs(10, 3)
    np.random.seed(0)
    second = samply.hypercube.lhs(10, 3)
    third = samply.hypercube.lhs(10, 3)

    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, third)


def test_halton_depends_only_on_its_seed():
    np.random.seed(0)
    first = samply.hypercube.halton(50, 4, seed=3)
    np.random.seed(1)
    second = samply.hypercube.halton(50, 4, seed=3)

    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, samply.hypercube.halton(50, 4, seed=4))


def test_halton_prefixes_are_prefixes():
    np.testing.assert_array_equal(
        samply.hypercube.halton(10, 3), samply.hypercube.halton(100, 3)[:10]
    )


def test_halton_is_low_discrepancy():
    np.random.seed(0)
    random = samply.hypercube.uniform(256, 2)
    assert (
        qmc.discrepancy(samply.hypercube.halton(256, 2)) < qmc.discrepancy(random) / 5
    )


def test_halton_breaks_up_lines_in_high_dimensions():
    # The plain sequence's last two coordinates in 20-D use the nearby primes
    # 67 and 71, so its first points fall on a few parallel lines and cover
    # their square far worse than the permuted digits do
    plain = qmc.Halton(20, scramble=False).random(300)[:, -2:]
    generalized = samply.hypercube.halton(300, 20)[:, -2:]

    assert qmc.discrepancy(generalized) < qmc.discrepancy(plain) / 5
