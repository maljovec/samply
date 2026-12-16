"""Tests for samply.subspace"""

import numpy as np
import pytest

import samply


def test_orthogonal_ball_needs_more_than_one_dimension():
    with pytest.raises(ValueError, match="Could not construct valid subspace."):
        samply.subspace.orthogonal_ball([1], 1)


def test_orthogonal_ball_to_the_x_axis_has_x_zero():
    np.random.seed(0)
    samples = samply.subspace.orthogonal_ball([1, 0], 1000)

    np.testing.assert_array_equal(samples[:, 0], 0)


@pytest.mark.parametrize(("vector", "axis"), [([1, 0], 0), ([0, 1], 1)])
def test_orthogonal_directional_in_2d_gives_the_two_perpendiculars(vector, axis):
    np.random.seed(0)
    samples = samply.subspace.orthogonal_directional(vector, 1000)

    assert len(samples) == 1000
    np.testing.assert_array_equal(samples[:, axis], 0)
    assert set(samples[:, 1 - axis]) == {-1.0, 1.0}


def test_grassmannian_bases_are_orthogonal():
    np.random.seed(0)
    for basis in samply.subspace.grassmannian(10, 3, 2):
        assert abs(basis[:, 0] @ basis[:, 1]) <= 1e-15
