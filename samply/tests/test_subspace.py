"""Tests for samply.subspace"""

import numpy as np
import pytest
from scipy.spatial.distance import pdist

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


@pytest.mark.parametrize(
    ("orthogonal", "sampler"),
    [
        (samply.subspace.orthogonal_directional, samply.directional.cvt),
        (samply.subspace.orthogonal_directional, samply.directional.poisson_disk),
        (samply.subspace.orthogonal_ball, samply.ball.uniform),
    ],
)
@pytest.mark.parametrize("vector", [[1.0, 2.0, 3.0], [0.0, -1.0, 2.0, 5.0, 1.0]])
def test_orthogonal_samplers_keep_the_sampler_spacing(orthogonal, sampler, vector):
    np.random.seed(0)
    own = sampler(40, len(vector) - 1)
    np.random.seed(0)
    samples = orthogonal(vector, 40, sampler=sampler)

    assert samples.shape == (40, len(vector))
    np.testing.assert_allclose(samples @ vector, 0, atol=1e-12)
    np.testing.assert_allclose(
        np.linalg.norm(samples, axis=1), np.linalg.norm(own, axis=1)
    )
    np.testing.assert_allclose(np.min(pdist(samples)), np.min(pdist(own)))


@pytest.mark.parametrize(
    "sampler", [samply.directional.cvt, samply.directional.poisson_disk]
)
def test_space_filling_orthogonal_directions_have_unit_length(sampler):
    np.random.seed(0)
    samples = samply.subspace.orthogonal_directional(
        [1.0, 2.0, 3.0, 4.0], 30, sampler=sampler
    )

    np.testing.assert_allclose(np.linalg.norm(samples, axis=1), 1)


@pytest.mark.parametrize(
    "orthogonal",
    [samply.subspace.orthogonal_ball, samply.subspace.orthogonal_directional],
)
def test_orthogonal_samplers_default_to_uniform(orthogonal):
    np.random.seed(0)
    default = orthogonal([1.0, 2.0, 3.0], 20)
    np.random.seed(0)
    uniform = orthogonal(
        [1.0, 2.0, 3.0],
        20,
        sampler=samply.ball.uniform
        if orthogonal is samply.subspace.orthogonal_ball
        else samply.directional.uniform,
    )

    np.testing.assert_array_equal(default, uniform)


def test_well_spaced_orthogonal_directions_in_2d_are_the_two_perpendiculars():
    np.random.seed(0)
    samples = samply.subspace.orthogonal_directional(
        [0, 1], 2, sampler=samply.directional.poisson_disk
    )

    np.testing.assert_array_equal(samples[:, 1], 0)
    assert set(samples[:, 0]) == {-1.0, 1.0}


def test_well_spaced_orthogonal_directions_in_2d_reject_more_than_two():
    with pytest.raises(ValueError, match="only two directions"):
        samply.subspace.orthogonal_directional(
            [0, 1], 3, sampler=samply.directional.poisson_disk
        )
