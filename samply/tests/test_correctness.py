"""Regression tests for the samplers' shapes, dtypes and supports (samply#16)."""

import numpy as np
import pytest

import samply


@pytest.fixture(autouse=True)
def _seed():
    np.random.seed(0)


def test_directional_uniform_1d_is_float():
    samples = samply.directional.uniform(2, 1)

    assert samples.dtype == np.float64
    np.testing.assert_array_equal(np.sort(samples, axis=0), [[-1.0], [1.0]])


@pytest.mark.parametrize("count", [0, 1, 5])
def test_halton_shape(count):
    samples = samply.hypercube.halton(count, 3)

    assert samples.shape == (count, 3)
    assert samples.dtype == np.float64


@pytest.mark.parametrize(
    ("data_dimensionality", "target_dimensionality"),
    [(1, 1), (3, 1), (3, 2), (4, 3), (3, 3), (10, 4)],
)
def test_grassmannian_returns_orthonormal_bases(
    data_dimensionality, target_dimensionality
):
    samples = samply.subspace.grassmannian(
        5, data_dimensionality, target_dimensionality
    )

    assert len(samples) == 5
    for basis in samples:
        assert basis.shape == (data_dimensionality, target_dimensionality)
        np.testing.assert_allclose(
            basis.T @ basis, np.eye(target_dimensionality), atol=1e-12
        )


@pytest.mark.parametrize(
    ("data_dimensionality", "target_dimensionality"), [(2, 3), (3, 0)]
)
def test_grassmannian_rejects_invalid_target(
    data_dimensionality, target_dimensionality
):
    with pytest.raises(ValueError, match="target_dimensionality"):
        samply.subspace.grassmannian(1, data_dimensionality, target_dimensionality)


@pytest.mark.parametrize(
    "sampler", [samply.subspace.orthogonal_ball, samply.subspace.orthogonal_directional]
)
@pytest.mark.parametrize(
    "vector", [[1, 1, 0], [1, 1, 0, 0], [0, 2, 0, 3, 0], [1, 2, 3], [0, 0, 1]]
)
def test_orthogonal_samplers_span_the_complement(sampler, vector):
    dimensionality = len(vector)
    samples = sampler(vector, 500)

    assert samples.shape == (500, dimensionality)
    np.testing.assert_allclose(samples @ np.asarray(vector, float), 0, atol=1e-12)
    assert np.all(np.linalg.norm(samples, axis=1) <= 1 + 1e-12)
    # The samples fill the whole (d - 1)-dimensional complement.
    assert np.linalg.matrix_rank(samples, tol=1e-8) == dimensionality - 1


@pytest.mark.parametrize(
    "sampler", [samply.subspace.orthogonal_ball, samply.subspace.orthogonal_directional]
)
@pytest.mark.parametrize("vector", [[0, 0], [0, 0, 0]])
def test_orthogonal_samplers_reject_zero_vector(sampler, vector):
    with pytest.raises(ValueError, match="Could not construct valid subspace."):
        sampler(vector, 10)
