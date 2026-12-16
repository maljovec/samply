"""Tests that the vectorized samplers return the same samples as the loops
they replaced (samply#52)."""

import numpy as np
import pytest

import samply


def _directional_uniform(count, dimensionality):
    samples = np.zeros((count, dimensionality))
    for i in range(count):
        X = np.random.normal(0, 1, dimensionality)
        samples[i, :] = X / np.linalg.norm(X)
    return samples


def _ball_uniform(count, dimensionality):
    samples = np.zeros((count, dimensionality))
    for i in range(count):
        X = np.random.normal(0, 1, dimensionality + 2)
        samples[i, :] = (X / np.linalg.norm(X))[:dimensionality]
    return samples


def _grassmannian(count, data_dimensionality, target_dimensionality):
    basis = np.eye(data_dimensionality, target_dimensionality)
    samples = []
    for _ in range(count):
        Q, _ = np.linalg.qr(np.random.randn(data_dimensionality, data_dimensionality))
        samples.append(np.dot(Q, basis))
    return samples


def _same(new, old, *args):
    np.random.seed(0)
    expected = old(*args)
    np.random.seed(0)
    np.testing.assert_allclose(new(*args), expected, rtol=0, atol=1e-14)


@pytest.mark.parametrize(("count", "dimensionality"), [(0, 3), (1, 2), (50, 5)])
def test_directional_uniform_unchanged(count, dimensionality):
    _same(samply.directional.uniform, _directional_uniform, count, dimensionality)


@pytest.mark.parametrize(("count", "dimensionality"), [(0, 3), (1, 1), (50, 5)])
def test_ball_uniform_unchanged(count, dimensionality):
    _same(samply.ball.uniform, _ball_uniform, count, dimensionality)


@pytest.mark.parametrize(("count", "data", "target"), [(1, 2, 2), (20, 6, 2)])
def test_grassmannian_unchanged(count, data, target):
    _same(samply.subspace.grassmannian, _grassmannian, count, data, target)


def test_grassmannian_with_no_samples():
    assert samply.subspace.grassmannian(0, 4, 2) == []


@pytest.mark.parametrize(
    ("sampler", "pseudo"),
    [
        (samply.subspace.orthogonal_ball, samply.ball.uniform),
        (samply.subspace.orthogonal_directional, samply.directional.uniform),
    ],
)
def test_orthogonal_samplers_unchanged(sampler, pseudo):
    vector = [1.0, 2.0, 3.0, 4.0]
    basis = samply.subspace._orthogonal_complement(vector)

    def old(count):
        pseudo_samples = pseudo(count, len(vector) - 1)
        samples = np.zeros((count, len(vector)))
        for i, Xi in enumerate(pseudo_samples):
            samples[i, :] = np.dot(Xi, basis)
        return samples

    _same(lambda count: sampler(vector, count), old, 30)
