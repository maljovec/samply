"""Tests that samply.directional.cvt spreads directions evenly (samply#37)."""

import logging

import numpy as np
import pytest

import samply


def _largest_gap_over_mean(points):
    angles = np.sort(np.arctan2(points[:, 1], points[:, 0]))
    gaps = np.diff(np.append(angles, angles[0] + 2 * np.pi))
    return gaps.max() / gaps.mean()


def test_cvt_spreads_directions_evenly_on_the_circle():
    np.random.seed(0)
    samples = samply.directional.cvt(40, 2)

    # A running mean over every query left the largest gap about twice the
    # mean here; one centroid step per round brings it to about 1.1.
    assert _largest_gap_over_mean(samples) < 1.5


@pytest.mark.parametrize(
    ("count", "dimensionality"), [(2, 1), (1, 2), (40, 2), (50, 3), (20, 5)]
)
def test_cvt_returns_unit_vectors(count, dimensionality):
    np.random.seed(0)
    samples = samply.directional.cvt(
        count, dimensionality, max_iterations=20000, update_size=1000
    )

    assert samples.shape == (count, dimensionality)
    assert samples.dtype == np.float64
    np.testing.assert_allclose(np.linalg.norm(samples, axis=1), 1)


def test_cvt_stops_only_once_every_generator_settles(monkeypatch):
    # Every query lands on the first generator, so the second never moves. The
    # rounds must keep going until the first one settles too.
    query = np.array([0.6, 0.8])

    def fake_uniform(count=1, dimensionality=2):
        return np.array([[1.0, 0.0], [-1.0, 0.0]])

    def fake_normal(*args, size, **kwargs):
        return np.tile(query, (size[0], 1))

    monkeypatch.setattr(samply.directional, "uniform", fake_uniform)
    monkeypatch.setattr(np.random, "normal", fake_normal)
    epsilon = 1e-6
    samples = samply.directional.cvt(
        2, 2, max_iterations=1000, epsilon=epsilon, update_size=10
    )

    expected = np.array([1.0, 0.0])
    while True:
        moved = expected + 10 * query
        moved /= np.linalg.norm(moved)
        settled = np.sum((moved - expected) ** 2) < epsilon**2
        expected = moved
        if settled:
            break
    np.testing.assert_allclose(samples, [expected, [-1.0, 0.0]])


def test_cvt_logs_convergence(caplog):
    caplog.set_level(logging.DEBUG, logger="samply")
    # In 1-D the two generators are -1 and 1, and every query lands on one of
    # them, so nothing moves and the first round converges
    samply.directional.cvt(2, 1, update_size=10)
    messages = [record.getMessage() for record in caplog.records]
    assert any(m.startswith("Converged at 10 ") for m in messages)
