"""Tests for samply.ball"""

import numpy as np
from scipy.stats import kstest, uniform

import samply


def test_uniform_2d_lies_in_the_ball_at_uniform_angles():
    np.random.seed(0)
    samples = samply.ball.uniform(10000, 2)

    assert np.max(np.linalg.norm(samples, axis=1)) <= 1
    thetas = np.arctan2(samples[:, 1], samples[:, 0]) / (2 * np.pi) + 0.5
    assert kstest(thetas, uniform.cdf).pvalue >= 0.05
