"""Tests for samply.shape"""

import numpy as np
import pytest

import samply


@pytest.mark.parametrize(
    "sampler",
    [
        samply.shape.concentric_shells,
        samply.shape.cross,
        samply.shape.curve,
        samply.shape.shell,
        samply.shape.stripes,
    ],
)
def test_shape_stays_in_the_hypercube(sampler):
    np.random.seed(0)
    samples = sampler(10, 2)

    assert samples.shape == (10, 2)
    assert np.min(samples) >= 0
    assert np.max(samples) <= 1
