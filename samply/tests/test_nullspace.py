"""Tests for samply.nullspace"""

import numpy as np

import samply


def test_nullspace_is_annihilated():
    A = np.array([[1, 0, 0], [0, 1, 0]])

    assert np.max(np.abs(A @ samply.nullspace(A))) <= 1e-15
