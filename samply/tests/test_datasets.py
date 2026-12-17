import numpy as np
import pytest
from scipy import stats

import samply
from samply import datasets

DATASETS = [
    datasets.normal,
    datasets.multimodal,
    datasets.shell,
    datasets.concentric_shells,
    datasets.cross,
    datasets.curve,
    datasets.stripes,
]


@pytest.mark.parametrize("dataset", DATASETS)
@pytest.mark.parametrize(("count", "dimension"), [(0, 2), (1, 3), (500, 2), (500, 6)])
def test_datasets_stay_in_the_unit_hypercube(dataset, count, dimension):
    points = dataset(count, dimension, rng=0)
    assert points.shape == (count, dimension)
    assert points.dtype == np.float64
    assert np.all((points >= 0) & (points <= 1))


@pytest.mark.parametrize("dataset", DATASETS)
def test_datasets_follow_their_rng(dataset):
    np.testing.assert_array_equal(dataset(50, 3, rng=1), dataset(50, 3, rng=1))
    assert not np.array_equal(dataset(50, 3, rng=1), dataset(50, 3, rng=2))


@pytest.mark.parametrize("dataset", DATASETS)
def test_datasets_ignore_numpy_global_random_state(dataset):
    np.random.seed(0)
    first = dataset(20, 2, rng=3)
    np.random.seed(1)
    np.testing.assert_array_equal(dataset(20, 2, rng=3), first)


@pytest.mark.parametrize("dataset", DATASETS)
def test_datasets_reject_negative_counts(dataset):
    with pytest.raises(ValueError):
        dataset(-1, 2)


@pytest.mark.parametrize("dataset", DATASETS)
@pytest.mark.parametrize(("dimension", "error"), [(0, ValueError), (2.0, TypeError)])
def test_datasets_reject_bad_dimensions(dataset, dimension, error):
    with pytest.raises(error):
        dataset(5, dimension)


@pytest.mark.parametrize("dataset", [datasets.cross, datasets.curve, datasets.stripes])
def test_shapes_along_a_first_coordinate_need_two_dimensions(dataset):
    with pytest.raises(ValueError, match="at least 2"):
        dataset(5, 1)


def test_normal_is_centered_with_its_spread():
    points = datasets.normal(100_000, 2, rng=0)
    np.testing.assert_allclose(points.mean(axis=0), 0.5, atol=0.005)
    np.testing.assert_allclose(points.std(axis=0), 0.15, atol=0.005)


def test_multimodal_draws_evenly_from_its_clusters():
    points = datasets.multimodal(30_000, 2, rng=0)
    # The two tight clusters sit at 1/3 and 2/3 along the diagonal
    near = [np.linalg.norm(points - c, axis=1) < 0.1 for c in (1 / 3, 2 / 3)]
    for members in near:
        assert 0.3 < members.mean() < 0.4


def test_multimodal_uses_the_given_clusters():
    means = [[0.2, 0.2], [0.8, 0.8]]
    covariances = [1e-6 * np.eye(2)] * 2
    points = datasets.multimodal(100, 2, means=means, covariances=covariances, rng=0)
    distances = np.min(
        [np.linalg.norm(points - m, axis=1) for m in np.array(means)], axis=0
    )
    assert np.all(distances < 0.01)


def test_multimodal_needs_a_covariance_per_mean():
    with pytest.raises(ValueError, match="one covariance matrix per mean"):
        datasets.multimodal(10, 2, means=[[0.5, 0.5]] * 2, covariances=[np.eye(2)])


@pytest.mark.parametrize("dimension", [1, 2, 5, 20])
def test_shell_is_uniform_in_its_volume(dimension):
    points = datasets.shell(4000, dimension, rng=0)
    radii = 2 * np.linalg.norm(points - 0.5, axis=1)
    assert np.all((radii >= 0.5 - 1e-12) & (radii <= 1 + 1e-12))
    # Uniform in volume between radii 1/2 and 1 of the unit ball
    fraction = (radii**dimension - 0.5**dimension) / (1 - 0.5**dimension)
    assert stats.kstest(fraction, "uniform").pvalue > 0.001


def test_concentric_shells_leave_gaps_between_levels():
    levels, gap_ratio = 3, 0.4
    points = datasets.concentric_shells(
        6000, 2, levels=levels, gap_ratio=gap_ratio, rng=0
    )
    radii = 2 * np.linalg.norm(points - 0.5, axis=1)
    width = 1 / (levels * (gap_ratio + 1))
    gap = width * gap_ratio
    low = gap
    for _ in range(levels):
        members = (radii >= low - 1e-12) & (radii <= low + width + 1e-12)
        assert abs(members.mean() - 1 / levels) < 0.03
        low += width + gap
    # Nothing falls in the hole at the center
    assert np.all(radii >= gap - 1e-12)


def test_cross_lies_near_the_diagonals():
    points = datasets.cross(2000, 3, rng=0)
    x = points[:, :1]
    others = points[:, 1:]
    near = np.minimum(np.abs(others - x), np.abs(others - (1 - x)))
    assert np.all(near <= 0.1 + 1e-12)


def test_curve_lies_near_the_sine():
    points = datasets.curve(2000, 3, rng=0)
    x = points[:, :1]
    offsets = points[:, 1:] - (x + 0.5 * np.sin(2 * np.pi * x))
    assert np.all(np.abs(offsets) <= 0.1 + 1e-12)


def test_stripes_split_into_three_parallel_bands():
    points = datasets.stripes(3000, 2, rng=0)
    offsets = points[:, 1] - points[:, 0]
    unclipped = (points[:, 1] > 0) & (points[:, 1] < 1)
    bands = np.round(offsets[unclipped] * 2) / 2
    assert set(np.unique(bands)) == {-0.5, 0.0, 0.5}
    assert np.all(np.abs(offsets[unclipped] - bands) <= 0.05 + 1e-12)


def test_datasets_are_exported():
    assert samply.datasets is datasets
