"""Regression tests for the sampler edge cases in samply#32."""

import numpy as np
import pytest

import samply


@pytest.fixture(autouse=True)
def _seed():
    np.random.seed(0)


# 1-D directions


@pytest.mark.parametrize("count", [0, 1, 2])
def test_directional_uniform_1d_returns_count_distinct_directions(count):
    samples = samply.directional.uniform(count, 1)

    assert samples.shape == (count, 1)
    assert samples.dtype == np.float64
    assert len(np.unique(samples)) == count
    assert set(samples.ravel()) <= {-1.0, 1.0}


def test_directional_uniform_1d_order_is_random():
    orders = {tuple(samply.directional.uniform(2, 1).ravel()) for _ in range(50)}

    assert orders == {(-1.0, 1.0), (1.0, -1.0)}


@pytest.mark.parametrize("count", [3, 10000])
def test_directional_uniform_1d_rejects_more_than_two(count):
    with pytest.raises(ValueError, match="only two directions in 1-D"):
        samply.directional.uniform(count, 1)


@pytest.mark.parametrize(
    "sampler", [samply.shape.shell, samply.shape.concentric_shells]
)
def test_shells_support_1d(sampler):
    samples = sampler(100, 1)

    assert samples.shape == (100, 1)
    assert samples.dtype == np.float64
    assert np.all((samples >= 0) & (samples <= 1))
    # Points land on both sides of the center.
    assert np.any(samples < 0.5)
    assert np.any(samples > 0.5)


def test_orthogonal_directional_in_2d_returns_count_samples():
    vector = [1.0, 1.0]
    samples = samply.subspace.orthogonal_directional(vector, 10)

    assert samples.shape == (10, 2)
    np.testing.assert_allclose(samples @ vector, 0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(samples, axis=1), 1)


def test_directional_cvt_1d():
    samples = samply.directional.cvt(2, 1, max_iterations=100)

    np.testing.assert_array_equal(np.sort(samples, axis=0), [[-1.0], [1.0]])


# cvt with count=0


@pytest.mark.parametrize("cvt", [samply.directional.cvt, samply.hypercube.cvt])
@pytest.mark.parametrize("dimensionality", [1, 2, 3])
def test_cvt_with_no_points_is_empty(cvt, dimensionality):
    samples = cvt(0, dimensionality)

    assert samples.shape == (0, dimensionality)
    assert samples.dtype == np.float64


# Shell radii are uniform in volume


def _fraction_inside_mid_volume(samples, center, low, high):
    dimensionality = samples.shape[1]
    radii = np.linalg.norm(samples - center, axis=1)
    mid = ((low**dimensionality + high**dimensionality) / 2) ** (1 / dimensionality)
    return np.mean(radii < mid)


@pytest.mark.parametrize("dimensionality", [1, 2, 3, 5])
def test_shell_is_uniform_in_volume(dimensionality):
    samples = samply.shape.shell(20000, dimensionality)

    radii = np.linalg.norm(samples - 0.5, axis=1)
    assert np.all((radii >= 0.25 - 1e-12) & (radii <= 0.5 + 1e-12))
    fraction = _fraction_inside_mid_volume(samples, 0.5, 0.25, 0.5)
    assert fraction == pytest.approx(0.5, abs=0.03)


@pytest.mark.parametrize("dimensionality", [2, 3, 5])
def test_concentric_shell_is_uniform_in_volume(dimensionality):
    gap_ratio = 0.4
    samples = samply.shape.concentric_shells(
        20000, dimensionality, levels=1, gap_ratio=gap_ratio
    )

    # concentric_shells maps radius r to r / 2 around the cube's center.
    width = 1 / (gap_ratio + 1)
    low = width * gap_ratio / 2
    high = low + width / 2
    radii = np.linalg.norm(samples - 0.5, axis=1)
    assert np.all((radii >= low - 1e-12) & (radii <= high + 1e-12))
    fraction = _fraction_inside_mid_volume(samples, 0.5, low, high)
    assert fraction == pytest.approx(0.5, abs=0.03)


# Unaffected inputs keep their outputs


def test_directional_uniform_unchanged_above_1d():
    expected = [
        [0.857718240997743, 0.19456459875913087, 0.475882376191256],
        [0.7284060285203259, 0.6070528033738051, -0.31766578589966277],
        [0.9819118094322864, -0.15642694672278662, -0.10667618682911226],
    ]
    np.testing.assert_allclose(samply.directional.uniform(3, 3), expected)


def test_orthogonal_directional_unchanged_above_2d():
    expected = [
        [0.9397493835416579, -0.3286426466808347, -0.09415469672666255],
        [0.3856919402265962, -0.8218325707987343, 0.41932440045695746],
        [0.8537902249368703, 0.2544253148466145, -0.45421361821003275],
    ]
    np.testing.assert_allclose(
        samply.subspace.orthogonal_directional([1, 2, 3], 3), expected
    )


@pytest.mark.parametrize(
    ("cvt", "expected"),
    [
        (
            samply.directional.cvt,
            [
                [0.316873694732931, 0.9484677440937574],
                [-0.6780358240225989, 0.7350288574892793],
                [-0.46538707130417756, -0.8851072668682143],
                [0.8740989616260078, -0.4857478824290796],
            ],
        ),
        (
            samply.hypercube.cvt,
            [
                [0.6800003077618124, 0.7781562762673255],
                [0.7058689447037962, 0.12383773827499922],
                [0.290069303416168, 0.2084624520278594],
                [0.2176019564128994, 0.6810888876620411],
            ],
        ),
    ],
)
def test_cvt_unchanged_without_convergence_test(cvt, expected):
    # epsilon=0 skips the convergence test, so the iterations are unchanged.
    samples = cvt(4, 2, max_iterations=50, epsilon=0, update_size=10)

    np.testing.assert_allclose(samples, expected)


# Small mismatches between the samplers and their docs (samply#46)


@pytest.mark.parametrize(
    ("count", "dimensionality", "per_axis"),
    [(100, 2, 10), (1000, 3, 10), (3125, 5, 5), (7776, 5, 6), (32768, 5, 8)],
)
def test_grid_is_complete_for_perfect_powers(count, dimensionality, per_axis):
    samples = samply.hypercube.grid(count, dimensionality)

    assert samples.shape == (count, dimensionality)
    for axis in samples.T:
        np.testing.assert_allclose(np.unique(axis), np.linspace(0, 1, per_axis))


@pytest.mark.parametrize(("count", "per_axis"), [(0, 0), (1, 1), (10, 4), (17, 5)])
def test_grid_rounds_other_counts_up(count, per_axis):
    samples = samply.hypercube.grid(count, 2)

    assert samples.shape == (count, 2)
    assert len(np.unique(samples[:, 0])) == min(per_axis, count)


def test_multimodal_needs_a_covariance_per_mean():
    means = [[0.1, 0.1], [0.2, 0.2], [0.3, 0.3], [0.4, 0.4]]
    with pytest.raises(ValueError, match="one covariance matrix per mean"):
        samply.hypercube.multimodal(10, 2, means=means)


@pytest.mark.parametrize(
    "vectors", [[[3.0, 4.0], [1.0, 0.0]], [[-1.0, 2.0, 2.0], [0, 1, 0], [0, 0, 1]]]
)
def test_orthogonalize_keeps_the_first_row(vectors):
    basis = samply.subspace.orthogonalize(vectors)

    first = np.asarray(vectors[0])
    np.testing.assert_allclose(basis[0], first / np.linalg.norm(first))
    np.testing.assert_allclose(basis @ basis.T, np.eye(len(basis)), atol=1e-12)


def test_grassmannian_unchanged():
    np.random.seed(0)
    expected = [np.linalg.qr(np.random.randn(4, 4))[0][:, :2] for _ in range(3)]
    np.random.seed(0)
    samples = samply.subspace.grassmannian(3, 4, 2)

    for sample, basis in zip(samples, expected, strict=True):
        np.testing.assert_allclose(sample, basis)


def test_multimodal_uses_the_given_covariances():
    np.random.seed(0)
    means = [[0.2, 0.2], [0.8, 0.8]]
    covariances = [np.zeros((2, 2)), np.zeros((2, 2))]
    samples = samply.hypercube.multimodal(20, 2, means=means, covariances=covariances)

    assert {tuple(point) for point in samples} == {(0.2, 0.2), (0.8, 0.8)}
