"""Every point a strategy places should be distributed as its domain says.

In more than three dimensions no picture can show a sampler doing the wrong
thing, so these tests check distributions against their exact laws instead,
up to 50 dimensions:

- In a ball or on a sphere, the projection ``v . x`` of a uniform point onto
  any unit vector ``v`` follows a known law: ``(1 + v . x) / 2`` is Beta
  distributed, with both parameters ``(d + 1) / 2`` in a ball and ``(d - 1) /
  2`` on a sphere. Projections onto the coordinate axes are where a map from
  the hypercube would show its seams, so every axis is checked, as well as a
  few random directions.
- A fraction ``r ** d`` of a ball lies within radius ``r``.
- Coordinates of a uniform point in a box are independent and uniform.
- The mean and covariance are those of the uniform distribution: 0 and the
  identity over ``d + 2`` in a ball, 0 and the identity over ``d`` on a
  sphere, and 1/2 and the identity over 12 in a box.

Each check is a Kolmogorov-Smirnov test or a bound several standard errors
wide, at a fixed seed, with thresholds strict enough that random points pass
every one of the many checks. A sampler with the wrong distribution fails by
many orders of magnitude at these sample sizes.

On the Grassmannian of k-planes of d-space, the squared length ``|B^T u|^2``
of a unit vector's projection onto a uniform subspace with basis ``B`` is
Beta distributed with parameters ``k / 2`` and ``(d - k) / 2``, and the mean
projection matrix is ``k / d`` times the identity. A ball or the directions
orthogonal to a vector are checked in the coordinates of their hyperplane,
against the laws one dimension down.

On the simplex of mixtures of d ingredients, the total share of any k of the
ingredients is Beta distributed with parameters ``k`` and ``d - k``, which
checks how the shares vary together as well as each one alone.

Strategies whose points are each exactly uniform (:func:`samply.uniform`, and
the hypercube strategies carried in by ``from_cube``) are checked everywhere.
:func:`samply.poisson_disk` corrects for a boundary, so it is checked in a
box and a ball too, with enough points to see a boundary crowded by as little
as a few percent. :func:`samply.cvt` pulls its points in from a boundary by
design, so it is only checked on domains with no boundary, where symmetry
makes every point uniform: the sphere, the periodic box and the Grassmannian.
"""

import numpy as np
import pytest
from scipy import special, stats

import samply
from samply import domains
from samply.domains import Ball, Box, Grassmannian, Simplex, Sphere, Stiefel

DIMENSIONS = [2, 5, 10, 20, 50]
COUNT = 2**14
SPACED_COUNT = 256
# The smallest p-value a check may have; with roughly 100 checks per case,
# random points almost never fall below it
P_MIN = 1e-6
# How many standard errors a mean or covariance may be off
SIGMAS = 6
RANDOM_DIRECTIONS = 5

SUBSPACES = [(2, 1), (5, 2), (10, 3), (20, 5), (50, 10)]
# Spacing subspaces compares projection matrices, d^2 numbers each
SPACED_SUBSPACES = [(2, 1), (3, 2), (5, 2), (10, 3)]

EXACT = [samply.uniform, samply.lhs, samply.halton, samply.sobol]
SPACED = [samply.poisson_disk, samply.cvt]


def _directions(dimension):
    random = np.random.default_rng(dimension).normal(
        size=(RANDOM_DIRECTIONS, dimension)
    )
    random /= np.linalg.norm(random, axis=1, keepdims=True)
    return np.vstack([np.eye(dimension), random])


def _check_projections(points, a):
    """Every projection onto an axis or random direction, against
    ``(1 + v . x) / 2 ~ Beta(a, a)``."""
    law = stats.beta(a, a)
    for v in _directions(points.shape[1]):
        pvalue = stats.kstest((1 + points @ v) / 2, law.cdf).pvalue
        assert pvalue > P_MIN, f"projection onto {v} has p = {pvalue:.1e}"


def _check_moments(points, mean, variance, fourth, cross):
    """The mean is ``mean`` and the covariance ``variance`` times the identity,
    each entry within ``SIGMAS`` of its standard errors.

    ``fourth`` is the fourth central moment of a coordinate, ``E[x_i^4]``, and
    ``cross`` is ``E[x_i^2 x_j^2]`` for two different coordinates, from which
    the standard errors of the variances and covariances follow.
    """
    count, dimension = points.shape
    centered = points - mean
    np.testing.assert_allclose(
        points.mean(axis=0), mean, atol=SIGMAS * np.sqrt(variance / count)
    )
    covariance = centered.T @ centered / count
    errors = np.full((dimension, dimension), np.sqrt(cross / count))
    np.fill_diagonal(errors, np.sqrt((fourth - variance**2) / count))
    deviations = np.abs(covariance - variance * np.eye(dimension)) / errors
    assert deviations.max() < SIGMAS, f"covariance is {deviations.max():.1f} off"


def _check_ball(points):
    d = points.shape[1]
    _check_projections(points, (d + 1) / 2)
    radii = np.linalg.norm(points, axis=1)
    assert np.all(radii <= 1 + 1e-12)
    assert stats.kstest(radii**d, "uniform").pvalue > P_MIN
    fourth = 3 / ((d + 2) * (d + 4))
    _check_moments(points, 0, 1 / (d + 2), fourth, fourth / 3)


def _check_sphere(points):
    d = points.shape[1]
    np.testing.assert_allclose(np.linalg.norm(points, axis=1), 1)
    _check_projections(points, (d - 1) / 2)
    fourth = 3 / (d * (d + 2))
    _check_moments(points, 0, 1 / d, fourth, fourth / 3)


def _check_box(points):
    assert np.all((points >= 0) & (points <= 1))
    for j, column in enumerate(points.T):
        pvalue = stats.kstest(column, "uniform").pvalue
        assert pvalue > P_MIN, f"coordinate {j} has p = {pvalue:.1e}"
    _check_moments(points, 0.5, 1 / 12, 1 / 80, 1 / 144)


@pytest.mark.parametrize("dimension", DIMENSIONS)
@pytest.mark.parametrize("strategy", EXACT)
def test_exact_strategies_are_uniform_in_a_ball(strategy, dimension):
    _check_ball(strategy(COUNT, Ball(dimension), rng=0))


@pytest.mark.parametrize("dimension", DIMENSIONS)
@pytest.mark.parametrize("strategy", EXACT)
def test_exact_strategies_are_uniform_on_a_sphere(strategy, dimension):
    _check_sphere(strategy(COUNT, Sphere(dimension), rng=0))


@pytest.mark.parametrize("dimension", DIMENSIONS)
@pytest.mark.parametrize("strategy", EXACT)
def test_exact_strategies_are_uniform_in_a_box(strategy, dimension):
    _check_box(strategy(COUNT, Box(dimension), rng=0))


POISSON_COUNT = 1024


@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_poisson_disk_is_uniform_in_a_ball(dimension):
    _check_ball(samply.poisson_disk(POISSON_COUNT, Ball(dimension), rng=0))


@pytest.mark.parametrize("dimension", DIMENSIONS)
def test_poisson_disk_is_uniform_in_a_box(dimension):
    _check_box(samply.poisson_disk(POISSON_COUNT, Box(dimension), rng=0))


@pytest.mark.parametrize("dimension", DIMENSIONS)
@pytest.mark.parametrize("strategy", SPACED)
def test_spaced_strategies_are_uniform_on_a_sphere(strategy, dimension):
    _check_sphere(strategy(SPACED_COUNT, Sphere(dimension), rng=0))


@pytest.mark.parametrize("dimension", DIMENSIONS)
@pytest.mark.parametrize("strategy", SPACED)
def test_spaced_strategies_are_uniform_in_a_periodic_box(strategy, dimension):
    _check_box(strategy(SPACED_COUNT, Box(dimension, periodic=True), rng=0))


def _check_simplex(points):
    count, d = points.shape
    np.testing.assert_allclose(points.sum(axis=1), 1)
    assert np.all(points >= -1e-12)
    rng = np.random.default_rng(d)
    groups = [[i] for i in range(d)] + [list(range(k)) for k in range(2, d)]
    groups += [
        list(rng.choice(d, size=k, replace=False)) for k in rng.integers(1, d, 5)
    ]
    for group in groups:
        k = len(group)
        if k == d:
            continue
        shares = points[:, group].sum(axis=1)
        pvalue = stats.kstest(shares, stats.beta(k, d - k).cdf).pvalue
        assert pvalue > P_MIN, f"shares of {group} have p = {pvalue:.1e}"


def _check_subspaces(bases):
    count, d, k = bases.shape
    np.testing.assert_allclose(
        bases.swapaxes(1, 2) @ bases,
        np.broadcast_to(np.eye(k), (count, k, k)),
        atol=1e-10,
    )
    law = stats.beta(k / 2, (d - k) / 2)
    for u in _directions(d):
        lengths = np.sum((bases.swapaxes(1, 2) @ u) ** 2, axis=1)
        pvalue = stats.kstest(lengths, law.cdf).pvalue
        assert pvalue > P_MIN, f"projection of {u} has p = {pvalue:.1e}"
    # Each entry of a uniform subspace's projection matrix P has mean k / d on
    # the diagonal and 0 off it, with these variances
    mean = np.einsum("nik,njk->ij", bases, bases) / count
    diagonal = 2 * k * (d - k) / (d**2 * (d + 2))
    off = k * (d - k) / (d * (d - 1) * (d + 2)) if d > 1 else 0
    errors = np.full((d, d), np.sqrt(off / count))
    np.fill_diagonal(errors, np.sqrt(diagonal / count))
    deviations = np.abs(mean - k / d * np.eye(d)) / np.where(errors > 0, errors, 1)
    assert deviations.max() < SIGMAS, f"mean projection is {deviations.max():.1f} off"


SIMPLICES = [2, 3, 5, 10, 20, 50]


@pytest.mark.parametrize("dimension", SIMPLICES)
@pytest.mark.parametrize("strategy", EXACT)
def test_exact_strategies_are_uniform_on_a_simplex(strategy, dimension):
    _check_simplex(strategy(COUNT, Simplex(dimension), rng=0))


@pytest.mark.parametrize("dimension", SIMPLICES)
def test_poisson_disk_is_uniform_on_a_simplex(dimension):
    _check_simplex(samply.poisson_disk(POISSON_COUNT, Simplex(dimension), rng=0))


@pytest.mark.parametrize(("dimension", "rank"), SUBSPACES)
def test_uniform_subspaces_are_uniform(dimension, rank):
    _check_subspaces(samply.uniform(COUNT, Grassmannian(dimension, rank), rng=0))


@pytest.mark.parametrize(("dimension", "rank"), SPACED_SUBSPACES)
@pytest.mark.parametrize("strategy", SPACED)
def test_spaced_subspaces_are_uniform(strategy, dimension, rank):
    _check_subspaces(strategy(SPACED_COUNT, Grassmannian(dimension, rank), rng=0))


@pytest.mark.parametrize(("dimension", "rank"), [(3, 1), (10, 3), (50, 10)])
def test_subspaces_orthogonal_to_a_vector_are_uniform(dimension, rank):
    v = np.random.default_rng(dimension).normal(size=dimension)
    domain = Grassmannian(dimension, rank).orthogonal_to(v)
    bases = samply.uniform(COUNT, domain, rng=0)
    np.testing.assert_allclose(np.einsum("j,njk->nk", v, bases), 0, atol=1e-10)
    # In the hyperplane's own coordinates, the laws one dimension down
    _check_subspaces(np.einsum("ji,njk->nik", domain.matrix, bases))


@pytest.mark.parametrize("dimension", [3, 10, 50])
@pytest.mark.parametrize("strategy", EXACT)
def test_exact_strategies_are_uniform_orthogonal_to_a_vector(strategy, dimension):
    v = np.random.default_rng(dimension).normal(size=dimension)
    for check, domain in [
        (_check_ball, Ball(dimension)),
        (_check_sphere, Sphere(dimension)),
    ]:
        restricted = domain.orthogonal_to(v)
        points = strategy(COUNT, restricted, rng=0)
        np.testing.assert_allclose(points @ v, 0, atol=1e-10)
        # In the hyperplane's own coordinates, the laws one dimension down
        check(points @ restricted.matrix)


# The checks must be strong enough to catch the mistakes they are for: a
# planted bug in the map from the hypercube, or a small distortion of one axis

BETA_OFF_BY_HALF = 0.5


def _direction_with_wrong_beta(points, dimension):
    direction = np.empty((len(points), dimension))
    scale = np.ones(len(points))
    for j in range(1, dimension - 1):
        a = (dimension - j) / 2 + BETA_OFF_BY_HALF
        cosine = 2 * special.betaincinv(a, a, points[:, j - 1]) - 1
        direction[:, j - 1] = scale * cosine
        scale = scale * np.sqrt(1 - cosine**2)
    angle = 2 * np.pi * points[:, -1]
    direction[:, -2] = scale * np.cos(angle)
    direction[:, -1] = scale * np.sin(angle)
    return direction


_direction_from_cube = domains._direction_from_cube


def _direction_with_half_the_angle(points, dimension):
    return _direction_from_cube(points * np.r_[np.ones(dimension - 2), 0.5], dimension)


@pytest.mark.parametrize(
    "bug", [_direction_with_wrong_beta, _direction_with_half_the_angle]
)
@pytest.mark.parametrize(
    "check, domain",
    [(_check_sphere, Sphere(5)), (_check_sphere, Sphere(50)), (_check_ball, Ball(50))],
    ids=["sphere-5", "sphere-50", "ball-50"],
)
def test_checks_catch_a_wrong_map(bug, check, domain, monkeypatch):
    monkeypatch.setattr(domains, "_direction_from_cube", bug)
    with pytest.raises(AssertionError):
        check(samply.sobol(COUNT, domain, rng=0))


@pytest.mark.parametrize(
    "check, domain",
    [(_check_ball, Ball(50)), (_check_sphere, Sphere(50))],
    ids=["ball", "sphere"],
)
def test_checks_catch_one_axis_stretched_by_five_percent(check, domain):
    points = samply.uniform(COUNT, domain, rng=1)
    stretched = points * np.r_[1.05, np.ones(domain.dimension - 1)]
    # Keep each point's distance from the center, so only directions change
    stretched *= np.linalg.norm(points, axis=1, keepdims=True) / np.linalg.norm(
        stretched, axis=1, keepdims=True
    )
    with pytest.raises(AssertionError):
        check(stretched)


def test_checks_catch_one_coordinate_bent():
    points = samply.uniform(COUNT, Box(50), rng=1)
    points[:, 7] **= 1.1
    with pytest.raises(AssertionError):
        _check_box(points)


def test_checks_catch_subspaces_leaning_toward_an_axis():
    # Spanning normal vectors stretched by 5% along one axis leans every
    # subspace toward it
    gaussian = np.random.default_rng(1).normal(size=(COUNT, 10, 3))
    gaussian[:, 0] *= 1.05
    leaning = np.linalg.qr(gaussian)[0]
    with pytest.raises(AssertionError):
        _check_subspaces(leaning)


@pytest.mark.parametrize(
    "check, domain", [(_check_ball, Ball(10)), (_check_box, Box(10))], ids=repr
)
def test_checks_catch_sample_elimination_without_its_boundary_correction(
    check, domain, monkeypatch
):
    # Elimination used to treat a box or ball as if it had no boundary, which
    # crowded the boundary
    from samply import _poisson_disk

    eliminate = _poisson_disk.eliminate

    def unbounded(candidates, count, dimensionality, volume, period=None, inside=None):
        return eliminate(candidates, count, dimensionality, volume, period)

    monkeypatch.setattr(_poisson_disk, "eliminate", unbounded)
    with pytest.raises(AssertionError):
        check(samply.poisson_disk(POISSON_COUNT, domain, rng=0))


@pytest.mark.parametrize("dimension", [3, 10, 50])
def test_checks_catch_normalized_uniform_mixtures(dimension, monkeypatch):
    # Dividing uniform random shares by their total looks like a mixture, but
    # crowds the center of the simplex
    def normalized(self, points):
        shares = np.hstack([points, np.random.default_rng(0).random((len(points), 1))])
        return shares / shares.sum(axis=1, keepdims=True)

    monkeypatch.setattr(Simplex, "from_cube", normalized)
    with pytest.raises(AssertionError):
        _check_simplex(samply.sobol(COUNT, Simplex(dimension), rng=0))


# Frames: their span follows the subspaces' laws, and each vector is a uniform
# direction
FRAMES = [(3, 1), (3, 2), (5, 2), (10, 3), (20, 3)]


def _check_frames(frames):
    _check_subspaces(frames)
    for j in range(frames.shape[2]):
        _check_sphere(np.ascontiguousarray(frames[:, :, j]))


@pytest.mark.parametrize(("dimension", "rank"), [*FRAMES, (50, 5)])
@pytest.mark.parametrize("strategy", [samply.uniform, samply.lhs, samply.halton])
def test_exact_strategies_are_uniform_on_frames(strategy, dimension, rank):
    _check_frames(strategy(COUNT, Stiefel(dimension, rank), rng=0))


@pytest.mark.parametrize(("dimension", "rank"), [(3, 1), (3, 2), (5, 2), (10, 3)])
def test_sobol_is_uniform_on_frames(dimension, rank):
    # Frames in more dimensions map from fifty or more hypercube coordinates,
    # where a few pairs of Sobol' coordinates are poorly balanced: its averages
    # stay unbiased, but those depending on such pairs scatter more than these
    # checks allow for random points
    _check_frames(samply.sobol(COUNT, Stiefel(dimension, rank), rng=0))


@pytest.mark.parametrize(("dimension", "rank"), [(3, 1), (3, 2), (5, 2)])
@pytest.mark.parametrize("strategy", SPACED)
def test_spaced_frames_are_uniform(strategy, dimension, rank):
    _check_frames(strategy(SPACED_COUNT, Stiefel(dimension, rank), rng=0))


def test_checks_catch_frames_whose_second_vector_leans():
    # Orthonormalizing a second vector stretched along the first axis leaves
    # the span uniform but leans the second vector
    gaussian = np.random.default_rng(2).normal(size=(COUNT, 10, 2))
    gaussian[:, 0, 1] *= 1.1
    frames = np.linalg.qr(gaussian)[0]
    with pytest.raises(AssertionError):
        _check_frames(frames)
