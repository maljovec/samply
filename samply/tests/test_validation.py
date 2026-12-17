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

Strategies whose points are each exactly uniform (:func:`samply.uniform`, and
the hypercube strategies carried in by ``from_cube``) are checked everywhere.
Strategies that space points out (:func:`samply.poisson_disk` and
:func:`samply.cvt`) treat a boundary differently from the interior, so they
are only checked on domains with no boundary, where symmetry makes every
point uniform: the sphere and the periodic box.
"""

import numpy as np
import pytest
from scipy import special, stats

import samply
from samply import domains
from samply.domains import Ball, Box, Sphere

DIMENSIONS = [2, 5, 10, 20, 50]
COUNT = 2**14
SPACED_COUNT = 256
# The smallest p-value a check may have; with roughly 100 checks per case,
# random points almost never fall below it
P_MIN = 1e-6
# How many standard errors a mean or covariance may be off
SIGMAS = 6
RANDOM_DIRECTIONS = 5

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


@pytest.mark.parametrize("dimension", DIMENSIONS)
@pytest.mark.parametrize("strategy", SPACED)
def test_spaced_strategies_are_uniform_on_a_sphere(strategy, dimension):
    _check_sphere(strategy(SPACED_COUNT, Sphere(dimension), rng=0))


@pytest.mark.parametrize("dimension", DIMENSIONS)
@pytest.mark.parametrize("strategy", SPACED)
def test_spaced_strategies_are_uniform_in_a_periodic_box(strategy, dimension):
    _check_box(strategy(SPACED_COUNT, Box(dimension, periodic=True), rng=0))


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
