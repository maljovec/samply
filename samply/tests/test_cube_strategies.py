import warnings

import numpy as np
import pytest
from scipy.stats import qmc

import samply
from samply.domains import Ball, Box, Simplex, Sphere

DOMAINS = [
    Box(1),
    Box(3),
    Box(2, periodic=True),
    Ball(1),
    Ball(4),
    Sphere(2),
    Sphere(3),
    Ball(3).orthogonal_to([1, 1, 1]),
    Sphere(3).orthogonal_to([0, 0, 1]),
    Box(2).transform([[2, 1], [0, 1]], [1, 1]),
    Simplex(2),
    Simplex(4),
]
STRATEGIES = [samply.lhs, samply.halton, samply.sobol]


@pytest.mark.filterwarnings("ignore:The balance properties of Sobol")
@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("domain", DOMAINS, ids=repr)
@pytest.mark.parametrize("count", [0, 1, 7])
def test_strategies_return_count_points_of_the_domain(strategy, domain, count):
    points = strategy(count, domain, rng=0)
    assert points.shape == (count, domain.dimension)
    assert points.dtype == np.float64
    np.testing.assert_allclose(domain.project(domain.embed(points)), points, atol=1e-12)


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("domain", DOMAINS, ids=repr)
def test_strategies_follow_their_rng(strategy, domain):
    np.testing.assert_array_equal(
        strategy(16, domain, rng=5), strategy(16, domain, rng=5)
    )
    assert not np.array_equal(strategy(16, domain, rng=5), strategy(16, domain, rng=6))


@pytest.mark.parametrize(
    ("strategy", "engine"),
    [(samply.lhs, qmc.LatinHypercube), (samply.halton, qmc.Halton)]
    + [(samply.sobol, qmc.Sobol)],
)
@pytest.mark.parametrize("domain", [Box(3), Ball(3), Sphere(3)], ids=repr)
def test_strategies_map_scipys_points_into_the_domain(strategy, engine, domain):
    # The same seed gives SciPy's own points, carried in by from_cube
    cube = engine(domain.manifold_dimension, rng=4).random(32)
    np.testing.assert_array_equal(strategy(32, domain, rng=4), domain.from_cube(cube))


@pytest.mark.parametrize("dimension", [1, 2, 6])
def test_lhs_puts_one_point_in_every_interval_of_every_axis(dimension):
    points = samply.lhs(50, Box(dimension), rng=0)
    for column in points.T:
        np.testing.assert_array_equal(np.sort(np.floor(50 * column)), np.arange(50))


def test_lhs_in_a_ball_stratifies_the_volume_within_each_radius():
    # A fraction r^d of the ball lies within radius r
    radii = np.linalg.norm(samply.lhs(50, Ball(3), rng=0), axis=1)
    np.testing.assert_array_equal(np.sort(np.floor(50 * radii**3)), np.arange(50))


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_strategies_reject_a_zero_dimensional_domain(strategy):
    with pytest.raises(ValueError, match="intrinsic dimension"):
        strategy(2, Sphere(1))


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_strategies_name_a_missing_from_cube(strategy):
    class Segment:
        dimension = manifold_dimension = 1

    with pytest.raises(TypeError, match=f"{strategy.__name__}.*'from_cube'"):
        strategy(4, Segment())


@pytest.mark.parametrize("strategy", [*STRATEGIES, samply.latinized_cvt])
def test_strategies_reserve_density(strategy):
    with pytest.raises(NotImplementedError):
        strategy(4, Box(2), density=lambda x: 1.0)


@pytest.mark.parametrize("strategy", [*STRATEGIES, samply.latinized_cvt])
def test_strategies_reject_negative_counts(strategy):
    with pytest.raises(ValueError):
        strategy(-1, Box(2))


@pytest.mark.parametrize("domain", [Box(2), Box(5), Box(2, periodic=True)], ids=repr)
def test_latinized_cvt_is_a_latin_hypercube(domain):
    points = samply.latinized_cvt(20, domain, rng=0)
    for column in points.T:
        np.testing.assert_allclose(np.sort(column), (np.arange(20) + 0.5) / 20)


def test_latinized_cvt_follows_its_rng():
    np.testing.assert_array_equal(
        samply.latinized_cvt(10, Box(2), rng=1), samply.latinized_cvt(10, Box(2), rng=1)
    )


def test_latinized_cvt_of_no_points_is_empty():
    assert samply.latinized_cvt(0, Box(3)).shape == (0, 3)


@pytest.mark.parametrize("strategy", [samply.latinized_cvt, samply.grid])
@pytest.mark.parametrize("domain", [Ball(2), Sphere(2)], ids=repr)
def test_box_strategies_reject_other_domains(strategy, domain):
    with pytest.raises(TypeError, match="only works on a Box"):
        if strategy is samply.grid:
            samply.grid(domain)
        else:
            strategy(4, domain)


@pytest.mark.parametrize(("dimension", "per_axis"), [(1, 5), (2, 8), (3, 4)])
def test_grid_has_per_axis_values_on_every_axis(dimension, per_axis):
    points = samply.grid(Box(dimension), per_axis=per_axis)
    assert points.shape == (per_axis**dimension, dimension)
    for column in points.T:
        np.testing.assert_allclose(np.unique(column), np.linspace(0, 1, per_axis))
    assert len(np.unique(points, axis=0)) == len(points)


def test_grid_changes_the_last_coordinate_fastest():
    np.testing.assert_array_equal(
        samply.grid(Box(2), per_axis=2), [[0, 0], [0, 1], [1, 0], [1, 1]]
    )


def test_periodic_grid_does_not_repeat_the_wrapped_face():
    np.testing.assert_allclose(
        samply.grid(Box(1, periodic=True), per_axis=4).ravel(), [0, 0.25, 0.5, 0.75]
    )


def test_grid_of_one_value_per_axis_is_the_corner():
    np.testing.assert_array_equal(samply.grid(Box(3), per_axis=1), [[0, 0, 0]])


@pytest.mark.parametrize(("per_axis", "error"), [(0, ValueError), (True, ValueError)])
def test_grid_rejects_bad_per_axis(per_axis, error):
    with pytest.raises(error):
        samply.grid(Box(2), per_axis=per_axis)


def test_grid_reserves_density():
    with pytest.raises(NotImplementedError):
        samply.grid(Box(2), density=lambda x: 1.0)  # ty: ignore[invalid-argument-type]


# The sequences' own guarantees


@pytest.mark.parametrize("strategy", [samply.halton, samply.sobol])
@pytest.mark.parametrize("domain", [Box(3), Ball(3), Sphere(3)], ids=repr)
def test_sequence_prefixes_are_prefixes(strategy, domain):
    np.testing.assert_array_equal(
        strategy(16, domain, rng=0), strategy(128, domain, rng=0)[:16]
    )


def test_sobol_puts_one_point_in_each_interval_at_powers_of_2():
    for axis in samply.sobol(64, Box(5), rng=0).T:
        np.testing.assert_array_equal(np.sort(np.floor(axis * 64)), range(64))


def test_sobol_warns_away_from_powers_of_2():
    with pytest.warns(UserWarning, match="power of 2"):
        samply.sobol(100, Box(2))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        samply.sobol(128, Box(2))


@pytest.mark.parametrize("dimension", [2, 5, 10])
def test_sobol_is_more_even_than_halton(dimension):
    def mean_discrepancy(strategy):
        return np.mean(
            [qmc.discrepancy(strategy(256, Box(dimension), rng=s)) for s in range(5)]
        )

    assert mean_discrepancy(samply.sobol) < mean_discrepancy(samply.halton)


def test_halton_is_low_discrepancy():
    random = samply.uniform(256, Box(2), rng=0)
    halton = samply.halton(256, Box(2), rng=0)
    assert qmc.discrepancy(halton) < qmc.discrepancy(random) / 5


def test_halton_breaks_up_lines_in_high_dimensions():
    # The plain sequence's last two coordinates in 20-D use the nearby primes
    # 67 and 71, so its first points fall on a few parallel lines and cover
    # their square far worse than the permuted digits do
    plain = qmc.Halton(20, scramble=False).random(300)[:, -2:]
    generalized = samply.halton(300, Box(20), rng=0)[:, -2:]
    assert qmc.discrepancy(generalized) < qmc.discrepancy(plain) / 5


def test_latinized_cvt_keeps_the_cvts_order():
    # Latinizing moves each point only within its coordinates' rank order
    points = samply.cvt(50, Box(3), rng=0)
    latinized = samply.latinized_cvt(50, Box(3), rng=0)
    for before, after in zip(points.T, latinized.T, strict=True):
        np.testing.assert_array_equal(np.argsort(before), np.argsort(after))
