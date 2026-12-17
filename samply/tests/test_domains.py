import math

import numpy as np
import pytest
from scipy import stats

import samply
from samply.domains import Ball, Box, Domain, Sphere

DOMAINS = [
    Box(1),
    Box(3),
    Box(2, periodic=True),
    Ball(1),
    Ball(4),
    Sphere(1),
    Sphere(3),
]

# ty checks that each domain follows the contract, member by member; the
# parametrized tests below hide their types from it
_box: Domain = Box(1)
_ball: Domain = Ball(1)
_sphere: Domain = Sphere(1)


@pytest.mark.parametrize("domain", DOMAINS, ids=repr)
def test_every_domain_follows_the_contract(domain):
    assert isinstance(domain, Domain)


@pytest.mark.parametrize("kind", [Box, Ball, Sphere])
@pytest.mark.parametrize("dimension", [0, -1])
def test_domains_reject_dimensions_below_one(kind, dimension):
    with pytest.raises(ValueError):
        kind(dimension)


@pytest.mark.parametrize("kind", [Box, Ball, Sphere])
@pytest.mark.parametrize("dimension", [True, 2.0])
def test_domains_reject_non_integer_dimensions(kind, dimension):
    with pytest.raises(TypeError):
        kind(dimension)


def test_domains_are_immutable_values():
    assert Ball(3) == Ball(3)
    assert Box(2) != Box(2, periodic=True)
    with pytest.raises(AttributeError):
        Ball(3).dimension = 4  # ty: ignore[invalid-assignment]


@pytest.mark.parametrize(
    "domain, manifold_dimension, volume",
    [
        (Box(3), 3, 1.0),
        (Ball(1), 1, 2.0),
        (Ball(2), 2, math.pi),
        (Ball(3), 3, 4 / 3 * math.pi),
        (Sphere(1), 0, 2.0),
        (Sphere(2), 1, 2 * math.pi),
        (Sphere(3), 2, 4 * math.pi),
    ],
    ids=repr,
)
def test_dimensions_and_volumes(domain, manifold_dimension, volume):
    assert domain.manifold_dimension == manifold_dimension
    assert domain.volume == pytest.approx(volume)


def test_only_a_periodic_box_has_a_period():
    assert Box(2, periodic=True).period == 1.0
    assert Box(2).period is None
    assert Ball(2).period is None
    assert Sphere(2).period is None


@pytest.mark.parametrize("domain", DOMAINS, ids=repr)
def test_embed_keeps_coordinates(domain):
    points = domain.uniform(5, np.random.default_rng(0))
    np.testing.assert_array_equal(domain.embed(points), points)


def test_box_project_clips_or_wraps():
    points = np.array([[-0.25, 0.5], [1.25, 1.0]])
    np.testing.assert_allclose(Box(2).project(points), [[0, 0.5], [1, 1]])
    np.testing.assert_allclose(
        Box(2, periodic=True).project(points), [[0.75, 0.5], [0.25, 0]]
    )


def test_ball_project_only_moves_points_outside():
    points = np.array([[0.3, 0.4], [3.0, 4.0]])
    np.testing.assert_allclose(Ball(2).project(points), [[0.3, 0.4], [0.6, 0.8]])


def test_sphere_project_scales_to_unit_length():
    np.testing.assert_allclose(Sphere(2).project([[3.0, 4.0]]), [[0.6, 0.8]])
    with pytest.raises(ValueError):
        Sphere(2).project([[0.0, 0.0]])


@pytest.mark.parametrize("dimension", [1, 2, 5])
def test_box_points_are_uniform_in_each_coordinate(dimension):
    points = Box(dimension).uniform(4000, np.random.default_rng(1))
    assert np.all((points >= 0) & (points < 1))
    for column in points.T:
        assert stats.kstest(column, "uniform").pvalue > 0.001


@pytest.mark.parametrize("dimension", [1, 2, 3, 10])
def test_ball_radii_are_uniform_in_volume(dimension):
    points = Ball(dimension).uniform(4000, np.random.default_rng(2))
    radii = np.linalg.norm(points, axis=1)
    assert np.all(radii <= 1)
    # A fraction r^d of the ball's volume lies within radius r
    assert stats.kstest(radii**dimension, "uniform").pvalue > 0.001


@pytest.mark.parametrize("dimension", [2, 3, 10])
def test_sphere_directions_are_unit_and_unbiased(dimension):
    points = Sphere(dimension).uniform(4000, np.random.default_rng(3))
    np.testing.assert_allclose(np.linalg.norm(points, axis=1), 1)
    # Each coordinate of a uniform direction averages 0 and squares to 1/d
    np.testing.assert_allclose(points.mean(axis=0), 0, atol=0.06)
    np.testing.assert_allclose((points**2).mean(axis=0), 1 / dimension, atol=0.03)


def test_one_dimensional_sphere_has_two_directions_drawn_evenly():
    points = Sphere(1).uniform(1000, np.random.default_rng(4))
    assert set(points.ravel()) == {-1.0, 1.0}
    assert 400 < (points > 0).sum() < 600


@pytest.mark.parametrize("domain", DOMAINS, ids=repr)
@pytest.mark.parametrize("count", [0, 1, 7])
def test_uniform_returns_count_points_of_the_domain(domain, count):
    points = samply.uniform(count, domain, rng=0)
    assert points.shape == (count, domain.dimension)
    assert points.dtype == np.float64
    np.testing.assert_allclose(domain.project(points), points)


@pytest.mark.parametrize("domain", DOMAINS, ids=repr)
def test_uniform_follows_its_rng(domain):
    np.testing.assert_array_equal(
        samply.uniform(10, domain, rng=5), samply.uniform(10, domain, rng=5)
    )
    generator = np.random.default_rng(6)
    first = samply.uniform(10, domain, rng=generator)
    second = samply.uniform(10, domain, rng=generator)
    assert not np.array_equal(first, second) or domain == Sphere(1)


def test_uniform_ignores_numpy_global_random_state():
    np.random.seed(0)
    first = samply.uniform(5, Box(2), rng=1)
    np.random.seed(99)
    np.testing.assert_array_equal(first, samply.uniform(5, Box(2), rng=1))


@pytest.mark.parametrize("count", [-1])
def test_uniform_rejects_negative_counts(count):
    with pytest.raises(ValueError):
        samply.uniform(count, Box(2))


@pytest.mark.parametrize("count", [True, 2.5])
def test_uniform_rejects_non_integer_counts(count):
    with pytest.raises(TypeError):
        samply.uniform(count, Box(2))


def test_uniform_reserves_density():
    with pytest.raises(NotImplementedError):
        samply.uniform(5, Box(2), density=lambda x: 1.0)  # ty: ignore[invalid-argument-type]


def test_uniform_names_what_a_domain_is_missing():
    with pytest.raises(TypeError, match="'uniform'.*object"):
        samply.uniform(5, object())  # ty: ignore[invalid-argument-type]


def test_uniform_works_on_a_domain_defined_outside_samply():
    class Segment:
        """The interval [0, 2]: a domain samply knows nothing about."""

        dimension = manifold_dimension = 1
        volume = 2.0
        period = None

        def uniform(self, count, rng):
            return 2 * rng.random((count, 1))

        def embed(self, points):
            return np.asarray(points, dtype=float)

        def project(self, points):
            return np.clip(points, 0, 2)

    assert isinstance(Segment(), Domain)
    points = samply.uniform(100, Segment(), rng=0)
    assert points.shape == (100, 1)
    assert np.all((points >= 0) & (points <= 2))


def test_periodic_box_project_stays_below_one():
    assert Box(1, periodic=True).project([[-1e-17]])[0, 0] < 1.0


@pytest.mark.parametrize("dimension", [1, 3])
def test_box_from_cube_keeps_points(dimension):
    points = np.random.default_rng(7).random((5, dimension))
    np.testing.assert_array_equal(Box(dimension).from_cube(points), points)


@pytest.mark.parametrize("dimension", [1, 2, 3, 10])
def test_ball_from_cube_keeps_volume(dimension):
    cube = np.random.default_rng(8).random((4000, dimension))
    points = Ball(dimension).from_cube(cube)
    radii = np.linalg.norm(points, axis=1)
    assert np.all(radii <= 1)
    assert stats.kstest(radii**dimension, "uniform").pvalue > 0.001
    np.testing.assert_allclose(points.mean(axis=0), 0, atol=0.06)


@pytest.mark.parametrize("dimension", [2, 3, 10])
def test_sphere_from_cube_keeps_area(dimension):
    cube = np.random.default_rng(9).random((4000, dimension - 1))
    points = Sphere(dimension).from_cube(cube)
    np.testing.assert_allclose(np.linalg.norm(points, axis=1), 1)
    np.testing.assert_allclose(points.mean(axis=0), 0, atol=0.06)
    np.testing.assert_allclose((points**2).mean(axis=0), 1 / dimension, atol=0.03)


def test_circle_from_cube_is_the_angle():
    np.testing.assert_allclose(
        Sphere(2).from_cube([[0.0], [0.25], [0.5]]),
        [[1, 0], [0, 1], [-1, 0]],
        atol=1e-12,
    )


def test_one_dimensional_sphere_has_no_from_cube():
    with pytest.raises(ValueError):
        Sphere(1).from_cube(np.empty((3, 0)))
