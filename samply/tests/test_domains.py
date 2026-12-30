import math

import numpy as np
import pytest
from scipy import stats

import samply
from samply.domains import (
    Ball,
    Box,
    Domain,
    Grassmannian,
    Simplex,
    Sphere,
    Transformed,
)

DOMAINS = [
    Box(1),
    Box(3),
    Box(2, periodic=True),
    Ball(1),
    Ball(4),
    Sphere(1),
    Sphere(3),
    Simplex(2),
    Simplex(4),
]

# ty checks that each domain follows the contract, member by member; the
# parametrized tests below hide their types from it
_box: Domain = Box(1)
_ball: Domain = Ball(1)
_sphere: Domain = Sphere(1)
_grassmannian: Domain = Grassmannian(3, 1)
_simplex: Domain = Simplex(3)
_transformed: Domain = Ball(3).orthogonal_to([1, 0, 0])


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


@pytest.mark.parametrize(
    "domain", [d for d in DOMAINS if not isinstance(d, Simplex)], ids=repr
)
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
    np.testing.assert_allclose(domain.project(domain.embed(points)), points, atol=1e-12)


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


# The Grassmannian


@pytest.mark.parametrize(
    "domain", [Grassmannian(2, 1), Grassmannian(4, 2), Grassmannian(3, 3)], ids=repr
)
def test_grassmannian_follows_the_contract(domain):
    assert isinstance(domain, Domain)


@pytest.mark.parametrize(("dimension", "rank"), [(3, 0), (3, 4), (0, 1)])
def test_grassmannian_rejects_ranks_outside_its_dimension(dimension, rank):
    with pytest.raises(ValueError):
        Grassmannian(dimension, rank)


def test_grassmannian_rejects_a_boolean_rank():
    with pytest.raises(TypeError):
        Grassmannian(3, True)


@pytest.mark.parametrize(
    ("domain", "manifold_dimension", "volume"),
    [
        # Lines through the origin: half the circle, half the sphere
        (Grassmannian(2, 1), 1, math.pi),
        (Grassmannian(3, 1), 2, 2 * math.pi),
        # A plane of 3-D is its normal line
        (Grassmannian(3, 2), 2, 2 * math.pi),
        (Grassmannian(3, 3), 0, 1.0),
    ],
    ids=repr,
)
def test_grassmannian_dimensions_and_volumes(domain, manifold_dimension, volume):
    assert domain.manifold_dimension == manifold_dimension
    assert domain.volume == pytest.approx(volume)
    assert domain.period is None


@pytest.mark.parametrize(("dimension", "rank"), [(5, 2), (7, 3)])
def test_grassmannian_volume_matches_its_complement(dimension, rank):
    # A subspace and its orthogonal complement determine each other
    assert Grassmannian(dimension, rank).volume == pytest.approx(
        Grassmannian(dimension, dimension - rank).volume
    )


@pytest.mark.parametrize(("dimension", "rank"), [(2, 1), (5, 2), (6, 6)])
def test_grassmannian_points_are_orthonormal_bases(dimension, rank):
    bases = Grassmannian(dimension, rank).uniform(50, np.random.default_rng(0))
    assert bases.shape == (50, dimension, rank)
    np.testing.assert_allclose(
        bases.swapaxes(1, 2) @ bases,
        np.broadcast_to(np.eye(rank), (50, rank, rank)),
        atol=1e-12,
    )


def test_grassmannian_uniform_projections_follow_their_law():
    # The squared length of a unit vector's projection onto a uniform random
    # k-plane of d-space is Beta(k / 2, (d - k) / 2)
    d, k = 6, 2
    bases = Grassmannian(d, k).uniform(4000, np.random.default_rng(1))
    for u in np.eye(d):
        lengths = np.sum((bases.swapaxes(1, 2) @ u) ** 2, axis=1)
        assert stats.kstest(lengths, stats.beta(k / 2, (d - k) / 2).cdf).pvalue > 0.001


def test_grassmannian_embedding_gives_the_chordal_distance():
    domain = Grassmannian(4, 2)
    a, b = domain.uniform(2, np.random.default_rng(2))
    angles = np.arccos(np.clip(np.linalg.svd(a.T @ b, compute_uv=False), -1, 1))
    first, second = domain.embed([a, b])
    assert np.linalg.norm(first - second) == pytest.approx(
        np.sqrt(np.sum(np.sin(angles) ** 2))
    )


def test_grassmannian_embedding_ignores_the_choice_of_basis():
    domain = Grassmannian(3, 2)
    basis = domain.uniform(1, np.random.default_rng(3))[0]
    rotation = np.array([[0.6, -0.8], [0.8, 0.6]])
    flipped = basis @ rotation * [1, -1]
    np.testing.assert_allclose(domain.embed([flipped]), domain.embed([basis]))


def test_grassmannian_project_recovers_a_subspace():
    domain = Grassmannian(5, 2)
    bases = domain.uniform(10, np.random.default_rng(4))
    embedded = domain.embed(bases)
    np.testing.assert_allclose(
        domain.embed(domain.project(embedded)), embedded, atol=1e-12
    )


def test_grassmannian_project_finds_the_nearest_subspace():
    # Averaging the projections onto two lines at a small angle gives the
    # line halfway between them
    domain = Grassmannian(2, 1)
    lines = np.array([[[1.0], [0.0]], [[np.cos(0.2)], [np.sin(0.2)]]])
    middle = domain.project(domain.embed(lines).mean(axis=0, keepdims=True))[0]
    assert abs(middle[1, 0] / middle[0, 0]) == pytest.approx(np.tan(0.1))


# Domains built by orthogonal_to and transform


def test_ball_orthogonal_to_is_the_ball_of_a_hyperplane():
    v = np.array([1.0, 2.0, 2.0])
    domain = Ball(3).orthogonal_to(v)
    points = domain.uniform(500, np.random.default_rng(5))
    assert points.shape == (500, 3)
    np.testing.assert_allclose(points @ v, 0, atol=1e-12)
    assert np.all(np.linalg.norm(points, axis=1) <= 1 + 1e-12)
    assert domain.manifold_dimension == 2
    assert domain.volume == pytest.approx(math.pi)
    assert domain.period is None


def test_sphere_orthogonal_to_is_the_directions_of_a_hyperplane():
    v = np.array([0.0, 0.0, 3.0])
    domain = Sphere(3).orthogonal_to(v)
    points = domain.uniform(200, np.random.default_rng(6))
    np.testing.assert_allclose(points @ v, 0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(points, axis=1), 1)
    assert domain.volume == pytest.approx(2 * math.pi)


def test_directions_orthogonal_to_a_vector_in_two_dimensions_are_two():
    points = Sphere(2).orthogonal_to([1.0, 1.0]).uniform(100, np.random.default_rng(7))
    np.testing.assert_allclose(np.abs(points), np.sqrt(0.5))
    np.testing.assert_allclose(points.sum(axis=1), 0, atol=1e-12)


@pytest.mark.parametrize(
    ("domain", "vector"),
    [(Ball(3), [0, 0, 0]), (Ball(3), [1, 0]), (Ball(1), [1]), (Sphere(1), [1])],
    ids=repr,
)
def test_orthogonal_to_rejects_bad_vectors(domain, vector):
    with pytest.raises(ValueError):
        domain.orthogonal_to(vector)


def test_project_into_an_orthogonal_ball_drops_the_normal_part():
    domain = Ball(3).orthogonal_to([0, 0, 1])
    np.testing.assert_allclose(
        domain.project([[0.3, 0.4, 5.0], [3.0, 4.0, 0.0]]),
        [[0.3, 0.4, 0], [0.6, 0.8, 0]],
    )


def test_transform_stretches_and_moves_a_ball():
    domain = Ball(2).transform([[2.0, 0.0], [0.0, 0.5]], [1.0, -1.0])
    points = domain.uniform(2000, np.random.default_rng(8))
    # An ellipse with semi-axes 2 and 1/2 around (1, -1)
    scaled = (points - [1.0, -1.0]) / [2.0, 0.5]
    assert np.all(np.linalg.norm(scaled, axis=1) <= 1 + 1e-12)
    assert domain.volume == pytest.approx(math.pi)
    np.testing.assert_allclose(points.mean(axis=0), [1.0, -1.0], atol=0.05)


def test_transform_gives_a_box_of_any_size():
    domain = Box(2).transform(np.diag([3.0, 2.0]), [-1.0, 0.0])
    points = domain.uniform(1000, np.random.default_rng(9))
    assert np.all((points >= [-1, 0]) & (points <= [2, 2]))
    assert domain.volume == pytest.approx(6.0)
    np.testing.assert_allclose(domain.project([[5.0, -1.0]]), [[2.0, 0.0]])


def test_transform_scales_a_sphere_by_its_surface():
    domain = Sphere(3).transform(2 * np.eye(3))
    assert domain.volume == pytest.approx(4 * 4 * math.pi)
    points = domain.uniform(100, np.random.default_rng(10))
    np.testing.assert_allclose(np.linalg.norm(points, axis=1), 2)


def test_transform_composes():
    domain = (
        Ball(2)
        .orthogonal_to([1.0, 0.0])
        .transform([[2.0, 0.0], [0.0, 2.0]], [1.0, 1.0])
    )
    assert isinstance(domain.domain, Ball) and domain.domain.dimension == 1
    points = domain.uniform(100, np.random.default_rng(11))
    np.testing.assert_allclose(points[:, 0], 1.0)
    assert np.all(np.abs(points[:, 1] - 1) <= 2 + 1e-12)
    assert domain.volume == pytest.approx(4.0)


@pytest.mark.parametrize(
    ("domain", "matrix", "offset"),
    [
        (Sphere(2), [[2.0, 0.0], [0.0, 1.0]], None),
        (Ball(2), [[1.0, 2.0], [2.0, 4.0]], None),
        (Ball(2), [[1.0, 0.0, 0.0]], None),
        (Ball(2), np.eye(2), [1.0, 2.0, 3.0]),
        (Box(2, periodic=True), np.eye(2), None),
    ],
    ids=["stretched sphere", "singular", "wrong shape", "wrong offset", "periodic"],
)
def test_transform_rejects_maps_it_cannot_carry(domain, matrix, offset):
    with pytest.raises(ValueError):
        domain.transform(matrix, offset)


def test_transformed_domains_carry_from_cube():
    domain = Ball(2).transform(np.diag([2.0, 1.0]))
    cube = np.random.default_rng(12).random((5, 2))
    np.testing.assert_allclose(domain.from_cube(cube), Ball(2).from_cube(cube) * [2, 1])


def test_transformed_domains_lack_from_cube_without_the_original():
    class Segment:
        dimension = manifold_dimension = 1
        volume = 1.0
        period = None

    domain = Transformed(Segment(), [[2.0]])  # ty: ignore[invalid-argument-type]
    assert not hasattr(domain, "from_cube")


def test_transformed_domains_show_their_map():
    assert repr(Ball(1).transform([[2.0]])) == (
        "Transformed(Ball(dimension=1), matrix=[[2.0]], offset=[0.0])"
    )


# The simplex


@pytest.mark.parametrize("dimension", [1, 0])
def test_simplex_needs_two_coordinates(dimension):
    with pytest.raises(ValueError):
        Simplex(dimension)


@pytest.mark.parametrize(
    ("dimension", "volume"),
    # A segment of length sqrt(2), and an equilateral triangle of side sqrt(2)
    [(2, math.sqrt(2)), (3, math.sqrt(3) / 2), (4, 2 / 6)],
)
def test_simplex_dimensions_and_volumes(dimension, volume):
    domain = Simplex(dimension)
    assert domain.manifold_dimension == dimension - 1
    assert domain.volume == pytest.approx(volume)
    assert domain.period is None


@pytest.mark.parametrize("dimension", [2, 3, 10])
def test_simplex_points_are_uniform_mixtures(dimension):
    points = Simplex(dimension).uniform(4000, np.random.default_rng(13))
    np.testing.assert_allclose(points.sum(axis=1), 1)
    assert np.all(points >= 0)
    # Each share of a uniform mixture of d ingredients is Beta(1, d - 1)
    for column in points.T:
        assert stats.kstest(column, stats.beta(1, dimension - 1).cdf).pvalue > 0.001


def test_simplex_embedding_keeps_distances():
    domain = Simplex(4)
    a, b = domain.uniform(2, np.random.default_rng(14))
    first, second = domain.embed([a, b])
    assert len(first) == 3
    assert np.linalg.norm(first - second) == pytest.approx(np.linalg.norm(a - b))


def test_simplex_project_recovers_mixtures():
    domain = Simplex(5)
    points = domain.uniform(20, np.random.default_rng(15))
    np.testing.assert_allclose(domain.project(domain.embed(points)), points)


def test_simplex_project_finds_the_nearest_mixture():
    domain = Simplex(3)
    # Past a corner, the nearest mixture is the corner; past an edge, the
    # nearest point on it
    nearest = domain.project(domain.embed([[2.0, -1.0, 0.0], [0.7, 0.7, -0.4]]))
    np.testing.assert_allclose(nearest, [[1, 0, 0], [0.5, 0.5, 0]], atol=1e-12)


def test_simplex_from_cube_takes_the_gaps_between_sorted_coordinates():
    np.testing.assert_allclose(Simplex(3).from_cube([[0.7, 0.2]]), [[0.2, 0.5, 0.3]])


def test_simplex_from_cube_keeps_volume():
    cube = np.random.default_rng(16).random((4000, 4))
    points = Simplex(5).from_cube(cube)
    np.testing.assert_allclose(points.sum(axis=1), 1)
    for column in points.T:
        assert stats.kstest(column, stats.beta(1, 4).cdf).pvalue > 0.001


def test_box_boundary_distance():
    points = np.array([[0.5, 0.5], [0.2, 0.7], [0.0, 0.4], [-0.1, 0.5]])
    np.testing.assert_allclose(Box(2).boundary_distance(points), [0.5, 0.2, 0.0, 0.0])
    np.testing.assert_allclose(Box(1).boundary_distance([[0.25], [0.85]]), [0.25, 0.15])
    assert Box(2).boundary_distance(np.empty((0, 2))).shape == (0,)
    assert np.all(np.isinf(Box(2, periodic=True).boundary_distance(points)))


def test_ball_boundary_distance():
    points = np.array([[0.0, 0.0], [0.3, 0.4], [0.6, 0.8], [1.2, 0.0]])
    np.testing.assert_allclose(Ball(2).boundary_distance(points), [1.0, 0.5, 0.0, 0.0])
    np.testing.assert_allclose(Ball(1).boundary_distance([[0.0], [-0.75]]), [1.0, 0.25])
    assert Ball(3).boundary_distance(np.empty((0, 3))).shape == (0,)


@pytest.mark.parametrize("dimension", [2, 3, 4])
def test_simplex_boundary_distance_matches_embedded_inradius(dimension):
    domain = Simplex(dimension)
    center = np.full((1, dimension), 1 / dimension)
    # Distance from the center to every facet is 1 / sqrt(d * (d - 1))
    expected = 1 / math.sqrt(dimension * (dimension - 1))
    np.testing.assert_allclose(domain.boundary_distance(center), [expected])
    vertex = np.eye(1, dimension)
    np.testing.assert_allclose(domain.boundary_distance(vertex), [0.0])
    assert domain.boundary_distance(np.empty((0, dimension))).shape == (0,)

    # Stepping by just under boundary_distance in any embedded direction stays
    # inside the simplex
    rng = np.random.default_rng(17 + dimension)
    points = domain.uniform(20, rng)
    distances = domain.boundary_distance(points)
    embedded = domain.embed(points)
    directions = rng.normal(size=embedded.shape)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    shifted = embedded + 0.999 * distances[:, None] * directions
    np.testing.assert_allclose(domain.embed(domain.project(shifted)), shifted)
