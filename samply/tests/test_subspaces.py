import numpy as np
import pytest

import samply
from samply.domains import Grassmannian

SUBSPACES = [
    Grassmannian(2, 1),
    Grassmannian(3, 2),
    Grassmannian(5, 2),
    Grassmannian(3, 3),
]
STRATEGIES = [samply.uniform, samply.poisson_disk, samply.cvt]


def _largest_angles(bases):
    """The largest principal angle between every pair of subspaces, in
    degrees."""
    cosines = [
        np.linalg.svd(a.T @ b, compute_uv=False).min()
        for i, a in enumerate(bases)
        for b in bases[i + 1 :]
    ]
    return np.degrees(np.arccos(np.clip(cosines, -1, 1)))


def _closest(strategy, count, domain):
    """The mean over seeds of the closest pair's angle."""
    return np.mean(
        [_largest_angles(strategy(count, domain, rng=s)).min() for s in range(10)]
    )


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("domain", SUBSPACES, ids=repr)
@pytest.mark.parametrize("count", [0, 1, 7])
def test_strategies_return_orthonormal_bases(strategy, domain, count):
    bases = strategy(count, domain, rng=0)
    assert bases.shape == (count, domain.dimension, domain.rank)
    np.testing.assert_allclose(
        bases.swapaxes(1, 2) @ bases,
        np.broadcast_to(np.eye(domain.rank), (count, domain.rank, domain.rank)),
        atol=1e-10,
    )


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_strategies_follow_their_rng_on_subspaces(strategy):
    domain = Grassmannian(4, 2)
    np.testing.assert_array_equal(
        strategy(8, domain, rng=1), strategy(8, domain, rng=1)
    )


@pytest.mark.parametrize(
    ("domain", "count", "best"),
    [
        # The best packings known (Conway, Hardin and Sloane): 12 lines of the
        # plane 15 degrees apart, and 6 lines or planes of 3-D 63.4 degrees
        (Grassmannian(2, 1), 12, 15.0),
        (Grassmannian(3, 1), 6, 63.43),
        (Grassmannian(3, 2), 6, 63.43),
    ],
    ids=repr,
)
def test_spacing_strategies_approach_the_best_packings(domain, count, best):
    random = np.mean(
        [_largest_angles(samply.uniform(count, domain, rng=s)).min() for s in range(10)]
    )
    spaced = {
        strategy: np.mean(
            [_largest_angles(strategy(count, domain, rng=s)).min() for s in range(10)]
        )
        for strategy in (samply.poisson_disk, samply.cvt)
    }
    assert spaced[samply.poisson_disk] > 2 * random
    assert spaced[samply.cvt] > 0.95 * best


@pytest.mark.parametrize("strategy", [samply.lhs, samply.halton, samply.sobol])
def test_cube_strategies_need_a_map_the_grassmannian_lacks(strategy):
    # Only lines and hyperplanes have a map from the cube
    with pytest.raises(TypeError, match="'from_cube'.*Grassmannian"):
        strategy(4, Grassmannian(4, 2))


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize(
    ("dimension", "rank", "vector"), [(3, 1, [0, 0, 1]), (5, 2, [1, 1, 1, 1, 1])]
)
def test_subspaces_orthogonal_to_a_vector_lie_in_its_hyperplane(
    strategy, dimension, rank, vector
):
    domain = Grassmannian(dimension, rank).orthogonal_to(vector)
    bases = strategy(12, domain, rng=0)
    assert bases.shape == (12, dimension, rank)
    np.testing.assert_allclose(np.einsum("j,njk->nk", vector, bases), 0, atol=1e-10)
    np.testing.assert_allclose(
        bases.swapaxes(1, 2) @ bases,
        np.broadcast_to(np.eye(rank), (12, rank, rank)),
        atol=1e-10,
    )
    assert domain.manifold_dimension == rank * (dimension - 1 - rank)
    assert domain.volume == pytest.approx(Grassmannian(dimension - 1, rank).volume)


def test_cvt_spaces_lines_of_a_plane_evenly():
    # Six lines of a plane of 3-D space are best 30 degrees apart
    bases = samply.cvt(6, Grassmannian(3, 1).orthogonal_to([1, 2, 2]), rng=0)
    assert _largest_angles(bases).min() > 28


def test_projecting_onto_restricted_subspaces_stays_in_the_hyperplane():
    domain = Grassmannian(3, 1).orthogonal_to([0, 0, 1])
    # The line nearest the z axis among those of the xy plane is any of them;
    # the nearest to a line tilted toward x is the x axis
    tilted = np.array([[[0.6], [0.0], [0.8]]])
    nearest = domain.project(domain.embed(tilted))
    np.testing.assert_allclose(np.abs(nearest[0, :, 0]), [1, 0, 0], atol=1e-12)


def test_rotating_subspaces_keeps_them_orthonormal():
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    domain = Grassmannian(3, 1).orthogonal_to([1, 0, 0]).transform(rotation)
    bases = samply.uniform(10, domain, rng=0)
    # The yz plane, rotated about z, is the xz plane
    np.testing.assert_allclose(bases[:, 1, 0], 0, atol=1e-12)


@pytest.mark.parametrize(
    ("make", "error"),
    [
        (lambda: Grassmannian(3, 3).orthogonal_to([0, 0, 1]), "hyperplane"),
        (lambda: Grassmannian(3, 1).orthogonal_to([0, 0, 0]), "zero"),
        (lambda: Grassmannian(2, 1).transform(2 * np.eye(2)), "lengths"),
        (
            lambda: samply.Transformed(Grassmannian(2, 1), np.eye(2), [1.0, 0.0]),
            "origin",
        ),
    ],
    ids=["too large", "zero vector", "scaling", "offset"],
)
def test_subspace_operations_reject_what_they_cannot_carry(make, error):
    with pytest.raises(ValueError, match=error):
        make()


def test_grassmannian_is_exported():
    assert samply.Grassmannian is Grassmannian


@pytest.mark.parametrize(
    ("dimension", "rank", "has_map"),
    [
        (2, 1, True),
        (3, 1, True),
        (3, 2, True),
        (6, 5, True),
        (4, 2, False),
        (3, 3, False),
    ],
)
def test_only_lines_and_hyperplanes_have_a_map_from_the_cube(dimension, rank, has_map):
    assert hasattr(Grassmannian(dimension, rank), "from_cube") == has_map


@pytest.mark.parametrize(("dimension", "rank"), [(2, 1), (4, 1), (4, 3), (7, 6)])
def test_map_from_the_cube_gives_orthonormal_bases(dimension, rank):
    domain = Grassmannian(dimension, rank)
    cube = np.random.default_rng(0).random((200, rank * (dimension - rank)))
    bases = domain.from_cube(cube)
    assert bases.shape == (200, dimension, rank)
    np.testing.assert_allclose(
        bases.swapaxes(1, 2) @ bases,
        np.broadcast_to(np.eye(rank), (200, rank, rank)),
        atol=1e-12,
    )


def test_map_from_the_cube_reaches_lines_at_every_angle():
    # In the plane, the line at angle pi * u for each cube coordinate u
    lines = Grassmannian(2, 1).from_cube([[0.0], [0.25], [0.5]])
    np.testing.assert_allclose(
        lines[:, :, 0], [[1, 0], [np.sqrt(0.5), np.sqrt(0.5)], [0, 1]], atol=1e-12
    )


def test_hyperplanes_from_the_cube_are_orthogonal_to_their_normals():
    # A hyperplane's basis spans everything orthogonal to the line the same
    # cube point maps to
    cube = np.random.default_rng(1).random((50, 4))
    normals = Grassmannian(5, 1).from_cube(cube)[:, :, 0]
    planes = Grassmannian(5, 4).from_cube(cube)
    np.testing.assert_allclose(np.einsum("nj,njk->nk", normals, planes), 0, atol=1e-12)
