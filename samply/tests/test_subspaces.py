import math

import numpy as np
import pytest

import samply
from samply.domains import Domain, Grassmannian, Stiefel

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
    with pytest.raises(TypeError, match="'from_cube'.*Grassmannian"):
        strategy(4, Grassmannian(3, 1))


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


# Frames of the Stiefel manifold


def test_frames_follow_the_contract():
    assert isinstance(Stiefel(3, 2), Domain)


@pytest.mark.parametrize(("dimension", "rank"), [(3, 0), (3, 4), (0, 1)])
def test_frames_reject_ranks_outside_their_dimension(dimension, rank):
    with pytest.raises(ValueError):
        Stiefel(dimension, rank)


def test_frames_reject_a_boolean_rank():
    with pytest.raises(TypeError):
        Stiefel(3, True)


@pytest.mark.parametrize(
    ("domain", "manifold_dimension", "volume"),
    [
        # One vector is a direction
        (Stiefel(3, 1), 2, 4 * math.pi),
        # The plane's frames: two circles of rotations and reflections, each
        # 2 pi sqrt(2) long under the Frobenius distance
        (Stiefel(2, 2), 1, 4 * math.pi * math.sqrt(2)),
        (Stiefel(3, 2), 3, 4 * math.pi * 2 * math.pi * 2**0.5),
    ],
    ids=repr,
)
def test_frame_dimensions_and_volumes(domain, manifold_dimension, volume):
    assert domain.manifold_dimension == manifold_dimension
    assert domain.volume == pytest.approx(volume)
    assert domain.period is None


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize(
    "domain", [Stiefel(2, 2), Stiefel(3, 2), Stiefel(5, 3)], ids=repr
)
def test_strategies_return_orthonormal_frames(strategy, domain):
    frames = strategy(9, domain, rng=0)
    assert frames.shape == (9, domain.dimension, domain.rank)
    np.testing.assert_allclose(
        frames.swapaxes(1, 2) @ frames,
        np.broadcast_to(np.eye(domain.rank), (9, domain.rank, domain.rank)),
        atol=1e-10,
    )


def test_frame_embedding_gives_the_frobenius_distance():
    domain = Stiefel(4, 2)
    a, b = domain.uniform(2, np.random.default_rng(3))
    first, second = domain.embed([a, b])
    assert np.linalg.norm(first - second) == pytest.approx(np.linalg.norm(a - b))


def test_frame_embedding_keeps_order_and_signs():
    # Unlike a subspace, a frame changes when its vectors swap or flip
    domain = Stiefel(3, 2)
    frame = domain.uniform(1, np.random.default_rng(4))[0]
    for other in (frame[:, ::-1], frame * [1, -1]):
        assert not np.allclose(domain.embed([other]), domain.embed([frame]))


def test_project_finds_the_nearest_frame():
    domain = Stiefel(3, 2)
    frame = domain.uniform(1, np.random.default_rng(5))
    # Scaling a frame leaves its nearest frame unchanged
    np.testing.assert_allclose(domain.project(domain.embed(2.5 * frame)), frame)


@pytest.mark.parametrize(
    ("dimension", "rank", "has_map"),
    [(3, 1, True), (3, 2, True), (5, 4, True), (3, 3, False), (2, 2, False)],
)
def test_only_frames_short_of_the_dimension_have_a_map_from_the_cube(
    dimension, rank, has_map
):
    assert hasattr(Stiefel(dimension, rank), "from_cube") == has_map


def test_map_from_the_cube_gives_orthonormal_frames():
    domain = Stiefel(5, 3)
    frames = domain.from_cube(np.random.default_rng(6).random((100, 9)))
    np.testing.assert_allclose(
        frames.swapaxes(1, 2) @ frames,
        np.broadcast_to(np.eye(3), (100, 3, 3)),
        atol=1e-12,
    )


def test_frames_are_exported():
    assert samply.Stiefel is Stiefel
