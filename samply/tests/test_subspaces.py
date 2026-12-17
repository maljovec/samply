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
    with pytest.raises(TypeError, match="'from_cube'.*Grassmannian"):
        strategy(4, Grassmannian(3, 1))


def test_grassmannian_has_no_operations_yet():
    assert not hasattr(Grassmannian(3, 1), "orthogonal_to")
    assert not hasattr(Grassmannian(3, 1), "transform")


def test_grassmannian_is_exported():
    assert samply.Grassmannian is Grassmannian
