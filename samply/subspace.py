from collections.abc import Callable, Sequence

import numpy as np
import numpy.typing as npt

from samply import ball, directional


def orthogonalize(vectors: npt.ArrayLike) -> npt.NDArray[np.floating]:
    """
    This is a more stable version of the gram_schmidt function that
    instead uses the QR factorization to construct a set of
    orthonormal vectors where the first row is the same as that
    given by the first row of the input vectors. Thus, the remaining
    rows define a subspace that is orthogonal to the desired vector.
    """
    A = np.array(vectors).T
    Q, R = np.linalg.qr(A)
    # QR may negate the first column; flip it back so it keeps its direction
    if R[0, 0] < 0:
        Q[:, 0] = -Q[:, 0]
    return Q.T


def _orthogonal_complement(
    vector: Sequence[float] | npt.NDArray[np.floating],
) -> npt.NDArray[np.floating]:
    """Return an orthonormal basis (as rows) of the complement of ``vector``."""
    dimensionality = len(vector)
    nonzero = np.flatnonzero(vector)
    if len(nonzero) == 0:
        raise ValueError("Could not construct valid subspace.")

    # Pair the vector with every standard basis vector except one along which
    # it is nonzero, so the d vectors are linearly independent.
    identity = np.delete(np.eye(dimensionality), nonzero[-1], axis=0)
    vectors = np.vstack((vector, identity))
    subspace_basis = orthogonalize(vectors)[1:]
    if len(subspace_basis) == 0:
        raise ValueError("Could not construct valid subspace.")
    return subspace_basis


def grassmannian(
    count: int = 1, data_dimensionality: int = 2, target_dimensionality: int = 2
) -> list[npt.NDArray[np.float64]]:
    """Sample random subspaces uniformly from the Grassmannian.

    The Grassmannian is the space of all ``target_dimensionality``-dimensional
    subspaces through the origin of ``data_dimensionality``-dimensional space.
    Each sample is an orthonormal basis of one such subspace, with every
    subspace equally likely, following Section 3.1 (Uniform Sampling) of
    Shusen Liu's EuroVis paper on the Grassmannian
    (http://www.sci.utah.edu/~shusenl/publications/EuroVis-Grassmannian.pdf).
    Pick this for random linear projections of high-dimensional data, for
    example to look at it from many random 2-D viewpoints.

    Parameters
    ----------
    count : int
        The number of subspaces to sample.
    data_dimensionality : int
        The dimensionality of the space the subspaces live in.
    target_dimensionality : int
        The dimensionality of each subspace.

    Returns
    -------
    list of npt.NDArray[np.float64]
        ``count`` arrays of shape ``(data_dimensionality,
        target_dimensionality)``, each with orthonormal columns spanning one
        subspace.

    Raises
    ------
    ValueError
        If ``target_dimensionality`` is not between 1 and
        ``data_dimensionality``.
    """
    if not 1 <= target_dimensionality <= data_dimensionality:
        raise ValueError(
            "target_dimensionality must be between 1 and data_dimensionality."
        )
    # Section 3.1 (Uniform Sampling) of
    # http://www.sci.utah.edu/~shusenl/publications/EuroVis-Grassmannian.pdf
    S = np.random.randn(count, data_dimensionality, data_dimensionality)
    # The first columns of each Q span the same subspace as those of its S,
    # which is uniform on the Grassmannian; their signs don't matter.
    Q, _ = np.linalg.qr(S)
    return list(Q[:, :, :target_dimensionality])


def orthogonal_ball(
    vector: Sequence[float] | npt.NDArray[np.floating],
    count: int = 1,
    *,
    sampler: Callable[[int, int], npt.NDArray[np.floating]] = ball.uniform,
) -> npt.NDArray[np.float64]:
    """Sample points from the unit ball orthogonal to a vector.

    The points lie in the unit ball of the hyperplane through the origin that
    ``vector`` is normal to: a flat disk in 3-D. They are drawn with
    ``sampler`` one dimension down and mapped into the hyperplane by an
    orthonormal basis, which preserves distances, so the points are exactly
    as well spaced as the sampler makes them. By default they are uniform at
    random. Pick this for random offsets that leave the component along
    ``vector`` unchanged, such as steps that stay on a level set of a linear
    function whose gradient is ``vector``.

    For well-spaced points rather than random ones, pass any space-filling
    sampler of the unit ball from :mod:`samply.ball` as ``sampler``.

    Parameters
    ----------
    vector : array_like
        The normal of the hyperplane; it need not have unit length.
    count : int
        The number of points to sample.
    sampler : callable
        Called as ``sampler(count, len(vector) - 1)``, it must return a
        ``(count, len(vector) - 1)`` array of points in the unit ball of that
        dimension, such as a sampler from :mod:`samply.ball`. Defaults to
        :func:`samply.ball.uniform`.

    Returns
    -------
    npt.NDArray[np.float64]
        A ``(count, len(vector))`` array of points orthogonal to ``vector``,
        with norms at most 1.

    Raises
    ------
    ValueError
        If ``vector`` is zero or has only one element.
    """
    dimensionality = len(vector)
    subspace_basis = _orthogonal_complement(vector)

    return sampler(count, dimensionality - 1) @ subspace_basis


def orthogonal_directional(
    vector: Sequence[float] | npt.NDArray[np.floating],
    count: int = 1,
    *,
    sampler: Callable[[int, int], npt.NDArray[np.floating]] = directional.uniform,
) -> npt.NDArray[np.float64]:
    """Sample unit vectors orthogonal to a vector.

    The directions are drawn with ``sampler`` one dimension down and mapped
    into the hyperplane ``vector`` is normal to by an orthonormal basis, which
    preserves distances, so they are exactly as well spaced as the sampler
    makes them. By default every unit vector orthogonal to ``vector`` is
    equally likely: a circle in 3-D, and only the two opposite directions
    perpendicular to ``vector`` in 2-D, each drawn as often as needed. Pick
    this for random directions that leave the component along ``vector``
    unchanged, such as search directions along a level set of a function
    whose gradient is ``vector``.

    For well-spaced directions rather than random ones, pass a space-filling
    sampler such as :func:`samply.directional.poisson_disk` or
    :func:`samply.directional.cvt` as ``sampler``, for example
    ``orthogonal_directional(vector, 40, sampler=directional.poisson_disk)``.

    Parameters
    ----------
    vector : array_like
        The vector the directions are orthogonal to; it need not have unit
        length.
    count : int
        The number of directions to sample.
    sampler : callable
        Called as ``sampler(count, len(vector) - 1)``, it must return a
        ``(count, len(vector) - 1)`` array of unit vectors, such as a sampler
        from :mod:`samply.directional`. Defaults to
        :func:`samply.directional.uniform`, except that in 2-D the default
        repeats the two directions as often as needed, so any ``count``
        works.

    Returns
    -------
    npt.NDArray[np.float64]
        A ``(count, len(vector))`` array of unit vectors orthogonal to
        ``vector``.

    Raises
    ------
    ValueError
        If ``vector`` is zero or has only one element, or if a sampler other
        than the default is asked for more than two directions in 2-D, as the
        samplers of :mod:`samply.directional` reject that.
    """
    dimensionality = len(vector)
    subspace_basis = _orthogonal_complement(vector)

    if sampler is directional.uniform:
        # Unlike uniform, this allows repeats when there are only two directions
        sampler = directional._random_directions
    return sampler(count, dimensionality - 1) @ subspace_basis
