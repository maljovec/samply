from collections.abc import Sequence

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
    """ """
    if not 1 <= target_dimensionality <= data_dimensionality:
        raise ValueError(
            "target_dimensionality must be between 1 and data_dimensionality."
        )
    basis = np.eye(data_dimensionality, target_dimensionality)
    samples = []
    # Using Shusen's notation from:
    # http://www.sci.utah.edu/~shusenl/publications/EuroVis-Grassmannian.pdf
    #   (Section 3.1 Uniform Sampling)
    for _ in range(count):
        S = np.random.randn(data_dimensionality, data_dimensionality)
        Q, R = np.linalg.qr(S)
        # T = np.dot(Q,(np.diag(np.sign(np.diag(R)))))
        # Shorthand: we can exploit numpy's default broadcast
        # multiplication behavior to cut off a few cycles.
        T = Q * np.sign(np.diag(R))
        # I have no idea why this works, but Shusen's code also does it.
        # His explanation says something completely different, but maybe he
        # changed his mind? I would really like this to be more clear.
        # Why does flipping the sign of an arbitrary column ensure this?
        if np.linalg.det(T) < 0:
            cols = T.shape[1]
            T[:, int(cols / 2)] = -T[:, int(cols / 2)]
        samples.append(np.dot(Q, basis))
    return samples


def orthogonal_ball(
    vector: Sequence[float] | npt.NDArray[np.floating], count: int = 1
) -> npt.NDArray[np.float64]:
    """ """
    dimensionality = len(vector)
    subspace_basis = _orthogonal_complement(vector)

    pseudoSamples = ball.uniform(count, dimensionality - 1)

    # In case the sampler overrides the user's count, make sure this is
    # the size of pseudoSamples, since the case where D=1 and the sampler
    # is directional, we only have two options (backward and forward)
    samples = np.zeros((len(pseudoSamples), dimensionality))
    for i, Xi in enumerate(pseudoSamples):
        samples[i, :] = np.dot(Xi, subspace_basis)

    return samples


def orthogonal_directional(
    vector: Sequence[float] | npt.NDArray[np.floating], count: int = 1
) -> npt.NDArray[np.float64]:
    """ """
    dimensionality = len(vector)
    subspace_basis = _orthogonal_complement(vector)

    pseudoSamples = directional.uniform(count, dimensionality - 1)

    # In case the sampler overrides the user's count, make sure this is
    # the size of pseudoSamples, since the case where D=1 and the sampler
    # is directional, we only have two options (backward and forward)
    samples = np.zeros((len(pseudoSamples), dimensionality))
    for i, Xi in enumerate(pseudoSamples):
        samples[i, :] = np.dot(Xi, subspace_basis)

    return samples
