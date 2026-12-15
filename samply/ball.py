import numpy as np
import numpy.typing as npt


def uniform(count: int = 1, dimensionality: int = 2) -> npt.NDArray[np.float64]:
    """Sample points uniformly at random from the solid unit ball.

    Every region of the ball centered at the origin with radius 1 is equally
    likely to hold a point, in proportion to its volume. Each point is a
    normally distributed vector in ``dimensionality + 2`` dimensions, scaled
    to unit length, with its last two coordinates dropped. Pick this for random
    points inside a sphere rather than on it (see
    :func:`samply.directional.uniform`); for points restricted to a subspace,
    see :func:`samply.subspace.orthogonal_ball`.

    Most of a high-dimensional ball's volume lies near its surface, so in
    higher dimensions nearly every point is close to distance 1 from the
    center.

    Parameters
    ----------
    count : int
        The number of points to sample.
    dimensionality : int
        The dimensionality of the ball.

    Returns
    -------
    npt.NDArray[np.float64]
        A ``(count, dimensionality)`` array of points with norms at most 1.
    """
    samples = np.zeros((count, dimensionality))
    for i in range(count):
        X = np.random.normal(0, 1, dimensionality + 2)
        X /= np.linalg.norm(X)
        samples[i, :] = X[0:dimensionality]

    return samples
