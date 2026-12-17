"""The domains samply samples from: where points may lie.

A domain is a small, immutable object that answers a few questions about
itself. The strategies, such as :func:`samply.uniform`, only ever ask these
questions, so they work on every domain, including ones defined outside
samply: any object with the members of :class:`Domain` is a domain.
"""

import math
import operator
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt
from scipy.special import betaincinv


@runtime_checkable
class Domain(Protocol):
    """What a strategy may ask of a domain.

    Attributes
    ----------
    dimension : int
        The ambient dimension: the number of coordinates of each point.
    manifold_dimension : int
        The intrinsic dimension: the number of directions one can move within
        the domain. The directions in three dimensions, for example, form a
        two-dimensional surface.
    volume : float
        The domain's volume, or area, in its intrinsic dimension.
    period : float or None
        The length after which coordinates wrap around, for a domain whose
        opposite faces meet, or ``None``.

    A domain may also have ``from_cube(points)``, which carries points of the
    unit hypercube with one coordinate per intrinsic dimension into the
    domain, so that uniform points become uniform points. Strategies that
    start from the hypercube, such as :func:`samply.sobol`, need it.
    """

    @property
    def dimension(self) -> int: ...

    @property
    def manifold_dimension(self) -> int: ...

    @property
    def volume(self) -> float: ...

    @property
    def period(self) -> float | None: ...

    def uniform(self, count: int, rng: np.random.Generator) -> npt.NDArray[np.float64]:
        """Draw ``count`` independent, uniformly random points."""
        ...

    def embed(self, points: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Coordinates in which straight-line distance is the domain's distance."""
        ...

    def project(self, points: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """The nearest points of the domain to ``points``, which are given in
        the coordinates of ``embed``: it undoes ``embed``."""
        ...


def _check_dimension(dimension: int) -> None:
    if isinstance(dimension, bool):
        raise TypeError("dimension must be an integer.")
    if operator.index(dimension) < 1:
        raise ValueError("dimension must be at least 1.")


@dataclass(frozen=True)
class Box:
    """The unit hypercube, :math:`[0, 1]^d`.

    Distance is straight-line distance. A periodic box wraps around, as if it
    were tiled, so points near opposite faces count as close: it is the flat
    torus, the natural domain for angles and phases.

    Parameters
    ----------
    dimension : int
        The number of coordinates of each point, at least 1.
    periodic : bool
        Whether opposite faces meet.

    Raises
    ------
    ValueError
        If ``dimension`` is less than 1.
    """

    dimension: int
    periodic: bool = False

    def __post_init__(self):
        _check_dimension(self.dimension)

    @property
    def manifold_dimension(self) -> int:
        return self.dimension

    @property
    def volume(self) -> float:
        return 1.0

    @property
    def period(self) -> float | None:
        return 1.0 if self.periodic else None

    def uniform(self, count: int, rng: np.random.Generator) -> npt.NDArray[np.float64]:
        """Draw each coordinate independently and uniformly from ``[0, 1)``."""
        return rng.random((count, self.dimension))

    def embed(self, points: npt.ArrayLike) -> npt.NDArray[np.float64]:
        return np.asarray(points, dtype=float)

    def project(self, points: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Clip ``points`` into the box, or wrap them into it if it is periodic."""
        points = np.asarray(points, dtype=float)
        if self.periodic:
            # A tiny negative coordinate wraps to 1.0 in floating point
            wrapped = np.mod(points, 1.0)
            return np.where(wrapped < 1.0, wrapped, 0.0)
        return np.clip(points, 0.0, 1.0)

    def from_cube(self, points: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """The box is the hypercube, so ``points`` stay where they are."""
        return np.asarray(points, dtype=float)


@dataclass(frozen=True)
class Ball:
    """The solid unit ball: every point at distance at most 1 from the origin.

    Distance is straight-line distance. The ball is solid; its surface, the
    hypersphere, is :class:`Sphere`.

    Parameters
    ----------
    dimension : int
        The number of coordinates of each point, at least 1.

    Raises
    ------
    ValueError
        If ``dimension`` is less than 1.
    """

    dimension: int

    def __post_init__(self):
        _check_dimension(self.dimension)

    @property
    def manifold_dimension(self) -> int:
        return self.dimension

    @property
    def volume(self) -> float:
        d = self.dimension
        return math.pi ** (d / 2) / math.gamma(d / 2 + 1)

    @property
    def period(self) -> float | None:
        return None

    def uniform(self, count: int, rng: np.random.Generator) -> npt.NDArray[np.float64]:
        """Draw uniform points of the ball.

        Each point is a normally distributed vector in two more dimensions,
        scaled to unit length, with its last two coordinates dropped, which
        is uniform in the ball.
        """
        samples = rng.normal(size=(count, self.dimension + 2))
        samples /= np.linalg.norm(samples, axis=1, keepdims=True)
        return samples[:, : self.dimension]

    def embed(self, points: npt.ArrayLike) -> npt.NDArray[np.float64]:
        return np.asarray(points, dtype=float)

    def project(self, points: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Scale points outside the ball back onto its surface."""
        points = np.asarray(points, dtype=float)
        norms = np.linalg.norm(points, axis=-1, keepdims=True)
        return points / np.maximum(norms, 1.0)

    def from_cube(self, points: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Carry points of the unit hypercube into the ball, keeping volume.

        The first coordinate ``u`` sets the distance from the center,
        ``u ** (1 / dimension)``, and the rest set the direction, as in
        :meth:`Sphere.from_cube`. In one dimension the point is ``2 * u - 1``.
        The map keeps volume but not distances: it squeezes the hypercube
        most near the center.
        """
        points = np.asarray(points, dtype=float)
        if self.dimension == 1:
            return 2 * points - 1
        radii = points[:, :1] ** (1 / self.dimension)
        return radii * _direction_from_cube(points[:, 1:], self.dimension)


@dataclass(frozen=True)
class Sphere:
    """The directions: unit vectors, the points of the hypersphere.

    The hypersphere is the surface of :class:`Ball`, so its intrinsic
    dimension is one less than its ambient one: the directions in three
    dimensions form a two-dimensional surface. In one dimension there are
    only two directions, ``[-1]`` and ``[1]``.

    Distance is the angle between two directions. Straight-line distance
    between unit vectors grows with that angle, so ``embed`` leaves them
    unchanged.

    Parameters
    ----------
    dimension : int
        The number of coordinates of each direction, at least 1.

    Raises
    ------
    ValueError
        If ``dimension`` is less than 1.
    """

    dimension: int

    def __post_init__(self):
        _check_dimension(self.dimension)

    @property
    def manifold_dimension(self) -> int:
        return self.dimension - 1

    @property
    def volume(self) -> float:
        """The surface area; in one dimension, the number of directions, 2."""
        d = self.dimension
        return 2 * math.pi ** (d / 2) / math.gamma(d / 2)

    @property
    def period(self) -> float | None:
        return None

    def uniform(self, count: int, rng: np.random.Generator) -> npt.NDArray[np.float64]:
        """Draw uniform directions: normally distributed vectors, scaled to unit
        length. In one dimension, each is ``[-1]`` or ``[1]`` with equal odds."""
        if self.dimension == 1:
            return rng.choice([-1.0, 1.0], size=(count, 1))
        samples = rng.normal(size=(count, self.dimension))
        return samples / np.linalg.norm(samples, axis=1, keepdims=True)

    def embed(self, points: npt.ArrayLike) -> npt.NDArray[np.float64]:
        return np.asarray(points, dtype=float)

    def project(self, points: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Scale nonzero ``points`` to unit length.

        Raises
        ------
        ValueError
            If any point is the origin, which has no nearest direction.
        """
        points = np.asarray(points, dtype=float)
        norms = np.linalg.norm(points, axis=-1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError("The origin has no nearest direction.")
        return points / norms

    def from_cube(self, points: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Carry points of the unit hypercube onto the sphere, keeping area.

        A point ``u`` of the ``dimension - 1``-dimensional hypercube gives a
        direction in hyperspherical coordinates: each coordinate but the last
        sets the cosine of a polar angle, by the inverse of that cosine's
        distribution over uniform directions, and the last sets the final
        angle, ``2 * pi * u[-1]``. In two dimensions this is the angle alone.
        Directions on either side of the seam where that angle wraps around
        come from opposite faces of the hypercube.

        Raises
        ------
        ValueError
            In one dimension, where the two directions leave no hypercube to
            map from.
        """
        if self.dimension == 1:
            raise ValueError("Sphere(1) has only two directions, and no from_cube.")
        return _direction_from_cube(np.asarray(points, dtype=float), self.dimension)


def _direction_from_cube(
    points: npt.NDArray[np.float64], dimension: int
) -> npt.NDArray[np.float64]:
    """Directions in ``dimension >= 2`` from ``dimension - 1`` coordinates."""
    # Build the direction one coordinate at a time: in an m-dimensional
    # space, the first coordinate of a random direction, mapped from [-1, 1]
    # to [0, 1], follows a beta distribution with both parameters (m - 1) / 2,
    # and the rest is a random direction in m - 1 dimensions, scaled down
    direction = np.empty((len(points), dimension))
    scale = np.ones(len(points))
    for j in range(1, dimension - 1):
        a = (dimension - j) / 2
        cosine = 2 * betaincinv(a, a, points[:, j - 1]) - 1
        direction[:, j - 1] = scale * cosine
        scale = scale * np.sqrt(1 - cosine**2)
    angle = 2 * np.pi * points[:, -1]
    direction[:, -2] = scale * np.cos(angle)
    direction[:, -1] = scale * np.sin(angle)
    return direction
