"""The domains samply samples from: where points may lie.

A domain is a small, immutable object that answers a few questions about
itself. The strategies, such as :func:`samply.uniform`, only ever ask these
questions, so they work on every domain, including ones defined outside
samply: any object with the members of :class:`Domain` is a domain.
"""

import functools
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

    Points are rows of coordinates, except on a :class:`Grassmannian`, whose
    points are subspaces, each an orthonormal basis of shape
    ``(dimension, rank)``.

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

    def transform(
        self, matrix: npt.ArrayLike, offset: npt.ArrayLike | None = None
    ) -> "Transformed":
        """The box carried by ``x -> matrix @ x + offset``: a box of any size
        and position, or a parallelepiped. See :class:`Transformed`."""
        return Transformed(self, matrix, offset)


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

    def orthogonal_to(self, vector: npt.ArrayLike) -> "Transformed":
        """The ball of the hyperplane through the center that ``vector`` is
        normal to: a disk in three dimensions.

        Raises
        ------
        ValueError
            If ``vector`` is zero, has the wrong length, or the ball is
            one-dimensional.
        """
        basis = _orthogonal_basis(vector, self.dimension)
        return Transformed(Ball(self.dimension - 1), basis)

    def transform(
        self, matrix: npt.ArrayLike, offset: npt.ArrayLike | None = None
    ) -> "Transformed":
        """The ball carried by ``x -> matrix @ x + offset``: an ellipsoid, or a
        ball of any size and position. See :class:`Transformed`."""
        return Transformed(self, matrix, offset)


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

    def orthogonal_to(self, vector: npt.ArrayLike) -> "Transformed":
        """The directions orthogonal to ``vector``: a circle in three
        dimensions, and two opposite directions in two.

        Raises
        ------
        ValueError
            If ``vector`` is zero, has the wrong length, or the sphere is
            one-dimensional.
        """
        basis = _orthogonal_basis(vector, self.dimension)
        return Transformed(Sphere(self.dimension - 1), basis)

    def transform(
        self, matrix: npt.ArrayLike, offset: npt.ArrayLike | None = None
    ) -> "Transformed":
        """The sphere carried by ``x -> matrix @ x + offset``, for a matrix
        that keeps angles: a rotation, a reflection or a uniform scaling. Any
        other map would crowd the points of a uniform sample where it squeezes
        the sphere. See :class:`Transformed`."""
        return Transformed(self, matrix, offset)


@dataclass(frozen=True)
class Simplex:
    """The mixtures: points whose coordinates are nonnegative and sum to 1.

    A point of the simplex is a mixture, or composition: how much of each of
    ``dimension`` ingredients, as fractions of the whole, like the shares of
    a budget or the proportions of an alloy. It is also a point's barycentric
    coordinates in a triangle, tetrahedron or their higher analogues: the
    weights that average the corners into it. ``Simplex(3)``, three
    ingredients, is a triangle, since the third share follows from the first
    two.

    Distance is straight-line distance between mixtures. ``embed`` gives each
    mixture's coordinates in the flat ``dimension - 1``-dimensional space the
    simplex lies in, where distances are the same, so a strategy can tell
    which points lie near the simplex's faces.

    Parameters
    ----------
    dimension : int
        The number of coordinates of each point, at least 2.

    Raises
    ------
    ValueError
        If ``dimension`` is less than 2.
    """

    dimension: int

    def __post_init__(self):
        _check_dimension(self.dimension)
        if self.dimension < 2:
            raise ValueError("A simplex needs at least two coordinates.")

    @property
    def manifold_dimension(self) -> int:
        return self.dimension - 1

    @property
    def volume(self) -> float:
        """The volume in its own dimension: ``sqrt(d) / (d - 1)!``."""
        d = self.dimension
        return math.sqrt(d) / math.factorial(d - 1)

    @property
    def period(self) -> float | None:
        return None

    def uniform(self, count: int, rng: np.random.Generator) -> npt.NDArray[np.float64]:
        """Draw uniform mixtures: Dirichlet distributed, with every parameter 1."""
        return rng.dirichlet(np.ones(self.dimension), size=count)

    def embed(self, points: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Each mixture's coordinates in the plane the simplex lies in, about its
        center."""
        points = np.asarray(points, dtype=float)
        return (points - 1 / self.dimension) @ _simplex_basis(self.dimension)

    def project(self, points: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """The nearest mixtures to embedded points: each carried back into the
        plane of the simplex, then onto the simplex itself (Duchi, Shalev-Shwartz,
        Singer and Chandra, "Efficient projections onto the l1-ball for learning
        in high dimensions", ICML 2008)."""
        basis = _simplex_basis(self.dimension)
        points = np.asarray(points, dtype=float) @ basis.T + 1 / self.dimension
        # Lower every coordinate by the same amount, theta, clipping at 0, so
        # that what is left sums to 1
        descending = -np.sort(-points, axis=1)
        sums = np.cumsum(descending, axis=1) - 1
        counts = np.arange(1, self.dimension + 1)
        kept = descending - sums / counts > 0
        last = self.dimension - 1 - np.argmax(kept[:, ::-1], axis=1)
        theta = sums[np.arange(len(points)), last] / (last + 1)
        return np.maximum(points - theta[:, None], 0)

    def from_cube(self, points: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Carry points of the ``dimension - 1``-dimensional unit hypercube into
        the simplex, keeping volume: the gaps between a point's sorted
        coordinates, with 0 and 1 added at the ends, are a uniform mixture
        when the coordinates are uniform. The map squeezes the hypercube most
        near the simplex's corners."""
        points = np.sort(np.asarray(points, dtype=float), axis=1)
        ends = np.ones((len(points), 1))
        return np.diff(np.hstack([0 * ends, points, ends]), axis=1)


@functools.cache
def _simplex_basis(dimension: int) -> npt.NDArray[np.float64]:
    """An orthonormal basis, as columns, of the plane where coordinates sum to
    0."""
    return _orthogonal_basis(np.ones(dimension), dimension)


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


def _orthogonal_basis(vector: npt.ArrayLike, dimension: int) -> npt.NDArray[np.float64]:
    """An orthonormal basis, as columns, of the hyperplane ``vector`` is
    normal to."""
    vector = np.asarray(vector, dtype=float)
    if vector.shape != (dimension,):
        raise ValueError(f"vector must have {dimension} coordinates.")
    if dimension < 2:
        raise ValueError("A one-dimensional domain has nothing orthogonal to a vector.")
    if not np.any(vector):
        raise ValueError("A zero vector is not normal to any hyperplane.")
    # The right singular vectors after the first span the vector's complement
    return np.linalg.svd(vector[None, :])[2][1:].T


class Transformed:
    """A domain carried by a linear map, ``x -> matrix @ x + offset``.

    ``domain.transform(matrix, offset)`` and ``domain.orthogonal_to(vector)``
    build these. The map must be one to one, so ``matrix`` has at least as
    many rows as the domain has coordinates: a square matrix stretches or
    rotates the domain, and a taller one carries it into more dimensions,
    such as a disk into a plane of three-dimensional space.

    A linear map keeps uniform points uniform in a flat domain, such as a
    box or a ball, whatever the map. On a curved one, such as a sphere, it
    does so only if it keeps angles (a rotation, a reflection or a uniform
    scaling), so other maps are refused. Distance is straight-line distance
    after the map, and the volume is the domain's, scaled by the map.

    Subspaces of a :class:`Grassmannian` are carried basis by basis, so the
    map must keep lengths as well as angles, keeping bases orthonormal, and
    takes no offset, since subspaces pass through the origin. Distance is
    still the chordal distance, now between subspaces of the larger space.

    Parameters
    ----------
    domain : Box, Ball, Sphere or Grassmannian
        The domain to carry, or another transformed one.
    matrix : array_like
        A ``(dimension, domain.dimension)`` matrix of full column rank.
    offset : array_like, optional
        Where the domain's origin goes; defaults to the origin.

    Raises
    ------
    ValueError
        If the map is not one to one, does not keep the angles of a curved
        domain, the shapes do not match, or the domain is periodic.
    """

    def __init__(
        self,
        domain: "Box | Ball | Sphere | Grassmannian | Transformed",
        matrix: npt.ArrayLike,
        offset: npt.ArrayLike | None = None,
    ):
        matrix = np.asarray(matrix, dtype=float)
        if isinstance(domain, Transformed):
            # Carry the original domain by the composed map
            offset = matrix @ domain.offset + (0 if offset is None else offset)
            matrix = matrix @ domain.matrix
            domain = domain.domain
        if domain.period is not None:
            raise ValueError("A periodic box cannot be transformed.")
        if matrix.ndim != 2 or matrix.shape[1] != domain.dimension:
            raise ValueError(
                f"matrix must have {domain.dimension} columns, one per coordinate "
                f"of {domain!r}."
            )
        if np.linalg.matrix_rank(matrix) < domain.dimension:
            raise ValueError("matrix must be one to one, with full column rank.")
        offset = np.zeros(len(matrix)) if offset is None else np.asarray(offset, float)
        if offset.shape != (len(matrix),):
            raise ValueError(f"offset must have {len(matrix)} coordinates.")
        gram = matrix.T @ matrix
        # Subspaces of the carried space, which measure distance there
        self._subspaces = None
        if isinstance(domain, Grassmannian):
            if np.any(offset):
                raise ValueError(
                    "Subspaces pass through the origin; they take no offset."
                )
            if not np.allclose(gram, np.eye(len(gram)), atol=1e-9):
                raise ValueError(
                    "Subspaces can only be carried by a map that keeps lengths and "
                    "angles, so that their bases stay orthonormal: a rotation, a "
                    "reflection, or such a map into more dimensions."
                )
            self._subspaces = Grassmannian(len(matrix), domain.rank)
            self._scale = 1.0
        elif domain.manifold_dimension == domain.dimension:
            self._scale = float(np.sqrt(np.linalg.det(gram)))
        else:
            factor = gram[0, 0]
            if not np.allclose(
                gram, factor * np.eye(len(gram)), rtol=1e-9, atol=1e-12 * factor
            ):
                raise ValueError(
                    f"{type(domain).__name__} can only be carried by a map that keeps "
                    "angles: a rotation, a reflection or a uniform scaling."
                )
            self._scale = float(np.sqrt(factor) ** domain.manifold_dimension)
        self.domain = domain
        self.matrix = matrix
        self.offset = offset
        self._inverse = np.linalg.pinv(matrix)

    def __repr__(self) -> str:
        return (
            f"Transformed({self.domain!r}, matrix={self.matrix.tolist()}, "
            f"offset={self.offset.tolist()})"
        )

    @property
    def dimension(self) -> int:
        return len(self.matrix)

    @property
    def manifold_dimension(self) -> int:
        return self.domain.manifold_dimension

    @property
    def volume(self) -> float:
        return self.domain.volume * self._scale

    @property
    def period(self) -> float | None:
        return None

    def _carry(self, points: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        if self._subspaces is not None:
            return np.einsum("ij,njk->nik", self.matrix, points)
        return points @ self.matrix.T + self.offset

    def uniform(self, count: int, rng: np.random.Generator) -> npt.NDArray[np.float64]:
        return self._carry(self.domain.uniform(count, rng))

    def embed(self, points: npt.ArrayLike) -> npt.NDArray[np.float64]:
        if self._subspaces is not None:
            return self._subspaces.embed(points)
        return np.asarray(points, dtype=float)

    def project(self, points: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Carry ``points`` back, project them into the domain, and carry them
        forward again: the nearest points when the map keeps angles, and
        points of the transformed domain in any case."""
        if self._subspaces is not None:
            # Compressing an embedded projection matrix P to M^T P M keeps the
            # part of it inside the carried space, whose nearest subspace is
            # the nearest one there
            n = len(self.matrix)
            matrices = np.asarray(points, dtype=float).reshape(-1, n, n)
            back = self.matrix.T @ matrices @ self.matrix
            return self._carry(self.domain.project(back.reshape(len(back), -1)))
        back = (np.asarray(points, dtype=float) - self.offset) @ self._inverse.T
        return self._carry(self.domain.project(back))

    @property
    def from_cube(self):
        """The domain's ``from_cube``, carried by the map; a transformed domain
        has one only if the original does."""
        from_cube = getattr(self.domain, "from_cube", None)
        if from_cube is None:
            raise AttributeError(f"{self.domain!r} has no from_cube")
        return lambda points: self._carry(from_cube(points))

    def transform(
        self, matrix: npt.ArrayLike, offset: npt.ArrayLike | None = None
    ) -> "Transformed":
        """Carry the transformed domain by another map."""
        return Transformed(self, matrix, offset)


def _sphere_area(m: int) -> float:
    """The area of the unit sphere of dimension ``m``, in ``m + 1``
    dimensions."""
    return 2 * math.pi ** ((m + 1) / 2) / math.gamma((m + 1) / 2)


@dataclass(frozen=True)
class Grassmannian:
    """The subspaces: every ``rank``-dimensional subspace through the origin
    of ``dimension``-dimensional space.

    Each point is a subspace, returned as an orthonormal basis: an array of
    shape ``(dimension, rank)`` whose columns span it. Which basis is
    arbitrary, since rotating or reflecting it within the subspace gives the
    same subspace. The lines through the origin of the plane, for example, are
    ``Grassmannian(2, 1)``, and each line is one unit vector along it; its
    negative is the same line.

    Distance is the chordal distance, ``sqrt(sum(sin(theta) ** 2))`` over the
    principal angles ``theta`` between two subspaces, which compares whole
    subspaces rather than their bases. ``embed`` gives it as straight-line
    distance, by sending each subspace to its projection matrix (scaled by
    ``1 / sqrt(2)`` and flattened), so the strategies that space points apart
    space subspaces apart too.

    Parameters
    ----------
    dimension : int
        The dimension of the space the subspaces lie in, at least 1.
    rank : int
        The dimension of each subspace, from 1 to ``dimension``.

    Raises
    ------
    ValueError
        If ``dimension`` is less than 1 or ``rank`` is not from 1 to
        ``dimension``.
    """

    dimension: int
    rank: int

    def __post_init__(self):
        _check_dimension(self.dimension)
        if isinstance(self.rank, bool):
            raise TypeError("rank must be an integer.")
        if not 1 <= operator.index(self.rank) <= self.dimension:
            raise ValueError("rank must be from 1 to dimension.")

    @property
    def manifold_dimension(self) -> int:
        return self.rank * (self.dimension - self.rank)

    @property
    def volume(self) -> float:
        """The volume under the distance for which nearby subspaces are as far
        apart as their principal angles: the volume of the orthonormal bases,
        divided by that of the bases of one subspace. For lines, half the
        sphere's area."""
        d, k = self.dimension, self.rank
        bases = math.prod(_sphere_area(i - 1) for i in range(d - k + 1, d + 1))
        rotations = math.prod(_sphere_area(i - 1) for i in range(1, k + 1))
        return bases / rotations

    @property
    def period(self) -> float | None:
        return None

    def uniform(self, count: int, rng: np.random.Generator) -> npt.NDArray[np.float64]:
        """Draw uniform subspaces: the span of ``rank`` normally distributed
        vectors, orthonormalized by a QR factorization."""
        gaussian = rng.normal(size=(count, self.dimension, self.rank))
        bases, triangles = np.linalg.qr(gaussian)
        # Fix each column's sign, which QR leaves to rounding
        signs = np.sign(np.diagonal(triangles, axis1=1, axis2=2))
        return bases * np.where(signs == 0, 1.0, signs)[:, None, :]

    def embed(self, points: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Each subspace's projection matrix, divided by ``sqrt(2)`` and
        flattened."""
        bases = np.asarray(points, dtype=float)
        projections = bases @ bases.swapaxes(-1, -2)
        return projections.reshape(len(bases), -1) / np.sqrt(2)

    def project(self, points: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """The nearest subspaces to embedded points: each spanned by the top
        ``rank`` eigenvectors of the symmetric matrix the point unflattens
        to."""
        d = self.dimension
        matrices = np.asarray(points, dtype=float).reshape(-1, d, d)
        matrices = (matrices + matrices.swapaxes(-1, -2)) / 2
        _, vectors = np.linalg.eigh(matrices)
        return vectors[..., ::-1][..., : self.rank].copy()

    def orthogonal_to(self, vector: npt.ArrayLike) -> Transformed:
        """The subspaces lying inside the hyperplane ``vector`` is normal to: in
        three dimensions, the lines of a plane.

        Raises
        ------
        ValueError
            If ``vector`` is zero or has the wrong length, or the subspaces are
            too large to fit in a hyperplane.
        """
        basis = _orthogonal_basis(vector, self.dimension)
        if self.rank == self.dimension:
            raise ValueError("The whole space does not fit inside a hyperplane.")
        return Transformed(Grassmannian(self.dimension - 1, self.rank), basis)

    def transform(self, matrix: npt.ArrayLike) -> Transformed:
        """The subspaces carried by ``matrix``, which must keep lengths and
        angles, such as a rotation, so that bases stay orthonormal. Uniform
        subspaces stay uniform; this is for subspaces already restricted, as by
        :meth:`orthogonal_to`. See :class:`Transformed`."""
        return Transformed(self, matrix)


@dataclass(frozen=True)
class Stiefel:
    """The frames: every ordered set of ``rank`` orthonormal vectors of
    ``dimension``-dimensional space.

    Each point is a frame, returned as an array of shape ``(dimension, rank)``
    whose columns are the vectors in order. Unlike a :class:`Grassmannian`,
    which keeps only the subspace the vectors span, a frame's axes and their
    order matter: ``Stiefel(3, 3)`` holds every orientation of a rigid body,
    reflected or not, and ``Stiefel(d, 1)`` is the directions of
    :class:`Sphere`.

    Distance is the Frobenius distance between frames, the straight-line
    distance between their entries, which ``embed`` gives by flattening them.

    Parameters
    ----------
    dimension : int
        The dimension of the space the frames lie in, at least 1.
    rank : int
        The number of vectors in each frame, from 1 to ``dimension``.

    Raises
    ------
    ValueError
        If ``dimension`` is less than 1 or ``rank`` is not from 1 to
        ``dimension``.
    """

    dimension: int
    rank: int

    def __post_init__(self):
        _check_dimension(self.dimension)
        if isinstance(self.rank, bool):
            raise TypeError("rank must be an integer.")
        if not 1 <= operator.index(self.rank) <= self.dimension:
            raise ValueError("rank must be from 1 to dimension.")

    @property
    def manifold_dimension(self) -> int:
        d, k = self.dimension, self.rank
        return d * k - k * (k + 1) // 2

    @property
    def volume(self) -> float:
        """The volume under the Frobenius distance: the product of the areas of
        the spheres each vector is drawn from, with each rotation within the
        frame's span counting ``sqrt(2)`` times its angle."""
        d, k = self.dimension, self.rank
        spheres = math.prod(_sphere_area(i - 1) for i in range(d - k + 1, d + 1))
        return spheres * 2 ** (k * (k - 1) / 4)

    @property
    def period(self) -> float | None:
        return None

    def uniform(self, count: int, rng: np.random.Generator) -> npt.NDArray[np.float64]:
        """Draw uniform frames: ``rank`` normally distributed vectors,
        orthonormalized in order by a QR factorization."""
        gaussian = rng.normal(size=(count, self.dimension, self.rank))
        frames, triangles = np.linalg.qr(gaussian)
        # QR leaves each vector's sign to rounding; matching it to the
        # triangle's diagonal makes the frame uniform
        signs = np.sign(np.diagonal(triangles, axis1=1, axis2=2))
        return frames * np.where(signs == 0, 1.0, signs)[:, None, :]

    def embed(self, points: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Each frame's entries, flattened."""
        frames = np.asarray(points, dtype=float)
        return frames.reshape(len(frames), -1)

    def project(self, points: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """The nearest frames to embedded points: each matrix's polar factor,
        ``U V^T`` from its singular value decomposition ``U S V^T``."""
        matrices = np.asarray(points, dtype=float).reshape(
            -1, self.dimension, self.rank
        )
        left, _, right = np.linalg.svd(matrices, full_matrices=False)
        return left @ right

    @property
    def from_cube(self):
        """Carry points of the unit hypercube to frames, keeping uniform points
        uniform: each vector is a direction of the space orthogonal to the
        vectors before it, from :meth:`Sphere.from_cube`, carried there by a
        Householder reflection. Square frames, ``rank`` equal to
        ``dimension``, have no ``from_cube``, since their last vector is fixed
        up to a sign that no coordinate of the hypercube can choose."""
        if self.rank == self.dimension:
            raise AttributeError(
                f"Stiefel({self.dimension}, {self.rank}) has no from_cube: its "
                "last vector is fixed up to a sign"
            )
        return self._from_cube

    def _from_cube(self, points: npt.ArrayLike) -> npt.NDArray[np.float64]:
        points = np.asarray(points, dtype=float)
        count, d = len(points), self.dimension
        # The columns of rest span what the vectors so far leave free
        rest = np.broadcast_to(np.eye(d), (count, d, d)).copy()
        start = 0
        for i in range(self.rank):
            m = d - i
            u = points[:, start : start + m - 1]
            start += m - 1
            direction = _direction_from_cube(u, m) if m > 1 else np.ones((count, 1))
            # Reflect the free space's first axis onto the direction, so the
            # reflection's other axes span what remains free
            mirrors = direction - np.eye(m)[0]
            lengths = np.linalg.norm(mirrors, axis=1, keepdims=True)
            mirrors = np.divide(
                mirrors, lengths, out=np.zeros_like(mirrors), where=lengths > 1e-12
            )
            reflections = np.eye(m) - 2 * mirrors[:, :, None] * mirrors[:, None, :]
            rest[:, :, i:] = rest[:, :, i:] @ reflections
        return rest[:, :, : self.rank]
