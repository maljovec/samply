"""The strategies samply places points by, for any domain in :mod:`samply.domains`.

Every strategy is called as ``strategy(count, domain, *, rng=None, ...)``, and
only asks the domain the questions in :class:`samply.domains.Domain`. A
strategy that needs something a domain cannot answer raises a ``TypeError``
naming what is missing.
"""

import operator

import numpy as np
import numpy.typing as npt

from samply.domains import Domain

RNG = int | np.random.Generator | None


def _check_count(count: int) -> int:
    if isinstance(count, bool):
        raise TypeError("count must be an integer.")
    count = operator.index(count)
    if count < 0:
        raise ValueError("count must be at least 0.")
    return count


def _check_density(density: None) -> None:
    if density is not None:
        raise NotImplementedError("Only uniform density is supported so far.")


def _require(domain: Domain, strategy: str, *members: str) -> None:
    for member in members:
        if not hasattr(domain, member):
            raise TypeError(
                f"{strategy} needs a domain with {member!r}, "
                f"which {type(domain).__name__} does not have."
            )


def uniform(
    count: int, domain: Domain, *, density: None = None, rng: RNG = None
) -> npt.NDArray[np.float64]:
    """Sample points independently and uniformly at random from a domain.

    Every region of the domain of the same size is equally likely to hold a
    point. This is the simplest strategy and the baseline for the others, but
    random points clump together in some places and leave holes in others.

    Parameters
    ----------
    count : int
        The number of points to sample.
    domain : Domain
        Where the points may lie, such as :class:`~samply.domains.Box`.
    density : None
        Reserved for densities other than uniform, which are not supported
        yet.
    rng : int, numpy.random.Generator or None
        The source of randomness, or a seed for one. The same seed gives the
        same points.

    Returns
    -------
    npt.NDArray[np.float64]
        A ``(count, domain.dimension)`` array of points.

    Raises
    ------
    ValueError
        If ``count`` is negative.
    TypeError
        If ``domain`` cannot draw uniform points.
    NotImplementedError
        If ``density`` is given.
    """
    count = _check_count(count)
    _check_density(density)
    _require(domain, "uniform", "uniform")
    return domain.uniform(count, np.random.default_rng(rng))
