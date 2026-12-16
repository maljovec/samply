"""Draw the figures for ``docs/theory.rst``.

``docs/theory.rst`` calls these from ``plot`` directives, so the figures are
drawn during the docs build and always show the code as it is.
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import pdist

import samply
from samply import _poisson_disk

COUNT = 150
SEED = 0
LOBES = 5


def _boundary(theta):
    """The radius of a five-lobed flower, a star-shaped domain, at each angle."""
    return 0.65 + 0.3 * np.cos(LOBES * theta)


def _inside(points):
    radius = np.linalg.norm(points, axis=1)
    return radius <= _boundary(np.arctan2(points[:, 1], points[:, 0]))


def _map_from_disk(points):
    """Map points in the unit disk into the flower, keeping areas in proportion.

    Each ray from the center is stretched to the flower's boundary, and the
    angles are redistributed so every wedge keeps its share of the area: the
    flower's area up to angle t is proportional to the integral of R(t)^2.
    """
    theta = np.mod(np.arctan2(points[:, 1], points[:, 0]), 2 * np.pi)
    grid = np.linspace(0, 2 * np.pi, 4097)
    area = np.concatenate(
        ([0], np.cumsum(np.diff(grid) * _boundary(grid[1:]) ** 2))
    )
    warped = np.interp(theta / (2 * np.pi) * area[-1], area, grid)
    radius = np.linalg.norm(points, axis=1) * _boundary(warped)
    return radius[:, None] * np.c_[np.cos(warped), np.sin(warped)]


def _carve(count):
    """Poisson disk points in the flower: candidates carved from the square
    around it, then eliminated down to ``count``."""
    candidates = 2 * samply.hypercube.uniform(20 * count, 2) - 1
    kept = candidates[_inside(candidates)]
    # The share of candidates kept estimates the flower's area
    area = 4 * len(kept) / len(candidates)
    kept = kept[: 5 * count]
    return _poisson_disk.eliminate(kept, count, 2, area, wrap=False)


def _draw(ax, points, title, boundary=_boundary):
    theta = np.linspace(0, 2 * np.pi, 400)
    radius = boundary(theta)
    ax.fill(radius * np.cos(theta), radius * np.sin(theta), color="0.93")
    ax.plot(radius * np.cos(theta), radius * np.sin(theta), color="0.5", lw=1)
    ax.scatter(points[:, 0], points[:, 1], s=12, color="C0", linewidths=0)
    closest = pdist(points).min()
    ax.set_title(f"{title}\nclosest pair: {closest:.3f}", fontsize="medium")
    ax.set_aspect("equal")
    ax.axis("off")


def mapped_vs_carved():
    """The same domain filled by mapping well-spaced points and by carving."""
    np.random.seed(SEED)
    disk = samply.ball.poisson_disk(COUNT, 2)
    np.random.seed(SEED)
    carved = _carve(COUNT)
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), layout="constrained")
    _draw(axes[0], disk, "Poisson disk points in the disk", np.ones_like)
    _draw(axes[1], _map_from_disk(disk), "mapped into the flower")
    _draw(axes[2], carved, "carved from the flower")
