"""Add a picture of every samply sampler to its API documentation.

autodoc hands each function's docstring to :func:`add_picture`, which appends a
``plot`` directive (from :mod:`matplotlib.sphinxext.plot_directive`) calling
:func:`draw`. The figures are drawn during the docs build, so they always show
the code as it is; the docstrings themselves stay unchanged.

Each picture is a demonstration: a small, well-behaved case that shows the
sampler's strategy, drawn from a fixed seed.
"""

import importlib

import matplotlib.pyplot as plt
import numpy as np
from sphinx.util import logging

logger = logging.getLogger(__name__)

SEED = 0

# Public functions in the sampler modules that are helpers rather than
# samplers, so there is nothing to picture.
NOT_SAMPLERS = {"samply.subspace.orthogonalize", "samply.nullspace"}

# The normal vector for the subspace samplers, drawn in three dimensions.
NORMAL = np.array([1.0, 1.0, 1.0]) / np.sqrt(3)

GRID_LINES = 10  # the Latin hypercube picture uses one stratum per point


def _square(ax):
    """Frame the unit square."""
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, fill=False, color="0.7", lw=0.8))
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)


def _circle(ax):
    """Frame the unit circle."""
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, color="0.7", lw=0.8))
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.15, 1.15)


def _scatter(ax, points, size=8):
    ax.scatter(points[:, 0], points[:, 1], s=size, color="C0", linewidths=0)


def _lines_through_origin(ax, subspaces):
    for basis in subspaces:
        direction = basis[:, 0]
        ax.plot(*np.outer([-1, 1], direction).T, color="C0", lw=1)


def _with_normal(ax, points):
    """Scatter 3-D points next to the vector they are orthogonal to."""
    ax.scatter(*points.T, s=6, color="C0", depthshade=False)
    ax.quiver(0, 0, 0, *NORMAL, color="C3", lw=2, arrow_length_ratio=0.15)
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_zlim(-1, 1)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_zticklabels([])
    ax.view_init(elev=15, azim=-30)


def _lhs_strata(ax):
    for t in np.linspace(0, 1, GRID_LINES + 1):
        ax.axhline(t, color="0.85", lw=0.6, zorder=0)
        ax.axvline(t, color="0.85", lw=0.6, zorder=0)


# Each picture: the call, how to frame it, and its caption. ``frame`` takes the
# axes and the samples; ``three_d`` asks for 3-D axes.
PICTURES = {
    "samply.ball.uniform": {
        "call": lambda f: f(500, 2),
        "frame": lambda ax, x: (_circle(ax), _scatter(ax, x)),
        "caption": "500 points spread evenly over the unit disk.",
    },
    "samply.directional.uniform": {
        "call": lambda f: f(40, 2),
        "frame": lambda ax, x: (_circle(ax), _scatter(ax, x, 16)),
        "caption": "40 random directions in 2-D, as points on the unit circle.",
    },
    "samply.directional.cvt": {
        "call": lambda f: f(40, 2),
        "frame": lambda ax, x: (_circle(ax), _scatter(ax, x, 16)),
        "caption": (
            "40 directions in 2-D on the unit circle, placed by a centroidal "
            "Voronoi tessellation of the circle."
        ),
    },
    "samply.hypercube.uniform": {
        "call": lambda f: f(300, 2),
        "frame": lambda ax, x: (_square(ax), _scatter(ax, x)),
        "caption": "300 uniform random points in the unit square.",
    },
    "samply.hypercube.grid": {
        "call": lambda f: f(100, 2),
        "frame": lambda ax, x: (_square(ax), _scatter(ax, x, 16)),
        "caption": "100 points on a regular 10 by 10 grid over the unit square.",
    },
    "samply.hypercube.normal": {
        "call": lambda f: f(300, 2),
        "frame": lambda ax, x: (_square(ax), _scatter(ax, x)),
        "caption": (
            "300 points from a normal distribution centered in the unit square, "
            "clipped to its edges."
        ),
    },
    "samply.hypercube.cvt": {
        "call": lambda f: f(100, 2),
        "frame": lambda ax, x: (_square(ax), _scatter(ax, x, 16)),
        "caption": (
            "100 points in the unit square, placed by a centroidal Voronoi "
            "tessellation."
        ),
    },
    "samply.hypercube.lhs": {
        "call": lambda f: f(GRID_LINES, 2),
        "frame": lambda ax, x: (_square(ax), _lhs_strata(ax), _scatter(ax, x, 30)),
        "caption": (
            f"A {GRID_LINES}-point Latin hypercube in the unit square: each row "
            "and each column of the grid holds exactly one point."
        ),
    },
    "samply.hypercube.halton": {
        "call": lambda f: f(300, 2),
        "frame": lambda ax, x: (_square(ax), _scatter(ax, x)),
        "caption": (
            "The first 300 points of a generalized Halton sequence in the unit "
            "square, a low-discrepancy cover with no clumps or gaps."
        ),
    },
    "samply.hypercube.multimodal": {
        "call": lambda f: f(600, 2),
        "frame": lambda ax, x: (_square(ax), _scatter(ax, x, 6)),
        "caption": (
            "600 points from the default mixture of three normal distributions "
            "on the diagonal of the unit square."
        ),
    },
    "samply.shape.shell": {
        "call": lambda f: f(600, 2),
        "frame": lambda ax, x: (_square(ax), _scatter(ax, x, 6)),
        "caption": "600 points in a 2-D shell (an annulus) inside the unit square.",
    },
    "samply.shape.concentric_shells": {
        "call": lambda f: f(600, 2),
        "frame": lambda ax, x: (_square(ax), _scatter(ax, x, 6)),
        "caption": "600 points in two concentric 2-D shells, the default.",
    },
    "samply.shape.cross": {
        "call": lambda f: f(600, 2),
        "frame": lambda ax, x: (_square(ax), _scatter(ax, x, 6)),
        "caption": "600 points along the two crossing diagonals of the unit square.",
    },
    "samply.shape.curve": {
        "call": lambda f: f(600, 2),
        "frame": lambda ax, x: (_scatter(ax, x, 6),),
        "caption": "600 points scattered about a sine-shaped curve in 2-D.",
    },
    "samply.shape.stripes": {
        "call": lambda f: f(600, 2),
        "frame": lambda ax, x: (_square(ax), _scatter(ax, x, 6)),
        "caption": "600 points in three parallel diagonal stripes in 2-D.",
    },
    "samply.subspace.grassmannian": {
        "call": lambda f: f(24, 2, 1),
        "frame": lambda ax, x: (_circle(ax), _lines_through_origin(ax, x)),
        "caption": (
            "24 random 1-D subspaces of 2-D space, each drawn as a line "
            "through the origin."
        ),
    },
    "samply.subspace.orthogonal_ball": {
        "call": lambda f: f(NORMAL, 400),
        "frame": _with_normal,
        "three_d": True,
        "caption": (
            "400 points from the unit ball of the plane orthogonal to the red "
            "vector in 3-D: a flat disk."
        ),
    },
    "samply.subspace.orthogonal_directional": {
        "call": lambda f: f(NORMAL, 100),
        "frame": _with_normal,
        "three_d": True,
        "caption": (
            "100 directions orthogonal to the red vector in 3-D: a circle in the "
            "plane the vector is normal to."
        ),
    },
}


def draw(name):
    """Draw the picture for the sampler with the fully qualified ``name``."""
    module_name, _, func_name = name.rpartition(".")
    func = getattr(importlib.import_module(module_name), func_name)
    picture = PICTURES[name]
    np.random.seed(SEED)
    samples = picture["call"](func)
    fig = plt.figure(figsize=(4, 4))
    if picture.get("three_d"):
        ax = fig.add_subplot(projection="3d")
    else:
        ax = fig.add_subplot()
        ax.set_aspect("equal")
    picture["frame"](ax, samples)
    fig.tight_layout()


def add_picture(app, what, name, obj, options, lines):
    """Append a plot of the sampler to its docstring."""
    if what != "function" or not name.startswith("samply.") or name in NOT_SAMPLERS:
        return
    # autodoc also reads imported members, which get their picture (if any)
    # where they are defined.
    if obj.__module__ != name.rpartition(".")[0]:
        return
    if name not in PICTURES:
        logger.warning("samply sampler %s has no picture in the docs", name)
        return
    picture = PICTURES[name]
    lines.extend(
        [
            "",
            ".. plot::",
            f"   :caption: {picture['caption']}",
            "",
            "   from sampler_pictures import draw",
            f"   draw({name!r})",
            "",
        ]
    )


def setup(app):
    app.setup_extension("matplotlib.sphinxext.plot_directive")
    app.connect("autodoc-process-docstring", add_picture)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
