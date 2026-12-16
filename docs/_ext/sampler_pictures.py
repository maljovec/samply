"""Add a picture of every samply sampler to its API documentation.

autodoc hands each function's docstring to :func:`add_picture`, which appends a
``plot`` directive (from :mod:`matplotlib.sphinxext.plot_directive`) calling
:func:`draw`. The figures are drawn during the docs build, so they always show
the code as it is; the docstrings themselves stay unchanged.

Each picture is a demonstration: a small, well-behaved case that shows the
sampler's strategy, drawn from a fixed seed. Where a sampler's behavior in
higher dimensions is not obvious from a 2-D scatter, a second, supporting plot
(see ``SUPPORTING``) shows it, drawn by :func:`draw_supporting`.
"""

import importlib

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import qmc
from sphinx.util import logging

import samply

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
    "samply.directional.poisson_disk": {
        "call": lambda f: f(40, 2),
        "frame": lambda ax, x: (_circle(ax), _scatter(ax, x, 16)),
        "caption": (
            "40 directions in 2-D on the unit circle from Poisson disk sample "
            "elimination: random, but no two of them close together."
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
    "samply.hypercube.latinized_cvt": {
        "call": lambda f: f(GRID_LINES, 2),
        "frame": lambda ax, x: (_square(ax), _lhs_strata(ax), _scatter(ax, x, 30)),
        "caption": (
            f"A {GRID_LINES}-point Latinized centroidal Voronoi tessellation in "
            "the unit square: spread apart like a CVT, with each row and each "
            "column of the grid holding exactly one point."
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
    "samply.hypercube.sobol": {
        "call": lambda f: f(256, 2),
        "frame": lambda ax, x: (_square(ax), _scatter(ax, x)),
        "caption": (
            "The first 256 points of a scrambled Sobol' sequence in the unit "
            "square, a low-discrepancy cover with no clumps or gaps."
        ),
    },
    "samply.hypercube.poisson_disk": {
        "call": lambda f: f(300, 2),
        "frame": lambda ax, x: (_square(ax), _scatter(ax, x)),
        "caption": (
            "300 points in the unit square from Poisson disk sample elimination: "
            "random, but no two of them close together."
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


def _radial_histograms(ax, sample, density, dimensions, radius):
    """Histogram distances from the center against their theoretical density.

    ``sample(count, d)`` returns points centered on the origin and ``density(r,
    d)`` is the density of their distance ``r`` from it, both relative to the
    outer ``radius``.
    """
    r = np.linspace(0, 1, 400)
    for i, d in enumerate(dimensions):
        distances = np.linalg.norm(sample(4000, d), axis=1) / radius
        ax.hist(
            distances,
            bins=50,
            range=(0, 1),
            density=True,
            histtype="step",
            color=f"C{i}",
            label=f"{d}-D",
        )
        ax.plot(r, density(r, d), color=f"C{i}", ls="--", lw=1)
    ax.set_xlim(0, 1)
    ax.set_xlabel("distance from the center / outer radius")
    ax.set_ylabel("density")
    ax.legend(title="histogram vs. theory (dashed)", loc="upper left")


def _shell_density(r, d, low, high):
    """Density of the distance of points uniform in volume between radii."""
    inside = (r >= low) & (r <= high)
    return np.where(inside, d * r ** (d - 1) / (high**d - low**d), 0.0)


def _ball_radii(fig):
    _radial_histograms(
        fig.add_subplot(),
        lambda n, d: samply.ball.uniform(n, d),
        lambda r, d: d * r ** (d - 1),
        (2, 5, 20),
        radius=1.0,
    )


def _shell_radii(fig):
    _radial_histograms(
        fig.add_subplot(),
        lambda n, d: samply.shape.shell(n, d) - 0.5,
        lambda r, d: _shell_density(r, d, 0.5, 1.0),
        (2, 5, 20),
        radius=0.5,
    )


def _concentric_shell_radii(fig):
    # The defaults: two shells, each 1 / 2.8 of the radius wide, with a gap
    # 0.4 times that width at the center and between the shells.
    width = 1 / 2.8
    gap = 0.4 * width
    shells = [(gap, gap + width), (2 * gap + width, 1.0)]
    _radial_histograms(
        fig.add_subplot(),
        lambda n, d: samply.shape.concentric_shells(n, d) - 0.5,
        # Each point picks either shell with equal probability.
        lambda r, d: sum(_shell_density(r, d, *s) for s in shells) / len(shells),
        (2, 5, 20),
        radius=0.5,
    )


def _pairwise_angles(fig):
    """Histogram the angles between random directions against theory."""
    ax = fig.add_subplot()
    theta = np.linspace(0, np.pi, 400)
    for i, d in enumerate((2, 3, 10, 50)):
        x = samply.directional.uniform(300, d)
        cosines = (x @ x.T)[np.triu_indices(len(x), 1)]
        angles = np.degrees(np.arccos(np.clip(cosines, -1, 1)))
        ax.hist(
            angles,
            bins=60,
            range=(0, 180),
            density=True,
            histtype="step",
            color=f"C{i}",
            label=f"{d}-D",
        )
        # The angle between two random directions has density proportional to
        # sin(theta)**(d - 2).
        weight = np.sin(theta) ** (d - 2)
        ax.plot(
            np.degrees(theta),
            weight / (weight.sum() * (180 / (len(theta) - 1))),
            color=f"C{i}",
            ls="--",
            lw=1,
        )
    ax.set_xlim(0, 180)
    ax.set_xticks(range(0, 181, 45))
    ax.set_xlabel("angle between two directions (degrees)")
    ax.set_ylabel("density")
    ax.legend(title="histogram vs. theory (dashed)", loc="upper left")


LHS_DIMENSIONS = 6


def _lhs_projections(fig):
    """Show each coordinate of a higher-dimensional Latin hypercube."""
    ax = fig.add_subplot()
    x = samply.hypercube.lhs(GRID_LINES, LHS_DIMENSIONS)
    for t in np.linspace(0, 1, GRID_LINES + 1):
        ax.axvline(t, color="0.75", lw=0.6, zorder=0)
    for j in range(LHS_DIMENSIONS):
        ax.scatter(x[:, j], np.full(GRID_LINES, j + 1), s=30, color="C0")
    ax.set_xlim(0, 1)
    ax.set_ylim(LHS_DIMENSIONS + 0.5, 0.5)
    ax.set_yticks(range(1, LHS_DIMENSIONS + 1))
    ax.set_xlabel("coordinate value")
    ax.set_ylabel("dimension")


HALTON_DIMENSIONS = 20


def _halton_projections(fig):
    """Compare the last two coordinates of plain and generalized Halton points."""
    plain = qmc.Halton(HALTON_DIMENSIONS, scramble=False).random(300)
    generalized = samply.hypercube.halton(300, HALTON_DIMENSIONS)
    for i, (title, x) in enumerate(
        (("plain Halton", plain), ("samply.hypercube.halton", generalized))
    ):
        ax = fig.add_subplot(1, 2, i + 1)
        _square(ax)
        _scatter(ax, x[:, -2:])
        ax.set_aspect("equal")
        ax.set_title(title, fontsize="medium")
        ax.set_xlabel(f"dimension {HALTON_DIMENSIONS - 1}")
        ax.set_ylabel(f"dimension {HALTON_DIMENSIONS}")


# Each supporting plot: a function that draws it on the figure, the figure size
# if not the default, and its caption.
SUPPORTING = {
    "samply.ball.uniform": {
        "draw": _ball_radii,
        "caption": (
            "Distances from the center of 4000 points in 2, 5 and 20 dimensions. "
            "Uniform in volume means a density proportional to the (d - 1)th power "
            "of the distance, so in higher dimensions nearly every point lies close "
            "to the surface."
        ),
    },
    "samply.shape.shell": {
        "draw": _shell_radii,
        "caption": (
            "Distances from the center of 4000 points in 2, 5 and 20 dimensions. "
            "Uniform in volume, the points crowd toward the outer radius as the "
            "dimension grows."
        ),
    },
    "samply.shape.concentric_shells": {
        "draw": _concentric_shell_radii,
        "caption": (
            "Distances from the center of 4000 points in 2, 5 and 20 dimensions. "
            "Each shell gets half of the points, so the thinner inner shell is "
            "denser, and within each shell the points crowd toward its outer "
            "radius as the dimension grows."
        ),
    },
    "samply.directional.uniform": {
        "draw": _pairwise_angles,
        "caption": (
            "Angles between every pair of 300 random directions in 2, 3, 10 and "
            "50 dimensions. In 2-D every angle is equally likely; in higher "
            "dimensions random directions are almost always nearly orthogonal."
        ),
    },
    "samply.hypercube.lhs": {
        "draw": _lhs_projections,
        "caption": (
            f"Every coordinate of a {GRID_LINES}-point Latin hypercube in "
            f"{LHS_DIMENSIONS}-D: in each dimension, each of the {GRID_LINES} "
            "strata holds exactly one point."
        ),
    },
    "samply.hypercube.halton": {
        "draw": _halton_projections,
        "figsize": (8, 4),
        "caption": (
            f"The last two coordinates of the first 300 points in "
            f"{HALTON_DIMENSIONS}-D. The plain Halton sequence uses large, "
            "nearby prime bases there and falls on a few parallel lines; the "
            "generalized sequence's digit permutations break up those lines."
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


def draw_supporting(name):
    """Draw the supporting plot for the sampler with the fully qualified ``name``."""
    supporting = SUPPORTING[name]
    np.random.seed(SEED)
    fig = plt.figure(figsize=supporting.get("figsize", (6, 4)))
    supporting["draw"](fig)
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
    if name in SUPPORTING:
        lines.extend(
            [
                ".. plot::",
                f"   :caption: {SUPPORTING[name]['caption']}",
                "",
                "   from sampler_pictures import draw_supporting",
                f"   draw_supporting({name!r})",
                "",
            ]
        )


def setup(app):
    app.setup_extension("matplotlib.sphinxext.plot_directive")
    app.connect("autodoc-process-docstring", add_picture)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
