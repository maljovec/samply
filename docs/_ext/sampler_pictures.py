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
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from scipy.spatial import cKDTree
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

# Every picture of a design in the square or the disk shows the same number of
# points, so the pictures compare fairly: an 8 by 8 grid, a power of 2 for
# Sobol', and 64 strata for the Latin hypercubes.
COUNT = 64
DIRECTIONS = 40

# Each design picture shades its domain by the distance from every spot to the
# nearest sample, so holes stand out. The pictures in a module share one scale,
# so their shading compares directly; farther spots get the darkest shade.
SHADING_CMAP = "Oranges"
SHADING_RESOLUTION = 400
SQUARE_SCALE = 0.2
DISK_SCALE = 0.3
CIRCLE_SCALE = 20  # degrees
SHADING_NOTE = (
    "The shading is the distance to the nearest point, on one scale for every "
    "{module} picture: dark patches are holes."
)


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


def _shade(ax, x, y, distances, scale, label):
    """Color a mesh by ``distances`` from 0 up to ``scale``, with a colorbar."""
    mesh = ax.pcolormesh(
        x,
        y,
        distances,
        cmap=SHADING_CMAP,
        vmin=0,
        vmax=scale,
        shading="gouraud",
        rasterized=True,
        zorder=0,
    )
    colorbar = ax.figure.colorbar(
        mesh, ax=ax, shrink=0.75, pad=0.03, extend="max", aspect=30
    )
    colorbar.set_label(label)
    colorbar.outline.set_visible(False)
    return mesh


def _nearest(points, low, high):
    """Distances to the nearest of ``points`` over a grid on [low, high]^2."""
    ticks = np.linspace(low, high, SHADING_RESOLUTION)
    x, y = np.meshgrid(ticks, ticks)
    distances, _ = cKDTree(points).query(np.column_stack([x.ravel(), y.ravel()]))
    return x, y, distances.reshape(x.shape)


def _shade_square(ax, points):
    """Shade the unit square by the distance to the nearest of ``points``."""
    _shade(ax, *_nearest(points, 0, 1), SQUARE_SCALE, "distance to nearest point")


def _shade_disk(ax, points):
    """Shade the unit disk by the distance to the nearest of ``points``."""
    mesh = _shade(
        ax, *_nearest(points, -1, 1), DISK_SCALE, "distance to nearest point"
    )
    disk = plt.Circle((0, 0), 1, transform=ax.transData)
    mesh.set_clip_path(disk)


def _shade_circle(ax, directions, width=0.12):
    """Shade a ring around the unit circle by the angle to the nearest direction."""
    angles = np.linspace(-np.pi, np.pi, 4 * SHADING_RESOLUTION + 1)
    sampled = np.arctan2(directions[:, 1], directions[:, 0])
    # The wrapped difference between each angle on the ring and each direction.
    differences = np.angle(np.exp(1j * (angles[:, None] - sampled[None, :])))
    nearest = np.degrees(np.abs(differences).min(axis=1))
    radii = np.array([1 - width, 1 + width])
    x = np.outer(radii, np.cos(angles))
    y = np.outer(radii, np.sin(angles))
    _shade(
        ax,
        x,
        y,
        np.tile(nearest, (2, 1)),
        CIRCLE_SCALE,
        "angle to nearest direction (degrees)",
    )


def _square_design(ax, points, size=14):
    _square(ax)
    _shade_square(ax, points)
    _scatter(ax, points, size)


def _disk_design(ax, points, size=14):
    _circle(ax)
    _shade_disk(ax, points)
    _scatter(ax, points, size)


def _circle_design(ax, directions, size=16):
    _circle(ax)
    _shade_circle(ax, directions)
    _scatter(ax, directions, size)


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


# Distinct colors for the few subspaces of a picture, one each
# Distinct, bold colors for the few subspaces of a picture, one each, in a
# fixed order checked for color-vision deficiencies; past eight, subspaces
# share one color
SUBSPACE_COLORS = [
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#eda100",
    "#e87ba4",
    "#008300",
    "#6250d6",
    "#e34948",
]
SUBSPACE_COLOR = "#1c3f66"
# Lines are shaded in gray, so the shading never competes with their colors
LINE_GAP_CMAP = LinearSegmentedColormap.from_list("line_gaps", ["white", "#8a8a8a"])
# The ring of shading just outside the unit circle, from and to these radii
LINE_RING = (1.08, 1.3)


def _shade_lines(ax, bases, scale, region="ring"):
    """Shade by the angle from each direction to the nearest of the lines
    spanned by ``bases``, in degrees, from 0 up to ``scale``: a ring just
    outside the unit circle, or the whole disk."""
    if region == "ring":
        angle = np.linspace(-np.pi, np.pi, 4 * SHADING_RESOLUTION + 1)
        radii = np.array([LINE_RING[0], LINE_RING[1]])
        x, y = np.outer(radii, np.cos(angle)), np.outer(radii, np.sin(angle))
    else:
        x, y = np.meshgrid(*[np.linspace(-1, 1, SHADING_RESOLUTION)] * 2)
    angles = np.arctan2(y, x)[..., None]
    lines = np.arctan2(bases[:, 1, 0], bases[:, 0, 0])
    # A line is the same at angles a and a + 180 degrees
    offsets = np.mod(angles - lines, np.pi)
    nearest = np.degrees(np.minimum(offsets, np.pi - offsets).min(axis=-1))
    if region != "ring":
        nearest[x**2 + y**2 > 1] = np.nan
    mesh = ax.pcolormesh(
        x, y, nearest, cmap=LINE_GAP_CMAP, vmin=0, vmax=scale,
        shading="gouraud", rasterized=True, zorder=0,
    )
    colorbar = ax.figure.colorbar(mesh, ax=ax, shrink=0.75, pad=0.03, extend="max", aspect=30)
    colorbar.set_label("angle to nearest line (degrees)")
    colorbar.outline.set_visible(False)


def _lines_with_bases(ax, bases, scale=None, region="ring"):
    """Draw lines through the origin of the plane, each in its own color,
    with its basis vector as an arrow and both points where it meets the
    unit circle as dots, over the disk shaded by the angle to the nearest
    line, up to ``scale`` degrees."""
    if scale is not None:
        _shade_lines(ax, bases, scale, region)
    # With the ring outside the circle, the lines stop at it
    reach = 1.0 if scale is not None and region == "ring" else 1.15
    _circle(ax)
    colors = SUBSPACE_COLORS if len(bases) <= len(SUBSPACE_COLORS) else [SUBSPACE_COLOR]
    for i, basis in enumerate(bases):
        u, color = basis[:, 0], colors[i % len(colors)]
        ax.plot(*np.outer([-reach, reach], u).T, color=color, lw=2, alpha=0.8)
        ax.annotate(
            "", xy=u, xytext=(0, 0),
            arrowprops={"arrowstyle": "-|>", "color": color, "lw": 3, "shrinkA": 0, "shrinkB": 0},
        )
        ax.scatter(*np.outer([-1, 1], u).T, s=70, color=color, zorder=3, edgecolor="white", linewidth=1.5)
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.35, 1.35)
    ax.set_xticks([])
    ax.set_yticks([])


def _planes_with_bases(ax, bases, arrows=True, alpha=0.25):
    """Draw planes through the origin of 3-D space as translucent disks, each
    in its own color, with their basis vectors as arrows."""
    t = np.linspace(0, 2 * np.pi, 60)
    r = np.linspace(0, 1, 2)
    radius, angle = np.meshgrid(r, t)
    for basis, color in zip(bases, SUBSPACE_COLORS, strict=False):
        a, b = basis[:, 0], basis[:, 1]
        disk = radius[..., None] * (np.cos(angle)[..., None] * a + np.sin(angle)[..., None] * b)
        ax.plot_surface(*np.moveaxis(disk, -1, 0), color=color, alpha=alpha, linewidth=0, shade=False)
        ax.plot(*(np.cos(t)[:, None] * a + np.sin(t)[:, None] * b).T, color=color, lw=1 if arrows else 2.5)
        if arrows:
            for vector in (a, b):
                ax.quiver(0, 0, 0, *vector, color=color, lw=2, arrow_length_ratio=0.15)
    _three_d_frame(ax)


def _three_d_frame(ax, view=(20, -60)):
    for set_lim in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
        set_lim(-1, 1)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_zticklabels([])
    ax.view_init(*view)


def _arrows_with_normal(ax, directions):
    """Draw 3-D directions as arrows from the origin, beside the red vector
    they are orthogonal to, in the plane it is normal to."""
    _, _, vt = np.linalg.svd(NORMAL[None, :])
    t = np.linspace(0, 2 * np.pi, 80)
    ring = np.cos(t)[:, None] * vt[1] + np.sin(t)[:, None] * vt[2]
    ax.plot(*ring.T, color="0.6", lw=1)
    ax.plot_trisurf(*np.vstack([[0, 0, 0], ring]).T, color="0.8", alpha=0.2, linewidth=0)
    for u in directions:
        ax.quiver(0, 0, 0, *u, color="C0", lw=1.5, arrow_length_ratio=0.12)
    ax.quiver(0, 0, 0, *NORMAL, color="C3", lw=2.5, arrow_length_ratio=0.15)
    _three_d_frame(ax, view=(15, -30))


def _projections(fig):
    """One dataset seen through a few random planes."""
    rng = np.random.default_rng(SEED)
    # Four tight clusters at random places in 5-D
    centers = rng.normal(size=(4, 5))
    labels = np.repeat(np.arange(4), 250)
    points = centers[labels] + 0.25 * rng.normal(size=(1000, 5))
    planes = samply.uniform(3, samply.Grassmannian(5, 2), rng=SEED)
    for i, basis in enumerate(planes):
        ax = fig.add_subplot(1, 3, i + 1)
        projected = points @ basis
        for label in range(4):
            ax.scatter(*projected[labels == label].T, s=3, color=SUBSPACE_COLORS[label])
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"plane {i + 1}", fontsize="medium")


def _closest_angle(bases):
    """The smallest angle, in degrees, between two of the subspaces: the
    largest principal angle of the closest pair."""
    cosines = [
        np.linalg.svd(a.T @ b, compute_uv=False).min()
        for i, a in enumerate(bases)
        for b in bases[i + 1 :]
    ]
    return np.degrees(np.arccos(np.clip(max(cosines), -1, 1)))


def _subspace_strategies(fig):
    """Uniform, Poisson disk and CVT on lines of the plane and planes of 3-D
    space."""
    strategies = [samply.uniform, samply.poisson_disk, samply.cvt]
    for j, strategy in enumerate(strategies):
        ax = fig.add_subplot(2, 3, j + 1)
        ax.set_aspect("equal")
        lines = strategy(12, samply.Grassmannian(2, 1), rng=SEED)
        _lines_with_bases(ax, lines, scale=15)
        ax.set_title(
            f"{strategy.__name__}: 12 lines, closest {_closest_angle(lines):.0f}°",
            fontsize="medium",
        )
        ax = fig.add_subplot(2, 3, j + 4, projection="3d")
        planes = strategy(6, samply.Grassmannian(3, 2), rng=SEED)
        _planes_with_bases(ax, planes, arrows=False, alpha=0.06)
        ax.set_axis_off()
        ax.set_title(
            f"{strategy.__name__}: 6 planes, closest {_closest_angle(planes):.0f}°",
            fontsize="medium",
        )


def _lhs_strata(ax, points, length=0.04):
    """Tick each stratum boundary along the bottom and left of the unit square.

    Each point gets a darker tick inside its stratum, so the ticks show one
    point per row and per column.
    """
    edges = np.linspace(0, 1, len(points) + 1)
    style = {"color": "0.75", "lw": 0.5, "clip_on": False}
    ax.vlines(edges, -length, 0, **style)
    ax.hlines(edges, -length, 0, **style)
    marks = {"color": "C0", "lw": 0.8, "clip_on": False}
    ax.vlines(points[:, 0], -length / 2, 0, **marks)
    ax.hlines(points[:, 1], -length / 2, 0, **marks)


# Each picture: the call, how to frame it, and its caption. ``frame`` takes the
# axes and the samples; ``three_d`` asks for 3-D axes.
# The domains every strategy is pictured on, with the frame that shades each.
def _domain_panels(count=COUNT, directions=DIRECTIONS):
    return [
        (f"Box(2): {count} points", count, samply.Box(2), _square_design),
        (f"Ball(2): {count} points", count, samply.Ball(2), _disk_design),
        (
            f"Sphere(2): {directions} directions",
            directions,
            samply.Sphere(2),
            _circle_design,
        ),
    ]


PICTURES = {
    "samply.uniform": {
        "panels": _domain_panels(),
        "caption": (
            "Uniform random points in the unit square, the unit disk and on the "
            "unit circle. The shading is the distance to the nearest point, on "
            "the same scale as every other picture of that domain: dark patches "
            "are holes."
        ),
    },
    "samply.poisson_disk": {
        "panels": _domain_panels(),
        "caption": (
            "Poisson disk sample elimination in the unit square, the unit disk "
            "and on the unit circle: random, but no two points close together. "
            "The shading is the distance to the nearest point, on the same scale "
            "as every other picture of that domain: dark patches are holes."
        ),
    },
    "samply.cvt": {
        "panels": _domain_panels(),
        "caption": (
            "Centroidal Voronoi tessellations of the unit square, the unit disk "
            "and the unit circle. The shading is the distance to the nearest "
            "point, on the same scale as every other picture of that domain: "
            "dark patches are holes."
        ),
    },
    "samply.lhs": {
        "panels": _domain_panels(),
        "caption": (
            "Latin hypercubes carried into the unit square, the unit disk and "
            "onto the unit circle. In the square each of the 64 rows and columns "
            "holds one point; the disk stratifies its area within each radius "
            "and its angle instead. The shading is the distance to the nearest "
            "point, on the same scale as every other picture of that domain: "
            "dark patches are holes."
        ),
    },
    "samply.halton": {
        "panels": _domain_panels(),
        "caption": (
            "The first points of a generalized Halton sequence, carried into the "
            "unit square, the unit disk and onto the unit circle. The shading is "
            "the distance to the nearest point, on the same scale as every other "
            "picture of that domain: dark patches are holes."
        ),
    },
    "samply.sobol": {
        "panels": _domain_panels(directions=32),
        "caption": (
            "The first points of a scrambled Sobol' sequence, carried into the "
            "unit square, the unit disk and onto the unit circle, each a power "
            "of 2. The shading is the distance to the nearest point, on the "
            "same scale as every other picture of that domain: dark patches are "
            "holes."
        ),
    },
    "samply.latinized_cvt": {
        "call": lambda f: f(COUNT, samply.Box(2), rng=SEED),
        "frame": lambda ax, x: (_square_design(ax, x), _lhs_strata(ax, x)),
        "caption": (
            f"A {COUNT}-point Latinized centroidal Voronoi tessellation of Box(2): "
            "spread apart like a CVT, with each of the "
            f"{COUNT} rows and columns (ticked along the edges) holding exactly "
            "one point. The shading is the distance to the nearest point, on the "
            "same scale as every other picture of the square."
        ),
    },
    "samply.grid": {
        "call": lambda f: f(samply.Box(2), per_axis=8),
        "frame": _square_design,
        "caption": (
            "grid(Box(2), per_axis=8): 64 points on a regular grid over the unit "
            "square. The shading is the distance to the nearest point, on the "
            "same scale as every other picture of the square."
        ),
    },
    "samply.Grassmannian": {
        "call": lambda f: samply.uniform(6, f(2, 1), rng=SEED),
        "frame": lambda ax, x: _lines_with_bases(ax, x, scale=30),
        "caption": (
            "uniform(6, Grassmannian(2, 1)): six random lines through the origin "
            "of the plane, each in its own color. A sample is the whole line: the "
            "arrow is the basis vector returned for it, and both dots where the "
            "line meets the circle belong to that one sample, since the opposite "
            "vector spans the same line. The gray ring is shaded by the angle from "
            "each direction to the nearest line: dark arcs are gaps between lines."
        ),
    },
    "samply.Ball.orthogonal_to": {
        "call": lambda f: samply.uniform(400, samply.Ball(3).orthogonal_to(NORMAL), rng=SEED),
        "frame": _with_normal,
        "three_d": True,
        "caption": (
            "uniform(400, Ball(3).orthogonal_to(v)): points of the unit ball of the "
            "plane orthogonal to the red vector v, a flat disk."
        ),
    },
    "samply.Sphere.orthogonal_to": {
        "call": lambda f: samply.cvt(12, samply.Sphere(3).orthogonal_to(NORMAL), rng=SEED),
        "frame": _arrows_with_normal,
        "three_d": True,
        "caption": (
            "cvt(12, Sphere(3).orthogonal_to(v)): twelve evenly spaced directions "
            "orthogonal to the red vector v, all in the plane it is normal to."
        ),
    },
    "samply.ball.uniform": {
        "call": lambda f: f(COUNT, 2),
        "frame": _disk_design,
        "caption": (
            f"{COUNT} points spread evenly over the unit disk. "
            + SHADING_NOTE.format(module="ball")
        ),
    },
    "samply.ball.cvt": {
        "call": lambda f: f(COUNT, 2),
        "frame": _disk_design,
        "caption": (
            f"{COUNT} points in the unit disk, placed by a centroidal Voronoi "
            "tessellation of the disk."
            + " "
            + SHADING_NOTE.format(module="ball")
        ),
    },
    "samply.ball.poisson_disk": {
        "call": lambda f: f(COUNT, 2),
        "frame": _disk_design,
        "caption": (
            f"{COUNT} points in the unit disk from Poisson disk sample elimination: "
            "random, but no two of them close together."
            + " "
            + SHADING_NOTE.format(module="ball")
        ),
    },
    "samply.ball.sobol": {
        "call": lambda f: f(COUNT, 2),
        "frame": _disk_design,
        "caption": (
            f"The first {COUNT} points of a scrambled Sobol' sequence, mapped into "
            "the unit disk by radius and angle."
            + " "
            + SHADING_NOTE.format(module="ball")
        ),
    },
    "samply.directional.uniform": {
        "call": lambda f: f(DIRECTIONS, 2),
        "frame": _circle_design,
        "caption": (
            f"{DIRECTIONS} random directions in 2-D, as points on the unit circle. "
            "The ring's shading is the angle to the nearest direction, on one "
            "scale for every directional picture: dark arcs are gaps."
        ),
    },
    "samply.directional.cvt": {
        "call": lambda f: f(DIRECTIONS, 2),
        "frame": _circle_design,
        "caption": (
            f"{DIRECTIONS} directions in 2-D on the unit circle, placed by a "
            "centroidal Voronoi tessellation of the circle. The ring's shading is "
            "the angle to the nearest direction, on one scale for every "
            "directional picture: dark arcs are gaps."
        ),
    },
    "samply.directional.poisson_disk": {
        "call": lambda f: f(DIRECTIONS, 2),
        "frame": _circle_design,
        "caption": (
            f"{DIRECTIONS} directions in 2-D on the unit circle from Poisson disk "
            "sample elimination: random, but no two of them close together. The "
            "ring's shading is the angle to the nearest direction, on one scale "
            "for every directional picture: dark arcs are gaps."
        ),
    },
    "samply.hypercube.uniform": {
        "call": lambda f: f(COUNT, 2),
        "frame": _square_design,
        "caption": (
            f"{COUNT} uniform random points in the unit square. "
            + SHADING_NOTE.format(module="hypercube")
        ),
    },
    "samply.hypercube.grid": {
        "call": lambda f: f(COUNT, 2),
        "frame": _square_design,
        "caption": (
            f"{COUNT} points on a regular 8 by 8 grid over the unit square. "
            + SHADING_NOTE.format(module="hypercube")
        ),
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
        "call": lambda f: f(COUNT, 2),
        "frame": _square_design,
        "caption": (
            f"{COUNT} points in the unit square, placed by a centroidal Voronoi "
            "tessellation. " + SHADING_NOTE.format(module="hypercube")
        ),
    },
    "samply.hypercube.latinized_cvt": {
        "call": lambda f: f(COUNT, 2),
        "frame": lambda ax, x: (_square_design(ax, x), _lhs_strata(ax, x)),
        "caption": (
            f"A {COUNT}-point Latinized centroidal Voronoi tessellation in the "
            "unit square: spread apart like a CVT, with each of the "
            f"{COUNT} rows and columns (ticked along the edges) holding exactly "
            "one point. " + SHADING_NOTE.format(module="hypercube")
        ),
    },
    "samply.hypercube.lhs": {
        "call": lambda f: f(COUNT, 2),
        "frame": lambda ax, x: (_square_design(ax, x), _lhs_strata(ax, x)),
        "caption": (
            f"A {COUNT}-point Latin hypercube in the unit square: each of the "
            f"{COUNT} rows and columns (ticked along the edges) holds exactly one "
            "point. " + SHADING_NOTE.format(module="hypercube")
        ),
    },
    "samply.hypercube.halton": {
        "call": lambda f: f(COUNT, 2),
        "frame": _square_design,
        "caption": (
            f"The first {COUNT} points of a generalized Halton sequence in the "
            "unit square, a low-discrepancy cover with no clumps or gaps. "
            + SHADING_NOTE.format(module="hypercube")
        ),
    },
    "samply.hypercube.sobol": {
        "call": lambda f: f(COUNT, 2),
        "frame": _square_design,
        "caption": (
            f"The first {COUNT} points of a scrambled Sobol' sequence in the unit "
            "square, a low-discrepancy cover with no clumps or gaps. "
            + SHADING_NOTE.format(module="hypercube")
        ),
    },
    "samply.hypercube.poisson_disk": {
        "call": lambda f: f(COUNT, 2),
        "frame": _square_design,
        "caption": (
            f"{COUNT} points in the unit square from Poisson disk sample "
            "elimination: random, but no two of them close together. "
            + SHADING_NOTE.format(module="hypercube")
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
    "samply.datasets.normal": {
        "call": lambda f: f(300, 2, rng=SEED),
        "frame": lambda ax, x: (_square(ax), _scatter(ax, x)),
        "caption": (
            "300 points from a normal distribution centered in the unit square, "
            "clipped to its edges."
        ),
    },
    "samply.datasets.multimodal": {
        "call": lambda f: f(600, 2, rng=SEED),
        "frame": lambda ax, x: (_square(ax), _scatter(ax, x, 6)),
        "caption": (
            "600 points from the default mixture of three normal distributions "
            "on the diagonal of the unit square."
        ),
    },
    "samply.datasets.shell": {
        "call": lambda f: f(600, 2, rng=SEED),
        "frame": lambda ax, x: (_square(ax), _scatter(ax, x, 6)),
        "caption": "600 points in a 2-D shell (an annulus) inside the unit square.",
    },
    "samply.datasets.concentric_shells": {
        "call": lambda f: f(600, 2, rng=SEED),
        "frame": lambda ax, x: (_square(ax), _scatter(ax, x, 6)),
        "caption": "600 points in two concentric 2-D shells, the default.",
    },
    "samply.datasets.cross": {
        "call": lambda f: f(600, 2, rng=SEED),
        "frame": lambda ax, x: (_square(ax), _scatter(ax, x, 6)),
        "caption": "600 points along the two crossing diagonals of the unit square.",
    },
    "samply.datasets.curve": {
        "call": lambda f: f(600, 2, rng=SEED),
        "frame": lambda ax, x: (_square(ax), _scatter(ax, x, 6)),
        "caption": "600 points scattered about a sine-shaped curve in the unit square.",
    },
    "samply.datasets.stripes": {
        "call": lambda f: f(600, 2, rng=SEED),
        "frame": lambda ax, x: (_square(ax), _scatter(ax, x, 6)),
        "caption": "600 points in three parallel diagonal stripes in the unit square.",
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


def _shell_radii(fig, shell=samply.shape.shell):
    _radial_histograms(
        fig.add_subplot(),
        lambda n, d: shell(n, d) - 0.5,
        lambda r, d: _shell_density(r, d, 0.5, 1.0),
        (2, 5, 20),
        radius=0.5,
    )


def _concentric_shell_radii(fig, concentric_shells=samply.shape.concentric_shells):
    # The defaults: two shells, each 1 / 2.8 of the radius wide, with a gap
    # 0.4 times that width at the center and between the shells.
    width = 1 / 2.8
    gap = 0.4 * width
    shells = [(gap, gap + width), (2 * gap + width, 1.0)]
    _radial_histograms(
        fig.add_subplot(),
        lambda n, d: concentric_shells(n, d) - 0.5,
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


LHS_COUNT = 10
LHS_DIMENSIONS = 6


def _lhs_projections(fig, lhs=samply.hypercube.lhs):
    """Show each coordinate of a higher-dimensional Latin hypercube."""
    ax = fig.add_subplot()
    x = lhs(LHS_COUNT, LHS_DIMENSIONS)
    for t in np.linspace(0, 1, LHS_COUNT + 1):
        ax.axvline(t, color="0.75", lw=0.6, zorder=0)
    for j in range(LHS_DIMENSIONS):
        ax.scatter(x[:, j], np.full(LHS_COUNT, j + 1), s=30, color="C0")
    ax.set_xlim(0, 1)
    ax.set_ylim(LHS_DIMENSIONS + 0.5, 0.5)
    ax.set_yticks(range(1, LHS_DIMENSIONS + 1))
    ax.set_xlabel("coordinate value")
    ax.set_ylabel("dimension")


HALTON_DIMENSIONS = 20


def _halton_projections(fig, halton=samply.hypercube.halton, name="hypercube.halton"):
    """Compare the last two coordinates of plain and generalized Halton points."""
    plain = qmc.Halton(HALTON_DIMENSIONS, scramble=False).random(300)
    generalized = halton(300, HALTON_DIMENSIONS)
    for i, (title, x) in enumerate(
        (("plain Halton", plain), (f"samply.{name}", generalized))
    ):
        ax = fig.add_subplot(1, 2, i + 1)
        _square(ax)
        _scatter(ax, x[:, -2:])
        ax.set_aspect("equal")
        ax.set_title(title, fontsize="medium")
        ax.set_xlabel(f"dimension {HALTON_DIMENSIONS - 1}")
        ax.set_ylabel(f"dimension {HALTON_DIMENSIONS}")


HISTOGRAM_NOTE = (
    " Each solid histogram is the sample and the dashed curve of the same color "
    "is the exact density: when the sampler is right, the two match up to "
    "random noise."
)

# Each supporting plot: a function that draws it on the figure, the figure size
# if not the default, and its caption.
SUPPORTING = {
    "samply.Grassmannian": [
        {
        "draw": lambda fig: _planes_with_bases(
            fig.add_subplot(projection="3d"),
            samply.uniform(4, samply.Grassmannian(3, 2), rng=SEED),
        ),
        "figsize": (5, 5),
        "caption": (
            "uniform(4, Grassmannian(3, 2)): four random planes through the origin "
            "of 3-D space, each a translucent disk with its two returned basis "
            "vectors as arrows. Rotating the arrows within their plane gives the "
            "same sample: only the plane matters."
        ),
    },
        {
        "draw": _projections,
        "figsize": (10, 3.6),
        "caption": (
            "What subspaces are for: one 5-D dataset of four clusters, projected "
            "onto three random planes from uniform(3, Grassmannian(5, 2)). Each "
            "plane gives a different view of the same points: clusters that "
            "overlap in one view separate in another."
        ),
    },
        {
        "draw": _subspace_strategies,
        "figsize": (11, 7.6),
        "caption": (
            "uniform, poisson_disk and cvt on 12 lines of the plane (top) and 6 "
            "planes of 3-D space (bottom), each titled with the angle between its "
            "closest pair, and ringed in gray by the angle to the nearest line, on "
            "one scale: dark arcs are gaps. Random subspaces bunch up; Poisson disk sample "
            "elimination keeps them apart, and a CVT spreads them nearly as far "
            "apart as possible: at best, 12 lines are 15 degrees apart and 6 "
            "planes 63 degrees apart, their normals pointing to the corners of an "
            "icosahedron."
        ),
        },
    ],
    "samply.lhs": {
        "draw": lambda fig: _lhs_projections(
            fig, lambda n, d: samply.lhs(n, samply.Box(d), rng=SEED)
        ),
        "caption": (
            f"Every coordinate of a {LHS_COUNT}-point Latin hypercube in "
            f"Box({LHS_DIMENSIONS}): in each dimension, each of the {LHS_COUNT} "
            "strata holds exactly one point. Each row is one dimension and the "
            "gray lines bound the strata: a correct Latin hypercube has exactly "
            "one point between each pair of neighboring lines in every row."
        ),
    },
    "samply.halton": {
        "draw": lambda fig: _halton_projections(
            fig, lambda n, d: samply.halton(n, samply.Box(d), rng=SEED), "halton"
        ),
        "figsize": (8, 4),
        "caption": (
            f"The last two coordinates of the first 300 points in "
            f"Box({HALTON_DIMENSIONS}). The plain Halton sequence uses large, "
            "nearby prime bases there and falls on a few parallel lines; the "
            "generalized sequence's digit permutations break up those lines. A "
            "good projection fills the square evenly, with no lines, stripes or "
            "empty bands."
        ),
    },
    "samply.ball.uniform": {
        "draw": _ball_radii,
        "caption": (
            "Distances from the center of 4000 points in 2, 5 and 20 dimensions. "
            "Uniform in volume means a density proportional to the (d - 1)th power "
            "of the distance, so in higher dimensions nearly every point lies close "
            "to the surface." + HISTOGRAM_NOTE
        ),
    },
    "samply.datasets.shell": {
        "draw": lambda fig: _shell_radii(
            fig, lambda n, d: samply.datasets.shell(n, d, rng=SEED)
        ),
        "caption": (
            "Distances from the center of 4000 points in 2, 5 and 20 dimensions. "
            "Uniform in volume, the points crowd toward the outer radius as the "
            "dimension grows." + HISTOGRAM_NOTE
        ),
    },
    "samply.datasets.concentric_shells": {
        "draw": lambda fig: _concentric_shell_radii(
            fig, lambda n, d: samply.datasets.concentric_shells(n, d, rng=SEED)
        ),
        "caption": (
            "Distances from the center of 4000 points in 2, 5 and 20 dimensions. "
            "Each shell gets half of the points, so the thinner inner shell is "
            "denser, and within each shell the points crowd toward its outer "
            "radius as the dimension grows." + HISTOGRAM_NOTE
        ),
    },
    "samply.shape.shell": {
        "draw": _shell_radii,
        "caption": (
            "Distances from the center of 4000 points in 2, 5 and 20 dimensions. "
            "Uniform in volume, the points crowd toward the outer radius as the "
            "dimension grows." + HISTOGRAM_NOTE
        ),
    },
    "samply.shape.concentric_shells": {
        "draw": _concentric_shell_radii,
        "caption": (
            "Distances from the center of 4000 points in 2, 5 and 20 dimensions. "
            "Each shell gets half of the points, so the thinner inner shell is "
            "denser, and within each shell the points crowd toward its outer "
            "radius as the dimension grows." + HISTOGRAM_NOTE
        ),
    },
    "samply.directional.uniform": {
        "draw": _pairwise_angles,
        "caption": (
            "Angles between every pair of 300 random directions in 2, 3, 10 and "
            "50 dimensions. In 2-D every angle is equally likely; in higher "
            "dimensions random directions are almost always nearly orthogonal."
            + HISTOGRAM_NOTE
        ),
    },
    "samply.hypercube.lhs": {
        "draw": _lhs_projections,
        "caption": (
            f"Every coordinate of a {LHS_COUNT}-point Latin hypercube in "
            f"{LHS_DIMENSIONS}-D: in each dimension, each of the {LHS_COUNT} "
            "strata holds exactly one point. Each row is one dimension and the "
            "gray lines bound the strata: a correct Latin hypercube has exactly "
            "one point between each pair of neighboring lines in every row."
        ),
    },
    "samply.hypercube.halton": {
        "draw": _halton_projections,
        "figsize": (8, 4),
        "caption": (
            f"The last two coordinates of the first 300 points in "
            f"{HALTON_DIMENSIONS}-D. The plain Halton sequence uses large, "
            "nearby prime bases there and falls on a few parallel lines; the "
            "generalized sequence's digit permutations break up those lines. A "
            "good projection fills the square evenly, with no lines, stripes or "
            "empty bands."
        ),
    },
}


def _resolve(name):
    """The object with the fully qualified ``name``, such as a function, a
    class or a method."""
    parts = name.split(".")
    for split in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:split]))
        except ModuleNotFoundError:
            continue
        for part in parts[split:]:
            obj = getattr(obj, part)
        return obj
    raise ImportError(name)


def _supporting(name):
    """The supporting plots for ``name``, as a list."""
    entries = SUPPORTING.get(name, [])
    return entries if isinstance(entries, list) else [entries]


def draw(name):
    """Draw the picture for the sampler with the fully qualified ``name``."""
    func = _resolve(name)
    picture = PICTURES[name]
    if "panels" in picture:
        _draw_panels(func, picture["panels"])
        return
    np.random.seed(SEED)
    samples = picture["call"](func)
    fig = plt.figure(figsize=(4, 4))
    if picture.get("three_d"):
        ax = fig.add_subplot(projection="3d")
    else:
        ax = fig.add_subplot()
        ax.set_aspect("equal")
    picture["frame"](ax, samples)
    if len(fig.axes) > 1:
        # Widen the figure for the colorbar, so the domain keeps its size.
        fig.set_size_inches(4.8, 4)
    fig.tight_layout()


def _draw_panels(strategy, panels):
    """Draw ``strategy`` on each domain of ``panels``, side by side.

    ``panels`` is a list of ``(title, count, domain, frame)``; each panel's
    points come from the same seed.
    """
    fig, axes = plt.subplots(1, len(panels), figsize=(4.8 * len(panels), 4))
    for ax, (title, count, domain, frame) in zip(axes, panels, strict=True):
        ax.set_aspect("equal")
        frame(ax, strategy(count, domain, rng=SEED))
        ax.set_title(title)
    fig.tight_layout()


def draw_supporting(name, index=0):
    """Draw the ``index``-th supporting plot for the sampler with the fully
    qualified ``name``."""
    supporting = _supporting(name)[index]
    np.random.seed(SEED)
    fig = plt.figure(figsize=supporting.get("figsize", (6, 4)))
    supporting["draw"](fig)
    fig.tight_layout()


def add_picture(app, what, name, obj, options, lines):
    """Append a plot of the sampler to its docstring."""
    if what not in ("function", "class", "method") or not name.startswith("samply."):
        return
    if name in NOT_SAMPLERS:
        return
    # autodoc also reads imported members, which get their picture (if any)
    # where they are defined.
    if what == "function" and obj.__module__ != name.rpartition(".")[0]:
        if name.count(".") > 1:
            return
    if name not in PICTURES:
        # Every sampler has a picture; classes and methods may
        if what == "function":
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
    for index, supporting in enumerate(_supporting(name)):
        lines.extend(
            [
                ".. plot::",
                f"   :caption: {supporting['caption']}",
                "",
                "   from sampler_pictures import draw_supporting",
                f"   draw_supporting({name!r}, {index})",
                "",
            ]
        )


def setup(app):
    app.setup_extension("matplotlib.sphinxext.plot_directive")
    app.connect("autodoc-process-docstring", add_picture)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
