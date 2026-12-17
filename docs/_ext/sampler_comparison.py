"""Draw the figures that compare samply's samplers across dimensions.

``docs/choosing.rst`` calls these from ``plot`` directives, so the figures are
drawn during the docs build and always show the code as it is.
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import qmc
from scipy.spatial import cKDTree

import samply
from validation_plots import STYLE

DIMENSIONS = [2, 3, 5, 10, 20]
SEEDS = range(3)
BOX_COUNT = 256
BALL_COUNT = 256
SPHERE_COUNT = 128
PROBES = 20000

# Every strategy that works on each domain; latinized_cvt needs a box
STRATEGIES = {
    name: getattr(samply, name)
    for name in ["uniform", "lhs", "halton", "sobol", "poisson_disk", "cvt"]
}
BOX = {**STRATEGIES, "latinized_cvt": samply.latinized_cvt}
BALL = STRATEGIES
SPHERE = STRATEGIES


def _sample(sampler, count, domain, seed):
    return sampler(count, domain, rng=seed)


def _largest_gap(points, probes):
    """The farthest any probe is from its nearest point."""
    return cKDTree(points).query(probes)[0].max()


def _box_measures(points, seed):
    probes = np.random.default_rng([1, seed]).uniform(size=(PROBES, points.shape[1]))
    return qmc.discrepancy(points), pdist(points).min(), _largest_gap(points, probes)


def _ball_measures(points, seed):
    probes = samply.Ball(points.shape[1]).uniform(PROBES, np.random.default_rng([3, seed]))
    return pdist(points).min(), _largest_gap(points, probes)


def _angle(chord):
    """The angle, in degrees, between unit vectors a ``chord`` apart."""
    return np.degrees(2 * np.arcsin(np.minimum(chord / 2, 1)))


def _sphere_measures(points, seed):
    probes = np.random.default_rng([2, seed]).normal(size=(PROBES, points.shape[1]))
    probes /= np.linalg.norm(probes, axis=1, keepdims=True)
    return _angle(pdist(points).min()), _angle(_largest_gap(points, probes))


def _average(samplers, count, domain, measures):
    return {
        (name, d): np.mean(
            [measures(_sample(sampler, count, domain(d), seed), seed) for seed in SEEDS],
            axis=0,
        )
        for name, sampler in samplers.items()
        for d in DIMENSIONS
    }


def _dimension_axis(ax):
    ax.set_xscale("log")
    ax.set_xticks(DIMENSIONS, [str(d) for d in DIMENSIONS])
    ax.minorticks_off()
    ax.set_xlabel("dimension")


# Uniform random points are the baseline every design is read against, so they
# are drawn as a dashed gray reference rather than as one more colored series.
REFERENCE = {"color": "0.4", "ls": "--", "lw": 1.2, "zorder": 3}


def _plot_designs(ax, samplers, values):
    """Plot each sampler's ``values(name)`` over the dimensions, in a fixed color."""
    for name in samplers:
        if name == "uniform":
            continue
        ax.plot(DIMENSIONS, values(name), label=name, ms=5, lw=1.8, **STYLE[name])


def _legend(fig, axes):
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside right center")


def box():
    """Compare the strategies in a box with uniform random points."""
    results = _average(BOX, BOX_COUNT, samply.Box, _box_measures)
    titles = [
        "Discrepancy\n(lower is more even)",
        "Closest pair\n(higher is fewer clumps)",
        "Largest empty gap\n(lower is fewer holes)",
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for k, (ax, title) in enumerate(zip(axes, titles, strict=True)):
        ax.axhline(1, label="uniform", **REFERENCE)
        _plot_designs(
            ax,
            BOX,
            lambda name, k=k: [
                results[name, d][k] / results["uniform", d][k] for d in DIMENSIONS
            ],
        )
        _dimension_axis(ax)
        ax.set_title(title, fontsize="medium")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("relative to uniform random points")
    _legend(fig, axes)


def ball():
    """Compare the strategies in a ball with uniform random points."""
    results = _average(BALL, BALL_COUNT, samply.Ball, _ball_measures)
    titles = [
        "Closest pair\n(higher is fewer clumps)",
        "Largest empty gap\n(lower is fewer holes)",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for k, (ax, title) in enumerate(zip(axes, titles, strict=True)):
        ax.axhline(1, label="uniform", **REFERENCE)
        _plot_designs(
            ax,
            BALL,
            lambda name, k=k: [
                results[name, d][k] / results["uniform", d][k] for d in DIMENSIONS
            ],
        )
        _dimension_axis(ax)
        ax.set_title(title, fontsize="medium")
    axes[0].set_ylabel("relative to uniform random points")
    _legend(fig, axes)


def sphere():
    """Compare the strategies on the sphere of directions with random ones."""
    results = _average(SPHERE, SPHERE_COUNT, samply.Sphere, _sphere_measures)
    titles = [
        "Smallest angle between two directions\n(higher is fewer clumps)",
        "Largest angle to the nearest direction\n(lower is fewer holes)",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for k, (ax, title) in enumerate(zip(axes, titles, strict=True)):
        ax.plot(
            DIMENSIONS,
            [results["uniform", d][k] for d in DIMENSIONS],
            label="uniform",
            **REFERENCE,
        )
        _plot_designs(
            ax,
            SPHERE,
            lambda name, k=k: [results[name, d][k] for d in DIMENSIONS],
        )
        _dimension_axis(ax)
        ax.set_title(title, fontsize="medium")
        ax.set_ylim(0, 95)
    axes[0].set_ylabel("degrees")
    _legend(fig, axes)
