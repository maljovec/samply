"""Draw the figures that compare samply's samplers across dimensions.

``docs/choosing.rst`` calls these from ``plot`` directives, so the figures are
drawn during the docs build and always show the code as it is.
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import qmc
from sklearn.neighbors import NearestNeighbors

import samply

DIMENSIONS = [2, 3, 5, 10, 20]
SEEDS = range(3)
HYPERCUBE_COUNT = 256
DIRECTIONAL_COUNT = 100
PROBES = 20000

HYPERCUBE = {
    "uniform": samply.hypercube.uniform,
    "lhs": samply.hypercube.lhs,
    "halton": samply.hypercube.halton,
    "sobol": samply.hypercube.sobol,
    "cvt": samply.hypercube.cvt,
    "latinized_cvt": samply.hypercube.latinized_cvt,
    "poisson_disk": samply.hypercube.poisson_disk,
}

DIRECTIONAL = {
    "uniform": samply.directional.uniform,
    "cvt": samply.directional.cvt,
    "poisson_disk": samply.directional.poisson_disk,
}


def _sample(name, sampler, count, dimensionality, seed):
    np.random.seed(seed)
    if name in ("halton", "sobol"):
        return sampler(count, dimensionality, seed=seed)
    return sampler(count, dimensionality)


def _largest_gap(points, probes):
    """The farthest any probe is from its nearest point."""
    nn = NearestNeighbors(n_neighbors=1).fit(points)
    return nn.kneighbors(probes)[0].max()


def _hypercube_measures(points, seed):
    probes = np.random.default_rng([1, seed]).uniform(size=(PROBES, points.shape[1]))
    return qmc.discrepancy(points), pdist(points).min(), _largest_gap(points, probes)


def _angle(chord):
    """The angle, in degrees, between unit vectors a ``chord`` apart."""
    return np.degrees(2 * np.arcsin(np.minimum(chord / 2, 1)))


def _directional_measures(points, seed):
    probes = np.random.default_rng([2, seed]).normal(size=(PROBES, points.shape[1]))
    probes /= np.linalg.norm(probes, axis=1, keepdims=True)
    return _angle(pdist(points).min()), _angle(_largest_gap(points, probes))


def _average(samplers, count, measures):
    return {
        (name, d): np.mean(
            [
                measures(_sample(name, sampler, count, d, seed), seed)
                for seed in SEEDS
            ],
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


def hypercube():
    """Compare the hypercube designs with uniform random points."""
    results = _average(HYPERCUBE, HYPERCUBE_COUNT, _hypercube_measures)
    titles = [
        "Discrepancy\n(lower is more even)",
        "Closest pair\n(higher is fewer clumps)",
        "Largest empty gap\n(lower is fewer holes)",
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for k, (ax, title) in enumerate(zip(axes, titles, strict=True)):
        for name in HYPERCUBE:
            ratios = [
                results[name, d][k] / results["uniform", d][k] for d in DIMENSIONS
            ]
            ax.plot(DIMENSIONS, ratios, "o-", label=name)
        _dimension_axis(ax)
        ax.set_title(title, fontsize="medium")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("relative to uniform random points")
    axes[0].legend()
    fig.tight_layout()


def directional():
    """Compare evenly spread directions with random ones."""
    results = _average(DIRECTIONAL, DIRECTIONAL_COUNT, _directional_measures)
    titles = [
        "Smallest angle between two directions\n(higher is fewer clumps)",
        "Largest angle to the nearest direction\n(lower is fewer holes)",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for k, (ax, title) in enumerate(zip(axes, titles, strict=True)):
        for name in DIRECTIONAL:
            angles = [results[name, d][k] for d in DIMENSIONS]
            ax.plot(DIMENSIONS, angles, "o-", label=name)
        _dimension_axis(ax)
        ax.set_title(title, fontsize="medium")
        ax.set_ylim(0, 95)
    axes[0].set_ylabel("degrees")
    axes[0].legend()
    fig.tight_layout()
