"""Measure every strategy on every domain, by dimension, for the validation page.

Run from the repository root, with samply installed from this tree (so the
version recorded is the code measured), to refresh
``docs/validation/results.json``:

    python docs/validation/measure.py [DOMAIN ...] [--strategies NAME,...]

Naming domains, such as ``Torus``, or strategies, such as ``poisson_disk``,
measures only those and keeps the saved results for the rest.

It takes several minutes, so the docs build reads the saved results rather
than measuring again. Each measurement is averaged over many seeds:

- ``smooth`` and ``region``: the root mean square error of estimating an
  integral by the mean over the points, for a smooth function, ``exp(2 v .
  x)``, and for the indicator of a region holding a quarter of the domain (a
  cap ``v . x > t`` of a ball or sphere, a corner of a box), with ``v`` a
  random unit vector for each seed. Both integrals are known exactly. On the
  Grassmannian, the same function and region are of ``q = |B^T v|^2``, the
  squared length of ``v`` projected onto a subspace with orthonormal basis
  ``B``, which is Beta(k / 2, (d - k) / 2) for uniform subspaces of rank
  ``k``: the region is ``q`` above its upper quartile, and the mean of
  ``exp(2 q)`` is the confluent hypergeometric function 1F1(k / 2; d / 2; 2).
- ``drift``: the largest Kolmogorov-Smirnov distance between the points'
  projections (onto every axis and a few random directions, and the radius of
  a ball; ``q`` for the same directions on the Grassmannian) and their exact
  laws for uniform points. It measures how far a
  strategy's points are from uniform, such as a CVT pulling away from a
  boundary.
- ``nearest`` and ``closest``: the mean distance from a point to its nearest
  neighbor, and the smallest distance between two points (on the
  Grassmannian, the chordal distance between subspaces).
- ``discrepancy``: the centered L2 discrepancy of points in a box.
"""

import json
import math
import multiprocessing
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import scipy
from scipy import special, stats
from scipy.spatial import cKDTree

import samply

RESULTS = Path(__file__).with_name("results.json")
DIMENSIONS = [2, 5, 10, 20, 50]
COUNT = 256
SEEDS = 50
# How the error shrinks as the number of points grows, in one dimension
CONVERGENCE_DIMENSION = 10
CONVERGENCE_COUNTS = [64, 256, 1024, 4096]
CONVERGENCE_SEEDS = 30
# CVT costs too much to run at the largest counts many times over
SLOW = {"cvt": 1024, "latinized_cvt": 1024, "poisson_disk": 1024}
RANDOM_DIRECTIONS = 5

STRATEGIES = {
    "uniform": samply.uniform,
    "lhs": samply.lhs,
    "halton": samply.halton,
    "sobol": samply.sobol,
    "poisson_disk": samply.poisson_disk,
    "cvt": samply.cvt,
    "latinized_cvt": samply.latinized_cvt,
}
DOMAINS = {
    "Box": samply.Box,
    "Ball": samply.Ball,
    "Sphere": samply.Sphere,
    # The periodic box: Poisson disk and CVT without a boundary
    "Torus": lambda d: samply.Box(d, periodic=True),
    "Grassmannian": lambda d: samply.Grassmannian(d, RANKS[d]),
}
# The torus is measured only to compare these with random points; the
# Grassmannian has no map from the hypercube, so these are all that apply
SPACING_STRATEGIES = {"uniform", "poisson_disk", "cvt"}
# The rank of the subspaces measured in each dimension, as in the tests
RANKS = {2: 1, 5: 2, 10: 3, 20: 5, 50: 10}
# The Grassmannian's embedding has d * d coordinates, so spacing subspaces of
# 50-dimensional space apart takes minutes per seed (256 subspaces of
# Gr(50, 10): about 15 minutes for Poisson disk, 2 for CVT); these stop at 20
GRASSMANNIAN_LARGEST = {"poisson_disk": 20, "cvt": 20}


def _beta_parameter(kind, d):
    """``(1 + v . x) / 2`` is Beta(a, a) for uniform points of these domains."""
    return (d + 1) / 2 if kind == "Ball" else (d - 1) / 2


def _grassmannian_law(d):
    """``q = |B^T v|^2`` is Beta(k / 2, (d - k) / 2) for uniform subspaces."""
    return stats.beta(RANKS[d] / 2, (d - RANKS[d]) / 2)


def _projected(points, v):
    """``q = |B^T v|^2`` for each basis ``B``."""
    return np.sum((points.swapaxes(1, 2) @ v) ** 2, axis=1)


def _smooth(kind, points, v):
    """``exp(2 v . x)``, or ``exp(2 q)`` on the Grassmannian, at each point."""
    if kind == "Grassmannian":
        return np.exp(2 * _projected(points, v))
    return np.exp(2 * points @ v)


def _smooth_exact(kind, d, v):
    """The mean of ``exp(2 v . x)`` (``exp(2 q)``) over uniform points."""
    if kind == "Grassmannian":
        # The moment generating function of Beta(a, b) at 2: 1F1(a; a + b; 2)
        return float(special.hyp1f1(RANKS[d] / 2, d / 2, 2))
    if kind in ("Box", "Torus"):
        a = 2 * v
        return float(np.prod(np.where(a == 0, 1, np.expm1(a) / np.where(a == 0, 1, a))))
    # Over a sphere or ball, the mean depends only on |v| = 1: a Bessel function
    order = d / 2 - 1 if kind == "Sphere" else d / 2
    # Gamma(order + 1) * I_order(2), in logs to stay finite in high dimensions
    return float(math.exp(special.gammaln(order + 1) + 2 + math.log(special.ive(order, 2))))


def _region(kind, d, v, points):
    """Which points lie in a region holding a quarter of the domain."""
    if kind in ("Box", "Torus"):
        return np.all(points < 0.25 ** (1 / d), axis=1)
    if kind == "Grassmannian":
        return _projected(points, v) > _grassmannian_law(d).ppf(0.75)
    a = _beta_parameter(kind, d)
    threshold = 2 * stats.beta(a, a).ppf(0.75) - 1
    return points @ v > threshold


def _drift(kind, d, points, directions):
    if kind in ("Box", "Torus"):
        return max(stats.kstest(c, "uniform").statistic for c in points.T)
    if kind == "Grassmannian":
        cdf = _grassmannian_law(d).cdf
        return max(stats.kstest(_projected(points, u), cdf).statistic for u in directions)
    law = stats.beta(*[_beta_parameter(kind, d)] * 2)
    distances = [stats.kstest((1 + points @ u) / 2, law.cdf).statistic for u in directions]
    if kind == "Ball":
        radii = np.linalg.norm(points, axis=1)
        distances.append(stats.kstest(radii**d, "uniform").statistic)
    return max(distances)


def _measure(task):
    name, kind, d, count, seeds = task
    strategy, domain = STRATEGIES[name], DOMAINS[kind](d)
    rows = {key: [] for key in ["smooth", "region", "drift", "nearest", "closest"]}
    if kind in ("Box", "Torus"):
        rows["discrepancy"] = []
    started = time.perf_counter()
    for seed in range(seeds):
        generator = np.random.default_rng(10_000 + seed)
        v = generator.normal(size=d)
        v /= np.linalg.norm(v)
        directions = np.vstack([np.eye(d), generator.normal(size=(RANDOM_DIRECTIONS, d))])
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            points = strategy(count, domain, rng=seed)
        rows["smooth"].append(np.mean(_smooth(kind, points, v)) - _smooth_exact(kind, d, v))
        rows["region"].append(np.mean(_region(kind, d, v, points)) - 0.25)
        rows["drift"].append(_drift(kind, d, points, directions))
        # Subspaces are compared by the chordal distance, which their
        # embedding gives as straight-line distance
        embedded = domain.embed(points) if kind == "Grassmannian" else points
        tree = cKDTree(embedded, boxsize=1 if kind == "Torus" else None)
        rows["nearest"].append(tree.query(embedded, 2)[0][:, 1].mean())
        rows["closest"].append(tree.query(embedded, 2)[0][:, 1].min())
        if kind in ("Box", "Torus"):
            rows["discrepancy"].append(stats.qmc.discrepancy(points, method="CD"))
    summary = {
        "strategy": name,
        "domain": kind,
        "dimension": d,
        "count": count,
        "seeds": seeds,
        "seconds": (time.perf_counter() - started) / seeds,
    }
    for key, values in rows.items():
        values = np.asarray(values)
        # Errors are summarized by their root mean square, the rest by means
        if key in ("smooth", "region"):
            summary[key] = float(np.sqrt(np.mean(values**2)))
        else:
            summary[key] = float(values.mean())
    return summary


def _tasks(domains, strategies):
    for kind in domains:
        for name in strategies:
            if name == "latinized_cvt" and kind != "Box":
                continue
            if kind in ("Torus", "Grassmannian") and name not in SPACING_STRATEGIES:
                continue
            for d in DIMENSIONS:
                if kind == "Grassmannian" and d > GRASSMANNIAN_LARGEST.get(name, d):
                    continue
                yield name, kind, d, COUNT, SEEDS
            for count in CONVERGENCE_COUNTS:
                # The torus only needs to show the trend, not the most points
                largest = 1024 if kind == "Torus" else SLOW.get(name, count)
                if count != COUNT and count <= largest:
                    yield name, kind, CONVERGENCE_DIMENSION, count, CONVERGENCE_SEEDS


def main(domains, strategies):
    tasks = sorted(_tasks(domains, strategies), key=lambda t: -(t[2] * t[3]))
    with multiprocessing.Pool() as pool:
        results = []
        for i, row in enumerate(pool.imap_unordered(_measure, tasks), 1):
            results.append(row)
            print(f"{i}/{len(tasks)} {row['strategy']} {row['domain']}({row['dimension']}) "
                  f"n={row['count']}: {row['seconds']:.2f}s per seed", flush=True)
    kept = []
    if RESULTS.exists():
        kept = [
            r
            for r in json.loads(RESULTS.read_text())["results"]
            if r["domain"] not in domains or r["strategy"] not in strategies
        ]
    RESULTS.write_text(
        json.dumps(
            {
                "samply": samply.__version__,
                "date": time.strftime("%Y-%m-%d"),
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "results": sorted(
                    results + kept,
                    key=lambda r: (r["domain"], r["strategy"], r["dimension"], r["count"]),
                ),
            },
            indent=1,
        )
        + "\n"
    )


if __name__ == "__main__":
    arguments = sys.argv[1:]
    strategies = list(STRATEGIES)
    if "--strategies" in arguments:
        at = arguments.index("--strategies")
        strategies = arguments[at + 1].split(",")
        del arguments[at : at + 2]
    main(arguments or list(DOMAINS), strategies)
