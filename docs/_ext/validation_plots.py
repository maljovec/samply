"""Draw the validation page's plots from ``docs/validation/results.json``.

The measurements take minutes, so ``docs/validation/measure.py`` saves them
and the plots here only read them. Each public function draws one figure,
for a ``plot`` directive; ``validation-table`` turns the same results into a
table, so no number is only shown as a color.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from docutils import nodes
from docutils.parsers.rst import Directive
from docutils.statemachine import StringList

RESULTS = json.loads(
    (Path(__file__).parents[1] / "validation" / "results.json").read_text()
)
ROWS = RESULTS["results"]
DOMAINS = ["Box", "Torus", "Ball", "Sphere", "Grassmannian"]
# The torus is the periodic box
TITLES = {"Torus": "Box (periodic)"}
COUNT = 256
CONVERGENCE_DIMENSION = 10

# Each strategy keeps its color and marker in every plot; uniform, the
# baseline, is gray
STYLE = {
    "uniform": {"color": "0.45", "marker": "o", "linestyle": "--"},
    "lhs": {"color": "#2a78d6", "marker": "s"},
    "halton": {"color": "#eb6834", "marker": "^"},
    "sobol": {"color": "#1baf7a", "marker": "D"},
    "poisson_disk": {"color": "#eda100", "marker": "v"},
    "cvt": {"color": "#e87ba4", "marker": "P"},
    "latinized_cvt": {"color": "#008300", "marker": "X"},
}


def _rows(domain, count=None, dimension=None):
    return [
        r
        for r in ROWS
        if r["domain"] == domain
        and (count is None or r["count"] == count)
        and (dimension is None or r["dimension"] == dimension)
    ]


def _series(domain, metric, by, relative, **where):
    """{strategy: (xs, ys)} for ``metric`` against ``by``, optionally divided by
    uniform's value at the same x."""
    rows = _rows(domain, **where)
    baseline = {r[by]: r[metric] for r in rows if r["strategy"] == "uniform"}
    series = {}
    for strategy in STYLE:
        points = sorted(
            (r[by], r[metric] / baseline[r[by]] if relative else r[metric])
            for r in rows
            if r["strategy"] == strategy and metric in r
        )
        if points:
            series[strategy] = tuple(np.array(p) for p in zip(*points, strict=True))
    return series


def _plot(ax, series, skip=(), floor=None):
    """Plot each series; values below ``floor`` sit on it, marked as below."""
    for strategy, (xs, ys) in series.items():
        if strategy in skip:
            continue
        if floor is not None:
            below = ys < floor
            ys = np.maximum(ys, floor)
            for x in xs[below]:
                ax.annotate(
                    "below",
                    (x, floor),
                    xytext=(6, 4),
                    textcoords="offset points",
                    fontsize="small",
                    color="0.3",
                )
        ax.plot(xs, ys, label=strategy, markersize=6, linewidth=2, **STYLE[strategy])


def _figure(panels):
    return plt.figure(figsize=(3.6 * panels + 0.5, 4.2), layout="constrained")


def _by_dimension(metric, ylabel, relative=True, log=True, domains=DOMAINS, floor=None):
    fig = _figure(len(domains))
    axes = fig.subplots(1, len(domains), sharey=True, squeeze=False)[0]
    for ax, domain in zip(axes, domains, strict=True):
        series = _series(domain, metric, "dimension", relative, count=COUNT)
        _plot(ax, series, skip=("uniform",) if relative else (), floor=floor)
        if relative:
            ax.axhline(1, **{k: STYLE["uniform"][k] for k in ("color", "linestyle")})
        ax.set_xscale("log")
        if log:
            ax.set_yscale("log")
        ax.set_xticks([2, 5, 10, 20, 50], ["2", "5", "10", "20", "50"])
        ax.set_xticks([], minor=True)
        ax.set_title(TITLES.get(domain, domain))
        ax.set_xlabel("dimension")
        ax.grid(True, color="0.9", linewidth=0.6)
    axes[0].set_ylabel(ylabel)
    handles, labels = axes[0].get_legend_handles_labels()
    if relative:
        handles.insert(0, plt.Line2D([], [], **STYLE["uniform"]))
        labels.insert(0, "uniform")
    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=min(len(labels), 2 * len(fig.axes)),
        frameon=False,
    )


# Errors below a thousandth of random points' (Halton's evenly spaced points
# on the circle integrate a smooth function to rounding error) sit on the
# floor, so the rest stay readable
ERROR_FLOOR = 1e-3


def integration(metric):
    _by_dimension(metric, "error relative to uniform", floor=ERROR_FLOOR)


def convergence(metric):
    fig = _figure(len(DOMAINS))
    axes = fig.subplots(1, len(DOMAINS), sharey=True)
    for ax, domain in zip(axes, DOMAINS, strict=True):
        series = _series(
            domain, metric, "count", False, dimension=CONVERGENCE_DIMENSION
        )
        _plot(ax, series)
        # Random points' error shrinks like n^(-1/2); a dotted guide shows
        # that rate, and n^(-1) beside it, through uniform's first point
        xs, ys = series["uniform"]
        guide = np.array([xs[0], xs[-1]])
        for power in (0.5, 1.0):
            ax.plot(guide, ys[0] * (guide / xs[0]) ** -power, color="0.7", linestyle=":")
            ax.annotate(
                f"$n^{{-{power:g}}}$",
                (guide[-1], ys[0] * (guide[-1] / xs[0]) ** -power),
                color="0.45",
                fontsize="small",
                xytext=(3, 0),
                textcoords="offset points",
                va="center",
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(xs, [str(x) for x in xs])
        ax.set_xticks([], minor=True)
        ax.set_title(f"{TITLES.get(domain, domain)}, {CONVERGENCE_DIMENSION}-D")
        ax.set_xlabel("points")
        ax.grid(True, color="0.9", linewidth=0.6)
    axes[0].set_ylabel("root mean square error")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=min(len(labels), 2 * len(fig.axes)),
        frameon=False,
    )


def drift():
    _by_dimension("drift", "distance from uniform (KS)", relative=False)


def spacing():
    _by_dimension("nearest", "nearest neighbor relative to uniform", log=False)


def discrepancy():
    _by_dimension(
        "discrepancy",
        "discrepancy relative to uniform",
        domains=["Box", "Torus"],
    )


def table(metric, domain, digits=2):
    """reStructuredText list-table lines: ``metric`` relative to uniform, one
    row per strategy and one column per dimension, with a dash where a
    strategy was not measured."""
    series = _series(domain, metric, "dimension", True, count=COUNT)
    dimensions = list(series["uniform"][0])
    lines = [".. list-table::", "   :header-rows: 1", ""]
    lines.append("   * - " + "\n     - ".join(["strategy"] + [f"{d}-D" for d in dimensions]))
    for strategy, (xs, ys) in series.items():
        if strategy != "uniform":
            values = dict(zip(xs, ys, strict=True))
            cells = [f"{values[d]:.{digits}f}" if d in values else "--" for d in dimensions]
            lines.append("   * - " + "\n     - ".join([strategy] + cells))
    return lines


class ValidationTable(Directive):
    """``.. validation-table:: metric domain``: the table for :func:`table`."""

    required_arguments = 2

    def run(self):
        container = nodes.container()
        self.state.nested_parse(
            StringList(table(*self.arguments)), self.content_offset, container
        )
        return container.children


def setup(app):
    app.add_directive("validation-table", ValidationTable)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
