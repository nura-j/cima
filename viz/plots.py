"""Plots of the steps before component analysis: filtering, circuit size, circuit overlap
and circuits over training checkpoints. Each takes the data the toolkit returns or stores."""

import itertools
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
from matplotlib.ticker import MaxNLocator

from .style import (DATA, DISCOVERY, GRID, INK, MUTED, NEUTRAL, SEQUENTIAL, TRAINING, figure_size, finish, plt,
                    styled, titled)

# Checks of the filter, in order, and the coverage field that counts the pairs left after each.
COVERAGE_STEPS = (("generated", "n_raw"), ("equal length,\nsingle tokens", "n_single_token"),
                  ("model prefers\ntarget", "n_both_correct"), ("kept", "n_kept"))


@styled
def plot_coverage(coverage: Dict[str, Dict], path: Optional[str] = None,
                  title: str = "Pairs left after each check"):
    """Share of each pool's pairs left after each check of the filter, one line per pool, labelled
    at its end with the pool and the share kept.

    coverage: the 'coverage' entry of <filtered_dir>/<model>/coverage.json, {pool: counts}.
    """
    pools = {k: v for k, v in sorted(coverage.items()) if v.get("n_raw")}
    if not pools:
        return None
    steps = [(label, key) for label, key in COVERAGE_STEPS if any(key in v for v in pools.values())]
    fig, ax = plt.subplots(figsize=figure_size((5.4, 2.6)))
    x = np.arange(len(steps))
    ends = []
    for pool, counts in pools.items():
        shares = [100 * counts.get(key, counts.get("n_both_correct", 0)) / counts["n_raw"] for _, key in steps]
        line, = ax.plot(x, shares, marker="o", label=pool)
        ends.append([shares[-1], shares[-1], line.get_color(), pool])
    ax.set_xticks(x, [label for label, _ in steps])
    ax.set_ylim(0, 105)
    fig.canvas.draw()                                 # keep the end labels a line of text apart
    height = ax.get_window_extent().height * 72 / fig.dpi
    gap = 1.1 * plt.rcParams["font.size"] / height * 105
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][1] = max(ends[i][1], ends[i - 1][1] + gap)
    for value, y, colour, pool in ends:
        ax.annotate(f"{pool} {value:.0f}%", (x[-1], value), xytext=(0.6 * plt.rcParams["font.size"], y),
                    textcoords=("offset points", "data"), va="center", fontsize="small", color=colour)
    ax.set_ylabel("pairs left (%)")
    titled(ax, title)
    return finish(fig, path)


@styled
def plot_kept(coverage: Dict[str, Dict], path: Optional[str] = None, title: Optional[str] = "Pairs kept",
              counts: bool = True):
    """Share of each pool's generated pairs that the filter keeps, one bar per pool, labelled with
    the share and, with counts, the number of pairs kept of those generated.

    coverage: the 'coverage' entry of <filtered_dir>/<model>/coverage.json, {pool: counts}.
    """
    pools = {k: v for k, v in sorted(coverage.items()) if v.get("n_raw")}
    if not pools:
        return None
    names = list(pools)
    kept = [pools[p].get("n_kept", pools[p].get("n_both_correct", 0)) for p in names]
    shares = [100 * k / pools[p]["n_raw"] for k, p in zip(kept, names)]
    y = np.arange(len(names))[::-1]
    fig, ax = plt.subplots(figsize=(4.2, 0.45 * len(names) + 0.9))
    ax.barh(y, [100] * len(names), color=NEUTRAL, height=0.6, zorder=1)
    ax.barh(y, shares, color=DATA, height=0.6, zorder=2)
    for yi, share, k, p in zip(y, shares, kept, names):
        label = f"{share:.0f}%" + (f"  ({k:,} of {pools[p]['n_raw']:,})" if counts else "")
        ax.annotate(label, (100, yi),
                    xytext=(4, 0), textcoords="offset points", va="center", fontsize="small")
    ax.set_yticks(y, names)
    ax.set_xlim(0, 100)
    ax.set_xticks([])
    ax.grid(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    titled(ax, title)
    return finish(fig, path)


@styled
def plot_faithfulness(curves: Dict[str, Dict[int, Sequence[float]]], path: Optional[str] = None,
                      kstar: Optional[int] = None, tau: Optional[float] = 0.5,
                      title: Optional[str] = "Faithfulness by circuit size",
                      groups: Optional[Sequence[str]] = None, labels: Optional[Dict[str, str]] = None,
                      bands: bool = True, legend: str = "lower right"):
    """Median faithfulness against the edge budget, with the interquartile range, per group.

    curves: discovery.faithfulness_curves(records, by=...), {group: {k: [q25, median, q75]}}.
    groups: the groups to draw, in this order (all, sorted, by default); labels: legend names;
    bands=False leaves out the interquartile range; legend: a matplotlib location, or "above" for
    two columns above the axes.
    """
    groups = [g for g in (groups or sorted(curves)) if g in curves]
    if not groups:
        return None
    labels = labels or {}
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    for group, marker in zip(groups, itertools.cycle(["o", "s", "^", "D", "v", "P"])):
        curve = {int(k): v for k, v in curves[group].items()}
        ks = sorted(curve)
        q = np.array([curve[k] for k in ks])
        line, = ax.plot(ks, q[:, 1], marker=marker, label=labels.get(group, group))
        if bands and q.shape[1] >= 3:
            ax.fill_between(ks, q[:, 0], q[:, -1], color=line.get_color(), alpha=0.12, lw=0)
    if tau is not None:
        ax.axhline(tau, color=MUTED, ls="--", lw=0.8)
    if kstar is not None:
        ax.axvline(kstar, color=INK, ls=":", lw=1)
        ax.annotate(f"k* = {kstar}", (kstar, 0.02), xycoords=("data", "axes fraction"), xytext=(4, 0),
                    textcoords="offset points", fontsize="small")
    ax.set_xscale("log")
    budgets = sorted({int(k) for g in groups for k in curves[g]})
    nice = [k for k in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000)
            if budgets[0] <= k <= budgets[-1]] or budgets
    ax.set_xticks(nice, [str(k) for k in nice])
    ax.minorticks_off()
    ax.set_xlabel("edges in the circuit")
    ax.set_ylabel("faithfulness")
    titled(ax, title)
    if len(groups) > 1:
        if legend == "above":
            ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, handlelength=1.4,
                      columnspacing=0.8, borderaxespad=0.2)
        else:
            ax.legend(loc=legend)
    return finish(fig, path)


def _matrix(matrix: Dict[str, Dict[str, float]], title: str,
            xlabel: Optional[str] = None, ylabel: Optional[str] = None):
    rows = list(matrix)
    cols = sorted({c for row in matrix.values() for c in row})
    if not rows or not cols:
        return None, None
    data = np.array([[matrix[a].get(b, np.nan) for b in cols] for a in rows])
    fig, ax = plt.subplots(figsize=(1.4 + 0.75 * len(cols), 1.0 + 0.65 * len(rows)))
    ax.imshow(np.clip(data, 0, 1), cmap=SEQUENTIAL, vmin=0, vmax=1)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in range(len(rows)):
        for j in range(len(cols)):
            if not np.isnan(data[i, j]):
                ax.text(j, i, f"{data[i, j]:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if data[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), rows)
    ax.tick_params(length=0)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    titled(ax, title)
    return fig, ax


@styled
def plot_overlap(matrix: Dict[str, Dict[str, float]], path: Optional[str] = None,
                 title: Optional[str] = None, unit: str = "edges"):
    """Heatmap of mean Jaccard overlap between framings: discovery.overlap_by_framing(records,
    task, k, unit=unit). The diagonal compares circuits of one framing found on different pairs."""
    fig, _ = _matrix(matrix, title or f"{'Edge' if unit == 'edges' else 'Node'} overlap between framings")
    return finish(fig, path) if fig else None


@styled
def plot_transfer(matrix: Dict[str, Dict[str, float]], path: Optional[str] = None,
                  title: str = "Faithfulness across framings"):
    """Heatmap of mean faithfulness of the circuits of one framing (rows) on the pairs of each
    framing (columns): discovery.transfer_by_framing(transfer_faithfulness(...)). Colours are
    clipped to [0, 1]; the numbers are the means."""
    fig, _ = _matrix(matrix, title, xlabel="pairs", ylabel="circuit")
    return finish(fig, path) if fig else None


@styled
def plot_edge_frequency(frequency: Dict[str, int], n_circuits: int, path: Optional[str] = None,
                        title: str = "Edge stability"):
    """How many edges are in 1, 2, ..., n of the circuits: discovery.edge_frequency(records, k).
    The last bar, the edges in every circuit, is the shared core."""
    if not frequency:
        return None
    counts = np.bincount(list(frequency.values()), minlength=n_circuits + 1)[1:n_circuits + 1]
    x = np.arange(1, n_circuits + 1)
    fig, ax = plt.subplots(figsize=(max(3.6, 0.45 * n_circuits + 1.6), 2.8))
    colours = [DATA] * (n_circuits - 1) + [DISCOVERY]
    ax.bar(x, counts, color=colours, width=0.7, zorder=2)
    for xi, c in zip(x, counts):
        if c:
            ax.annotate(str(c), (xi, c), xytext=(0, 2), textcoords="offset points", ha="center",
                        va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel(f"number of circuits that contain the edge (of {n_circuits})")
    ax.set_ylabel("edges")
    titled(ax, title)
    return finish(fig, path)


@styled
def plot_overlap_by_relation(groups: Dict[str, List[float]], path: Optional[str] = None,
                             title: Optional[str] = "Edge overlap by relation",
                             points: Optional[Dict[str, List[float]]] = None, points_label: str = "selected"):
    """Distribution of pairwise overlaps per relation: discovery.overlap_by_relation(records, k).

    points: the same for a subset of the circuits (e.g. one task's), drawn as points beside the boxes.
    """
    names = [n for n, v in groups.items() if v]
    if not names:
        return None
    fig, ax = plt.subplots(figsize=(1.5 + 1.4 * len(names), 2.8))
    colours = [DATA, TRAINING, DISCOVERY] + [MUTED] * max(0, len(names) - 3)
    box = ax.boxplot([groups[n] for n in names], widths=0.5, patch_artist=True, showfliers=False,
                     medianprops={"color": "white", "lw": 1.5}, whiskerprops={"color": MUTED},
                     capprops={"color": MUTED})
    for patch, colour in zip(box["boxes"], colours):
        patch.set(facecolor=colour, edgecolor=colour)
    if points:
        rng = np.random.default_rng(0)
        first = True
        for i, n in enumerate(names, start=1):
            values = points.get(n) or []
            if values:
                ax.scatter(i + 0.36 + rng.uniform(-0.04, 0.04, len(values)), values, s=10, facecolor="white",
                           edgecolor=INK, lw=0.7, zorder=3, label=points_label if first else None)
                first = False
        if not first:
            ax.legend(loc="upper right")
    ax.set_xticks(range(1, len(names) + 1),
                  [f"{n.replace(', ', ',' + chr(10))}\n(n = {len(groups[n])})" for n in names])
    ax.set_ylim(0, 1)
    ax.set_ylabel("edge overlap")
    titled(ax, title)
    return finish(fig, path)


@styled
def plot_accuracy_faithfulness(result: Dict, path: Optional[str] = None, tau: Optional[float] = 0.5,
                               k: Optional[int] = None, highlight: Optional[str] = None,
                               highlight_label: Optional[str] = None,
                               title: Optional[str] = "Model accuracy and faithfulness"):
    """One point per circuit: the share of its task-framing's pairs that the model gets right
    against its faithfulness, with the Spearman correlation.

    result: discovery.accuracy_vs_faithfulness(records, coverage, k), {'rows': [(key, share,
    faithfulness), ...], 'spearman': rho}. highlight: a task whose circuits are drawn as open points,
    named highlight_label in the legend.
    """
    rows = result.get("rows") or []
    if not rows:
        return None
    x = np.array([100 * r[1] for r in rows])
    y = np.array([r[2] for r in rows])
    mark = np.array([bool(highlight) and r[0].startswith(f"{highlight}_") for r in rows])
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    ax.scatter(x[~mark], y[~mark], s=14, color=DATA, alpha=0.5, lw=0,
               label="other tasks" if mark.any() else None)
    if mark.any():
        ax.scatter(x[mark], y[mark], s=16, facecolor="white", edgecolor=DATA, lw=0.9,
                   label=highlight_label or highlight)
        ax.legend(loc="lower right")
    if tau is not None:
        ax.axhline(tau, color=MUTED, ls="--", lw=0.8)
    rho = result.get("spearman")
    if rho is not None and rho == rho:
        ax.text(0.98, 0.97, f"Spearman \u03c1 = {rho:.2f}", transform=ax.transAxes, ha="right", va="top")
    ax.set_xlim(0, 100)
    ax.set_xlabel("pairs the model gets right (%)")
    ax.set_ylabel("faithfulness" + (f" at k = {k}" if k else ""))
    titled(ax, title)
    return finish(fig, path)


@styled
def plot_checkpoints(steps: Iterable[int], values: Iterable[float], path: Optional[str] = None,
                     ylabel: str = "faithfulness", title: str = "Circuit over training",
                     stable_from: Optional[int] = None):
    """One value of a circuit (e.g. its faithfulness) at each saved checkpoint; stable_from marks
    the step from which the circuit's edges stay the same."""
    steps, values = list(steps), list(values)
    if not steps:
        return None
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    ax.plot(steps, values, marker="o", color=TRAINING)
    if stable_from is not None:
        ax.axvspan(stable_from, max(steps), color=GRID, alpha=0.6, lw=0, zorder=0)
        ax.annotate("same edges", (stable_from, 0.04), xycoords=("data", "axes fraction"), xytext=(4, 0),
                    textcoords="offset points", fontsize=8, color=MUTED)
    ax.set_xlabel("training step")
    ax.set_ylabel(ylabel)
    titled(ax, title)
    return finish(fig, path)
