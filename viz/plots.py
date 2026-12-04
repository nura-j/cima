"""Plots of the steps before component analysis: filtering, circuit size, circuit overlap
and circuits over training checkpoints. Each takes the data the toolkit returns or stores."""

from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
from matplotlib.ticker import MaxNLocator

from .style import (DATA, DISCOVERY, GRID, INK, MUTED, SEQUENTIAL, TRAINING, finish, plt, styled,
                    titled)

# Checks of the filter, in order, and the coverage field that counts the pairs left after each.
COVERAGE_STEPS = (("generated", "n_raw"), ("equal length, single tokens", "n_single_token"),
                  ("model prefers target", "n_both_correct"), ("kept", "n_kept"))


@styled
def plot_coverage(coverage: Dict[str, Dict], path: Optional[str] = None,
                  title: str = "Pairs left after each check"):
    """Share of each pool's pairs left after each check of the filter.

    coverage: the 'coverage' entry of <filtered_dir>/<model>/coverage.json, {pool: counts}.
    """
    pools = {k: v for k, v in sorted(coverage.items()) if v.get("n_raw")}
    if not pools:
        return None
    steps = [(label, key) for label, key in COVERAGE_STEPS if any(key in v for v in pools.values())]
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    x = np.arange(len(steps))
    ends = []
    for pool, counts in pools.items():
        shares = [100 * counts.get(key, counts.get("n_both_correct", 0)) / counts["n_raw"] for _, key in steps]
        line, = ax.plot(x, shares, marker="o", label=pool)
        ends.append([shares[-1], shares[-1], line.get_color()])
    ends.sort()
    for i in range(1, len(ends)):                     # keep the end labels at least 6 points apart
        ends[i][1] = max(ends[i][1], ends[i - 1][1] + 6)
    for value, y, colour in ends:
        ax.annotate(f"{value:.0f}%", (x[-1], y), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8, color=colour)
    ax.set_xticks(x, [label for label, _ in steps])
    ax.set_ylim(0, 105)
    ax.set_ylabel("pairs left (%)")
    titled(ax, title, "share of each pool's generated pairs")
    ax.legend(loc="lower left")
    return finish(fig, path)


@styled
def plot_faithfulness(curves: Dict[str, Dict[int, Sequence[float]]], path: Optional[str] = None,
                      kstar: Optional[int] = None, tau: Optional[float] = 0.5,
                      title: str = "Faithfulness by circuit size"):
    """Median faithfulness against the edge budget, with the interquartile range, per group.

    curves: discovery.faithfulness_curves(records, by=...), {group: {k: [q25, median, q75]}}.
    """
    if not curves:
        return None
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    for group, curve in sorted(curves.items()):
        ks = sorted(curve)
        q = np.array([curve[k] for k in ks])
        line, = ax.plot(ks, q[:, 1], marker="o", label=group)
        if q.shape[1] >= 3:
            ax.fill_between(ks, q[:, 0], q[:, -1], color=line.get_color(), alpha=0.12, lw=0)
    if tau is not None:
        ax.axhline(tau, color=MUTED, ls="--", lw=0.8)
    if kstar is not None:
        ax.axvline(kstar, color=INK, ls=":", lw=1)
        ax.annotate(f"k* = {kstar}", (kstar, 0.02), xycoords=("data", "axes fraction"), xytext=(4, 0),
                    textcoords="offset points", fontsize=8)
    ax.set_xscale("log")
    budgets = sorted({k for curve in curves.values() for k in curve})
    nice = [k for k in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000)
            if budgets[0] <= k <= budgets[-1]] or budgets
    ax.set_xticks(nice, [str(k) for k in nice])
    ax.minorticks_off()
    ax.set_xlabel("edges in the circuit")
    ax.set_ylabel("faithfulness")
    titled(ax, title, "median and interquartile range over circuits"
           + (f" · dashed: τ = {tau}" if tau is not None else ""))
    if len(curves) > 1:
        ax.legend(loc="lower right")
    return finish(fig, path)


def _matrix(matrix: Dict[str, Dict[str, float]], title: str, subtitle: str,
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
    titled(ax, title, subtitle)
    return fig, ax


@styled
def plot_overlap(matrix: Dict[str, Dict[str, float]], path: Optional[str] = None,
                 title: Optional[str] = None, unit: str = "edges"):
    """Heatmap of mean Jaccard overlap between framings: discovery.overlap_by_framing(records,
    task, k, unit=unit). The diagonal compares circuits of one framing found on different pairs."""
    what = {"edges": "edges", "nodes": "components"}[unit]
    fig, _ = _matrix(matrix, title or f"{'Edge' if unit == 'edges' else 'Node'} overlap between framings",
                     f"mean Jaccard overlap: shared {what} / {what} in either circuit")
    return finish(fig, path) if fig else None


@styled
def plot_transfer(matrix: Dict[str, Dict[str, float]], path: Optional[str] = None,
                  title: str = "Faithfulness across framings"):
    """Heatmap of mean faithfulness of the circuits of one framing (rows) on the pairs of each
    framing (columns): discovery.transfer_by_framing(transfer_faithfulness(...)). Colours are
    clipped to [0, 1]; the numbers are the means."""
    fig, _ = _matrix(matrix, title, "circuit found on one framing, run on held-out pairs of each framing",
                     xlabel="pairs", ylabel="circuit")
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
    titled(ax, title, f"maroon: the {counts[-1]} edges in every circuit")
    return finish(fig, path)


@styled
def plot_overlap_by_relation(groups: Dict[str, List[float]], path: Optional[str] = None,
                             title: str = "Edge overlap by relation"):
    """Distribution of pairwise overlaps per relation: discovery.overlap_by_relation(records, k)."""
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
    ax.set_xticks(range(1, len(names) + 1), [f"{n}\n(n = {len(groups[n])})" for n in names])
    ax.set_ylim(0, 1)
    ax.set_ylabel("edge overlap")
    titled(ax, title, "Jaccard overlap of pairs of circuits, by what they share")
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
    titled(ax, title, "the circuit of one split at every saved checkpoint")
    return finish(fig, path)
