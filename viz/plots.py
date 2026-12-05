"""Plots of the steps before component analysis: filtering, circuit size, circuit overlap,
per-circuit values by group and circuits over training checkpoints. Each takes the data the toolkit returns or stores."""

import itertools
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from matplotlib.ticker import MaxNLocator

from .style import (COMPONENTS, DATA, DISCOVERY, GRID, INK, MUTED, NEUTRAL, SEQUENTIAL, SERIES, TRAINING,
                    component_label, figure_size, finish, plt, styled, titled)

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
              counts: bool = True, breakdown: bool = False):
    """Share of each pool's generated pairs that the filter keeps, one bar per pool, labelled with
    the share and, with counts, the number of pairs kept of those generated. With breakdown, each
    bar counts the generated pairs, split into those kept and those each check removes.

    coverage: the 'coverage' entry of <filtered_dir>/<model>/coverage.json, {pool: counts}.
    """
    pools = {k: v for k, v in sorted(coverage.items()) if v.get("n_raw")}
    if not pools:
        return None
    names = list(pools)
    kept = [pools[p].get("n_kept", pools[p].get("n_both_correct", 0)) for p in names]
    shares = [100 * k / pools[p]["n_raw"] for k, p in zip(kept, names)]
    y = np.arange(len(names))[::-1]
    if breakdown:
        return _kept_breakdown(pools, names, kept, shares, y, path, title)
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


# Pairs removed by each check of the filter, from the counts of coverage.json.
REMOVED = (("wrong answer", lambda c, kept: c.get("n_single_token", kept) - kept, "#E4E4E7"),
           ("multi-token", lambda c, kept: c["n_raw"] - c.get("n_length_mismatch", 0)
            - c.get("n_single_token", c["n_raw"] - c.get("n_length_mismatch", 0)), "#BABAC0"),
           ("length mismatch", lambda c, kept: c.get("n_length_mismatch", 0), "#8A8F99"))


def _kept_breakdown(pools, names, kept, shares, y, path, title):
    fig, ax = plt.subplots(figsize=figure_size((4.6, 0.45 * len(names) + 1.2)))
    for i, (yi, k, p) in enumerate(zip(y, kept, names)):
        ax.barh(yi, k, color=DATA, height=0.62, edgecolor="white", lw=0.5, label="kept" if i == 0 else None)
        left = k
        for name, removed, colour in REMOVED:
            n = max(0, removed(pools[p], k))
            ax.barh(yi, n, left=left, color=colour, height=0.62, edgecolor="white", lw=0.5,
                    label=name if i == 0 else None)
            left += n
        ax.annotate(f"{shares[i]:.0f}%", (left, yi), xytext=(3, 0), textcoords="offset points", va="center",
                    fontsize="small")
    ax.set_yticks(y, names)
    ax.tick_params(axis="y", length=0)
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("pairs")
    # below the x label at any figure size: the gap is set in font sizes, not in axes fractions
    from matplotlib.transforms import ScaledTranslation
    below = ScaledTranslation(0, -3.0 * plt.rcParams["font.size"] / 72, fig.dpi_scale_trans)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.12, 0.0), bbox_transform=ax.transAxes + below, ncol=2,
              handlelength=0.8, handletextpad=0.4, columnspacing=0.6, borderaxespad=0.0)
    titled(ax, title)
    return finish(fig, path)


@styled
def plot_pairs(pairs: Dict[str, Dict], path: Optional[str] = None, title: Optional[str] = "Prompt pairs"):
    """One minimal pair per group (e.g. framing): the clean prompt with its target and the corrupted
    prompt with its alternative. pairs: {label: row}, a row of a pool or split CSV (clean, corrupted,
    target_word, incorrect_word)."""
    if not pairs:
        return None
    fig, ax = plt.subplots(figsize=figure_size((4.0, 0.55 * len(pairs) + 0.4)))
    ax.axis("off")
    n = len(pairs)
    for i, (label, row) in enumerate(pairs.items()):
        y = 1 - (i + 0.15) / n
        ax.text(0.0, y, label, color=MUTED, va="top", transform=ax.transAxes, fontsize="small")
        ax.text(0.1, y, f"{row['clean']} \u2192 {row['target_word']}", va="top", style="italic",
                transform=ax.transAxes)
        ax.text(0.1, y - 0.42 / n, f"{row['corrupted']} \u2192 {row['incorrect_word']}", va="top",
                style="italic", color=MUTED, transform=ax.transAxes)
    titled(ax, title)
    return finish(fig, path)


def _node(name: str):
    """('input' | 'logits' | 'head' | 'mlp', layer, head) of a node name such as a5.h2 or m3."""
    name = re.sub(r"<[qkv]>$", "", name)
    if name in ("input", "logits"):
        return name, -1, -1
    m = re.fullmatch(r"a(\d+)\.h(\d+)", name)
    if m:
        return "head", int(m.group(1)), int(m.group(2))
    m = re.fullmatch(r"m(\d+)", name)
    return ("mlp", int(m.group(1)), -1) if m else ("other", -1, -1)


@styled
def plot_circuit(edges: Iterable[str], path: Optional[str] = None, highlight_edges: Iterable[str] = (),
                 highlight_nodes: Iterable[str] = (), n_layers: Optional[int] = None,
                 n_heads: Optional[int] = None, title: Optional[str] = "Circuit",
                 highlight_label: str = "highlighted edges", other_label: str = "other edges"):
    """A circuit inside the model: the model's heads and MLPs by layer (input at the bottom, logits at
    the top), unused ones faint, the circuit's nodes and edges on top. highlight_edges (e.g.
    discovery.shared_edges) are drawn in the discovery colour, highlight_nodes in the component colour.
    edges: edge names such as 'm3->a5.h2<v>', e.g. discovery.top_edges(record, k)."""
    from matplotlib.patches import FancyArrowPatch

    edges = list(edges)
    if not edges:
        return None
    pairs = [(a, b) for a, b in (e.split("->", 1) for e in edges)]
    parsed = [_node(n) for ab in pairs for n in ab]
    n_layers = n_layers or 1 + max([lay for _, lay, _ in parsed] + [0])
    n_heads = n_heads or 1 + max([h for kind, _, h in parsed if kind == "head"] + [0])
    centre, top = (n_heads - 1) / 2, 2.0 * n_layers + 1.0

    def xy(name):
        kind, layer, head = _node(name)
        if kind == "input":
            return centre, 0.0
        if kind == "logits":
            return centre, top
        if kind == "mlp":
            return n_heads + 0.3, 2.0 * layer + 1.9
        return float(head), 2.0 * layer + 1.2

    shared, marked = set(highlight_edges), {re.sub(r"<[qkv]>$", "", n) for n in highlight_nodes}
    used = {re.sub(r"<[qkv]>$", "", n) for ab in pairs for n in ab}
    fig, ax = plt.subplots(figsize=figure_size((3.0, 3.6)))
    for e, (a, b) in sorted(zip(edges, pairs), key=lambda t: t[0] in shared):
        (x0, y0), (x1, y1) = xy(a), xy(b)
        on = e in shared
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-", shrinkA=2.5, shrinkB=2.5,
                                     connectionstyle=f"arc3,rad={-0.3 if abs(x0 - x1) < 1e-6 else 0.06}",
                                     color=DISCOVERY if on else NEUTRAL, lw=1.0 if on else 0.6,
                                     zorder=2 if on else 1))
    model = ["input", "logits"] + [f"m{l}" for l in range(n_layers)] + \
        [f"a{l}.h{h}" for l in range(n_layers) for h in range(n_heads)]
    size = plt.rcParams["lines.markersize"] ** 2
    for name in model:
        x, y = xy(name)
        marker = {"mlp": "s", "head": "o"}.get(_node(name)[0], "D")
        if name in used:
            ax.scatter([x], [y], s=1.3 * size, marker=marker, color=COMPONENTS if name in marked else INK,
                       zorder=4, lw=0)
        else:
            ax.scatter([x], [y], s=0.8 * size, marker=marker, facecolor="white", edgecolor=NEUTRAL, lw=0.6,
                       zorder=3)
    for layer in range(n_layers):
        ax.text(-0.55, 2.0 * layer + 1.2, f"L{layer}", color=MUTED, ha="right", va="center", fontsize="small")
    ax.text(centre - 0.4, 0.0, "input", ha="right", va="center", color=MUTED, fontsize="small")
    ax.text(centre - 0.4, top, "logits", ha="right", va="center", color=MUTED, fontsize="small")
    for name in marked:
        if name in used:
            x, y = xy(name)
            ax.annotate(component_label(name), (x, y), xytext=(0, -1.1 * plt.rcParams["font.size"]),
                        textcoords="offset points", ha="center", va="top", color=COMPONENTS, fontsize="small")
    ax.set_xlim(-0.9, n_heads + 0.9)
    ax.set_ylim(-0.25 * top, top + 0.6)
    ax.axis("off")
    if shared:
        ax.plot([], [], color=DISCOVERY, lw=1.0, label=highlight_label)
    ax.plot([], [], color=NEUTRAL, lw=0.9, label=other_label if shared else "edges")
    ax.scatter([], [], marker="o", color=INK, lw=0, label="head")
    ax.scatter([], [], marker="s", color=INK, lw=0, label="MLP")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, handlelength=1.2, columnspacing=0.8,
              borderaxespad=0.0)
    titled(ax, title)
    return finish(fig, path)


@styled
def plot_faithfulness(curves: Dict[str, Dict[int, Sequence[float]]], path: Optional[str] = None,
                      kstar: Optional[int] = None, tau: Optional[float] = 0.5,
                      title: Optional[str] = "Faithfulness by circuit size",
                      groups: Optional[Sequence[str]] = None, labels: Optional[Dict[str, str]] = None,
                      bands=True, legend: str = "lower right", colors: Optional[Dict[str, str]] = None):
    """Median faithfulness against the edge budget, with the interquartile range, per group.

    curves: discovery.faithfulness_curves(records, by=...), {group: {k: [q25, median, q75]}}.
    groups: the groups to draw, in this order (all, sorted, by default); labels: legend names;
    bands=False leaves out the interquartile range, a list of groups keeps it for those only;
    colors: {group: colour}; legend: a matplotlib location, or "above" for two columns above the axes.
    """
    groups = [g for g in (groups or sorted(curves)) if g in curves]
    if not groups:
        return None
    labels, colors = labels or {}, colors or {}
    banded = set(groups) if bands is True else set(bands or ())
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    for group, marker in zip(groups, itertools.cycle(["o", "s", "^", "D", "v", "P"])):
        curve = {int(k): v for k, v in curves[group].items()}
        ks = sorted(curve)
        q = np.array([curve[k] for k in ks])
        style = {"color": colors[group]} if group in colors else {}
        line, = ax.plot(ks, q[:, 1], marker=marker, label=labels.get(group, group), **style)
        if group in banded and q.shape[1] >= 3:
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
                ax.text(j, i, f"{data[i, j]:.2f}", ha="center", va="center", fontsize="small",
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


def edge_label(name: str) -> str:
    """'m3->a5.h2<v>' -> 'MLP3 \u2192 H5.2 (v)'."""
    src, dst = name.split("->", 1)
    m = re.fullmatch(r"(.+?)<([qkv])>", dst)
    dst, port = (m.group(1), f" ({m.group(2)})") if m else (dst, "")
    return f"{component_label(src)} \u2192 {component_label(dst)}{port}"


@styled
def plot_edge_frequency(frequency: Dict[str, int], n_circuits: int, path: Optional[str] = None,
                        title: Optional[str] = "Edge stability", by_edge: bool = False, min_count: int = 1):
    """How often each edge is found across n circuits (e.g. the framings and splits of one task):
    discovery.edge_frequency(records, k). By default, how many edges are in 1, 2, ..., n of the
    circuits. With by_edge, one bar per edge in at least min_count circuits, named and sorted, the
    edges in every circuit (the shared core) in the discovery colour."""
    if not frequency:
        return None
    if by_edge:
        return _edge_bars(frequency, n_circuits, path, title, min_count)
    counts = np.bincount(list(frequency.values()), minlength=n_circuits + 1)[1:n_circuits + 1]
    x = np.arange(1, n_circuits + 1)
    fig, ax = plt.subplots(figsize=(max(3.6, 0.45 * n_circuits + 1.6), 2.8))
    colours = [DATA] * (n_circuits - 1) + [DISCOVERY]
    ax.bar(x, counts, color=colours, width=0.7, zorder=2)
    for xi, c in zip(x, counts):
        if c:
            ax.annotate(str(c), (xi, c), xytext=(0, 2), textcoords="offset points", ha="center",
                        va="bottom", fontsize="small")
    ax.set_xticks(x)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel(f"circuits that contain the edge (of {n_circuits})")
    ax.set_ylabel("edges")
    titled(ax, title)
    return finish(fig, path)


@styled
def plot_edge_presence(presence: Dict[str, Dict[str, bool]], path: Optional[str] = None,
                       title: Optional[str] = "Edge stability", min_count: int = 1, group_by_framing: bool = True):
    """Which circuits contain which edges: a row per edge found in at least min_count circuits,
    a column per circuit, a filled cell where the circuit contains the edge. The edges in every
    circuit (the shared core) are filled in the discovery colour.

    presence: discovery.edge_presence(records, k). With group_by_framing, circuit keys such as
    sva_v1_s0 are labelled by framing, with a gap between framings.
    """
    keys = sorted({k for row in presence.values() for k in row})
    rows = [e for e, row in presence.items() if sum(row.values()) >= min_count]
    if not rows or not keys:
        return None
    framings = [k.rsplit("_", 2)[1] if group_by_framing and k.count("_") >= 2 else "" for k in keys]
    x, gap, prev = [], 0.0, None
    for i, f in enumerate(framings):
        if prev is not None and f != prev:
            gap += 0.6
        x.append(i + gap)
        prev = f
    fig, ax = plt.subplots(figsize=figure_size((0.25 * len(keys) + 1.6, 0.16 * len(rows) + 0.9)))
    n = len(keys)
    for r, edge in enumerate(rows):
        y = len(rows) - 1 - r
        full = sum(presence[edge].values()) == n
        for xi, key in zip(x, keys):
            on = presence[edge].get(key, False)
            ax.add_patch(plt.Rectangle((xi - 0.4, y - 0.4), 0.8, 0.8, lw=0,
                                       facecolor=(DISCOVERY if full else DATA) if on else GRID))
    ax.set_xlim(x[0] - 0.6, x[-1] + 0.6)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_yticks(range(len(rows))[::-1], [edge_label(e) for e in rows])
    if group_by_framing and any(framings):
        centres = {}
        for xi, f in zip(x, framings):
            centres.setdefault(f, []).append(xi)
        ax.set_xticks([float(np.mean(v)) for v in centres.values()], list(centres))
        ax.xaxis.tick_top()
    else:
        ax.set_xticks(x, keys, rotation=90)
    ax.tick_params(length=0)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    rest = len(presence) - len(rows)
    if rest:
        ax.annotate(f"+ {rest} edges in fewer than {min_count} circuits", (0.5, 0), xycoords="axes fraction",
                    xytext=(0, -0.6 * plt.rcParams["font.size"]), textcoords="offset points", ha="center",
                    va="top", color=MUTED, fontsize="small")
    titled(ax, title)
    if ax.get_title() and group_by_framing:
        ax.set_title(ax.get_title(), pad=1.6 * plt.rcParams["font.size"])
    return finish(fig, path)


def _edge_bars(frequency, n_circuits, path, title, min_count):
    shown = sorted((e for e, c in frequency.items() if c >= min_count), key=lambda e: (-frequency[e], e))
    rest = len(frequency) - len(shown)
    fig, ax = plt.subplots(figsize=figure_size((3.0, 0.16 * len(shown) + 1.0)))
    y = np.arange(len(shown))[::-1]
    ax.barh(y, [frequency[e] for e in shown], height=0.62, zorder=2,
            color=[DISCOVERY if frequency[e] == n_circuits else NEUTRAL for e in shown])
    ax.set_yticks(y, [edge_label(e) for e in shown])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, len(shown) - 0.4)
    ax.set_xlim(0, n_circuits)
    ax.set_xticks(range(0, n_circuits + 1, 3 if n_circuits > 6 else 1))
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    ax.set_xlabel(f"circuits with the edge (of {n_circuits})")
    if rest:
        ax.annotate(f"+ {rest} edges in fewer than {min_count}", (0.5, 0), xycoords="axes fraction",
                    xytext=(0, -3.2 * plt.rcParams["font.size"]), textcoords="offset points", ha="center",
                    va="top", color=MUTED, fontsize="small")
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
def plot_by_group(values: Dict[str, List[float]], path: Optional[str] = None, title: Optional[str] = None,
                  ylabel: str = "", order: Optional[Sequence[str]] = None, labels: Optional[Dict[str, str]] = None,
                  ref: Optional[float] = None, ylim: Optional[Tuple[float, float]] = None):
    """One column of points per group, one point per circuit, with the median as a bar.

    values: {group: [values]}, e.g. discovery.group_values({key: faithfulness_area(record)['area']},
    by='task'). order: the groups to draw, in this order; labels: their names on the axis; ref: a
    dashed reference line (e.g. tau); ylim: the range of the values axis.
    """
    names = [g for g in (order or values) if values.get(g)]
    if not names:
        return None
    fig, ax = plt.subplots(figsize=figure_size((1.0 + 0.45 * len(names), 2.6)))
    rng = np.random.default_rng(0)
    for i, g in enumerate(names):
        v = np.asarray(values[g], dtype=float)
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=12, color=DATA, alpha=0.55, lw=0, zorder=2)
        ax.plot([i - 0.25, i + 0.25], [np.median(v)] * 2, color=INK, lw=1.6, zorder=3, solid_capstyle="butt")
    if ref is not None:
        ax.axhline(ref, color=MUTED, ls="--", lw=0.8, zorder=1)
    ticks = [(labels or {}).get(g, g) for g in names]
    turn = len(names) > 5 or max(len(t) for t in ticks) > 8
    ax.set_xticks(range(len(names)), ticks, rotation=45 if turn else 0, ha="right" if turn else "center")
    ax.set_xlim(-0.6, len(names) - 0.4)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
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
def plot_training(steps: Sequence[int], accuracy: Optional[Dict[str, Dict[str, Sequence[float]]]] = None,
                  circuit: Optional[Dict[str, Sequence[Optional[float]]]] = None, path: Optional[str] = None,
                  chance: Optional[float] = 0.5, colors: Optional[Dict[str, str]] = None,
                  accuracy_label: str = "pairs correct", circuit_label: str = "circuit",
                  title: Optional[str] = None):
    """A model over training: (a) the share of pairs it gets right at each checkpoint, per task,
    and (b) measures of one circuit at each checkpoint, e.g. its faithfulness and its edge overlap
    with the final circuit. Either panel can be left out.

    accuracy: {task: {series: values}}; a task's first series is drawn solid (e.g. the trained
    framings) and the others dashed with open markers (e.g. a held-out framing).
    circuit: {series: values}, None where a value is missing.
    colors: {task or series: colour}.
    """
    panels = [p for p in (accuracy, circuit) if p]
    if not panels:
        return None
    colors = colors or {}
    fig, axes = plt.subplots(len(panels), 1, sharex=True, squeeze=False,
                             figsize=figure_size((3.2, 1.75 * len(panels) + 0.4)),
                             gridspec_kw={"hspace": 0.3})
    axes = list(axes[:, 0])
    palette = itertools.cycle(SERIES)
    if accuracy:
        ax = axes[0]
        for task, series in accuracy.items():
            colour = colors.get(task) or next(palette)
            for i, (name, values) in enumerate(series.items()):
                ax.plot(steps, values, "-o" if i == 0 else "--o", color=colour,
                        mfc=colour if i == 0 else "white", label=f"{task}, {name}")
        if chance is not None:
            ax.axhline(chance, color=MUTED, lw=0.8, zorder=0)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(accuracy_label)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=2.2,
                  columnspacing=1.0)
    if circuit:
        ax = axes[-1]
        for (name, values), marker in zip(circuit.items(), itertools.cycle(["o", "s", "^", "D"])):
            pts = [(x, v) for x, v in zip(steps, values) if v is not None]
            colour = colors.get(name) or (INK if marker == "o" else TRAINING if marker == "s" else next(palette))
            ax.plot([x for x, _ in pts], [v for _, v in pts], "-" + marker, color=colour, label=name)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(circuit_label)
        ax.legend(loc="lower right")
    axes[-1].set_xlabel("training step")
    for ax in axes:
        ax.margins(x=0.03)
    if len(axes) > 1:
        for ax, letter in zip(axes, "abcdefgh"):
            ax.text(-0.22, 1.0, letter, transform=ax.transAxes, fontweight="bold", va="bottom",
                    fontsize=plt.rcParams["axes.titlesize"])
    titled(axes[0], title)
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
