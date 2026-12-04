"""Figures for one or several signatures (DLA, role profiles, the logit lens) and for
activation patching and causal tracing, in the toolkit's style (viz.style).

Every function saves to path (PNG, PDF or SVG, from the extension) and returns the path, or,
with path=None, returns the figure for a notebook to show.
"""

from typing import Dict, Optional, Sequence

import matplotlib.patches as mpatches
import numpy as np
from matplotlib.colors import TwoSlopeNorm

from viz.style import (ATTENTION, COMPONENTS, DATA, DIVERGING, INK, MLP, MUTED, NEGATIVE, NEUTRAL,
                       POSITIVE, SEQUENTIAL, SERIES, TRAINING, component_label, finish, plt, styled,
                       titled)

from ..attribution import LogitLensResult
from ..labellers import SIMPLE_ROLE
from ..patching import PatchingResult
from ..signature import CFSResult

ROLE_COLORS = {"subject": DATA, "object": COMPONENTS, "verb": TRAINING,
               "function": "#5B8BC9", "entity": "#3FA7A3", "other": NEUTRAL}


def _by_size(cfs: CFSResult):
    return sorted(cfs.components.values(), key=lambda c: abs(c.dla_score), reverse=True)


def _component_axis(ax, comps):
    ax.set_xticks(range(len(comps)), [component_label(c.name) for c in comps], rotation=45, ha="right")
    ax.axhline(0, color=MUTED, lw=0.8)


@styled
def plot_dla(cfs: CFSResult, path: Optional[str] = None, title: Optional[str] = "Direct logit attribution",
             max_components: int = 40, legend: bool = True, highlight: Sequence[str] = (),
             horizontal: bool = False):
    """Bar per component, largest |DLA| first: blue favours the target, maroon the alternative,
    grey marginal (|DLA| below epsilon, the shaded band). highlight: components drawn in the
    component colour, all others in grey. horizontal: one row per component, largest |DLA| at the
    top. title=None and legend=False leave out the title and the legend, e.g. for a small panel."""
    comps = _by_size(cfs)[:max_components]
    if not comps:
        return None
    if highlight:
        colors = [COMPONENTS if c.name in set(highlight) else NEUTRAL for c in comps]
        legend = False
    else:
        colors = [NEUTRAL if c.causally_marginal else POSITIVE if c.dla_score >= 0 else NEGATIVE for c in comps]
    if horizontal:
        fig, ax = plt.subplots(figsize=(3.2, 0.28 * len(comps) + 0.8))
        y = np.arange(len(comps))[::-1]
        ax.axvspan(-cfs.epsilon, cfs.epsilon, color=NEUTRAL, alpha=0.35, lw=0, zorder=0)
        ax.barh(y, [c.dla_score for c in comps], color=colors, height=0.68, zorder=2)
        ax.set_yticks(y, [component_label(c.name) for c in comps])
        ax.tick_params(axis="y", length=0)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.grid(True, axis="x")
        ax.grid(False, axis="y")
        ax.set_xlabel("DLA")
    else:
        fig, ax = plt.subplots(figsize=(max(4.5, 0.42 * len(comps) + 1), 2.8))
        ax.axhspan(-cfs.epsilon, cfs.epsilon, color=NEUTRAL, alpha=0.35, lw=0, zorder=0)
        ax.bar(range(len(comps)), [c.dla_score for c in comps], color=colors, width=0.7, zorder=2)
        _component_axis(ax, comps)
        ax.set_ylabel("DLA")
    titled(ax, title)
    if legend:
        ax.legend(handles=[mpatches.Patch(color=POSITIVE, label="favours target"),
                           mpatches.Patch(color=NEGATIVE, label="favours alternative"),
                           mpatches.Patch(color=NEUTRAL, label="marginal")], loc="upper right", ncol=3)
    return finish(fig, path)


@styled
def plot_attention_profiles(cfs: CFSResult, path: Optional[str] = None, task: bool = False,
                            title: str = "Attention-role profiles"):
    """Heatmap of profiled heads x roles (shared roles at the signature's level, or task roles
    with task=True): the share of each head's attention on each role."""
    heads = [c for c in cfs.causal_components()
             if (c.task_profile if task else c.attention_profile)
             and sum((c.task_profile if task else c.attention_profile).values()) > 0]
    if not heads:
        return None
    roles = list(cfs.task_roles) if task else list(cfs.linguistic_roles)
    data = np.array([[(c.task_profile if task else c.attention_profile).get(r, 0.0) for r in roles]
                     for c in heads])
    fig, ax = plt.subplots(figsize=(1.6 + 0.8 * len(roles), 1.2 + 0.36 * len(heads)))
    im = ax.imshow(data, cmap=SEQUENTIAL, aspect="auto", vmin=0, vmax=1)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(range(len(roles)), [r.replace("_", " ") for r in roles], rotation=30, ha="right")
    ax.set_yticks(range(len(heads)), [component_label(c.name) for c in heads])
    ax.tick_params(length=0)
    for i in range(len(heads)):
        for j in range(len(roles)):
            ax.text(j, i, f"{data[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if data[i, j] > 0.55 else INK)
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cbar.outline.set_visible(False)
    cbar.set_label("share of attention")
    titled(ax, title)
    return finish(fig, path)


@styled
def plot_cfs_summary(cfs: CFSResult, path: Optional[str] = None, title: str = "Signature",
                     max_components: int = 40):
    """DLA bars coloured by each head's dominant shared role, in simple roles
    (MLPs and marginal components grey)."""
    comps = _by_size(cfs)[:max_components]
    if not comps:
        return None
    colors = [NEUTRAL if c.causally_marginal or c.dominant_role() is None
              else ROLE_COLORS[SIMPLE_ROLE[c.dominant_role()]] for c in comps]
    fig, ax = plt.subplots(figsize=(max(4.5, 0.42 * len(comps) + 1), 2.8))
    ax.bar(range(len(comps)), [c.dla_score for c in comps], color=colors, width=0.7, zorder=2)
    _component_axis(ax, comps)
    ax.set_ylabel("direct logit attribution")
    titled(ax, title)
    ax.legend(handles=[mpatches.Patch(color=c, label=r) for r, c in ROLE_COLORS.items() if r != "other"]
              + [mpatches.Patch(color=NEUTRAL, label="other, MLP or marginal")],
              loc="upper right", ncol=3)
    return finish(fig, path)


@styled
def plot_dla_comparison(signatures: Dict[str, CFSResult], path: Optional[str] = None,
                        title: str = "|DLA| across circuits", epsilon: float = 0.05):
    """|DLA| of every component, one column per signature, with the mean as a bar."""
    if not signatures:
        return None
    fig, ax = plt.subplots(figsize=(max(4.5, 0.9 * len(signatures) + 1.5), 2.8))
    rng = np.random.default_rng(42)
    for i, cfs in enumerate(signatures.values()):
        s = [abs(c.dla_score) for c in cfs.components.values()]
        if s:
            ax.bar(i, np.mean(s), width=0.5, color=DATA, alpha=0.15, zorder=1)
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(s)), s, s=14, color=DATA, alpha=0.8, lw=0, zorder=2)
    ax.axhline(epsilon, color=MUTED, ls="--", lw=0.8)
    ax.set_xticks(range(len(signatures)), list(signatures), rotation=30, ha="right")
    ax.set_ylabel("|direct logit attribution|")
    titled(ax, title)
    return finish(fig, path)


@styled
def plot_logit_lens(ll: LogitLensResult, path: Optional[str] = None, title: str = "Logit lens"):
    """Left: answer logit after each layer (mean and standard error), with the layer where it
    turns positive when it starts at or below zero. Right: per-layer DLA of attention and MLP."""
    if not ll.per_layer:
        return None
    layers = np.arange(ll.n_layers)
    mean = np.array(ll.per_layer)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"wspace": 0.35})
    a.plot(layers, mean, color=DATA, marker="o", zorder=3)
    if ll.curves:
        se = np.std(np.array(ll.curves), axis=0) / np.sqrt(len(ll.curves))
        a.fill_between(layers, mean - se, mean + se, color=DATA, alpha=0.12, lw=0)
    a.axhline(0, color=MUTED, lw=0.8)
    cross = ll.crossing_layer()
    if cross is not None and mean[0] <= 0 < mean[cross]:
        a.axvline(cross, color=INK, ls=":", lw=1)
        a.annotate("target overtakes\nalternative", (cross, 0.97), xycoords=("data", "axes fraction"),
                   xytext=(4, 0), textcoords="offset points", fontsize=8, va="top")
    a.set_xticks(layers)
    a.set_xlabel("layer")
    a.set_ylabel("answer logit")
    titled(a, title)
    w = 0.38
    b.bar(layers - w / 2, [d["attn"] for d in ll.per_layer_dla], w, color=ATTENTION, label="attention", zorder=2)
    b.bar(layers + w / 2, [d["mlp"] for d in ll.per_layer_dla], w, color=MLP, label="MLP", zorder=2)
    b.axhline(0, color=MUTED, lw=0.8)
    b.set_xticks(layers)
    b.set_xlabel("layer")
    b.set_ylabel("direct logit attribution")
    titled(b, "Per-layer DLA")
    b.legend(loc="upper left")
    return finish(fig, path)


@styled
def plot_logit_lens_overlay(lenses: Dict[str, LogitLensResult], path: Optional[str] = None,
                            title: str = "Logit lens"):
    """One curve per signature, against relative depth so models of different depth align."""
    if not lenses:
        return None
    fig, ax = plt.subplots(figsize=(5.6, 2.8))
    for (name, ll), colour in zip(lenses.items(), SERIES * 4):
        if ll.per_layer:
            ax.plot(np.arange(ll.n_layers) / max(ll.n_layers - 1, 1), ll.per_layer, marker="o",
                    color=colour, label=name)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xlabel("relative depth")
    ax.set_ylabel("answer logit")
    titled(ax, title)
    ax.legend(loc="best")
    return finish(fig, path)


def _position_label(label: str) -> str:
    return label.replace("t-", "−") if label.startswith("t-") else label


@styled
def plot_patching(result: PatchingResult, path: Optional[str] = None, prompt: Optional[int] = None,
                  title: Optional[str] = None):
    """Heatmap of layers against positions (or heads): the mean over prompts, or one prompt
    with its own tokens. Blue marks activations that restore the clean behaviour, maroon those
    that push the other way, near-white no effect; the scale runs from -1 to 1 (wider if needed)."""
    if prompt is None:
        scores, labels = result.scores, [_position_label(t) for t in result.labels]
    else:
        scores, labels = result.per_prompt[prompt], [repr(t)[1:-1] for t in result.tokens[prompt]]
        if result.component == "heads":
            labels = result.labels
    if scores.size == 0:
        return None
    limit = max(1.0, float(np.abs(scores).max()))
    rows, cols = scores.shape
    fig, ax = plt.subplots(figsize=(max(4.0, 0.42 * cols + 1.8), max(2.4, 0.38 * rows + 1.2)))
    im = ax.imshow(scores, cmap=DIVERGING, norm=TwoSlopeNorm(0, -limit, limit), aspect="auto", origin="lower")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, cols), minor=True)
    ax.set_yticks(np.arange(-0.5, rows), minor=True)
    ax.grid(which="minor", color="white", lw=1.0)
    ax.tick_params(which="both", length=0)
    rotate = prompt is not None or result.component == "heads"
    ax.set_xticks(range(len(labels)), labels, rotation=45 if rotate else 0, ha="right" if rotate else "center")
    ax.set_yticks(range(rows))
    ax.set_xlabel("head" if result.component == "heads"
                  else "token position (from the end)" if prompt is None else "token")
    ax.set_ylabel("layer")
    what = {"patching": "Activation patching", "tracing": "Causal tracing"}[result.method]
    where = {"resid": "residual stream", "mlp": "MLP outputs", "attn": "attention outputs",
             "heads": "attention heads"}.get(result.component, result.component)
    titled(ax, title or f"{what}, {where}")
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.outline.set_visible(False)
    cbar.set_label("share of clean behaviour restored")
    return finish(fig, path)
