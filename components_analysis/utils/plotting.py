"""Figures for one or several signatures (DLA, role profiles, the logit lens) and for
activation patching and causal tracing."""

from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import matplotlib.pyplot as plt
import numpy as np

from ..attribution import LogitLensResult
from ..labellers import SIMPLE_ROLE
from ..patching import PatchingResult
from ..signature import CFSResult

POSITIVE, NEGATIVE, MARGINAL = "#10B981", "#EF4444", "#CBD5E1"
ROLE_COLORS = {"subject": "#3B82F6", "object": "#F59E0B", "verb": "#8B5CF6",
               "function": "#EC4899", "entity": "#10B981", "other": "#94A3B8"}
ATTN, MLP = "#6366F1", "#F59E0B"
# Diverging blue <-> red with a neutral grey midpoint at zero.
DIVERGING = LinearSegmentedColormap.from_list("patching", ["#257de0", "#efefef", "#ec4647"])


def _save(fig, path: str):
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _by_size(cfs: CFSResult):
    return sorted(cfs.components.values(), key=lambda c: abs(c.dla_score), reverse=True)


def plot_dla(cfs: CFSResult, path: str, title: str = "DLA per component",
             max_components: int = 40):
    """Bar per component, largest |delta| first; grey below epsilon."""
    comps = _by_size(cfs)[:max_components]
    if not comps:
        return None
    colors = [MARGINAL if c.causally_marginal else POSITIVE if c.dla_score >= 0 else NEGATIVE
              for c in comps]
    fig, ax = plt.subplots(figsize=(max(6, 0.35 * len(comps)), 4))
    ax.bar(range(len(comps)), [c.dla_score for c in comps], color=colors)
    for y in (cfs.epsilon, -cfs.epsilon):
        ax.axhline(y, color=NEGATIVE, ls="--", lw=0.8, alpha=0.5)
    ax.axhline(0, color="#64748B", lw=0.5)
    ax.set_xticks(range(len(comps)))
    ax.set_xticklabels([c.name for c in comps], rotation=60, ha="right", fontsize=8)
    ax.set_ylabel(r"$\delta_v$")
    ax.set_title(f"{title} (n={cfs.num_examples})")
    ax.legend(handles=[mpatches.Patch(color=POSITIVE, label="positive"),
                       mpatches.Patch(color=NEGATIVE, label="negative"),
                       mpatches.Patch(color=MARGINAL, label=f"|δ| < {cfs.epsilon}")], fontsize=8)
    return _save(fig, path)


def plot_attention_profiles(cfs: CFSResult, path: str, task: bool = False,
                            title: str = "Attention-role profiles"):
    """Heatmap of profiled heads x roles (shared roles at the signature's level, or
    task roles with task=True)."""
    heads = [c for c in cfs.causal_components()
             if (c.task_profile if task else c.attention_profile)
             and sum((c.task_profile if task else c.attention_profile).values()) > 0]
    if not heads:
        return None
    roles = list(cfs.task_roles) if task else list(cfs.linguistic_roles)
    data = np.array([[(c.task_profile if task else c.attention_profile).get(r, 0.0) for r in roles]
                     for c in heads])
    fig, ax = plt.subplots(figsize=(1 + 0.9 * len(roles), max(2.5, 0.4 * len(heads))))
    im = ax.imshow(data, cmap="YlOrRd", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(len(roles)))
    ax.set_xticklabels(roles, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(len(heads)))
    ax.set_yticklabels([c.name for c in heads], fontsize=8)
    for i in range(len(heads)):
        for j in range(len(roles)):
            ax.text(j, i, f"{data[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if data[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(title)
    return _save(fig, path)


def plot_cfs_summary(cfs: CFSResult, path: str, title: str = "Signature",
                     max_components: int = 40):
    """DLA bars coloured by each head's dominant shared role, in simple roles
    (MLPs and marginal grey)."""
    comps = _by_size(cfs)[:max_components]
    if not comps:
        return None
    colors = [MARGINAL if c.causally_marginal or c.dominant_role() is None
              else ROLE_COLORS[SIMPLE_ROLE[c.dominant_role()]] for c in comps]
    fig, ax = plt.subplots(figsize=(max(6, 0.35 * len(comps)), 4))
    ax.bar(range(len(comps)), [c.dla_score for c in comps], color=colors)
    ax.axhline(0, color="#64748B", lw=0.5)
    ax.set_xticks(range(len(comps)))
    ax.set_xticklabels([c.name for c in comps], rotation=60, ha="right", fontsize=8)
    ax.set_ylabel(r"$\delta_v$")
    ax.set_title(title)
    ax.legend(handles=[mpatches.Patch(color=c, label=r) for r, c in ROLE_COLORS.items()]
              + [mpatches.Patch(color=MARGINAL, label="MLP / marginal")], fontsize=7, ncol=2)
    return _save(fig, path)


def plot_dla_comparison(signatures: Dict[str, CFSResult], path: str,
                        title: str = "|DLA| across circuits", epsilon: float = 0.05):
    """|delta| of every component, one column per signature."""
    if not signatures:
        return None
    fig, ax = plt.subplots(figsize=(max(6, 0.8 * len(signatures)), 4))
    rng = np.random.default_rng(42)
    for i, cfs in enumerate(signatures.values()):
        s = [abs(c.dla_score) for c in cfs.components.values()]
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(s)), s, s=18, alpha=0.7)
        if s:
            ax.bar(i, np.mean(s), width=0.4, alpha=0.2)
    ax.axhline(epsilon, color=NEGATIVE, ls="--", lw=0.8, label=f"ε={epsilon}")
    ax.set_xticks(range(len(signatures)))
    ax.set_xticklabels(list(signatures), rotation=30, ha="right")
    ax.set_ylabel(r"$|\delta_v|$")
    ax.set_title(title)
    ax.legend(fontsize=8)
    return _save(fig, path)


def plot_logit_lens(ll: LogitLensResult, path: str, title: str = "Logit lens"):
    """Left: answer logit after each layer (mean +- s.e.). Right: per-layer DLA of
    attention and MLP outputs."""
    if not ll.per_layer:
        return None
    layers = np.arange(ll.n_layers)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4))
    mean = np.array(ll.per_layer)
    a.plot(layers, mean, lw=2)
    if ll.curves:
        se = np.std(np.array(ll.curves), axis=0) / np.sqrt(len(ll.curves))
        a.fill_between(layers, mean - se, mean + se, alpha=0.2)
    a.axhline(0, color="black", ls="--", lw=0.8, alpha=0.4)
    a.set_xlabel("layer")
    a.set_ylabel("answer logit")
    a.set_title(f"{title} (n={ll.num_examples})")
    w = 0.4
    b.bar(layers - w / 2, [d["attn"] for d in ll.per_layer_dla], w, color=ATTN, label="attention")
    b.bar(layers + w / 2, [d["mlp"] for d in ll.per_layer_dla], w, color=MLP, label="MLP")
    b.axhline(0, color="black", ls="--", lw=0.8, alpha=0.4)
    b.set_xlabel("layer")
    b.set_ylabel("DLA")
    b.set_title("Per-layer DLA")
    b.legend(fontsize=8)
    return _save(fig, path)


def plot_logit_lens_overlay(lenses: Dict[str, LogitLensResult], path: str,
                            title: str = "Logit lens"):
    """One curve per signature, against relative depth so models of different depth align."""
    if not lenses:
        return None
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, ll in lenses.items():
        if ll.per_layer:
            ax.plot(np.arange(ll.n_layers) / max(ll.n_layers - 1, 1), ll.per_layer, lw=2, label=name)
    ax.axhline(0, color="black", ls="--", lw=0.8, alpha=0.4)
    ax.set_xlabel("relative depth")
    ax.set_ylabel("answer logit")
    ax.set_title(title)
    ax.legend(fontsize=8)
    return _save(fig, path)


def plot_patching(result: PatchingResult, path: str, prompt: int = None, title: str = None):
    """Heatmap of layers against positions (or heads): the mean over prompts, or
    one prompt with its own tokens. Red marks activations that restore the
    clean behaviour, blue those that push the other way, grey no effect."""
    if prompt is None:
        scores, labels = result.scores, result.labels
    else:
        scores, labels = result.per_prompt[prompt], result.tokens[prompt]
        if result.component == "heads":
            labels = result.labels
    if scores.size == 0:
        return None
    limit = max(float(np.abs(scores).max()), 1e-6)
    fig, ax = plt.subplots(figsize=(max(4, 0.45 * scores.shape[1] + 2), max(3, 0.3 * scores.shape[0] + 1.5)))
    im = ax.imshow(scores, cmap=DIVERGING, norm=TwoSlopeNorm(0, -limit, limit), aspect="auto",
                   origin="lower")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([repr(t)[1:-1] for t in labels], rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(scores.shape[0]))
    ax.set_xlabel("head" if result.component == "heads" else "position")
    ax.set_ylabel("layer")
    what = {"patching": f"Activation patching ({result.settings.get('direction', '')})",
            "tracing": "Causal tracing"}[result.method]
    n = len(result.per_prompt) if prompt is None else 1
    ax.set_title(title or f"{what}, {result.component} (n={n})")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("share of the clean behaviour")
    return _save(fig, path)
