"""Pool A: fixed clause templates over aggregate facts and motifs.

Thresholds come from the positive training circuits (with the margins of
ILPConfig); the motifs are the ones that best separate positives from
negatives (information gain, by default weighted by the motif's mean edge
attribution in the positives).
"""

import math
from typing import Any, Dict, List, Optional, Tuple

from .config import ILPConfig

# Edge-type pair or path that a motif stands for (for the attribution weight).
MOTIF_EDGES = {
    "attn_to_attn": ("attn", "attn"),
    "attn_feeds_mlp": ("attn", "mlp"),
    "mlp_gates_attn": ("mlp", "attn"),
    "attn_chain_3": ("attn", "attn", "attn"),
    "attn_mlp_attn_sandwich": ("attn", "mlp", "attn"),
    "scaffold_event_entity": ("attn", "attn", "mlp"),
}


def _entropy(p: float) -> float:
    return 0.0 if p <= 0.0 or p >= 1.0 else -p * math.log2(p) - (1 - p) * math.log2(1 - p)


def _gini(pos: int, total: int) -> float:
    if total == 0:
        return 0.0
    p = pos / total
    return 1.0 - p * p - (1.0 - p) * (1.0 - p)


def motif_scores(motif: str, pos: List[Dict], neg: List[Dict]) -> Dict[str, Any]:
    """Information gain, gain ratio, Gini drop, attribution weight, attribution-weighted
    gain (ig * (1 + weight)) and the contingency counts of one motif."""
    n_pos, n_neg = len(pos), len(neg)
    n_all = n_pos + n_neg
    if n_all == 0:
        return {"ig": 0.0, "gain_ratio": 0.0, "gini_drop": 0.0, "attr_weight": 0.0,
                "attr_ig": 0.0, "tp": 0, "fp": 0, "tn": 0, "fn": 0}
    tp = sum(1 for f in pos if motif in f.get("motifs", []))
    fp = sum(1 for f in neg if motif in f.get("motifs", []))
    tn, fn = n_neg - fp, n_pos - tp
    n_with, n_without = tp + fp, tn + fn
    h_cond = ((n_with / n_all) * (_entropy(tp / n_with) if n_with else 0.0)
              + (n_without / n_all) * (_entropy(fn / n_without) if n_without else 0.0))
    ig = max(0.0, _entropy(n_pos / n_all) - h_cond)
    h_split = _entropy(n_with / n_all)
    gain_ratio = ig / h_split if h_split > 1e-9 else ig
    gini_after = ((n_with / n_all) * (_gini(tp, n_with) if n_with else 0.0)
                  + (n_without / n_all) * (_gini(fn, n_without) if n_without else 0.0))
    gini_drop = max(0.0, _gini(n_pos, n_all) - gini_after)

    key = MOTIF_EDGES.get(motif)
    weights = []
    if key is not None:
        table = "pair_mean_score" if len(key) == 2 else "path3_mean_score"
        weights = [v for f in pos for v in [f.get(table, {}).get(str(key), 0.0)] if v > 0.0]
    attr_weight = sum(weights) / len(weights) if weights else 0.0
    return {"ig": round(ig, 6), "gain_ratio": round(gain_ratio, 6), "gini_drop": round(gini_drop, 6),
            "attr_weight": round(attr_weight, 6), "attr_ig": round(ig * (1.0 + attr_weight), 6),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn}


def rank_motifs(pos: List[Dict], neg: List[Dict], config: Optional[ILPConfig] = None
                ) -> List[Tuple[str, float]]:
    """Motifs seen in the positives with a positive score, best first (ties by name)."""
    config = config or ILPConfig.paper()
    seen = {m for f in pos for m in f.get("motifs", [])}
    ranked = []
    for motif in seen:
        score = motif_scores(motif, pos, neg)[config.motif_metric]
        if score > 0.0:
            ranked.append((motif, score))
    ranked.sort(key=lambda x: (-x[1], x[0]))
    return ranked[:config.max_ranked_motifs]


def generate_pool_a(target: str, pos: List[Dict], neg: List[Dict],
                    config: Optional[ILPConfig] = None) -> List[str]:
    """Template clauses for one target from the positive and negative feature dicts."""
    config = config or ILPConfig.paper()
    t = target
    if not pos:
        return [f"arch_{t}(C) :- size(C, N), N > 0."]
    lo = max(0, min(round(f["depth_min"] * f["n_layers"]) for f in pos) - config.layer_margin)
    hi = max(round(f["depth_max"] * f["n_layers"]) for f in pos) + config.layer_margin
    size = max(f["num_nodes"] for f in pos) + config.size_margin
    ratio = round(max(0.0, sum(f["component_ratio_float"] for f in pos) / len(pos)
                      - config.ratio_margin), 2)
    rel = round(max(f["rel_size"] for f in pos) + config.rel_size_margin, 3)
    top = [m for m, _ in rank_motifs(pos, neg, config)[:config.template_motifs]]
    common = set(pos[0].get("motifs", []))
    for f in pos[1:]:
        common &= set(f.get("motifs", []))

    span = f"layer_span(C, Lmin, Lmax), Lmin >= {lo}, Lmax =< {hi}"
    out = [
        f"arch_{t}(C) :- size(C, N), N < {size}.",
        f"arch_{t}(C) :- {span}, size(C, N), N < {size}.",
        f"arch_{t}(C) :- {span}, component_ratio(C, attention, R), R > {ratio}.",
        f"arch_{t}(C) :- rel_size(C, S), S =< {rel}, component_ratio(C, attention, R), R > {ratio}.",
    ]
    for motif in top:
        out.append(f"arch_{t}(C) :- has_motif(C, {motif}), {span}, "
                   f"component_ratio(C, attention, R), R > {ratio}, size(C, N), N < {size}.")
    for motif in sorted(common)[:config.common_motif_templates]:
        out.append(f"arch_{t}(C) :- has_motif(C, {motif}), component_ratio(C, attention, R), R > {ratio}.")
    if any(f.get("skip_connections", 0) > 0 for f in pos):
        out.append(f"arch_{t}(C) :- has_skip_connections(C), size(C, N), N < {size}.")
    if any(f.get("hub_count", 0) > 0 for f in pos):
        out.append(f"arch_{t}(C) :- has_hub_node(C), {span}.")
    if len(top) >= 2:
        out.append(f"arch_{t}(C) :- has_motif(C, {top[0]}), has_motif(C, {top[1]}), {span}, "
                   f"component_ratio(C, attention, R), R > {ratio}, size(C, N), N < {size}.")
    return out
