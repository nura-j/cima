"""Structural features and motifs of a stored circuit.

Depths are relative to the model: layer / n_layers. Sizes are relative to
the model's attention heads (n_layers * n_heads). The features read the
circuit record as stored: every node (including the input node, stored with
type 'mlp') and every edge (including edges into the readout).
"""

import math
import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional

MOTIFS = (
    "attn_to_attn",            # at least two attention -> attention edges
    "attn_feeds_mlp",          # an attention -> MLP edge
    "mlp_gates_attn",          # an MLP -> attention edge
    "attn_chain_3",            # a path attention -> attention -> attention
    "attn_mlp_attn_sandwich",  # a path attention -> MLP -> attention
    "scaffold_event_entity",   # a path attention -> attention -> MLP
    "early_circuit",           # starts in the first third (depth_min < 0.33)
    "late_circuit",            # ends in the last third (depth_max > 0.67)
    "deep_span",               # spans more than half the depth
    "shallow_span",            # spans less than a third
    "attn_dominant",           # more than 75% attention heads
    "balanced_mix",            # 33-67% attention heads
    "mlp_heavy",               # under 50% heads and at least two MLPs
    "has_skip_connections",    # an edge skipping a layer
    "has_hub_node",            # a node with degree >= mean + 1 sd
    "early_attn_peak",         # most heads in a layer with (layer+1)/L <= 0.3
    "mid_layer_attn_peak",     # ... in (0.3, 0.7)
    "late_attn_peak",          # ... >= 0.7
)

# With ports=True: attention -> attention edges by the input of the receiving head.
PORT_MOTIFS = (
    "q_composition", "k_composition", "v_composition",   # at least one such edge
    "q_dominant", "k_dominant", "v_dominant",            # the most frequent of the three
)

ROLES = ("subject", "object", "verb", "function", "entity", "other")

# With functional=True, from the circuit's Causal Functional Signature.
FUNCTIONAL_MOTIFS = (
    "dla_attn_dominant",       # attention heads carry more than half of the total |DLA|
    "dla_negative_mass",       # at least a quarter of the total |DLA| is negative
    *(f"role_peak_{r}" for r in ROLES),   # the shared role with most |DLA|-weighted attention
)

_PORT = re.compile(r"<([qkv])>$")


def port_counts(nodes: List[Dict], edges: List[Dict]) -> Dict[str, int]:
    """Attention -> attention edges by the receiving head's input (q, k, v)."""
    types = {n.get("name"): n.get("type") for n in nodes}
    counts = {"q": 0, "k": 0, "v": 0}
    for e in edges:
        m = _PORT.search(str(e.get("name", "")))
        if m and types.get(e.get("source")) == "attn" and types.get(e.get("target")) == "attn":
            counts[m[1]] += 1
    return counts


def port_motifs(counts: Dict[str, int]) -> List[str]:
    out = [f"{p}_composition" for p in "qkv" if counts[p] > 0]
    if sum(counts.values()):
        out.append(f"{max('qkv', key=lambda p: (counts[p], -'qkv'.index(p)))}_dominant")
    return out


def functional_summary(components: Dict[str, Dict]) -> Dict[str, Any]:
    """Attention share and negative share of the total |DLA|, and the shared-role
    proportions over profiled heads (|DLA|-weighted after per-head normalisation)."""
    total = negative = attn = role_mass = 0.0
    roles = dict.fromkeys(ROLES, 0.0)
    for name, c in components.items():
        score = float(c["dla_score"])
        mass = abs(score)
        total += mass
        negative += mass if score < 0 else 0.0
        if re.fullmatch(r"a\d+\.h\d+", name):
            attn += mass
            profile = c.get("attention_profile") or {}
            z = sum(profile.get(r, 0.0) for r in ROLES)
            if z > 0:
                for r in ROLES:
                    roles[r] += mass * profile.get(r, 0.0) / z
                role_mass += mass
    return {"attn_share": attn / total if total else 0.0,
            "negative_share": negative / total if total else 0.0,
            "roles": {r: v / role_mass if role_mass else 0.0 for r, v in roles.items()}}


def functional_motifs(summary: Dict[str, Any], roles: bool = True) -> List[str]:
    out = []
    if summary["attn_share"] > 0.5:
        out.append("dla_attn_dominant")
    if summary["negative_share"] >= 0.25:
        out.append("dla_negative_mass")
    if roles and any(summary["roles"].values()):
        out.append(f"role_peak_{max(ROLES, key=lambda r: (summary['roles'][r], -ROLES.index(r)))}")
    return out


def infer_motifs(num_attn: int, num_mlp: int, depth_min: float, depth_max: float,
                 depth_span: float, component_ratio: float, pair_counts: Counter,
                 path3_counts: Counter, skip_connections: int, hub_count: int,
                 layer_attn_profile: Dict[int, float], n_layers: int) -> List[str]:
    """Motif labels of a circuit, in the order of MOTIFS."""
    m = []
    if pair_counts.get(("attn", "attn"), 0) >= 2:
        m.append("attn_to_attn")
    if pair_counts.get(("attn", "mlp"), 0) >= 1:
        m.append("attn_feeds_mlp")
    if pair_counts.get(("mlp", "attn"), 0) >= 1:
        m.append("mlp_gates_attn")
    if path3_counts.get(("attn", "attn", "attn"), 0) >= 1:
        m.append("attn_chain_3")
    if path3_counts.get(("attn", "mlp", "attn"), 0) >= 1:
        m.append("attn_mlp_attn_sandwich")
    if path3_counts.get(("attn", "attn", "mlp"), 0) >= 1:
        m.append("scaffold_event_entity")
    if depth_min < 0.33:
        m.append("early_circuit")
    if depth_max > 0.67:
        m.append("late_circuit")
    if depth_span > 0.5:
        m.append("deep_span")
    if depth_span < 0.33:
        m.append("shallow_span")
    if component_ratio > 0.75:
        m.append("attn_dominant")
    if 0.33 <= component_ratio <= 0.67:
        m.append("balanced_mix")
    if component_ratio < 0.5 and num_mlp >= 2:
        m.append("mlp_heavy")
    if skip_connections > 0:
        m.append("has_skip_connections")
    if hub_count >= 1:
        m.append("has_hub_node")
    if layer_attn_profile:
        peak = max(layer_attn_profile, key=layer_attn_profile.get)
        peak_rel = (peak + 1) / max(n_layers, 1)
        m.append("mid_layer_attn_peak" if 0.3 < peak_rel < 0.7
                 else "early_attn_peak" if peak_rel <= 0.3 else "late_attn_peak")
    return m


def circuit_features(circuit: Dict[str, Any], n_layers: int = 0, n_heads: int = 0,
                     ports: bool = False, functional: Optional[Dict[str, Dict]] = None,
                     functional_roles: bool = True) -> Dict[str, Any]:
    """Features of a record's layer1.circuit.

    n_layers and n_heads default to the values stored in the circuit; depth
    predicates of Pool B need them (model_n_layers). With ports=True the port
    motifs are added; with the components of a Causal Functional Signature
    (functional), the functional motifs.
    """
    nodes = circuit.get("nodes", [])
    edges = circuit.get("edges", [])
    num_attn = sum(1 for n in nodes if n.get("type") == "attn")
    num_mlp = sum(1 for n in nodes if n.get("type") == "mlp")
    total = num_attn + num_mlp or 1

    explicit_layers = n_layers or int(circuit.get("n_layers") or 0)
    n_layers = explicit_layers
    n_heads = n_heads or int(circuit.get("n_heads") or 0)
    raw_layers = [n["layer"] for n in nodes if "layer" in n]
    if n_layers <= 0:
        n_layers = (max(raw_layers) + 1) if raw_layers else 6
    layers = [min(l, n_layers - 1) for l in raw_layers]
    depth_min = min(layers) / n_layers if layers else 0.0
    depth_max = max(layers) / n_layers if layers else 0.0
    depth_mean = sum(layers) / len(layers) / n_layers if layers else 0.0
    depth_span = depth_max - depth_min

    total_heads = n_layers * (n_heads if n_heads > 0 else max(4, num_attn))
    rel_size = len(nodes) / max(total_heads, 1)
    density = len(edges) / len(nodes) if nodes else 0.0

    layer_counts: Dict[int, int] = defaultdict(int)
    for n in nodes:
        if n.get("type") == "attn":
            layer_counts[n.get("layer", 0)] += 1
    layer_attn_profile = {l: c / max(num_attn, 1) for l, c in layer_counts.items()}

    type_of = {n.get("name", f"n{i}"): n.get("type", "?") for i, n in enumerate(nodes)}
    layer_of = {n.get("name", f"n{i}"): n.get("layer", 0) for i, n in enumerate(nodes)}
    in_deg, out_deg = Counter(), Counter()
    for e in edges:
        out_deg[e.get("source", "")] += 1
        in_deg[e.get("target", "")] += 1

    pair_counts, pair_scores = Counter(), {}
    skip = 0
    adj, edge_score = defaultdict(list), {}
    for e in edges:
        s, t = e.get("source", ""), e.get("target", "")
        key = (type_of.get(s, "?"), type_of.get(t, "?"))
        pair_counts[key] += 1
        pair_scores.setdefault(key, []).append(abs(float(e.get("score", 0.0))))
        # A node missing from the stored nodes (the readout) counts as layer 0.
        if abs(layer_of.get(t, 0) - layer_of.get(s, 0)) > 1:
            skip += 1
        adj[s].append(t)
        edge_score[(s, t)] = abs(float(e.get("score", 0.0)))

    path3_counts, path3_scores = Counter(), {}
    for src, mids in adj.items():
        for mid in mids:
            for end in adj.get(mid, []):
                key = (type_of.get(src, "?"), type_of.get(mid, "?"), type_of.get(end, "?"))
                path3_counts[key] += 1
                s1, s2 = edge_score.get((src, mid), 0.0), edge_score.get((mid, end), 0.0)
                path3_scores.setdefault(key, []).append(math.sqrt(s1 * s2) if s1 > 0 and s2 > 0 else 0.0)

    degrees = [in_deg[n.get("name", "")] + out_deg[n.get("name", "")] for n in nodes]
    if len(degrees) > 1:
        mean = sum(degrees) / len(degrees)
        threshold = mean + math.sqrt(sum((d - mean) ** 2 for d in degrees) / len(degrees))
    else:
        threshold = 1.0
    hub_count = sum(1 for d in degrees if d >= threshold)

    motifs = infer_motifs(num_attn, num_mlp, depth_min, depth_max, depth_span,
                          num_attn / total, pair_counts, path3_counts, skip, hub_count,
                          layer_attn_profile, n_layers)
    extra = {}
    if ports:
        counts = port_counts(nodes, edges)
        motifs += port_motifs(counts)
        extra["port_counts"] = counts
    if functional is not None:
        summary = functional_summary(functional)
        motifs += functional_motifs(summary, functional_roles)
        extra["functional"] = summary
    return {
        "num_nodes": len(nodes),
        "num_edges": len(edges),
        "num_attn": num_attn,
        "num_mlp": num_mlp,
        "n_layers": n_layers,
        "model_n_layers": explicit_layers,
        "model_n_heads": n_heads,
        "depth_min": round(depth_min, 4),
        "depth_max": round(depth_max, 4),
        "depth_mean": round(depth_mean, 4),
        "depth_span": round(depth_span, 4),
        "component_ratio_float": round(num_attn / total, 4),
        "component_ratio_str": f"{num_attn}:{num_mlp}",
        "rel_size": round(rel_size, 4),
        "density": round(density, 4),
        "attn_fraction_of_model": round(num_attn / max(total_heads, 1), 4),
        "skip_connections": skip,
        "hub_count": hub_count,
        "pair_mean_score": {str(k): sum(v) / len(v) for k, v in pair_scores.items()},
        "path3_mean_score": {str(k): sum(v) / len(v) for k, v in path3_scores.items()},
        "motifs": motifs,
        **extra,
    }
