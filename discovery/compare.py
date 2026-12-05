"""Comparing circuits across tasks, framings and splits from their records.

Records are keyed <task>_<framing>_s<split>, as discovery writes them, and each holds the
circuit's scored edges and, with a sweep, its faithfulness at every budget. A circuit at
budget k is the k edges of largest |score| (top-k circuits are nested). Besides the comparisons,
faithfulness_area and circuit_composition summarise one circuit, and group_values groups such
per-circuit values by task or framing.
"""

import itertools
import re
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

RELATIONS = ("same task, same framing", "same task, other framing", "other task")


def parse_key(key: str) -> Tuple[str, str, str]:
    """(task, framing, split) of a record key such as 'sva_v1_s0'."""
    task, framing, split = key.rsplit("_", 2)
    return task, framing, split


def top_edges(record: dict, k: Optional[int] = None) -> Set[str]:
    """Names of the circuit's k edges of largest |score| (all its edges without k)."""
    edges = sorted(record["layer1"]["circuit"]["edges"], key=lambda e: -abs(e.get("score") or 0.0))
    return {e["name"] for e in (edges if k is None else edges[:k])}


def top_nodes(record: dict, k: Optional[int] = None) -> Set[str]:
    """Components (heads and MLPs) joined by the circuit's k edges of largest |score|; the input
    and the logits, which every circuit has, are left out."""
    names = top_edges(record, k)
    nodes = set()
    for e in record["layer1"]["circuit"]["edges"]:
        if e["name"] in names:
            nodes |= {re.sub(r"<[qkv]>$", "", n) for n in (e["source"], e["target"])}
    return nodes - {"input", "logits"}


UNITS = {"edges": top_edges, "nodes": top_nodes}


def jaccard(a: Set[str], b: Set[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


def shared_edges(records: Dict[str, dict], k: Optional[int] = None) -> Set[str]:
    """Edges that are in every one of the circuits at budget k."""
    sets = [top_edges(r, k) for r in records.values()]
    return set.intersection(*sets) if sets else set()


def _sweep(record: dict) -> dict:
    """The record's faithfulness at every budget of its sweep, {budget: {'faithfulness': ...}}."""
    return ((record.get("layer1") or {}).get("metrics") or {}).get("k_sweep") or {}


def faithfulness_curves(records: Dict[str, dict], by: Optional[str] = "task",
                        quantiles: Sequence[float] = (0.25, 0.5, 0.75)) -> Dict[str, Dict[int, List[float]]]:
    """{group: {budget: [quantiles of faithfulness]}} over the circuits of each group.

    by is 'task', 'framing' or None (one group, 'all').
    """
    groups: Dict[str, Dict[int, list]] = {}
    for key, rec in records.items():
        sweep = _sweep(rec)
        if not sweep:
            continue
        task, framing, _ = parse_key(key)
        g = {"task": task, "framing": framing, None: "all"}[by]
        for k, v in sweep.items():
            groups.setdefault(g, {}).setdefault(int(k), []).append(v["faithfulness"])
    return {g: {k: [float(q) for q in np.quantile(v, quantiles)] for k, v in sorted(per_k.items())}
            for g, per_k in sorted(groups.items())}


def edge_overlap(records: Dict[str, dict], k: Optional[int] = None,
                 unit: str = "edges") -> Dict[Tuple[str, str], float]:
    """Jaccard overlap at budget k, |A & B| / |A | B|, for every pair of circuits: of their edge
    sets, or with unit='nodes' of their component sets."""
    if unit not in UNITS:
        raise ValueError(f"unit must be one of {sorted(UNITS)}")
    sets = {key: UNITS[unit](rec, k) for key, rec in records.items()}
    return {(a, b): jaccard(sets[a], sets[b]) for a, b in itertools.combinations(sorted(sets), 2)}


def edge_frequency(records: Dict[str, dict], k: Optional[int] = None) -> Dict[str, int]:
    """Number of the circuits that contain each edge at budget k, most frequent first; the
    edges in all of them are shared_edges."""
    counts = Counter(name for rec in records.values() for name in top_edges(rec, k))
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def edge_presence(records: Dict[str, dict], k: Optional[int] = None) -> Dict[str, Dict[str, bool]]:
    """{edge: {circuit key: whether the circuit contains the edge at budget k}} for every edge of
    any of the circuits, the edges in most circuits first and the keys in sorted order."""
    sets = {key: top_edges(rec, k) for key, rec in sorted(records.items())}
    return {edge: {key: edge in s for key, s in sets.items()} for edge in edge_frequency(records, k)}


def _area(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.sum((y[1:] + y[:-1]) / 2 * np.diff(x)))


def faithfulness_area(record: dict, scale: str = "log") -> Dict[str, float]:
    """Area under the circuit's faithfulness curve over the budgets of its sweep, with the budget
    axis rescaled to [0, 1] (on a log scale by default, or scale='linear'). 'area' is 1 for a
    circuit that recovers the full model at every budget; 'distance', the area between the curve
    and 1, is 0 for it and also counts faithfulness above 1. A single budget gives its own values;
    a record without a sweep gives NaN. Compare areas only between records of the same budgets."""
    if scale not in ("log", "linear"):
        raise ValueError("scale must be 'log' or 'linear'")
    points = sorted((int(k), float(v["faithfulness"])) for k, v in _sweep(record).items()
                    if v.get("faithfulness") is not None)
    if not points:
        return {"area": float("nan"), "distance": float("nan")}
    k = np.array([p[0] for p in points], dtype=float)
    f = np.array([p[1] for p in points])
    if len(k) == 1:
        return {"area": float(f[0]), "distance": float(abs(1 - f[0]))}
    x = np.log(k) if scale == "log" else k
    x = (x - x[0]) / (x[-1] - x[0])
    return {"area": _area(x, f), "distance": _area(x, np.abs(1 - f))}


def _component(name: str) -> Tuple[str, int]:
    """('head' | 'mlp' | name, layer) of a node name such as a5.h2<v>, m3, input or logits."""
    name = re.sub(r"<[qkv]>$", "", name)
    m = re.fullmatch(r"a(\d+)\.h\d+", name)
    if m:
        return "head", int(m.group(1))
    m = re.fullmatch(r"m(\d+)", name)
    return ("mlp", int(m.group(1))) if m else (name, -1)


def circuit_composition(record: dict, k: Optional[int] = None) -> Dict[str, int]:
    """What the circuit's k edges of largest |score| join: its edges, components (heads and
    MLPs, without the input and the logits), heads and MLPs, the first and last layer of its
    components (-1 without any), and its edges by where they end (into a head's query, key or
    value, into an MLP or into the logits) and by whether they leave the input."""
    names = top_edges(record, k)
    edges = [e for e in record["layer1"]["circuit"]["edges"] if e["name"] in names]
    kinds = {}
    for e in edges:
        for n in (e["source"], e["target"]):
            kind, layer = _component(n)
            if kind in ("head", "mlp"):
                kinds[re.sub(r"<[qkv]>$", "", n)] = (kind, layer)
    layers = [layer for _, layer in kinds.values()]
    port = Counter(m.group(1) for m in (re.search(r"<([qkv])>$", e["name"]) for e in edges) if m)
    return {"edges": len(edges), "components": len(kinds),
            "heads": sum(kind == "head" for kind, _ in kinds.values()),
            "mlps": sum(kind == "mlp" for kind, _ in kinds.values()),
            "first_layer": min(layers, default=-1), "last_layer": max(layers, default=-1),
            "into_q": port["q"], "into_k": port["k"], "into_v": port["v"],
            "into_mlp": sum(_component(e["target"])[0] == "mlp" for e in edges),
            "into_logits": sum(e["target"] == "logits" for e in edges),
            "from_input": sum(e["source"] == "input" for e in edges)}


def group_values(values: Dict[str, float], by: str = "task") -> Dict[str, List[float]]:
    """Per-circuit values, {record key: value} (e.g. each circuit's faithfulness_area), as
    {task or framing: [values]}, sorted by group, with NaN left out."""
    if by not in ("task", "framing"):
        raise ValueError("by must be 'task' or 'framing'")
    out: Dict[str, List[float]] = {}
    for key, v in sorted(values.items()):
        task, framing, _ = parse_key(key)
        if v is not None and v == v:
            out.setdefault(task if by == "task" else framing, []).append(float(v))
    return dict(sorted(out.items()))


def overlap_by_relation(records: Dict[str, dict], k: Optional[int] = None,
                        unit: str = "edges") -> Dict[str, List[float]]:
    """Pairwise overlaps grouped by how the two circuits relate: same task and framing (found on
    different splits, so on different pairs), same task in another framing, or another task."""
    out: Dict[str, List[float]] = {r: [] for r in RELATIONS}
    for (a, b), j in edge_overlap(records, k, unit).items():
        (ta, fa, _), (tb, fb, _) = parse_key(a), parse_key(b)
        out[RELATIONS[2] if ta != tb else RELATIONS[0] if fa == fb else RELATIONS[1]].append(j)
    return out


def overlap_by_framing(records: Dict[str, dict], task: str, k: Optional[int] = None,
                       framings: Optional[Iterable[str]] = None, unit: str = "edges") -> Dict[str, Dict[str, float]]:
    """{framing: {framing: mean overlap}} between the circuits of one task; the diagonal
    compares circuits of the same framing on different splits."""
    own = {key: rec for key, rec in records.items() if parse_key(key)[0] == task}
    framings = sorted({parse_key(key)[1] for key in own}) if framings is None else list(framings)
    pairs = edge_overlap(own, k, unit)
    out = {}
    for fa in framings:
        out[fa] = {}
        for fb in framings:
            vals = [j for (a, b), j in pairs.items() if {parse_key(a)[1], parse_key(b)[1]} == {fa, fb}
                    and (fa != fb or parse_key(a)[1] == parse_key(b)[1])]
            out[fa][fb] = float(np.mean(vals)) if vals else float("nan")
    return out


def transfer_by_framing(scores: Dict[Tuple[str, str], float],
                        task: Optional[str] = None) -> Dict[str, Dict[str, float]]:
    """{circuit framing: {pairs framing: mean faithfulness}} from transfer_faithfulness: how well
    the circuits found on one framing explain the pairs of each framing. A circuit is never
    scored on its own split, so the diagonal is measured on held-out pairs of the same framing."""
    groups: Dict[str, Dict[str, list]] = {}
    for (circuit, pairs), f in scores.items():
        (tc, fc, sc), (tp, fp, sp) = parse_key(circuit), parse_key(pairs)
        if (task is not None and (tc != task or tp != task)) or (tc, fc, sc) == (tp, fp, sp):
            continue
        if not np.isnan(f):
            groups.setdefault(fc, {}).setdefault(fp, []).append(f)
    return {fc: {fp: float(np.mean(v)) for fp, v in sorted(row.items())} for fc, row in sorted(groups.items())}


def _ranks(x: np.ndarray) -> np.ndarray:
    """Ranks with ties given their average rank."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    ranks[order] = np.arange(len(x), dtype=float)
    for v in np.unique(x):
        tie = x == v
        ranks[tie] = ranks[tie].mean()
    return ranks


def accuracy_vs_faithfulness(records: Dict[str, dict], coverage: Dict[str, dict], k: int,
                             of: str = "valid") -> dict:
    """Share of each task-framing's pairs that the model gets right (it prefers the target on the
    clean prompt and the alternative on the corrupted one) against the faithfulness of its circuits
    at budget k, with the Spearman correlation over the circuits.

    of='valid' counts over the pairs that pass the length and single-token checks, of='all' over
    all generated pairs (the share that filtering keeps). coverage is the 'coverage' block of the
    filter's coverage.json ({'<task>_<framing>': {'n_raw', 'n_single_token', 'n_both_correct', ...}}).
    """
    if of not in ("valid", "all"):
        raise ValueError("of must be 'valid' or 'all'")
    rows = []
    for key, rec in sorted(records.items()):
        task, framing, _ = parse_key(key)
        cov = coverage.get(f"{task}_{framing}") or {}
        total = cov.get("n_single_token" if of == "valid" else "n_raw")
        sweep = _sweep(rec)
        if not total or str(k) not in sweep:
            continue
        rows.append((key, cov["n_both_correct"] / total, sweep[str(k)]["faithfulness"]))
    if len(rows) < 3:
        return {"rows": rows, "spearman": float("nan")}
    x, y = np.array([r[1] for r in rows]), np.array([r[2] for r in rows])
    rho = float(np.corrcoef(_ranks(x), _ranks(y))[0, 1])
    return {"rows": rows, "spearman": rho}
