"""Circuit records: the per-circuit results JSON read by every later stage.

    {
      "schema_version", "timestamp",
      "meta":   {task, task_family, role, model_name, owl_path, registry_id,
                 operation_type, logical_category},
      "layer0": {task_family, role, model_name, step, attribution_method, intervention,
                 top_k, owl_path, operation_type, logical_category},
      "layer1": {"circuit": {num_nodes, num_edges, n_layers, n_heads, nodes, edges},
                 "metrics": {faithfulness, ..., k_sweep, acdc, AccT, DeltaT},
                 "validation": {epsilon_minimal, permutation_pvalue,
                                statistically_significant}},
      "inputs": {pairs_file, sha256, n_pairs, pairs, settings},   # null if not given
      "layer2": null,   # written by the CFS stage
      "layer3": null,   # written by the ILP stage
    }
"""

import csv
import datetime
import glob
import hashlib
import json
import os
from typing import Any, Dict, Optional

from .tasks import Task

METRIC_KEYS = (
    "faithfulness", "faithfulness_simple", "baseline_performance", "circuit_performance",
    "ablated_performance", "performance_drop", "performance_drop_pct",
    "num_nodes_in_circuit", "num_edges_in_circuit", "k_sweep", "contrast_gap", "contrast_valid",
    "acdc",
)

PAIR_COLUMNS = ("clean", "corrupted", "target_word", "incorrect_word", "correct_idx", "incorrect_idx")


def timestamp() -> str:
    """UTC time, ISO-8601 to the second."""
    return (datetime.datetime.now(datetime.timezone.utc)
            .isoformat(timespec="seconds").replace("+00:00", "Z"))


def to_json_safe(v: Any) -> Any:
    """Tensors and numpy scalars to Python numbers, recursively."""
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if hasattr(v, "item"):
        return to_json_safe(v.item())
    if isinstance(v, (list, tuple)):
        return [to_json_safe(x) for x in v]
    if isinstance(v, dict):
        return {k: to_json_safe(x) for k, x in v.items()}
    return str(v)


def node_type(name: str) -> str:
    """'attn' for a{layer}.h{head}, 'mlp' otherwise."""
    return "attn" if name.startswith("a") and ".h" in name else "mlp"


def graph_to_dict(graph) -> Dict[str, Any]:
    """In-circuit nodes (without the logits node) sorted by layer and name,
    and in-circuit edges sorted by score, highest first."""
    nodes = []
    for name, node in graph.nodes.items():
        if not node.in_graph:
            continue
        name = getattr(node, "name", name)
        if name == "logits":
            continue
        entry = {"name": name, "layer": int(node.layer), "type": node_type(name)}
        if node.score is not None:
            try:
                entry["score"] = float(node.score)
            except (TypeError, ValueError):
                entry["score"] = None
        nodes.append(entry)

    edges = []
    for name, edge in graph.edges.items():
        if not edge.in_graph:
            continue
        try:
            score = float(edge.score)
        except (TypeError, ValueError):
            score = None
        edges.append({"name": name, "source": edge.parent.name,
                      "target": edge.child.name, "score": score})

    nodes.sort(key=lambda n: (n["layer"], n["name"]))
    edges.sort(key=lambda e: -(e["score"] or 0.0))
    cfg = graph.cfg
    get = cfg.get if isinstance(cfg, dict) else lambda k, d: getattr(cfg, k, d)
    return {"num_nodes": len(nodes), "num_edges": len(edges),
            "n_layers": int(get("n_layers", 0)), "n_heads": int(get("n_heads", 0)),
            "nodes": nodes, "edges": edges}


def discovery_inputs(pairs_path: str, settings: Dict[str, Any]) -> Dict[str, Any]:
    """The prompt pairs of a split file, with its path and SHA-256, and the discovery settings."""
    with open(pairs_path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    with open(pairs_path, newline="", encoding="utf-8") as f:
        pairs = [{c: row[c] for c in PAIR_COLUMNS if c in row} for row in csv.DictReader(f)]
    for pair in pairs:
        for c in ("correct_idx", "incorrect_idx"):
            pair[c] = int(float(pair[c]))   # "619" or "619.0"
    return {"pairs_file": pairs_path, "sha256": digest, "n_pairs": len(pairs), "pairs": pairs,
            "settings": to_json_safe(settings)}


def circuit_record(task: Task, model_name: str, results: Dict[str, Any], graph,
                   owl_path: Optional[str] = None, step: int = 0,
                   inputs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Record for one discovered circuit; layer2 and layer3 start empty.

    inputs: what the circuit was discovered on, from discovery_inputs.
    """
    safe = to_json_safe(results)
    now = timestamp()
    labels = {"operation_type": task.operation_type, "logical_category": task.logical_category}
    metrics = {k: safe[k] for k in METRIC_KEYS if k in safe}
    metrics["AccT"] = safe.get("circuit_performance")
    # Full model minus empty graph.
    metrics["DeltaT"] = safe.get("baseline_performance", 0.0) - safe.get("ablated_performance", 0.0)
    return {
        "schema_version": "1.1",
        "timestamp": now,
        "meta": {"task": task.name, "task_family": task.family, "role": task.role,
                 "model_name": model_name, "owl_path": owl_path,
                 "registry_id": f"{task.key}_{model_name}_{step}_{now.replace(':', '-')}",
                 **labels},
        "layer0": {"task_family": task.family, "role": task.role, "model_name": model_name,
                   "step": step, "attribution_method": safe.get("method"),
                   "intervention": safe.get("intervention", "patching"),
                   "top_k": safe.get("top_k"), "owl_path": owl_path, **labels},
        "layer1": {"circuit": graph_to_dict(graph), "metrics": metrics,
                   "validation": {k: safe.get(k) for k in (
                       "epsilon_minimal", "permutation_pvalue", "statistically_significant")}},
        "inputs": inputs,
        "layer2": None,
        "layer3": None,
    }


def write_record(record: Dict[str, Any], path: str) -> str:
    """Write a record, keeping layer2/layer3 of an existing file at the same path."""
    if os.path.isfile(path):
        try:
            with open(path) as f:
                previous = json.load(f)
            record = {**record, "layer2": previous.get("layer2"), "layer3": previous.get("layer3")}
        except (json.JSONDecodeError, OSError):
            pass
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(record, f, indent=2)
    return path


def load_records(results_dir: str) -> Dict[str, Dict[str, Any]]:
    """{file stem without '_results': record} for every *_results.json in a folder."""
    out = {}
    for path in sorted(glob.glob(os.path.join(results_dir, "*_results.json"))):
        with open(path) as f:
            out[os.path.basename(path)[:-len("_results.json")]] = json.load(f)
    return out


def reconstruct_graph(model, record_or_path):
    """EAP Graph of the model with the stored circuit's nodes and edges switched on."""
    from eap import Graph

    rec = record_or_path
    if isinstance(rec, str):
        with open(rec) as f:
            rec = json.load(f)
    circuit = (rec.get("layer1") or {}).get("circuit", {})
    graph = Graph.from_model(model)
    graph.reset(empty=True)
    for n in circuit.get("nodes", []):
        if n["name"] in graph.nodes:
            graph.nodes[n["name"]].in_graph = True
    for e in circuit.get("edges", []):
        if e["name"] in graph.edges:
            graph.edges[e["name"]].in_graph = True
            graph.edges[e["name"]].score = e.get("score", 0.0)
    return graph
