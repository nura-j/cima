"""Choosing the edge budget k* per model and trimming circuits to it.

k* is the smallest swept budget whose median faithfulness over all of a
model's circuits reaches tau. If none does, the largest budget is used.
Top-k circuits are nested, so trimming an exported circuit to its k* edges
of highest |score| gives exactly the k* circuit.
"""

import copy
import json
import os
from typing import Dict, Optional, Tuple

import numpy as np

from .records import load_records


def records_with_sweep(results_dir: str) -> Dict[str, dict]:
    return {k: r for k, r in load_records(results_dir).items()
            if ((r.get("layer1") or {}).get("metrics") or {}).get("k_sweep")}


def contrast_valid(record: dict) -> bool:
    """Whether the full model beats the empty circuit (records written before the flag
    existed are judged from their stored performances)."""
    m = record["layer1"]["metrics"]
    if "contrast_valid" in m:
        return bool(m["contrast_valid"])
    return m.get("baseline_performance", 0.0) > m.get("ablated_performance", 0.0)


def median_curve(records: Dict[str, dict]) -> Dict[int, float]:
    """{budget: median faithfulness over the circuits}, by increasing budget."""
    per_k: Dict[int, list] = {}
    for rec in records.values():
        for k, v in rec["layer1"]["metrics"]["k_sweep"].items():
            per_k.setdefault(int(k), []).append(v["faithfulness"])
    return {k: float(np.median(v)) for k, v in sorted(per_k.items())}


def choose_kstar(curve: Dict[int, float], tau: float = 0.5) -> Tuple[int, float, bool]:
    """(k*, its median faithfulness, whether tau was reached)."""
    for k, med in curve.items():
        if med >= tau:
            return k, med, True
    k = max(curve)
    return k, curve[k], False


def trim_circuit(record: dict, kstar: int) -> dict:
    """Copy of a record with its circuit cut to the top-k* edges.

    Faithfulness and circuit performance come from the sweep at k*. DeltaT was
    measured at the exported budget, which is kept as delta_t_budget. layer3
    is cleared so that the ILP stage learns again on the trimmed circuit.
    """
    edges = sorted(record["layer1"]["circuit"]["edges"],
                   key=lambda e: -abs(e.get("score") or 0.0))[:kstar]
    kept = {e["source"] for e in edges} | {e["target"] for e in edges}

    new = copy.deepcopy(record)
    circuit = new["layer1"]["circuit"]
    circuit["edges"] = edges
    circuit["nodes"] = [n for n in circuit["nodes"] if n["name"] in kept]
    circuit["num_edges"] = len(edges)
    circuit["num_nodes"] = len(circuit["nodes"])

    m = new["layer1"]["metrics"]
    at_k = record["layer1"]["metrics"]["k_sweep"][str(kstar)]
    m["faithfulness"] = at_k["faithfulness"]
    m["circuit_performance"] = at_k["circuit_performance"]
    m["AccT"] = at_k["circuit_performance"]
    m["num_edges_in_circuit"] = len(edges)
    m["num_nodes_in_circuit"] = len(circuit["nodes"])
    m["delta_t_budget"] = record["layer1"]["metrics"].get("num_edges_in_circuit")
    new["layer3"] = None
    return new


def select_kstar(results_dir: str, tau: float = 0.5, out_dir: Optional[str] = None) -> Dict:
    """Choose k* over the circuits of results_dir and, with out_dir, write every circuit trimmed to it.

    Circuits whose full model does not beat the empty circuit do not vote (they are still
    trimmed and written). out_dir may contain {kstar}. Returns {kstar, median, reached,
    curve, excluded, out_dir}.
    """
    records = records_with_sweep(results_dir)
    if not records:
        raise ValueError(f"No circuits with a k_sweep in {results_dir}")
    valid = {k: r for k, r in records.items() if contrast_valid(r)}
    if not valid:
        raise ValueError("No circuit has a full model above its empty circuit; k* cannot be chosen")
    curve = median_curve(valid)
    kstar, med, reached = choose_kstar(curve, tau)
    written = None
    if out_dir is not None:
        written = out_dir.format(kstar=kstar)
        derive_pool(records, kstar, written)
    return {"kstar": kstar, "median": med, "reached": reached, "curve": curve,
            "n_circuits": len(records), "excluded": sorted(set(records) - set(valid)), "out_dir": written}


def derive_pool(records: Dict[str, dict], kstar: int, out_dir: str) -> int:
    """Write every record trimmed to k* as <out_dir>/<key>_results.json."""
    os.makedirs(out_dir, exist_ok=True)
    for key, rec in records.items():
        with open(os.path.join(out_dir, f"{key}_results.json"), "w") as f:
            json.dump(trim_circuit(rec, kstar), f, indent=2)
    return len(records)
