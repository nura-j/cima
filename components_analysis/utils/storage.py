"""Saving and loading signatures: JSON, Prolog facts and the circuit record."""

import glob
import json
import os
from typing import Dict

from ..attribution import LogitLensResult
from ..signature import CFSResult, ComponentCFS


def save_cfs_json(cfs: CFSResult, path: str, meta: Dict = None) -> str:
    data = cfs.to_dict()
    if meta:
        data["meta"] = meta
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=1)
    return path


def cfs_from_dict(data: Dict) -> CFSResult:
    """CFSResult from a saved signature (components and settings; no raw sub-results)."""
    result = CFSResult(epsilon=data.get("epsilon_dla", 0.05),
                       num_examples=data.get("num_examples", 0),
                       linguistic_level=data.get("linguistic_level", "simple"),
                       task_roles=tuple(data["task_roles"]) if data.get("task_roles") else None)
    for name, c in data.get("components", {}).items():
        result.components[name] = ComponentCFS(
            name=name, dla_score=c["dla_score"], attention_profile=c["attention_profile"],
            causally_marginal=c["causally_marginal"], task_profile=c.get("task_profile"))
    if data.get("logit_lens"):
        ll = data["logit_lens"]
        result.logit_lens = LogitLensResult(per_layer=ll["per_layer"],
                                            per_layer_dla=ll["per_layer_dla"],
                                            n_layers=len(ll["per_layer"]),
                                            num_examples=ll.get("num_examples", 0))
    return result


def load_cfs_json(path: str) -> CFSResult:
    with open(path) as f:
        return cfs_from_dict(json.load(f))


def load_cfs_records(root: str = "./analysis/cfs_scaled") -> Dict[str, Dict[str, Dict]]:
    """{model: {task: saved signature dict}} for every <root>/<model>/<task>.json."""
    out: Dict[str, Dict[str, Dict]] = {}
    for path in sorted(glob.glob(os.path.join(root, "*", "*.json"))):
        model = os.path.basename(os.path.dirname(path))
        with open(path) as f:
            out.setdefault(model, {})[os.path.basename(path)[:-5]] = json.load(f)
    return out


def save_cfs_prolog(cfs: CFSResult, path: str) -> str:
    """dla_score/2, attends_to/3 and causally_marginal/1 facts."""
    header = [f"% epsilon = {cfs.epsilon}", f"% examples = {cfs.num_examples}",
              f"% components = {len(cfs.components)}", ""]
    with open(path, "w") as f:
        f.write("\n".join(header + cfs.to_prolog_facts()) + "\n")
    return path


def add_cfs_to_record(record_path: str, cfs: CFSResult) -> str:
    """Store the signature as layer2.cfs of a circuit record."""
    with open(record_path) as f:
        record = json.load(f)
    record["layer2"] = {**(record.get("layer2") or {}), "cfs": cfs.to_dict()}
    with open(record_path, "w") as f:
        json.dump(record, f, indent=2)
    return record_path


def save_logit_lens_json(ll: LogitLensResult, path: str) -> str:
    with open(path, "w") as f:
        json.dump({"n_layers": ll.n_layers, "num_examples": ll.num_examples,
                   "per_layer": ll.per_layer, "per_layer_dla": ll.per_layer_dla,
                   "crossing_layer": ll.crossing_layer()}, f, indent=2)
    return path
