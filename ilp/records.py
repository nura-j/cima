"""Circuits as learning examples: features, raw graph and Pool B graph."""

import glob
import json
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .config import ILPConfig
from .features import circuit_features
from .pool_b import circuit_graph

_NAME = re.compile(r"(.+)_v(\d+)_s(\d+)_results\.json")


@dataclass
class CircuitExample:
    task: str
    variant: int
    split: int
    path: str
    features: Dict
    raw: Tuple[List, List]   # (nodes, edges) as stored
    graph: Dict              # Pool B matching structure

    @classmethod
    def from_record(cls, record: Dict, task: str, variant: int = 0, split: int = 0,
                    path: str = "", config: Optional[ILPConfig] = None,
                    functional: Optional[Dict[str, Dict]] = None) -> "CircuitExample":
        """functional: the 'components' of the circuit's Causal Functional Signature,
        used when config.functional is set."""
        config = config or ILPConfig.paper()
        circuit = record["layer1"]["circuit"]
        if not circuit.get("n_layers") or not circuit.get("n_heads"):
            raise ValueError(f"{path or task}: circuit needs n_layers and n_heads")
        if config.functional and functional is None:
            raise ValueError(f"{path or task}: functional=True needs the circuit's CFS components")
        func = functional if config.functional else None
        features = circuit_features(circuit, circuit["n_layers"], circuit["n_heads"],
                                    ports=config.ports, functional=func,
                                    functional_roles=config.functional_roles)
        raw = (circuit["nodes"], circuit["edges"])
        graph = circuit_graph(features, raw, func, config.functional_epsilon,
                              config.functional_roles)
        return cls(task, variant, split, path, features, raw, graph)


def load_examples(results_dir: str, splits: str = "first", path_root: Optional[str] = None,
                  config: Optional[ILPConfig] = None, cfs_dir: Optional[str] = None
                  ) -> Dict[str, Dict[int, List[CircuitExample]]]:
    """{task: {variant: [examples]}} for every <task>_v<i>_s<j>_results.json.

    splits='first' keeps only the lowest split of each task and variant (as
    in the paper); 'all' keeps every split, lowest first. Paths are stored
    relative to path_root when it is given. With config.functional, the
    signature of each circuit is read from <cfs_dir>/<task>_v<i>_s<j>.json
    (components_analysis.scripts.compute_cfs --all_circuits).
    """
    config = config or ILPConfig.paper()
    if config.functional and not cfs_dir:
        raise ValueError("functional=True needs cfs_dir")
    if splits not in ("first", "all"):
        raise ValueError("splits must be 'first' or 'all'")
    found: Dict[str, Dict[int, List[Tuple[int, str]]]] = {}
    for p in sorted(glob.glob(os.path.join(results_dir, "*_v*_s*_results.json"))):
        m = _NAME.fullmatch(os.path.basename(p))
        if m:
            found.setdefault(m[1], {}).setdefault(int(m[2]), []).append((int(m[3]), p))
    out: Dict[str, Dict[int, List[CircuitExample]]] = {}
    for task in sorted(found):
        out[task] = {}
        for variant in sorted(found[task]):
            chosen = sorted(found[task][variant])
            if splits == "first":
                chosen = chosen[:1]
            out[task][variant] = []
            for split, p in chosen:
                with open(p) as f:
                    record = json.load(f)
                rel = os.path.relpath(p, path_root) if path_root else p
                functional = None
                if config.functional:
                    with open(os.path.join(cfs_dir, f"{task}_v{variant}_s{split}.json")) as f:
                        functional = json.load(f)["components"]
                out[task][variant].append(CircuitExample.from_record(
                    record, task, variant, split, rel, config, functional))
    return out


def find_kstar(results_template: str, model: str) -> int:
    """The k* of the single folder matching results_template ('{model}' and
    '{kstar}' placeholders) for a model; raises if there is none or several."""
    template = results_template.rstrip("/")
    regex = re.compile(re.escape(template).replace(re.escape("{model}"), re.escape(model))
                       .replace(re.escape("{kstar}"), r"(\d+)") + "$")
    found = sorted(int(m.group(1)) for d in glob.glob(template.format(model=model, kstar="*"))
                   if (m := regex.match(d.rstrip("/"))))
    if len(found) != 1:
        raise ValueError(f"set --kstar: found {found or 'no'} k* folders for {model}")
    return found[0]
