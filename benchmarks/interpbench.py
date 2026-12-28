"""The InterpBench IOI model of MIB, whose circuit is known, and edge ROC against it.

The model was trained to implement a simplified IOI circuit, which MIB stores as a
reference graph. A discovery method's edge scores are compared with that circuit at
the shares of edges MIB uses, and summarised as the area under the ROC curve.
"""

import pickle
from typing import Dict, Optional, Sequence

from .mib import MIB_PERCENTAGES

INTERPBENCH_REPO = "mib-bench/interpbench"
# The revision the documented results were computed with; None follows the latest.
INTERPBENCH_REVISION = "6ce0d290e72e13019f3cc88dc6b1ac3673725655"
INTERPBENCH_WEIGHTS = "ioi_all_splits/ll_model_100_100_80.pth"


def _download(filename: str, revision: Optional[str], cache_dir: Optional[str]) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(INTERPBENCH_REPO, filename=filename, revision=revision, cache_dir=cache_dir)


def load_interpbench(device: str = "cpu", revision: Optional[str] = INTERPBENCH_REVISION,
                     cache_dir: Optional[str] = None):
    """The InterpBench IOI model as a HookedTransformer ready for EAP, with its tokenizer."""
    import torch
    from transformer_lens import HookedTransformer, HookedTransformerConfig

    from discovery.models import prepare_for_eap

    with open(_download("ll_model_cfg.pkl", revision, cache_dir), "rb") as f:
        cfg = pickle.load(f)
    cfg = HookedTransformerConfig.from_dict(cfg) if isinstance(cfg, dict) else cfg
    if not isinstance(cfg, HookedTransformerConfig):
        raise TypeError(f"unexpected InterpBench config of type {type(cfg).__name__}")
    cfg.device = device
    model = HookedTransformer(cfg)
    model.load_state_dict(torch.load(_download(INTERPBENCH_WEIGHTS, revision, cache_dir), map_location=device))
    return prepare_for_eap(model)


def interpbench_reference(revision: Optional[str] = INTERPBENCH_REVISION, cache_dir: Optional[str] = None):
    """The known circuit of the InterpBench IOI model, as an eap.Graph."""
    from eap import Graph

    return Graph.from_json(_download("interpbench_graph.json", revision, cache_dir))


def compare_edges(reference, hypothesis) -> Dict[str, float]:
    """True and false positive rates, precision and recall of the hypothesis's circuit
    against the reference's, counted over the reference's edges as MIB counts them."""
    tp = fp = tn = fn = 0
    ref, hyp = reference.edges, hypothesis.edges
    for edge in ref.values():
        if edge.name not in hyp:
            if edge.in_graph:
                tp += 1
            else:
                fp += 1
            continue
        found = hyp[edge.name].in_graph
        if edge.in_graph and found:
            tp += 1
        elif edge.in_graph:
            fn += 1
        elif found:
            fp += 1
        else:
            tn += 1
    return {"precision": tp / (tp + fp) if tp + fp else 0.0, "recall": tp / (tp + fn),
            "TP_rate": tp / (tp + fn), "FP_rate": fp / (fp + tn)}


def edge_roc(reference, hypothesis, percentages: Sequence[float] = MIB_PERCENTAGES) -> Dict:
    """The hypothesis's circuit at each share of the reference's edges, chosen greedily from
    the logits by edge score as MIB does, compared with the reference. The hypothesis's
    circuit is overwritten. Returns TPR, FPR, precision and recall per share, and the AUROC."""
    out = {"percentages": list(percentages), "TPR": [], "FPR": [], "precision": [], "recall": []}
    n_edges = len(reference.edges)
    for pct in percentages:
        hypothesis.apply_greedy(pct * n_edges)
        scores = compare_edges(reference, hypothesis)
        out["TPR"].append(scores["TP_rate"])
        out["FPR"].append(scores["FP_rate"])
        out["precision"].append(scores["precision"])
        out["recall"].append(scores["recall"])
    out["auroc"] = auroc(out["FPR"], out["TPR"])
    return out


def auroc(fpr: Sequence[float], tpr: Sequence[float]) -> float:
    """Trapezoid area under the ROC points, with the false positive rates divided by the last."""
    area = 0.0
    for i in range(len(fpr) - 1):
        x1, x2 = fpr[i] / fpr[-1], fpr[i + 1] / fpr[-1]
        area += (x2 - x1) * (tpr[i + 1] + tpr[i]) / 2
    return area
