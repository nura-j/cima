"""Faithfulness of one circuit under each intervention, with its spread over prompts.

For each intervention (patching with the corrupted prompts, zero, the mean activation, or
the mean per position), the circuit, the full model and the empty circuit (every edge
ablated) are scored per prompt with the log-probability gap of cnp_metric. Faithfulness is
(circuit - empty) / (model - empty), on the means and per prompt; the per-prompt values
give the median, the quartiles, the 5th percentile and the worst prompt.
"""

from typing import Dict, Sequence

import numpy as np
import torch

from .attribute import INTERVENTIONS
from .hypothesis import circuit_scores, model_scores

# The interventions of the default report; 'mean-legacy' can be asked for as well.
ABLATION_INTERVENTIONS = ['patching', 'zero', 'mean', 'mean-positional']


def per_prompt_faithfulness(circuit: torch.Tensor, full: torch.Tensor, empty: torch.Tensor,
                            min_gap: float = 1e-6) -> np.ndarray:
    """(circuit - empty) / (full - empty) per prompt; prompts with |full - empty| < min_gap are left out."""
    gap = (full - empty).double()
    keep = gap.abs() >= min_gap
    return ((circuit - empty).double()[keep] / gap[keep]).numpy()


def summarise(values: np.ndarray) -> Dict:
    """Median, quartiles, 5th percentile, minimum, maximum and count of per-prompt values."""
    if len(values) == 0:
        return {'n': 0}
    q = np.percentile(values, [5, 25, 50, 75])
    return {'n': int(len(values)), 'median': float(q[2]), 'q25': float(q[1]), 'q75': float(q[3]),
            'p5': float(q[0]), 'worst': float(values.min()), 'best': float(values.max())}


def ablation_report(model, graph, dataloader, interventions: Sequence[str] = ABLATION_INTERVENTIONS,
                    intervention_dataloader=None, min_gap: float = 1e-6) -> Dict[str, Dict]:
    """Faithfulness of the circuit in graph.in_graph under each intervention.

    intervention_dataloader gives the prompts the mean interventions average over
    (default: dataloader). graph.in_graph is restored afterwards. Returns, per
    intervention, the mean scores of model, circuit and empty circuit, the faithfulness on
    the means, the per-prompt summary and the per-prompt values.
    """
    unknown = set(interventions) - set(INTERVENTIONS)
    if unknown:
        raise ValueError(f"unknown interventions {sorted(unknown)}; choose from {INTERVENTIONS}")
    mean_loader = intervention_dataloader or dataloader
    saved_edges, saved_nodes = graph.in_graph.clone(), graph.nodes_in_graph.clone()
    circuit = graph.in_graph.clone() & graph.real_edge_mask
    out = {}
    try:
        full = model_scores(model, dataloader)
        for name in interventions:
            loader = mean_loader if 'mean' in name else None
            own = circuit_scores(model, graph, circuit, dataloader, name, loader)
            empty = circuit_scores(model, graph, torch.zeros_like(circuit), dataloader, name, loader)
            gap = float(full.mean() - empty.mean())
            values = per_prompt_faithfulness(own, full, empty, min_gap)
            out[name] = {'model': float(full.mean()), 'circuit': float(own.mean()), 'empty': float(empty.mean()),
                         'faithfulness': float(own.mean() - empty.mean()) / gap if abs(gap) >= min_gap else float('nan'),
                         'per_prompt': summarise(values), 'values': values.tolist(),
                         'n_edges': int(circuit.sum())}
    finally:
        graph.in_graph[:] = saved_edges
        graph.nodes_in_graph[:] = saved_nodes
    return out


def ablation_table(report: Dict[str, Dict]) -> str:
    """The report as a plain-text table, one row per intervention."""
    rows = [f"{'intervention':16s} {'faith.':>7s} {'median':>7s} {'q25':>7s} {'q75':>7s} {'p5':>7s} {'worst':>7s} {'n':>5s}"]
    for name, r in report.items():
        p = r['per_prompt']
        rows.append(f"{name:16s} {r['faithfulness']:7.3f} {p.get('median', np.nan):7.3f} {p.get('q25', np.nan):7.3f} "
                    f"{p.get('q75', np.nan):7.3f} {p.get('p5', np.nan):7.3f} {p.get('worst', np.nan):7.3f} {p['n']:5d}")
    return "\n".join(rows)
