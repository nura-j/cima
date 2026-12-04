"""Circuit discovery on one pair file: attribution, top-k circuit, faithfulness.
The code is mainly based on the original paper by  Hanna et al. (2023).
"""

import json
import os
from functools import partial
from typing import Any, Dict, Optional, Tuple

from .attribute import attribute
from .cnp import PairDataset, cnp_metric
from .config import EAPConfig
from .evaluate import evaluate_baseline, evaluate_graph
from .graph import Graph
from .validation import compute_validation_statistics


def faithfulness(circuit: float, full: float, empty: float) -> float:
    """Share of the full-minus-empty contrast that the circuit recovers (0 when full == empty)."""
    return (circuit - empty) / (full - empty) if full != empty else 0.0


class EAPAnalyzer:
    """Scores every edge with the configured attribution method, keeps the top_k
    edges and measures the circuit against the full and the empty model.

    Example:
        analyzer = EAPAnalyzer(EAPConfig(top_k=500, k_sweep=[100, 200, 500]))
        results, graph = analyzer.analyze(model, "analysis/gpt2/splits_variants/goal_v1_s0.csv",
                                          model_name="gpt2")
        results["faithfulness"], results["k_sweep"]["200"]["faithfulness"]

    The model must be a TransformerLens HookedTransformer with use_attn_result,
    use_split_qkv_input and use_hook_mlp_in set, and
    ungroup_grouped_query_attention for grouped-query models.
    """

    def __init__(self, config: Optional[EAPConfig] = None):
        self.config = config or EAPConfig()

    def analyze(self, model, pairs_path: str, model_name: str = "",
                step: int = 0) -> Tuple[Dict[str, Any], Graph]:
        cfg = self.config
        dataset = PairDataset(pairs_path)
        if len(dataset) == 0:
            raise ValueError(f"{pairs_path} has no pairs")
        loader = dataset.to_dataloader(cfg.batch_size)
        eval_metric = partial(cnp_metric, loss=False, mean=False)
        last_only = cfg.track_last_token_only

        # Zero and mean interventions replace removed edges by zero or by the mean
        # activations over the clean prompts, in attribution and in evaluation alike.
        ablation = dict(intervention=cfg.intervention,
                        intervention_dataloader=loader if "mean" in cfg.intervention else None)

        graph = Graph.from_model(model)
        attribute(model, graph, loader, partial(cnp_metric, loss=True, mean=True),
                  method=cfg.method, ig_steps=cfg.ig_steps, track_last_token_only=last_only,
                  acdc_threshold=cfg.acdc_threshold, **ablation)
        acdc = getattr(graph, "acdc", None)
        acdc_circuit = getattr(graph, "acdc_circuit", None)
        graph.apply_topn(cfg.top_k, True)

        full = evaluate_baseline(model, loader, eval_metric, track_last_token_only=last_only).mean().item()
        circuit = evaluate_graph(model, graph, loader, eval_metric,
                                 track_last_token_only=last_only, **ablation).mean().item()
        empty_graph = Graph.from_model(model)
        empty_graph.reset(empty=True)
        empty = evaluate_graph(model, empty_graph, loader, eval_metric, skip_clean=False,
                               track_last_token_only=last_only, **ablation).mean().item()
        # Faithfulness divides by full - empty: it means something only when the full model
        # prefers the target more than the corrupted run does.
        contrast_valid = full > empty
        if full == empty:
            print("Warning: full and empty model score the same, faithfulness set to 0")
        elif not contrast_valid:
            print(f"Warning: the empty circuit scores at least as high as the full model "
                  f"(full {full:.4f}, empty {empty:.4f}); faithfulness is not meaningful for these pairs")

        # Faithfulness at other edge budgets. Attribution does not depend on the
        # budget and top-k circuits are nested, so each budget is one evaluation.
        sweep = {}
        for k in sorted(set(cfg.k_sweep or [])):
            if k == cfg.top_k:
                perf_k = circuit
            else:
                graph.apply_topn(k, True)
                perf_k = evaluate_graph(model, graph, loader, eval_metric,
                                        track_last_token_only=last_only, **ablation).mean().item()
            sweep[str(k)] = {"circuit_performance": perf_k,
                             "faithfulness": faithfulness(perf_k, full, empty)}
        # ACDC also finds a circuit of its own size, measured here; the budgets use its scores.
        if acdc is not None and acdc["edges"] > 0:
            graph.in_graph[:] = acdc_circuit
            graph.prune()
            perf_acdc = evaluate_graph(model, graph, loader, eval_metric,
                                       track_last_token_only=last_only, **ablation).mean().item()
            acdc = {**acdc, "circuit_performance": perf_acdc,
                    "faithfulness": faithfulness(perf_acdc, full, empty)}
        if sweep or acdc is not None:
            graph.apply_topn(cfg.top_k, True)

        results = {
            "method": cfg.method,
            "intervention": cfg.intervention,
            "top_k": cfg.top_k,
            "baseline_performance": full,
            "circuit_performance": circuit,
            "ablated_performance": empty,
            "faithfulness": faithfulness(circuit, full, empty),
            "faithfulness_simple": circuit / full if full != 0 else 0.0,
            "contrast_gap": full - empty,
            "contrast_valid": contrast_valid,
            **({"k_sweep": sweep} if sweep else {}),
            **({"acdc": acdc} if acdc is not None else {}),
            "num_edges_in_circuit": sum(1 for edge in graph.edges.values() if edge.in_graph),
            "num_nodes_in_circuit": sum(1 for node in graph.nodes.values() if node.in_graph),
            "performance_drop": full - circuit,
            "performance_drop_pct": (full - circuit) / full * 100 if full != 0 else 0,
        }

        if cfg.compute_validation:
            stats = compute_validation_statistics(
                graph=graph, model=model, dataloader=loader, metric_fn=eval_metric,
                baseline_performance=full, epsilon=cfg.epsilon,
                n_permutations=cfg.n_permutations, track_last_token_only=last_only,
                verbose=cfg.validation_verbose)
            results.update({
                "epsilon_minimal": stats["epsilon_minimal"],
                "permutation_pvalue": stats["permutation_pvalue"],
                "statistically_significant": stats["statistically_significant"],
            })
            if cfg.log_dir:
                self._save_validation(stats, model_name, step)

        if cfg.log_dir:
            self._save_graph(graph, model_name, step)
        return results, graph

    def _save_graph(self, graph: Graph, model_name: str, step: int):
        graph_dir = os.path.join(self.config.log_dir, "eap_graphs")
        os.makedirs(graph_dir, exist_ok=True)
        stem = os.path.join(graph_dir, f"{model_name}_graph_step_{step}")
        if self.config.save_json:
            graph.to_json(stem + ".json")
        if self.config.save_pt:
            graph.to_pt(stem + ".pt")

    def _save_validation(self, stats: Dict, model_name: str, step: int):
        os.makedirs(self.config.log_dir, exist_ok=True)
        path = os.path.join(self.config.log_dir, f"validation_{model_name}_step_{step}.json")
        with open(path, "w") as f:
            json.dump({
                "epsilon_minimal": stats["epsilon_minimal"],
                "epsilon_details": {k: v for k, v in stats["epsilon_minimal_details"].items()
                                    if k != "non_essential_edges"},
                "permutation_pvalue": stats["permutation_pvalue"],
                "permutation_details": {k: v for k, v in stats["permutation_test_details"].items()
                                        if k != "null_distribution"},
            }, f, indent=2)
