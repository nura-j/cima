"""Circuit discovery for every task x variant x split of one model."""

import gc
import os
from typing import Dict, List, Optional

import torch

from eap import EAPAnalyzer
from .config import DiscoveryConfig
from .records import circuit_record, discovery_inputs, write_record
from .tasks import Task, select_tasks


def split_files(splits_dir: str, task: Task, n_splits: int) -> List[str]:
    """Existing <task>_s<i>.csv files for i < n_splits, in order."""
    paths = [os.path.join(splits_dir, f"{task.key}_s{i}.csv") for i in range(n_splits)]
    return [p for p in paths if os.path.isfile(p)]


class CircuitDiscovery:
    """Runs EAP on each split file and writes one record per circuit to
    <out_dir>/<task>_<variant>_s<i>_results.json.

    Existing records are kept unless config.overwrite is set, so an
    interrupted run resumes where it stopped.

    Example:
        config = DiscoveryConfig.for_model("EleutherAI/pythia-1b")
        model = load_model(config.model, config.device, config.dtype)
        paths = CircuitDiscovery(config).run(model)
    """

    def __init__(self, config: Optional[DiscoveryConfig] = None):
        self.config = config or DiscoveryConfig()
        self.analyzer = EAPAnalyzer(self.config.eap_config())

    def tasks(self) -> List[Task]:
        return select_tasks(self.config.tasks, self.config.variants)

    def fit_budgets(self, model, verbose: bool = True):
        """Drop the edge budgets that exceed the model's graph (small custom models).

        When fewer than two budgets remain, the sweep becomes 5, 10, 25 and 50 per
        cent of the graph's edges. top_k becomes the largest remaining budget."""
        from eap import Graph

        cfg = self.config
        n_edges = int(Graph.from_model(model).real_edge_mask.sum())
        sweep = cfg.k_sweep or [cfg.top_k]
        if max(sweep + [cfg.top_k]) <= n_edges:
            return
        kept = [k for k in sweep if k <= n_edges]
        if len(kept) < 2:
            kept = sorted({max(1, round(n_edges * f)) for f in (0.05, 0.1, 0.25, 0.5)})
        cfg.k_sweep, cfg.top_k = kept, max(kept)
        self.analyzer = EAPAnalyzer(cfg.eap_config())
        if verbose:
            print(f"The graph has {n_edges} edges: budgets {sweep} -> {kept}")

    def run(self, model, verbose: bool = True) -> Dict[str, str]:
        """{record key: path} for every circuit on disk after the run."""
        self.fit_budgets(model, verbose)
        cfg = self.config
        splits_dir, out_dir = cfg.resolved_splits_dir(), cfg.resolved_out_dir()
        name = cfg.model_short
        written, missing = {}, []
        for task in self.tasks():
            files = split_files(splits_dir, task, cfg.n_splits)
            if not files:
                missing.append(task.name)
                continue
            for csv_path in files:
                key = os.path.basename(csv_path)[:-len(".csv")]
                path = os.path.join(out_dir, f"{key}_results.json")
                if os.path.isfile(path) and not cfg.overwrite:
                    if verbose:
                        print(f"[cached] {key}")
                    written[key] = path
                    continue
                if verbose:
                    print(f"[run]    {key}")
                try:
                    results, graph = self.analyzer.analyze(model, csv_path, model_name=name)
                    inputs = discovery_inputs(csv_path, cfg.settings())
                    write_record(circuit_record(task, name, results, graph, inputs=inputs), path)
                    written[key] = path
                    if verbose:
                        print(f"         faithfulness={results['faithfulness']:.4f}, "
                              f"nodes={results['num_nodes_in_circuit']}, "
                              f"edges={results['num_edges_in_circuit']}")
                    # Large models' graphs hold millions of edges; free each one.
                    del graph, results
                except Exception as e:  # keep going with the other circuits
                    print(f"         error: {e}")
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        if verbose:
            if missing:
                print(f"No split files in {splits_dir} for: {missing}")
            print(f"{len(written)} circuits in {out_dir}")
        return written
