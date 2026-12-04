"""Faithfulness of stored circuits on the pairs of other splits and framings."""

import math
import os
from functools import partial
from typing import Dict, Tuple

from .records import reconstruct_graph


def transfer_faithfulness(model, records: Dict[str, dict], splits_dir: str, batch_size: int = 10,
                          own: bool = False, quiet: bool = True) -> Dict[Tuple[str, str], float]:
    """{(circuit key, split key): faithfulness} of every circuit on the pairs of every split.

    Each record is rebuilt as a graph (reconstruct_graph) and evaluated on <splits_dir>/<key>.csv
    of every record key, with the removed edges given what the record's run gave them (patching
    by default). The full model and the empty circuit are evaluated once per split. A circuit is
    not scored on its own split unless own=True. Faithfulness is NaN where the full model does
    not beat the empty circuit on the split. discovery.compare.transfer_by_framing averages the
    scores by framing.
    """
    from eap import Graph, PairDataset, cnp_metric, evaluate_baseline, evaluate_graph, faithfulness

    metric = partial(cnp_metric, loss=False, mean=False)
    graphs = {key: reconstruct_graph(model, rec) for key, rec in sorted(records.items())}
    out = {}
    for split in sorted(records):
        path = os.path.join(splits_dir, f"{split}.csv")
        if not os.path.exists(path):
            continue
        loader = PairDataset(path).to_dataloader(batch_size)
        intervention = (records[split].get("layer0") or {}).get("intervention", "patching")
        ablation = dict(intervention=intervention,
                        intervention_dataloader=loader if "mean" in intervention else None)
        full = evaluate_baseline(model, loader, metric, quiet=quiet).mean().item()
        empty_graph = Graph.from_model(model)
        empty_graph.reset(empty=True)
        empty = evaluate_graph(model, empty_graph, loader, metric, quiet=quiet, skip_clean=False,
                               **ablation).mean().item()
        for key, graph in graphs.items():
            if key == split and not own:
                continue
            if full <= empty:
                out[(key, split)] = math.nan
                continue
            circuit = evaluate_graph(model, graph, loader, metric, quiet=quiet, **ablation).mean().item()
            out[(key, split)] = faithfulness(circuit, full, empty)
    return out
