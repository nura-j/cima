"""MIB's circuit track: its tasks as pair files, its scores, and its file layout.

The pairs, answer tokens and token-length filters follow MIB's circuit track, so a
pair file written here holds the same examples, in the same order, as MIB's own
evaluation of the same task, split and tokenizer. The files have the columns that
eap.PairDataset reads.

A circuit is scored as MIB scores it: by the faithfulness of the top-n edges at fixed
shares of all edges (MIB_PERCENTAGES), and the areas under that curve (CPR) and
between it and 1 (CMD).
"""

import json
import os
from functools import partial
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

from .config import MIB_DATASETS, MIB_OPERATORS, MIBConfig

# Shares of all edges at which MIB scores a circuit.
MIB_PERCENTAGES = (.001, .002, .005, .01, .02, .05, .1, .2, .5, 1)

PAIR_COLUMNS = ["clean", "corrupted", "correct_idx", "incorrect_idx",
                "target_word", "incorrect_word", "mib_index"]


def load_mib(task: str, split: str = "validation", revision: Optional[str] = "pinned",
             cache_dir: Optional[str] = None):
    """The rows of one MIB task and split as a Hugging Face dataset, downloaded on first
    use. revision="pinned" uses the revision in MIB_DATASETS; None the latest."""
    from datasets import load_dataset

    spec = MIB_DATASETS[task]
    revision = spec["revision"] if revision == "pinned" else revision
    return load_dataset(spec["repo"], spec["name"], split=split, revision=revision, cache_dir=cache_dir)


def _ids(tokenizer, text: str) -> List[int]:
    return tokenizer(text, add_special_tokens=False).input_ids


def mib_example(task: str, row: Dict, counterfactual: str) -> Tuple[str, str, str, str]:
    """(clean prompt, corrupted prompt, target, alternative) of one row, the answers as
    the strings whose first token is scored. IOI names take a leading space; the
    answer symbols of MCQA and ARC and the arithmetic results do not."""
    if task == "ioi":
        meta = row["metadata"]
        return row["prompt"], row[counterfactual]["prompt"], f" {meta['indirect_object']}", f" {meta['subject']}"
    if task == "mcqa" or task.startswith("arc"):
        cf = row[counterfactual]
        return (row["prompt"], cf["prompt"], str(row["choices"]["label"][row["answerKey"]]),
                str(cf["choices"]["label"][cf["answerKey"]]))
    if task.startswith("arithmetic"):
        cf = row["random_counterfactual"]
        return row["prompt"], cf["prompt"], str(row["label"]), str(cf["label"])
    raise ValueError(f"unknown MIB task {task!r}")


def keep_row(task: str, row: Dict, counterfactual: str, tokenizer) -> bool:
    """MIB's filter for one row: the answers it compares must tokenize to the same
    number of tokens (IOI: indirect object, subject and the third name; MCQA and ARC:
    the two answer symbols), and arithmetic keeps rows of the task's operator whose two
    results are single tokens."""
    if task == "ioi":
        meta = row["metadata"]
        n = len(_ids(tokenizer, f" {meta['indirect_object']}"))
        return n == len(_ids(tokenizer, f" {meta['subject']}")) == len(_ids(tokenizer, f" {meta['random_c']}"))
    if task == "mcqa" or task.startswith("arc"):
        cf = row[counterfactual]
        return (len(_ids(tokenizer, str(row["choices"]["label"][row["answerKey"]])))
                == len(_ids(tokenizer, str(cf["choices"]["label"][cf["answerKey"]]))))
    if task.startswith("arithmetic"):
        cf = row["random_counterfactual"]
        return (len(_ids(tokenizer, str(row["label"]))) == 1 and cf is not None and cf["prompt"] is not None
                and row["operator"] == MIB_OPERATORS[task] and len(_ids(tokenizer, str(cf["label"]))) == 1)
    raise ValueError(f"unknown MIB task {task!r}")


def mib_pairs(task: str, tokenizer, rows: Iterable[Dict], counterfactual: str,
              n_examples: Optional[int] = None) -> pd.DataFrame:
    """The pairs of the given rows (in dataset order) that pass MIB's filter, the first
    n_examples of them if given, with the first token id of each answer.
    mib_index is the row's position in the split."""
    out = []
    for i, row in enumerate(rows):
        if not keep_row(task, row, counterfactual, tokenizer):
            continue
        clean, corrupted, target, alternative = mib_example(task, row, counterfactual)
        out.append((clean, corrupted, _ids(tokenizer, target)[0], _ids(tokenizer, alternative)[0],
                    target, alternative, i))
        if n_examples is not None and len(out) == n_examples:
            break
    return pd.DataFrame(out, columns=PAIR_COLUMNS)


def write_mib_pairs(config: MIBConfig, tokenizer, model: str,
                    rows: Optional[Dict[str, Iterable[Dict]]] = None) -> Dict[str, str]:
    """Write one pair file per task, <out_dir>/<task>_<split>.csv, with a report
    (rows, pairs kept, counterfactual, revision) beside it; returns {task: path}.

    model names the output folder; rows replaces the download with given rows per task.
    """
    out_dir = config.out_dir.format(model=model)
    os.makedirs(out_dir, exist_ok=True)
    paths, report = {}, {}
    for task in config.tasks:
        cf = config.counterfactual_for(task)
        data = rows[task] if rows is not None else load_mib(task, config.split, config.revisions.get(task),
                                                           config.cache_dir)
        data = list(data)
        pairs = mib_pairs(task, tokenizer, data, cf, config.n_examples)
        path = os.path.join(out_dir, f"{task}_{config.split}.csv")
        pairs.to_csv(path, index=False)
        paths[task] = path
        report[task] = {"split": config.split, "rows": len(data), "pairs": len(pairs), "counterfactual": cf,
                        "n_examples": config.n_examples, "repo": MIB_DATASETS[task]["repo"],
                        "revision": config.revisions.get(task)}
        print(f"  {task:<24} {len(pairs):6} of {len(data)} rows -> {path}")
    with open(os.path.join(out_dir, f"report_{config.split}.json"), "w") as f:
        json.dump(report, f, indent=2)
    return paths


def mib_areas(faithfulness: Sequence[float], percentages: Sequence[float] = MIB_PERCENTAGES,
              log_scale: bool = False) -> Dict[str, float]:
    """Trapezoid areas over the shares of edges: 'cpr', under the faithfulness curve, and
    'cmd', between the curve and 1 (|1 - faithfulness|), with 'average' the mean faithfulness."""
    import math

    cpr = cmd = 0.0
    for i in range(len(faithfulness) - 1):
        x1, x2 = percentages[i], percentages[i + 1]
        if log_scale:
            x1, x2 = math.log(x1), math.log(x2)
        cmd += (x2 - x1) * (abs(1.0 - faithfulness[i]) + abs(1.0 - faithfulness[i + 1])) / 2
        cpr += (x2 - x1) * (faithfulness[i] + faithfulness[i + 1]) / 2
    return {"cpr": cpr, "cmd": cmd, "average": sum(faithfulness) / len(faithfulness)}


def mib_curve(model, graph, dataloader, absolute: bool = False, intervention: str = "patching",
              intervention_dataloader=None, percentages: Sequence[float] = MIB_PERCENTAGES,
              quiet: bool = True) -> Dict:
    """Faithfulness of the edge circuits at each share of all edges, as MIB scores a scored
    graph: the top-n edges by score (by |score| with absolute), pruned, with every other edge
    replaced as the intervention says. MIB reports CPR from absolute=False and CMD from
    absolute=True. The graph's circuit is overwritten.

    Returns percentages, n_edges (the n asked for), weighted_edge_counts (edges kept after
    pruning), faithfulness, and the areas of mib_areas.
    """
    from eap import cnp_metric, evaluate_baseline, evaluate_graph

    metric = partial(cnp_metric, mean=False, loss=False)
    ablation = dict(intervention=intervention, intervention_dataloader=intervention_dataloader)
    full = evaluate_baseline(model, dataloader, metric, quiet=quiet).mean().item()
    graph.apply_topn(0, True)
    empty = evaluate_graph(model, graph, dataloader, metric, quiet=quiet, **ablation).mean().item()
    n_scored = len(graph.edges)
    n_edges, counts, faithfulness = [], [], []
    for pct in percentages:
        n = int(pct * n_scored)
        graph.apply_topn(n, absolute, level="edge", prune=True)
        counts.append(graph.weighted_edge_count())
        score = evaluate_graph(model, graph, dataloader, metric, quiet=quiet, **ablation).mean().item()
        n_edges.append(n)
        faithfulness.append((score - empty) / (full - empty))
    return {"percentages": list(percentages), "n_edges": n_edges, "weighted_edge_counts": counts,
            "faithfulness": faithfulness, "full": full, "empty": empty, "absolute": absolute,
            "intervention": intervention, **mib_areas(faithfulness, percentages)}


def mib_folder(task: str, model: str) -> str:
    """MIB's folder name for a task and a model: 'ioi_gpt2', 'arc-easy_llama3'."""
    return f"{task.replace('_', '-')}_{model}"


def export_importances(graph, out_dir: str, method: str, task: str, model: str,
                       intervention: str = "patching", fmt: str = "json") -> str:
    """Save a scored graph as MIB's circuit track reads it:
    <out_dir>/<method>_<intervention>_edge/<task>_<model>/importances.<json|pt>."""
    if fmt not in ("json", "pt"):
        raise ValueError("fmt must be 'json' or 'pt'")
    # MIB's 'mean' is CIMA's 'mean-legacy'
    name = "mean" if intervention == "mean-legacy" else intervention
    folder = os.path.join(out_dir, f"{method}_{name}_edge", mib_folder(task, model))
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"importances.{fmt}")
    (graph.to_json if fmt == "json" else graph.to_pt)(path)
    return path
