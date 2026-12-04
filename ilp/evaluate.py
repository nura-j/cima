"""Held-out evaluation by prompt variant: learn on the other variants, test on one.

For each held-out variant and task, the signature is learned from the
training circuits (positives: the task's; negatives: the other tasks') and
applied to the held-out circuits of every task. Prediction counts are pooled
over the held-out variants before the task F1, and the macro-F1 averages the
tasks. Tasks with fewer than two training positives or no held-out circuit
are skipped for that variant.
"""

import time
from typing import Dict, List, Optional

from .config import ILPConfig
from .learner import SignatureLearner, coverage, f1_counts
from .records import CircuitExample

POOLS = ("A", "B", "A+B")


def _pick(examples: List[CircuitExample], splits: str) -> List[CircuitExample]:
    return examples[:1] if splits == "first" else list(examples)


def heldout_by_variant(data: Dict[str, Dict[int, List[CircuitExample]]],
                       config: Optional[ILPConfig] = None, test_splits: str = "first",
                       verbose: bool = False) -> Dict:
    """Macro-F1 of the Pool A, Pool B and A+B clauses on held-out variants.

    data comes from load_examples (with splits='all' if config.train_splits
    or test_splits is 'all'). Training uses config.train_splits; testing uses
    test_splits ('first', as in the paper, keeps the test set fixed when only
    the training data change).
    """
    config = config or ILPConfig.paper()
    learner = SignatureLearner(config)
    variants = sorted({v for vs in data.values() for v in vs})
    counts = {m: {} for m in POOLS}
    folds = []
    start = time.monotonic()
    for held_variant in variants:
        train = [e for t, vs in sorted(data.items()) for v, es in sorted(vs.items())
                 if v != held_variant for e in _pick(es, config.train_splits)]
        held = [e for t, vs in sorted(data.items()) for v, es in vs.items()
                if v == held_variant for e in _pick(es, test_splits)]
        for task in sorted(data):
            pos = [e for e in train if e.task == task]
            neg = [e for e in train if e.task != task]
            if len(pos) < 2 or not any(e.task == task for e in held):
                continue
            tick = time.monotonic()
            sig = learner.fit(task, pos, neg)
            truth = [e.task == task for e in held]
            fold = {"held_out_variant": held_variant, "task": task,
                    "n_positive": len(pos), "n_negative": len(neg),
                    "seconds": round(time.monotonic() - tick, 2), "search": sig.search}
            for pool, learned in zip(POOLS, (sig.A, sig.B, sig.best)):
                c = f1_counts(truth, coverage(learned.clause, held))
                agg = counts[pool].setdefault(task, {"tp": 0, "fp": 0, "fn": 0, "tn": 0})
                for k in agg:
                    agg[k] += c[k]
                fold[pool] = {**learned.to_dict(), "test": c}
            folds.append(fold)
            if verbose:
                print(f"  v{held_variant} {task:12} A+B {sig.best.pool} "
                      f"train {sig.best.train_f1:.2f} test {fold['A+B']['test']['f1']:.2f}", flush=True)
    tasks = {}
    for pool in POOLS:
        for task, c in counts[pool].items():
            d = 2 * c["tp"] + c["fp"] + c["fn"]
            tasks.setdefault(task, {})[pool] = {**c, "f1": 2 * c["tp"] / d if d else 0.0}
    macro = {pool: (sum(t[pool]["f1"] for t in tasks.values()) / len(tasks) if tasks else 0.0)
             for pool in POOLS}
    return {"config": config.to_dict(), "test_splits": test_splits, "macro_f1": macro,
            "tasks": tasks, "folds": folds, "seconds": round(time.monotonic() - start, 1)}
