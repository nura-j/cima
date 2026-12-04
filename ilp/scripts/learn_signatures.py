"""Learn one architectural signature per task from a model's k* circuits.

Positives are the task's circuits, negatives the other tasks' circuits, over
the chosen prompt variants. Writes analysis/<model>-k<k*>_multi/signatures.json
with the Pool A, Pool B and A+B clause of every task, the training circuits,
the ILP version and the full configuration.

    python -m ilp.scripts.learn_signatures --model pythia1b
    python -m ilp.scripts.learn_signatures --model pythia1b --variants 1 2
"""

import argparse
import json
import os
import time

from data_generation.pool import model_short
from ilp import ILPConfig, SignatureLearner, load_examples
from ilp.records import find_kstar


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="Model name or folder name, e.g. pythia1b")
    ap.add_argument("--kstar", type=int, default=None,
                    help="Edge budget (default: the single <model>-k*_multi folder)")
    ap.add_argument("--variants", nargs="*", type=int, default=None,
                    help="Prompt variants to learn from (default: all)")
    ap.add_argument("--tasks", nargs="*", default=None, help="Task keys (default: all)")
    ap.add_argument("--splits", default="first", choices=["first", "all"],
                    help="Use the first split of each variant (as in the paper) or every split")
    ap.add_argument("--results_dir", default="./analysis/{model}-k{kstar}_multi/results")
    ap.add_argument("--out", default="./analysis/{model}-k{kstar}_multi/signatures.json")
    args = ap.parse_args()

    model = model_short(args.model)
    kstar = args.kstar if args.kstar is not None else find_kstar(args.results_dir, model)
    results_dir = args.results_dir.format(model=model, kstar=kstar)
    config = ILPConfig.paper()
    data = load_examples(results_dir, splits=args.splits)
    examples = [e for t, vs in sorted(data.items()) for v, es in sorted(vs.items())
                if args.variants is None or v in args.variants for e in es]
    learner = SignatureLearner(config)
    signatures = []
    for task in sorted(data):
        if args.tasks and task not in args.tasks:
            continue
        pos = [e for e in examples if e.task == task]
        neg = [e for e in examples if e.task != task]
        if not pos or not neg:
            print(f"  {task}: needs positive and negative circuits, skipped")
            continue
        start = time.monotonic()
        sig = learner.fit(task, pos, neg)
        signatures.append({**sig.to_dict(), "seconds": round(time.monotonic() - start, 2),
                           "training": [e.path for e in pos + neg]})
        print(f"  {task}: {sig.best.pool} F1={sig.best.train_f1:.3f}  {sig.best.clause}")

    out = args.out.format(model=model, kstar=kstar)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump({"config": config.to_dict(), "model": model, "kstar": kstar,
                   "variants": args.variants, "splits": args.splits,
                   "signatures": signatures}, f, indent=2)
    print(f"{len(signatures)} signatures in {out}")


if __name__ == "__main__":
    main()
