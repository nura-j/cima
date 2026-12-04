"""Held-out evaluation by prompt variant of the learned signatures of one model.

Writes analysis/<model>-k<k*>_multi/heldout_<preset>.json with the macro-F1
of the Pool A, Pool B and A+B clauses, per-task counts and every fold.

    python -m ilp.scripts.evaluate_heldout --model pythia1b
    python -m ilp.scripts.evaluate_heldout --model pythia1b --train_splits all --ports
"""

import argparse
import json
import os

from data_generation.pool import model_short
from ilp import ILPConfig, load_examples
from ilp.evaluate import heldout_by_variant
from ilp.records import find_kstar


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="Model name or folder name, e.g. pythia1b")
    ap.add_argument("--kstar", type=int, default=None)
    ap.add_argument("--train_splits", default="first", choices=["first", "all"],
                    help="Learn from the first or every split of the training variants")
    ap.add_argument("--test_splits", default="first", choices=["first", "all"])
    ap.add_argument("--ports", action="store_true", help="Add query/key/value inputs of edges")
    ap.add_argument("--functional", action="store_true", help="Add facts from the circuits' CFS")
    ap.add_argument("--no_roles", action="store_true",
                    help="With --functional: DLA facts only, no attention roles")
    ap.add_argument("--cfs_dir", default="./analysis/cfs_circuits/{model}",
                    help="Per-circuit signatures for --functional")
    ap.add_argument("--preset", default=None, help="Name stored with the results (default: from the flags)")
    ap.add_argument("--results_dir", default="./analysis/{model}-k{kstar}_multi/results")
    ap.add_argument("--out", default="./analysis/{model}-k{kstar}_multi/heldout_{preset}.json")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    model = model_short(args.model)
    kstar = args.kstar if args.kstar is not None else find_kstar(args.results_dir, model)
    flags = [f for f, on in (("all_splits", args.train_splits == "all"), ("ports", args.ports),
                             ("functional", args.functional),
                             ("no_roles", args.functional and args.no_roles)) if on]
    preset = args.preset or ("_".join(flags) if flags else "paper")
    config = ILPConfig.paper().with_(train_splits=args.train_splits, ports=args.ports,
                                     functional=args.functional,
                                     functional_roles=not args.no_roles, preset=preset)
    splits = "all" if "all" in (args.train_splits, args.test_splits) else "first"
    data = load_examples(args.results_dir.format(model=model, kstar=kstar), splits=splits,
                         config=config, cfs_dir=args.cfs_dir.format(model=model))
    result = heldout_by_variant(data, config, args.test_splits, verbose=not args.quiet)
    result.update(model=model, kstar=kstar)
    out = args.out.format(model=model, kstar=kstar, preset=preset)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"{model} {preset}: macro-F1 " + ", ".join(f"{k} {v:.4f}" for k, v in result["macro_f1"].items())
          + f"  ({result['seconds']}s) -> {out}")


if __name__ == "__main__":
    main()
