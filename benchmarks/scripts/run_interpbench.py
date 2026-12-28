"""Edge AUROC of discovery methods on InterpBench's Tracr cases.

Needs the case inputs from benchmarks/scripts/interpbench_inputs.py. Writes one row per
case and method to <out>/auroc.csv, with the model's accuracy on the clean targets, and
prints the mean AUROC of each method over the cases whose accuracy is at least
--min_accuracy.

    python -m benchmarks.scripts.run_interpbench --inputs_dir data/interpbench/inputs
    python -m benchmarks.scripts.run_interpbench --inputs_dir data/interpbench/inputs --cases 3 11 \\
        --methods EAP EAP-IG-inputs exact
"""

import argparse
import os

import pandas as pd

DEFAULT_METHODS = ["EAP", "EAP-IG-inputs", "clean-corrupted", "EAP-IG-activations", "information-flow-routes",
                   "exact"]


def main():
    from eap import INTERVENTIONS, METHODS

    from ..interpbench_cases import INTERPBENCH_CASES_REVISION, interpbench_case_auroc, interpbench_cases

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--inputs_dir", required=True, help="Folder of <case>.json files from interpbench_inputs.py")
    ap.add_argument("--cases", nargs="*", default=None,
                    help="Case ids (default: every Tracr case with a model and an input file)")
    ap.add_argument("--methods", nargs="+", default=DEFAULT_METHODS, choices=METHODS)
    ap.add_argument("--intervention", default="patching", choices=INTERVENTIONS)
    ap.add_argument("--n_inputs", type=int, default=None, help="First n inputs of each case (default: all)")
    ap.add_argument("--ig_steps", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=25)
    ap.add_argument("--min_accuracy", type=float, default=0.9,
                    help="Cases below this accuracy on their clean targets are left out of the summary")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="./results/interpbench")
    args = ap.parse_args()

    cases = args.cases or [c for c in interpbench_cases(INTERPBENCH_CASES_REVISION)
                           if os.path.isfile(os.path.join(args.inputs_dir, f"{c}.json"))]
    if not cases:
        ap.error(f"no <case>.json input files in {args.inputs_dir}; write them with benchmarks/scripts/interpbench_inputs.py")
    rows = []
    for case in cases:
        aurocs = interpbench_case_auroc(case, args.inputs_dir, args.methods, args.device, args.n_inputs,
                                        args.batch_size, args.ig_steps, args.intervention)
        acc = aurocs.pop("accuracy")
        rows += [{"case": case, "method": m, "intervention": args.intervention, "auroc": a, "model_accuracy": acc}
                 for m, a in aurocs.items()]
        print(f"case {case} (accuracy {acc:.2f}): " + ", ".join(f"{m} {a:.3f}" for m, a in aurocs.items()))
    os.makedirs(args.out, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "auroc.csv"), index=False)
    kept = df[df.model_accuracy >= args.min_accuracy]
    left = sorted(set(df.case) - set(kept.case))
    undefined = sorted(set(kept[kept.auroc.isna()].case))
    print(f"summary over {kept.case.nunique() - len(undefined)} cases"
          + (f"; left out, accuracy < {args.min_accuracy}: {left}" if left else "")
          + (f"; no AUROC, as no known edge lies outside the embeddings: {undefined}" if undefined else ""))
    print(kept.groupby("method", sort=False)["auroc"].agg(["mean", "median", "count"]).round(3).to_string())


if __name__ == "__main__":
    main()
