"""Find circuits on MIB tasks and score them as MIB's circuit track does.

For each model and task: write MIB's pairs for the model's tokenizer, score every edge
on the attribution split with a discovery method, save the scores in MIB's layout,
and score the circuits on the evaluation split (CPR and CMD; edge AUROC against the
known circuit for the InterpBench model). The defaults are those of MIB's own runs.

    python -m benchmarks.scripts.run_mib --models gpt2 --tasks ioi --eval_examples 100
    python -m benchmarks.scripts.run_mib --models interpbench --tasks ioi --method EAP
    python -m benchmarks.scripts.run_mib --models qwen2.5 --tasks ioi mcqa --dtype bfloat16 --device cuda
    python -m benchmarks.scripts.run_mib --models gpt2 --tasks ioi --importances path/to/importances.json
"""

import argparse
import json
import os
from functools import partial

from ..config import MIB_ATTRIBUTION_EXAMPLES, MIB_LEADERBOARD, MIB_MODELS, MIB_SPLITS, MIB_TASKS, MIBConfig
from ..mib import export_importances, mib_curve, mib_folder, write_mib_pairs


def load(model_name: str, device: str, dtype: str):
    if model_name == "interpbench":
        from ..interpbench import load_interpbench
        return load_interpbench(device)
    from discovery.models import load_model
    return load_model(MIB_MODELS.get(model_name, model_name), device, dtype)


def count(value: str):
    """A number of pairs, or 'all' (kept as the string)."""
    return value if value == "all" else int(value)


def main():
    from eap import METHODS

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True,
                    help=f"MIB names {sorted(MIB_MODELS)} or 'interpbench', or Hugging Face model names")
    ap.add_argument("--tasks", nargs="+", default=["ioi"], help=f"MIB tasks, or 'all': {MIB_TASKS}")
    ap.add_argument("--any_pair", action="store_true",
                    help="Also run task and model pairs that are not on MIB's leaderboard")
    ap.add_argument("--method", default="EAP-IG-inputs", choices=METHODS)
    ap.add_argument("--ig_steps", type=int, default=5)
    ap.add_argument("--intervention", default="patching", choices=["patching", "zero", "mean", "mean-positional", "mean-legacy"],
                    help="What a removed edge receives; mean-legacy is the mean of MIB's runs, saved as MIB's 'mean'")
    ap.add_argument("--attribution_split", default="train", choices=MIB_SPLITS)
    ap.add_argument("--attribution_examples", type=count, default=None,
                    help="First n attribution pairs, or 'all' (default: MIB's count for the task: "
                         "1000 for ioi, all for mcqa, 100 for the others)")
    ap.add_argument("--eval_split", default="validation", choices=MIB_SPLITS)
    ap.add_argument("--eval_examples", type=count, default="all", help="First n evaluation pairs, or 'all' (default)")
    ap.add_argument("--importances", nargs="+", default=None,
                    help="Score these importance files (.json or .pt, one per model and task in order) "
                         "instead of running attribution")
    ap.add_argument("--batch_size", type=int, default=20)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32", help="float32, or bfloat16 as MIB runs its larger models")
    ap.add_argument("--out_dir", default="./results/mib")
    args = ap.parse_args()

    from eap import Graph, PairDataset, attribute, cnp_metric

    tasks = MIB_TASKS if args.tasks == ["all"] else args.tasks
    files = iter(args.importances or [])
    for model_name in args.models:
        model = load(model_name, args.device, args.dtype)
        short = model_name if model_name in MIB_MODELS or model_name == "interpbench" else model_name.replace("/", "_")
        for task in tasks:
            if not args.any_pair and (task, model_name) not in MIB_LEADERBOARD and \
                    not (model_name == "interpbench" and task == "ioi"):
                print(f"skipping {task} with {model_name}: not on MIB's leaderboard (--any_pair runs it)")
                continue
            n_attr = MIB_ATTRIBUTION_EXAMPLES[task] if args.attribution_examples is None else args.attribution_examples
            n_attr = None if n_attr == "all" else n_attr
            n_eval = None if args.eval_examples == "all" else args.eval_examples
            pair_dir = os.path.join(args.out_dir, "pairs", short)
            pairs = {}
            for split, n in ((args.attribution_split, n_attr), (args.eval_split, n_eval)):
                cfg = MIBConfig(tasks=[task], split=split, n_examples=n, out_dir=os.path.join(pair_dir, f"n{n or 'all'}"))
                pairs[split, n] = write_mib_pairs(cfg, model.tokenizer, short)[task]

            if args.importances:
                path = next(files)
                graph = Graph.from_json(path) if path.endswith(".json") else Graph.from_pt(path)
            else:
                loader = PairDataset(pairs[args.attribution_split, n_attr]).to_dataloader(args.batch_size)
                graph = Graph.from_model(model)
                attribute(model, graph, loader, partial(cnp_metric, loss=True, mean=True), method=args.method,
                          intervention=args.intervention, ig_steps=args.ig_steps,
                          intervention_dataloader=loader if "mean" in args.intervention else None)
                path = export_importances(graph, os.path.join(args.out_dir, "circuits"), args.method, task, short,
                                          args.intervention)
                # Score the saved file, as MIB's evaluation reads it.
                graph = Graph.from_json(path)
            print(f"importances: {path}")

            name = f"{args.method}_{args.intervention}_edge"
            result = {"model": model_name, "task": task, "method": args.method, "intervention": args.intervention,
                      "importances": path, "eval_split": args.eval_split, "eval_examples": n_eval, "attribution_examples": n_attr,
                      "attribution_pairs": pairs[args.attribution_split, n_attr],
                      "eval_pairs": pairs[args.eval_split, n_eval], "batch_size": args.batch_size,
                      "dtype": args.dtype}
            if model_name == "interpbench":
                from ..interpbench import edge_roc, interpbench_reference
                result["roc"] = edge_roc(interpbench_reference(), graph)
                print(f"{task} {model_name}: AUROC {result['roc']['auroc']:.3f}")
            else:
                loader = PairDataset(pairs[args.eval_split, n_eval]).to_dataloader(args.batch_size)
                mean_loader = loader if "mean" in args.intervention else None
                result["signed"] = mib_curve(model, graph, loader, absolute=False, intervention=args.intervention,
                                             intervention_dataloader=mean_loader)
                result["absolute"] = mib_curve(model, graph, loader, absolute=True, intervention=args.intervention,
                                               intervention_dataloader=mean_loader)
                result["cpr"], result["cmd"] = result["signed"]["cpr"], result["absolute"]["cmd"]
                print(f"{task} {model_name}: CPR {result['cpr']:.3f}  CMD {result['cmd']:.3f}")
            out = os.path.join(args.out_dir, "results", name)
            os.makedirs(out, exist_ok=True)
            with open(os.path.join(out, f"{mib_folder(task, short)}_{args.eval_split}.json"), "w") as f:
                json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
