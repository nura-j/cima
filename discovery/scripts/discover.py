"""Discover the circuits of one model for every task x variant x split.

Reads analysis/<model>/splits_variants/<task>_<variant>_s<i>.csv and writes
analysis/<model>_multi/results/<task>_<variant>_s<i>_results.json.
Batch size, dtype and edge budgets default to the per-model settings.

    python -m discovery.scripts.discover --model EleutherAI/pythia-1b
    python -m discovery.scripts.discover --model EleutherAI/pythia-14m --method ACDC --out results_acdc
"""

import argparse

from discovery import CircuitDiscovery, DiscoveryConfig, TASK_NAMES, get_task, load_model
from eap import INTERVENTIONS, METHODS


def task_name(name: str) -> str:
    """Task name in its canonical case, e.g. 'ioi' -> 'IOI'."""
    try:
        return get_task(name).name
    except KeyError as e:
        raise argparse.ArgumentTypeError(str(e))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="HuggingFace model name")
    ap.add_argument("--tasks", nargs="*", default=None, type=task_name, metavar="TASK",
                    help=f"Tasks to run, case ignored (default: all): {', '.join(TASK_NAMES)}")
    ap.add_argument("--variants", nargs="*", default=["v1", "v2", "v3"],
                    help="Prompt variants; pass none for unsuffixed split files")
    ap.add_argument("--n_splits", type=int, default=3, help="Splits per task and variant")
    ap.add_argument("--top_k", type=int, default=None,
                    help="Edges in the exported circuit (default: largest budget of the sweep)")
    ap.add_argument("--k_sweep", default=None,
                    help="Comma-separated budgets to measure faithfulness at (default: per model)")
    ap.add_argument("--method", default="EAP-IG-inputs", choices=METHODS,
                    help="Edge scoring method (default: EAP-IG-inputs)")
    ap.add_argument("--intervention", default="patching", choices=INTERVENTIONS,
                    help="What a removed edge receives: the corrupted activations (patching), zero, "
                         "or the mean activations over the clean prompts")
    ap.add_argument("--ig_steps", type=int, default=3, help="Integrated-gradient steps of the EAP-IG methods")
    ap.add_argument("--acdc_threshold", type=float, default=0.01,
                    help="ACDC: share of |full - empty| below which an edge is removed")
    ap.add_argument("--batch_size", type=int, default=None, help="Pairs per batch (default: per model)")
    ap.add_argument("--dtype", default=None, choices=["float32", "bfloat16", "float16"],
                    help="Model dtype (default: per model)")
    ap.add_argument("--device", default="auto", help="cpu, cuda, mps or auto")
    ap.add_argument("--splits_dir", default="./analysis/{model}/splits_variants")
    ap.add_argument("--out", default="./analysis/{model}_multi/results")
    ap.add_argument("--overwrite", action="store_true", help="Redo circuits that already have a record")
    args = ap.parse_args()

    overrides = {k: v for k, v in dict(
        top_k=args.top_k, batch_size=args.batch_size, dtype=args.dtype,
        k_sweep=[int(x) for x in args.k_sweep.split(",")] if args.k_sweep else None,
    ).items() if v is not None}
    if "k_sweep" in overrides and "top_k" not in overrides:
        overrides["top_k"] = max(overrides["k_sweep"])
    config = DiscoveryConfig.for_model(
        args.model, tasks=args.tasks, variants=tuple(args.variants), n_splits=args.n_splits,
        device=args.device, splits_dir=args.splits_dir, out_dir=args.out,
        overwrite=args.overwrite, method=args.method, intervention=args.intervention,
        ig_steps=args.ig_steps, acdc_threshold=args.acdc_threshold, **overrides)

    print(f"{config.model} ({config.model_short}): {config.method} ({config.intervention}), "
          f"batch={config.batch_size}, dtype={config.dtype}, top_k={config.top_k}, k_sweep={config.k_sweep}")
    model = load_model(config.model, config.device, config.dtype)
    CircuitDiscovery(config).run(model)


if __name__ == "__main__":
    main()
