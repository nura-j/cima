"""Compute the Causal Functional Signature of one k* circuit per task of a model.

Reads analysis/<model>-k<k*>_multi/results/<task>_v1_s0_results.json and the
matching split file, and writes analysis/cfs_scaled/<model>/<task>.json.

    python -m components_analysis.scripts.compute_cfs --model EleutherAI/pythia-1b
"""

import argparse

from components_analysis import CFSConfig, CFSRunner
from data_generation.pool import model_short
from discovery import load_model


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="HuggingFace model name")
    ap.add_argument("--kstar", type=int, default=None,
                    help="Edge budget of the circuits (default: the single <model>-k*_multi folder)")
    ap.add_argument("--tasks", nargs="*", default=None, help="Task keys, e.g. goal ioi (default: all)")
    ap.add_argument("--variant", default="v1")
    ap.add_argument("--split", type=int, default=0)
    ap.add_argument("--all_circuits", action="store_true",
                    help="Every variant and split, written as <task>_v<i>_s<j>.json")
    ap.add_argument("--max_examples", type=int, default=50, help="Prompts per circuit")
    ap.add_argument("--epsilon", type=float, default=0.05,
                    help="|DLA| at which a head's attention profile is computed")
    ap.add_argument("--answer", default="token", choices=["token", "word"],
                    help="Score the stored answer token, or target_word without a leading space")
    ap.add_argument("--contrast", action="store_true", help="Subtract the incorrect answer's logit")
    ap.add_argument("--no_ln", action="store_true",
                    help="Project outputs without the final layer norm")
    ap.add_argument("--linguistic_level", default="simple", choices=["simple", "detailed"],
                    help="Shared roles: six simple roles or thirteen detailed subtypes")
    ap.add_argument("--no_task_profiles", action="store_true", help="Shared roles only")
    ap.add_argument("--logit_lens", action="store_true", help="Also store the logit lens")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--records_dir", default="./analysis/{model}-k{kstar}_multi/results")
    ap.add_argument("--splits_dir", default="./analysis/{model}/splits_variants")
    ap.add_argument("--out", default="./analysis/cfs_scaled/{model}")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    config = CFSConfig(epsilon=args.epsilon, max_examples=args.max_examples, answer=args.answer,
                       contrast=args.contrast, apply_ln=not args.no_ln,
                       linguistic_level=args.linguistic_level,
                       task_profiles=not args.no_task_profiles,
                       logit_lens=args.logit_lens, variant=args.variant, split=args.split,
                       all_circuits=args.all_circuits,
                       tasks=args.tasks, kstar=args.kstar, records_dir=args.records_dir,
                       splits_dir=args.splits_dir, out_dir=args.out, overwrite=args.overwrite)
    model = load_model(args.model, args.device, args.dtype)
    CFSRunner(config).run(model, model_short(args.model))


if __name__ == "__main__":
    main()
