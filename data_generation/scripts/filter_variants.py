"""Filter the prompt-variant pools by one model's next-token behaviour.

Run from the repository root:
    python -m data_generation.scripts.filter_variants --model EleutherAI/pythia-1b --device cuda

Keeps pairs whose clean and corrupted prompts have the same number of tokens
for the model's tokenizer and that the model answers correctly. Writes
data/variants_filtered/<model>/<task>_<variant>/prompts.csv and a
coverage.json with the counts of every pool and the raw pool id.
"""

import argparse

from ..filtering import VariantFilter, VariantFilterConfig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Hugging Face model name")
    ap.add_argument("--pool_dir", default="./data/variants", help="Raw pools from generate_variants")
    ap.add_argument("--out", default="./data/variants_filtered", help="Filtered pools, one folder per model")
    ap.add_argument("--device", default="auto", help="auto, cpu, cuda[:n] or mps")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--tasks", nargs="*", default=None, help="Task folders to filter, e.g. goal ioi")
    ap.add_argument("--max_rows", type=int, default=None, help="Debug: cap raw rows per pool")
    ap.add_argument("--require_argmax", action="store_true",
                    help="Also require the target to be the top token over the vocabulary")
    ap.add_argument("--allow_unequal_length", action="store_true",
                    help="Keep pairs whose clean and corrupted prompts differ in token count")
    ap.add_argument("--clean_only", nargs="*", default=None, metavar="TASK",
                    help="Keep pairs on the clean condition alone, without the corrupted one: for the "
                         "given task folders (e.g. ioi), or every task when none is given")
    args = ap.parse_args()

    config = VariantFilterConfig(model_name=args.model, pool_dir=args.pool_dir, filtered_dir=args.out,
                                 device=args.device, batch_size=args.batch_size, tasks=args.tasks,
                                 max_rows=args.max_rows, require_argmax=args.require_argmax,
                                 equal_token_length=not args.allow_unequal_length,
                                 clean_only=False if args.clean_only is None else (args.clean_only or True))
    VariantFilter(config).run()


if __name__ == "__main__":
    main()
