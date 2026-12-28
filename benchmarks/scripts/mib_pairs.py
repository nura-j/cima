"""Write pair files of MIB tasks for one model's tokenizer.

    python -m benchmarks.scripts.mib_pairs --model gpt2 --tasks ioi mcqa
    python -m benchmarks.scripts.mib_pairs --model Qwen/Qwen2.5-0.5B --tasks all --split test
"""

import argparse

from data_generation.pool import model_short

from ..config import MIB_MODELS, MIB_SPLITS, MIB_TASKS, MIBConfig
from ..mib import write_mib_pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True,
                    help=f"Tokenizer to use: a Hugging Face model name or one of MIB's names {sorted(MIB_MODELS)}")
    ap.add_argument("--tasks", nargs="+", default=["ioi"], help=f"MIB tasks, or 'all': {MIB_TASKS}")
    ap.add_argument("--split", default="validation", choices=MIB_SPLITS)
    ap.add_argument("--counterfactual", default=None,
                    help="Counterfactual column for every task (default: each task's own)")
    ap.add_argument("--n_examples", type=int, default=None, help="Keep the first n pairs after filtering")
    ap.add_argument("--out_dir", default="./data/mib/pairs/{model}",
                    help='Output folder; "{model}" becomes the model folder name')
    ap.add_argument("--cache_dir", default=None, help="Hugging Face datasets cache")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    name = MIB_MODELS.get(args.model, args.model)
    tasks = MIB_TASKS if args.tasks == ["all"] else args.tasks
    config = MIBConfig(tasks=tasks, split=args.split, counterfactual=args.counterfactual,
                       n_examples=args.n_examples, out_dir=args.out_dir, cache_dir=args.cache_dir)
    write_mib_pairs(config, AutoTokenizer.from_pretrained(name), model_short(name))


if __name__ == "__main__":
    main()
