"""Split each filtered variant pool of a model into k disjoint prompt sets.

Run from the repository root:
    python -m data_generation.scripts.split_variants --model pythia1b
    python -m data_generation.scripts.split_variants --model Llama3.21B --k 3 --split_size 50

--model is the model folder name under data/variants_filtered (the Hugging
Face name without organisation, dashes or underscores, e.g. EleutherAI/pythia-1b
-> pythia1b). Writes analysis/<model>/splits_variants/<task>_<variant>_s<i>.csv.
"""

import argparse

from ..splits import SplitConfig, split_model


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Model folder name, e.g. pythia1b")
    ap.add_argument("--k", type=int, default=3, help="Splits per pool")
    ap.add_argument("--split_size", type=int, default=50, help="Prompts per split")
    ap.add_argument("--min_rows", type=int, default=20, help="Skip pools and splits smaller than this")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--filtered_dir", default="./data/variants_filtered")
    ap.add_argument("--out", default="./analysis/{model}/splits_variants",
                    help="Output folder; {model} is replaced by --model")
    args = ap.parse_args()

    config = SplitConfig(k=args.k, split_size=args.split_size, min_split_rows=args.min_rows,
                         min_pool_rows=args.min_rows, seed=args.seed,
                         filtered_dir=args.filtered_dir, out_dir=args.out)
    n = split_model(args.model, config)
    print(f"\n{n} split files in {config.out_dir.format(model=args.model)}/")


if __name__ == "__main__":
    main()
