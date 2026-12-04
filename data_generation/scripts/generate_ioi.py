"""Generate IOI minimal pairs as CSV.

Run from the repository root:
    # Wang et al. templates (BABA, ABBA, ABC, ...), names filtered for one tokenizer
    python -m data_generation.scripts.generate_ioi \
        --tokenizer EleutherAI/pythia-1b --out ./data/ioi/ioi_pairs.csv --n 1000

    # the three framings of the prompt-variant pools (model-independent)
    python -m data_generation.scripts.generate_ioi --prompt_type variants --out ./data/variants --n 992
"""

import argparse

from ..ioi import IOIConfig, IOIGenerator, IOIVariantConfig, IOIVariantGenerator
from ..ioi.templates import TEMPLATE_SETS
from ..lexicon import Lexicon, LexiconConfig
from ..pool import write_pool


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompt_type", choices=list(TEMPLATE_SETS) + ["variants"], default="BABA",
                    help="Template family, or 'variants' for the three prompt-variant framings")
    ap.add_argument("--tokenizer", default="EleutherAI/pythia-1b", help="Tokenizer for the name filter")
    ap.add_argument("--out", default=None,
                    help="CSV path (default ./data/ioi/ioi_pairs.csv), or the pool folder for "
                         "variants (default ./data/variants)")
    ap.add_argument("--n", type=int, default=None, help="Number of pairs (default 1000; 992 for variants)")
    ap.add_argument("--seed", type=int, default=None, help="Default 123; 42 for variants")
    ap.add_argument("--symmetric", action="store_true", help="Also emit the A/B-swapped twin of each prompt")
    args = ap.parse_args()

    if args.prompt_type == "variants":
        config = IOIVariantConfig(n_rows=args.n or 992, seed=42 if args.seed is None else args.seed)
        out = args.out or "./data/variants"
        n = write_pool({"ioi": IOIVariantGenerator(config).generate()}, out)
        print(f"Wrote {n} rows under {out}/ioi/")
        return

    lexicon = Lexicon(LexiconConfig(tokenizer_name=args.tokenizer))
    print(f"{len(lexicon.names)} single-token names")
    out = args.out or "./data/ioi/ioi_pairs.csv"
    config = IOIConfig(out_path=out, n_examples=args.n or 1000, seed=123 if args.seed is None else args.seed,
                       prompt_type=args.prompt_type, symmetric=args.symmetric)
    df = IOIGenerator(lexicon, config).generate_all()
    print(f"Wrote {len(df)} rows to {out}")


if __name__ == "__main__":
    main()
