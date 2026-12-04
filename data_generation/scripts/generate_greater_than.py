"""Generate greater-than prompts as CSV.

Run from the repository root:
    # EAP-IG template: "The <noun> lasted from the year CCYY to the year CC"
    python -m data_generation.scripts.generate_greater_than \
        --tokenizer gpt2 --out ./data/numbers/greater_than.csv --n 1000

    # the three framings of the prompt-variant pools (model-independent)
    python -m data_generation.scripts.generate_greater_than --prompt_type variants --out ./data/variants --n 960
"""

import argparse

from ..lexicon import Lexicon, LexiconConfig
from ..numbers import (GreaterThanConfig, GreaterThanGenerator, GreaterThanVariantConfig,
                       GreaterThanVariantGenerator)
from ..pool import write_pool


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompt_type", choices=["eap_ig", "variants"], default="eap_ig",
                    help="EAP-IG template, or 'variants' for the three prompt-variant framings")
    ap.add_argument("--tokenizer", default="gpt2", help="Tokenizer for the two-digit year check")
    ap.add_argument("--out", default=None,
                    help="CSV path (default ./data/numbers/greater_than.csv), or the pool folder for "
                         "variants (default ./data/variants)")
    ap.add_argument("--n", type=int, default=None, help="Number of prompts (default 1000; 960 for variants)")
    ap.add_argument("--seed", type=int, default=None, help="Default 0; 42 for variants")
    args = ap.parse_args()

    if args.prompt_type == "variants":
        config = GreaterThanVariantConfig(n_rows=args.n or 960, seed=42 if args.seed is None else args.seed)
        out = args.out or "./data/variants"
        n = write_pool({"greaterthan": GreaterThanVariantGenerator(config).generate()}, out)
        print(f"Wrote {n} rows under {out}/greaterthan/")
        return

    lexicon = Lexicon(LexiconConfig(tokenizer_name=args.tokenizer, include_names=False))
    out = args.out or "./data/numbers/greater_than.csv"
    config = GreaterThanConfig(out_path=out, n_examples=args.n or 1000, seed=0 if args.seed is None else args.seed)
    df = GreaterThanGenerator(lexicon, config).generate_all()
    print(f"Wrote {len(df)} rows to {out}")


if __name__ == "__main__":
    main()
