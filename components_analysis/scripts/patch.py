"""Activation patching or causal tracing of one model on one pair file.

Writes the scores as JSON and, with --plot, a heatmap of the mean over the
prompts (and one per prompt with --plot_prompts).

    python -m components_analysis.scripts.patch --model EleutherAI/pythia-1b \
        --pairs analysis/pythia1b/splits_variants/ioi_v1_s0.csv --method patching --plot
"""

import argparse
import json
import os

from components_analysis import COMPONENTS, activation_patching, causal_tracing, load_examples
from components_analysis.utils.plotting import plot_patching
from data_generation.pool import model_short
from discovery import load_model


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="HuggingFace model name")
    ap.add_argument("--pairs", required=True, help="Pair file (split or filtered pool)")
    ap.add_argument("--method", default="patching", choices=["patching", "tracing"])
    ap.add_argument("--component", nargs="+", default=["resid"], choices=COMPONENTS,
                    help="resid, attn, mlp and/or heads")
    ap.add_argument("--max_examples", type=int, default=20, help="Pairs to analyse")
    ap.add_argument("--direction", default="denoise", choices=["denoise", "noise"],
                    help="Patching: clean into corrupted (denoise) or corrupted into clean")
    ap.add_argument("--head_positions", default="all", choices=["all", "last"],
                    help="Heads: patch every position or only the last one")
    ap.add_argument("--noise", type=float, default=3.0, help="Tracing: noise scale, in std of W_E")
    ap.add_argument("--n_samples", type=int, default=10, help="Tracing: noise draws per prompt")
    ap.add_argument("--window", type=int, default=None,
                    help="Tracing: layers restored together (default 10 for attn/mlp, 1 otherwise)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=32, help="Patching: patched runs per batch")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--out", default="./analysis/patching/{model}",
                    help="Folder for <pairs>_<method>_<component>.json ({model} is replaced)")
    ap.add_argument("--plot", action="store_true", help="Also save the mean heatmap as PNG")
    ap.add_argument("--plot_prompts", type=int, default=0, help="Also plot the first n prompts")
    args = ap.parse_args()

    model = load_model(args.model, args.device, args.dtype)
    model.eval()
    examples = load_examples(args.pairs, args.max_examples)
    out_dir = args.out.format(model=model_short(args.model))
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.pairs))[0]

    for component in args.component:
        if args.method == "patching":
            result = activation_patching(model, examples, component, args.direction,
                                         args.head_positions, args.batch_size)
        else:
            result = causal_tracing(model, examples, component, args.noise, args.n_samples,
                                    args.window, head_positions=args.head_positions,
                                    seed=args.seed)
        base = os.path.join(out_dir, f"{stem}_{args.method}_{component}")
        with open(base + ".json", "w") as f:
            json.dump(result.to_dict(), f)
        print(f"{component}: {len(result.per_prompt)} prompts ({result.num_skipped} skipped), "
              f"clean {result.clean:.3f}, corrupted {result.corrupted:.3f} -> {base}.json")
        for layer, label, score in result.top(5):
            print(f"  layer {layer:<3} {label!r:<14} {score:+.3f}")
        if args.plot:
            plot_patching(result, base + ".png")
        for i in range(min(args.plot_prompts, len(result.per_prompt))):
            plot_patching(result, f"{base}_prompt{i}.png", prompt=i)


if __name__ == "__main__":
    main()
