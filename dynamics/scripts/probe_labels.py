"""Train probes on any labels of a table of texts, from activations cached with TransformerLens.

One probe per layer, on the activation of --hook at --position; writes report.json and
probe_layer<i>.pt to --out and prints the accuracy per layer.

    python -m dynamics.scripts.probe_labels --model EleutherAI/pythia-14m \\
        --data analysis/pythia14m/splits_variants/sva_v1_s0.csv --label_column target_role --out results/probes/sva
    python -m dynamics.scripts.probe_labels --model gpt2 --data my_texts.csv --text_column text \\
        --label_column tags --position all --layers 3 6 9 --hook mlp_out --out results/probes/tags
"""

import argparse


def position(value: str):
    try:
        return int(value)
    except ValueError:
        return value


def main():
    from dynamics.label_probes import HOOK_SHORT, POSITIONS, LabelProbeConfig, probe_labels, probe_table

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--model", required=True, help="Hugging Face model name or a custom checkpoint (.pt)")
    ap.add_argument("--data", required=True, help="Table of texts and labels (.csv, .json or .jsonl)")
    ap.add_argument("--text_column", default="clean")
    ap.add_argument("--label_column", default="label")
    ap.add_argument("--layers", type=int, nargs="*", default=None, help="Layers to probe (default: all)")
    ap.add_argument("--hook", default="resid_post",
                    help=f"One of {', '.join(HOOK_SHORT)}, or a hook name with {{layer}} (default: resid_post)")
    ap.add_argument("--position", type=position, default="last",
                    help=f"One of {', '.join(POSITIONS)}, or a token index with BOS at 0 (default: last)")
    ap.add_argument("--multilabel", action="store_true", help="Labels are '|'-separated sets")
    ap.add_argument("--probe_type", choices=("linear", "mlp"), default="linear")
    ap.add_argument("--hidden_dim", type=int, default=128)
    ap.add_argument("--test_size", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--batch_size", type=int, default=64, help="Texts per forward pass")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from discovery.models import load_model

    model = load_model(args.model, args.device, args.dtype).eval()
    config = LabelProbeConfig(label_column=args.label_column, text_column=args.text_column, layers=args.layers,
                              hook=args.hook, position=args.position, multilabel=args.multilabel,
                              probe_type=args.probe_type, hidden_dim=args.hidden_dim, test_size=args.test_size,
                              epochs=args.epochs, lr=args.lr, batch_size=args.batch_size, seed=args.seed,
                              device=args.device, save_path=args.out)
    report = probe_labels(model, args.data, config)
    print(f"{report['n_texts']} texts, {report['n_train']} training and {report['n_test']} test examples, "
          f"classes: {report['classes']}")
    print(probe_table(report))


if __name__ == "__main__":
    main()
