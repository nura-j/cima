"""Define and train a custom TransformerLens model on pair pools.

Writes <out>/<name>.pt (the best checkpoint, name = the folder's name), the
tokenizer in <out>/tokenizer, <name>_step<N>.pt with --save_checkpoints all,
the training-dynamics analyses named in --track under <out>/analysis, and
<out>/custom_model.json. Every later script takes <out>/<name>.pt as --model.

    python -m custom_models.scripts.train --tasks ioi sva --out models/toy
    python -m custom_models.scripts.train --tasks ioi --variants v1 v2 --n_layers 4 --d_model 256 \\
        --save_checkpoints all --checkpoint_interval 200 --track id probes --out models/ioi4l
"""

import argparse

from custom_models import ANALYSES, CustomModelConfig, pool_files, train_custom_model, training_config
from dynamics.probes import probe_paths


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    data = ap.add_argument_group("data")
    data.add_argument("--pool_dir", default="./data/variants", help="Raw pools of data_generation")
    data.add_argument("--tasks", nargs="*", default=None, help="Task folders, e.g. ioi sva (default: all)")
    data.add_argument("--variants", nargs="*", default=None, help="Framings, e.g. v1 v2 (default: all)")
    data.add_argument("--pairs", nargs="*", default=None, help="Pair files to train on instead of the pools")
    data.add_argument("--tokenizer", default="word",
                      help="'word' (a word-level vocabulary of the pairs) or a pretrained tokenizer name")
    data.add_argument("--all_tokens", action="store_true", help="Loss on every token, not only the target")
    model = ap.add_argument_group("model")
    model.add_argument("--n_layers", type=int, default=2)
    model.add_argument("--d_model", type=int, default=128)
    model.add_argument("--n_heads", type=int, default=4)
    model.add_argument("--d_head", type=int, default=None, help="Default: d_model / n_heads")
    model.add_argument("--d_mlp", type=int, default=None, help="Default: 4 * d_model")
    model.add_argument("--n_ctx", type=int, default=64, help="Raised to the longest sequence if needed")
    model.add_argument("--act_fn", default="gelu")
    model.add_argument("--norm", default="LN", choices=["LN", "RMS", "none"], help="Normalisation")
    model.add_argument("--attn_only", action="store_true", help="Attention-only model, without MLPs")
    model.add_argument("--positional_embedding", default="standard", choices=["standard", "rotary", "shortformer"])
    model.add_argument("--seed", type=int, default=0)
    train = ap.add_argument_group("training")
    train.add_argument("--epochs", type=int, default=20)
    train.add_argument("--batch_size", type=int, default=64)
    train.add_argument("--learning_rate", type=float, default=1e-3)
    train.add_argument("--weight_decay", type=float, default=0.01)
    train.add_argument("--warmup_steps", type=int, default=100)
    train.add_argument("--save_checkpoints", default="best", choices=["best", "all"])
    train.add_argument("--checkpoint_interval", type=int, default=None,
                       help="Steps between checkpoints with --save_checkpoints all (default: every epoch)")
    train.add_argument("--track", nargs="*", default=[], choices=sorted(ANALYSES),
                       help="Training-dynamics analyses to run (default: none)")
    train.add_argument("--track_interval", type=int, default=100, help="Steps between two analyses")
    train.add_argument("--probe_dir", default=None, help="Trained probes for --track probes (default: random)")
    train.add_argument("--device", default=None)
    ap.add_argument("--out", required=True, help="Output folder; its name is the model's name")
    args = ap.parse_args()

    paths = args.pairs or pool_files(args.pool_dir, args.tasks or (), args.variants or ())
    if not paths:
        raise SystemExit(f"No pair files: check --pool_dir {args.pool_dir}, --tasks and --variants")
    model_config = CustomModelConfig(
        n_layers=args.n_layers, d_model=args.d_model, n_heads=args.n_heads, d_head=args.d_head,
        d_mlp=args.d_mlp, n_ctx=args.n_ctx, act_fn=args.act_fn,
        normalization_type=None if args.norm == "none" else args.norm,
        attn_only=args.attn_only, positional_embedding_type=args.positional_embedding, seed=args.seed)
    settings = dict(epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate,
                    weight_decay=args.weight_decay, warmup_steps=args.warmup_steps,
                    save_checkpoints=args.save_checkpoints, checkpoint_interval=args.checkpoint_interval,
                    track_interval=args.track_interval)
    if args.device:
        settings["device"] = args.device
    if args.probe_dir:
        settings.update(probe_load_paths=probe_paths(args.probe_dir, "pos"),
                        semantic_probe_load_paths=probe_paths(args.probe_dir, "semantic"))
    print(f"Training on {len(paths)} pair files")
    path = train_custom_model(paths, args.out, model_config, training_config(args.track, **settings),
                              tokenizer=args.tokenizer, answer_only=not args.all_tokens, seed=args.seed)
    print(f"Model {path}; pass it as --model to the filtering, discovery and analysis scripts")


if __name__ == "__main__":
    main()
