"""Train POS and semantic-role probes on the hidden states of a trained model.

The probes are trained on the hidden states of either an ABSynth corpus (--corpus,
labels from the corpus's own annotations by default) or data_generation pair files
(--pairs, labels from spaCy by default). With --pairs the model is a Trainer
checkpoint (a custom model, with its tokenizer in the checkpoint's folder) or the
name of a pre-trained TransformerLens model.

Writes pos_layer{i}_{stack}.pt, semantic_layer{i}_{stack}.pt and
training_results.json to --out; pass that folder as --probe_dir to
dynamics.scripts.train or custom_models.scripts.train to track the probes'
confidence during a new training run.

    python -m dynamics.scripts.train_probes --checkpoint models/dec.pt --corpus data/corpus.json --out probes/dec
    python -m dynamics.scripts.train_probes --checkpoint models/toy/toy.pt \\
        --pairs data/variants/ioi/v1/prompts_raw.csv data/variants/sva/v1/prompts_raw.csv --out models/toy/probes
"""

import argparse
import itertools
import json
import os

from dynamics.data import get_dataloader, get_pair_dataloader
from dynamics.probes import ProbeConfig, ProbeTrainer
from dynamics.training import load_model


def load_for_pairs(name: str, tokenizer_dir, device: str):
    """(model, tokenizer) for pair data: a Trainer checkpoint with its folder's tokenizer,
    or a pre-trained TransformerLens model with its own tokenizer."""
    if name.endswith(".pt") and os.path.isfile(name):
        from custom_models.tokenizer import load_tokenizer
        tokenizer = load_tokenizer(tokenizer_dir or os.path.join(os.path.dirname(name) or ".", "tokenizer"))
        return load_model(name, device, tokenizer=tokenizer).eval(), tokenizer
    import transformer_lens as tl
    model = tl.HookedTransformer.from_pretrained(name, device=device).eval()
    if model.tokenizer.pad_token is None:
        model.tokenizer.pad_token = model.tokenizer.eos_token
    return model, model.tokenizer


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", required=True,
                    help="Trainer checkpoint; with --pairs also a TransformerLens model name")
    ap.add_argument("--tokenizer", default=None, help="Tokenizer folder (default: <checkpoint folder>/tokenizer)")
    data = ap.add_mutually_exclusive_group(required=True)
    data.add_argument("--corpus", help="ABSynth corpus")
    data.add_argument("--pairs", nargs="+", help="Pair files of data_generation (raw pools, filtered pools or splits)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batches", type=int, default=20, help="Training batches whose states are used")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--max_length", type=int, default=64, help="Pairs: tokens per sequence")
    ap.add_argument("--layers", type=int, nargs="*", default=None)
    ap.add_argument("--probe_type", choices=("multilabel", "linear"), default="multilabel")
    ap.add_argument("--hidden_dim", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--granularity", choices=("basic", "detailed"), default="basic")
    ap.add_argument("--no_semantic", action="store_true", help="POS probes only")
    ap.add_argument("--label_source", choices=("absynth", "spacy", "trace"), default=None,
                    help="Labels: the corpus's own annotations (default with --corpus), spaCy "
                         "(default with --pairs) or the original TRACE rules")
    ap.add_argument("--seed", type=int, default=0, help="Pairs: train/validation/test split")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    if args.pairs:
        model, tokenizer = load_for_pairs(args.checkpoint, args.tokenizer, args.device)
        train, _, _ = get_pair_dataloader(args.pairs, tokenizer, batch_size=args.batch_size,
                                          max_length=args.max_length, seed=args.seed)
        label_source = args.label_source or "spacy"
    else:
        from dynamics.tokenizer import LogicalFormTokenizer
        model = load_model(args.checkpoint, args.device).eval()
        tokenizer = LogicalFormTokenizer.from_pretrained(
            args.tokenizer or os.path.join(os.path.dirname(args.checkpoint) or ".", "tokenizer"))
        train, _, _ = get_dataloader(args.corpus, tokenizer, batch_size=args.batch_size, max_length=model.cfg.n_ctx,
                                     model_type=model.model_type, task_mode="next_token" if model.model_type ==
                                     "decoder_only" else "mlm" if model.model_type == "encoder_only" else "seq2seq")
        label_source = args.label_source or "absynth"
    config = ProbeConfig(probe_type=args.probe_type, hidden_dim=args.hidden_dim, epochs=args.epochs,
                         pos_granularity=args.granularity, semantic_granularity=args.granularity,
                         track_semantic=not args.no_semantic, layers=args.layers, save_path=args.out,
                         label_source=label_source, device=args.device)
    results = ProbeTrainer(config, tokenizer).train_all_probes(model, list(itertools.islice(train, args.batches)))
    print(json.dumps({f"{k[1]} layer {k[0]}": {kind: round(r["accuracy"], 4) for kind, r in v.items()}
                      for k, v in results.items()}, indent=2))


if __name__ == "__main__":
    main()
