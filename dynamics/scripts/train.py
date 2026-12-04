"""Train a TRACE transformer on an ABSynth corpus with the training-dynamics analyses.

Builds the tokenizer from the corpus (saved next to the model), splits the
corpus into train/validation/test, trains, and writes the checkpoint to
--save_path and the analyses to --plots_path. Every TrainingConfig field is
an option; booleans take true/false.

    python -m dynamics.scripts.train --corpus data/corpus.json --model_type decoder_only \
        --epochs 30 --track_interval 1000 --save_path models/dec.pt --plots_path results/dec
    python -m dynamics.scripts.train --corpus data/corpus.json --probe_dir probes/dec --track_hessian false
"""

import argparse
import dataclasses
import os
import typing

from dynamics.data import get_dataloader
from dynamics.probes import probe_paths
from dynamics.tokenizer import LogicalFormTokenizer
from dynamics.training import Trainer, TrainingConfig
from dynamics.transformer import Transformer

SKIP = {"vocab_size", "device", "id_selected_layers", "probe_layers", "probe_load_paths", "semantic_probe_layers",
        "semantic_probe_load_paths", "component_list"}


def boolean(text: str) -> bool:
    if text.lower() in ("true", "1", "yes"):
        return True
    if text.lower() in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError(f"expected true or false, got {text!r}")


def add_config_options(ap: argparse.ArgumentParser):
    hints = typing.get_type_hints(TrainingConfig)
    for f in dataclasses.fields(TrainingConfig):
        if f.name in SKIP:
            continue
        kind = hints[f.name]
        if typing.get_origin(kind) is typing.Union:          # Optional[X]
            kind = next(a for a in typing.get_args(kind) if a is not type(None))
        kind = boolean if kind is bool else kind
        ap.add_argument(f"--{f.name}", type=kind, default=f.default)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpus", required=True, help="ABSynth corpus JSON")
    ap.add_argument("--max_length", type=int, default=None, help="Sequence length (default: n_ctx)")
    ap.add_argument("--split_seed", type=int, default=None, help="Seed for the train/val/test split")
    ap.add_argument("--layers", type=int, nargs="*", default=None, help="Layers analysed (default: all)")
    ap.add_argument("--components", nargs="*", default=None, help="Hessian components (default: all)")
    ap.add_argument("--probe_dir", default=None, help="Trained POS probes (dynamics.scripts.train_probes)")
    ap.add_argument("--semantic_probe_dir", default=None, help="Trained semantic probes (default: --probe_dir)")
    ap.add_argument("--legacy_masks", type=boolean, default=False, help="Reproduce the original TRACE masks")
    ap.add_argument("--device", default=None)
    add_config_options(ap)
    args = ap.parse_args()

    tokenizer = LogicalFormTokenizer.from_corpus(args.corpus)
    tok_dir = os.path.join(os.path.dirname(args.save_path) or ".", "tokenizer")
    tokenizer.save_pretrained(tok_dir)
    extra = {"vocab_size": tokenizer.vocab_size, "id_selected_layers": args.layers, "probe_layers": args.layers,
             "semantic_probe_layers": args.layers, "component_list": args.components}
    if args.device:
        extra["device"] = args.device
    if args.probe_dir:
        extra["probe_load_paths"] = probe_paths(args.probe_dir, "pos")
    semantic_dir = args.semantic_probe_dir or args.probe_dir
    if semantic_dir:
        extra["semantic_probe_load_paths"] = probe_paths(semantic_dir, "semantic")
    config = TrainingConfig(**{**{k: v for k, v in vars(args).items()
                                  if k in {f.name for f in dataclasses.fields(TrainingConfig)}}, **extra})

    train, val, test = get_dataloader(args.corpus, tokenizer, batch_size=config.batch_size,
                                      max_length=args.max_length or config.n_ctx, model_type=config.model_type,
                                      task_mode=config.task_mode, seed=args.split_seed)
    model = Transformer(config.transformer_config(legacy_masks=args.legacy_masks))
    best, _ = Trainer(config, tokenizer, model).train(train, val, test)
    print(f"best validation loss {best:.4f}; model {config.save_path}, tokenizer {tok_dir}, "
          f"analyses {config.plots_path}")


if __name__ == "__main__":
    main()
