"""Training a custom model on pair pools, with the training-dynamics analyses.

    path = train_custom_model(pool_files("./data/variants", tasks=["ioi", "sva"]), "models/toy",
                              CustomModelConfig(n_layers=2, d_model=128),
                              TrainingConfig(epochs=20, save_checkpoints="all", checkpoint_interval=200))

writes models/toy/toy.pt (the best checkpoint), toy_step<N>.pt with
save_checkpoints='all', tokenizer/, the analyses under analysis/ and
custom_model.json with the settings of the run.
"""

import json
import os
from dataclasses import asdict, fields
from typing import Optional, Sequence

from dynamics.data import PairDataset, get_pair_dataloader
from dynamics.training import Trainer, TrainingConfig, jsonable

from .model import CustomModelConfig, build_model
from .tokenizer import build_word_tokenizer, is_word_tokenizer, load_tokenizer, pair_texts

# Analyses of the trainer, by the name used on the command line.
ANALYSES = {
    "id": ("track_intrinsic_dimensions",),
    "probes": ("track_linguistic_probes", "track_semantic_probes"),
    "hessian": ("track_hessian", "track_component_hessian", "track_gradient_alignment",
                "track_train_val_landscape_divergence"),
    "outputs": ("track_pos_performance", "track_semantic_roles_performance"),
}


def training_config(track: Sequence[str] = (), **settings) -> TrainingConfig:
    """A TrainingConfig with only the analyses named in track (keys of ANALYSES) turned on, and
    the spaCy labels of English prompts."""
    flags = {flag: False for names in ANALYSES.values() for flag in names}
    for name in track:
        if name not in ANALYSES:
            raise ValueError(f"unknown analysis {name!r}; choose from {sorted(ANALYSES)}")
        flags.update({flag: True for flag in ANALYSES[name]})
    return TrainingConfig(**{"label_source": "spacy", **flags, **settings})


def train_custom_model(pair_paths: Sequence[str], out_dir: str, model_config: Optional[CustomModelConfig] = None,
                       training: Optional[TrainingConfig] = None, tokenizer: str = "word",
                       answer_only: bool = True, seed: int = 0) -> str:
    """Train a custom model on the clean prompts and targets of pair files; returns the checkpoint path.

    tokenizer is 'word' (a word-level vocabulary built from the pairs) or the name or
    folder of a pretrained tokenizer. The checkpoint is <out_dir>/<name>.pt, where name is
    the folder's name, and settings of training not given take the TrainingConfig defaults
    with every analysis off.
    """
    model_config = model_config or CustomModelConfig()
    name = os.path.basename(os.path.normpath(out_dir))
    tok_dir = os.path.join(out_dir, "tokenizer")
    if tokenizer == "word":
        tok = build_word_tokenizer(pair_texts(pair_paths), tok_dir)
    else:
        tok = load_tokenizer(tokenizer)
        tok.save_pretrained(tok_dir)
    word = is_word_tokenizer(tok)

    # Sequence length: the longest prompt with its target, and the BOS token.
    probe = PairDataset(pair_paths, tok, max_length=10 ** 6, answer_space=True if word else None)
    needed = max(len(tok(probe.text(i), add_special_tokens=False)["input_ids"]) for i in range(len(probe))) + 1
    if needed > model_config.n_ctx:
        model_config.n_ctx = needed

    base = training or training_config()
    settings = {f.name: getattr(base, f.name) for f in fields(base) if f.init}
    settings.update(model_type="decoder_only", vocab_size=len(tok), n_ctx=model_config.n_ctx,
                    save_path=os.path.join(out_dir, f"{name}.pt"), plots_path=os.path.join(out_dir, "analysis"),
                    seed=seed)
    config = TrainingConfig(**settings)

    train, val, test = get_pair_dataloader(pair_paths, tok, batch_size=config.batch_size, max_length=needed - 1,
                                           answer_only=answer_only, seed=seed,
                                           answer_space=True if word else None)
    model = build_model(model_config, tok, config.device)
    best, _ = Trainer(config, tok, model).train(train, val, test)

    with open(os.path.join(out_dir, "custom_model.json"), "w") as f:
        json.dump(jsonable({"model": model_config.to_dict(), "tokenizer": tokenizer, "pairs": list(pair_paths),
                            "answer_only": answer_only, "seed": seed, "best_val_loss": best,
                            "training": asdict(config)}), f, indent=2)
    return config.save_path
