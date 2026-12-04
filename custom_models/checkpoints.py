"""Loading custom models back from their checkpoints.

A custom model is saved by custom_models.train as <out>/<name>.pt, with its
tokenizer in <out>/tokenizer. Every script that takes --model also takes such
a path: the model's folder name is then the checkpoint's file name without
the extension (models/toy/toy.pt -> toy).
"""

import os
from typing import Optional, Tuple


def is_checkpoint(name: str) -> bool:
    """Whether a model name is the path of a saved checkpoint (*.pt) instead of a Hugging Face name."""
    return name.endswith(".pt") and os.path.isfile(name)


def tokenizer_dir(path: str) -> str:
    return os.path.join(os.path.dirname(os.path.abspath(path)), "tokenizer")


def load_checkpoint(path: str, device: str = "cpu", tokenizer=None) -> Tuple[object, object]:
    """(HookedTransformer, tokenizer) of a checkpoint; the tokenizer defaults to the folder's tokenizer/."""
    from dynamics.training import load_model
    from .tokenizer import load_tokenizer

    tokenizer = tokenizer or load_tokenizer(tokenizer_dir(path))
    model = load_model(path, device, tokenizer=tokenizer)
    model.eval()
    return model, tokenizer


def checkpoint_name(path: str) -> str:
    """The model's folder name for the outputs of later stages."""
    return os.path.splitext(os.path.basename(path))[0]


def resolve(name: str, device: str = "cpu") -> Optional[Tuple[object, object]]:
    """load_checkpoint(name) for a checkpoint path, None for anything else."""
    return load_checkpoint(name, device) if is_checkpoint(name) else None
