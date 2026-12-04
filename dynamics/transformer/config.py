"""Configuration of the TRACE transformers."""

from dataclasses import dataclass, field
from typing import Optional

import torch

MODEL_TYPES = ("encoder_only", "decoder_only", "encoder_decoder")


def get_device() -> torch.device:
    """The CUDA device with the most free memory, else the CPU."""
    if torch.cuda.is_available():
        free = [torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())]
        return torch.device(f"cuda:{free.index(max(free))}")
    return torch.device("cpu")


@dataclass
class TransformerConfig:
    """Hyperparameters of a TRACE transformer.

    Field names follow TransformerLens where they overlap (n_heads, n_ctx,
    d_head, n_layers). n_layers and d_head are derived.

    legacy_masks reproduces the masks of the original TRACE implementation,
    in which the causal mask let every position attend only to later
    positions and the padding mask hid the real tokens instead of the pads.
    It exists to reproduce models trained with that implementation; leave it
    False for new models.
    """
    model_type: str = "decoder_only"
    model_name: str = "custom_transformer"
    vocab_size: int = 32000
    d_model: int = 512
    n_heads: int = 8
    num_encoder_layers: int = 0
    num_decoder_layers: int = 6
    d_ff: Optional[int] = 2048
    n_ctx: int = 64
    dropout: float = 0.1
    pad_idx: int = 0
    no_fnn: bool = False
    legacy_masks: bool = False
    device: torch.device = field(default_factory=get_device)
    n_layers: int = field(init=False)
    d_head: int = field(init=False)

    def __post_init__(self):
        if self.model_type not in MODEL_TYPES:
            raise ValueError(f"model_type must be one of {MODEL_TYPES}, got {self.model_type!r}")
        if self.model_type == "encoder_only":
            self.num_decoder_layers = 0
        if self.model_type == "decoder_only":
            self.num_encoder_layers = 0
        if self.model_type in ("encoder_only", "encoder_decoder") and self.num_encoder_layers <= 0:
            raise ValueError("encoder models need num_encoder_layers > 0")
        if self.model_type in ("decoder_only", "encoder_decoder") and self.num_decoder_layers <= 0:
            raise ValueError("decoder models need num_decoder_layers > 0")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if self.d_ff is None:
            self.d_ff = 4 * self.d_model
        self.n_layers = self.num_encoder_layers + self.num_decoder_layers
        self.d_head = self.d_model // self.n_heads

    @property
    def d_mlp(self) -> int:
        return self.d_ff

    @property
    def d_vocab(self) -> int:
        return self.vocab_size

    @classmethod
    def encoder_only(cls, **kwargs) -> "TransformerConfig":
        return cls(**{"model_type": "encoder_only", "num_encoder_layers": 6, **kwargs})

    @classmethod
    def decoder_only(cls, **kwargs) -> "TransformerConfig":
        return cls(**{"model_type": "decoder_only", "num_decoder_layers": 6, **kwargs})

    @classmethod
    def encoder_decoder(cls, **kwargs) -> "TransformerConfig":
        return cls(**{"model_type": "encoder_decoder", "num_encoder_layers": 6, "num_decoder_layers": 6, **kwargs})
