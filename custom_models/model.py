"""Defining a custom TransformerLens model."""

from dataclasses import asdict, dataclass
from typing import Optional


@dataclass
class CustomModelConfig:
    """Architecture of a decoder-only TransformerLens model.

    d_head defaults to d_model // n_heads and d_mlp to 4 * d_model.
    attn_only drops the MLPs; positional_embedding_type is 'standard' (learned),
    'rotary' or 'shortformer'; normalization_type is 'LN', 'RMS' or None.
    """

    n_layers: int = 2
    d_model: int = 128
    n_heads: int = 4
    d_head: Optional[int] = None
    d_mlp: Optional[int] = None
    n_ctx: int = 64
    act_fn: str = "gelu"
    normalization_type: Optional[str] = "LN"
    attn_only: bool = False
    positional_embedding_type: str = "standard"
    seed: int = 0

    def __post_init__(self):
        if self.d_model % self.n_heads and self.d_head is None:
            raise ValueError("d_model must be divisible by n_heads, or give d_head")
        if self.normalization_type not in ("LN", "RMS", None):
            raise ValueError(f"normalization_type must be 'LN', 'RMS' or None, got {self.normalization_type!r}")

    def hooked_config(self, d_vocab: int, device: str = "cpu"):
        import transformer_lens as tl

        return tl.HookedTransformerConfig(
            n_layers=self.n_layers, d_model=self.d_model, n_heads=self.n_heads,
            d_head=self.d_head or self.d_model // self.n_heads,
            d_mlp=None if self.attn_only else (self.d_mlp or 4 * self.d_model),
            n_ctx=self.n_ctx, d_vocab=d_vocab, act_fn=None if self.attn_only else self.act_fn,
            normalization_type=self.normalization_type, attn_only=self.attn_only,
            positional_embedding_type=self.positional_embedding_type, seed=self.seed, device=device)

    def to_dict(self):
        return asdict(self)


def build_model(config: CustomModelConfig, tokenizer, device: str = "cpu"):
    """A randomly initialised HookedTransformer with the tokenizer's vocabulary, the tokenizer attached."""
    import transformer_lens as tl

    return tl.HookedTransformer(config.hooked_config(len(tokenizer), device), tokenizer=tokenizer)
