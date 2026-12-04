"""The TRACE transformer: encoder-only, decoder-only or encoder-decoder, with hook points.

The model is a TransformerLens HookedRootModule, so run_with_cache,
run_with_hooks and hooks() work on it as on a TransformerLens model. Its
parameter names are those of the original TRACE Transformer, so checkpoints
saved from it load directly (with legacy_masks=True to reproduce their
behaviour). Encoder-only models also have the output projection, so they
can be trained with masked language modelling; an encoder-only checkpoint
saved without it loads with load_state_dict(..., strict=False).

Hook names: hook_embed (token embeddings), then per layer
encoder.layers.{i}.<hook> and decoder.layers.{i}.<hook> (see components).
"""

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from transformer_lens.hook_points import HookedRootModule, HookPoint

from .components import Decoder, Encoder, PositionalEncoding
from .config import TransformerConfig


class Transformer(HookedRootModule):
    """Embedding, sinusoidal positions, encoder and/or decoder stacks, and an output projection
    to the vocabulary."""

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.cfg = config
        self.model_type = config.model_type
        self.vocab_size, self.d_model, self.pad_idx = config.vocab_size, config.d_model, config.pad_idx
        self.n_heads, self.n_layers, self.d_ff = config.n_heads, config.n_layers, config.d_ff
        self.no_fnn = config.no_fnn
        self.embedding = nn.Embedding(config.vocab_size, config.d_model, padding_idx=config.pad_idx)
        self.positional_encoding = PositionalEncoding(config.d_model, config.n_ctx, config.dropout)
        self.hook_embed = HookPoint()
        self.encoder = (Encoder(config.d_model, config.num_encoder_layers, config.n_heads, config.d_ff,
                                config.dropout, config.no_fnn)
                        if config.model_type in ("encoder_only", "encoder_decoder") else None)
        self.decoder = (Decoder(config.d_model, config.num_decoder_layers, config.n_heads, config.d_ff,
                                config.dropout, decoder_only=config.model_type == "decoder_only",
                                no_fnn=config.no_fnn)
                        if config.model_type in ("decoder_only", "encoder_decoder") else None)
        self.output_projection = nn.Linear(config.d_model, config.vocab_size)
        self.setup()

    @classmethod
    def from_config(cls, config: TransformerConfig) -> "Transformer":
        return cls(config)

    # -- masks ---------------------------------------------------------------

    def padding_mask(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """[batch, 1, 1, key]: True for real tokens (from attention_mask if given, else from pad_idx)."""
        if self.cfg.legacy_masks:
            return (x == self.pad_idx).unsqueeze(1).unsqueeze(2)
        keep = attention_mask.bool() if attention_mask is not None else x != self.pad_idx
        return keep[:, None, None, :]

    def causal_mask(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """[batch, 1, query, key]: True where a query may attend to a key (itself, earlier real tokens)."""
        size = x.size(1)
        if self.cfg.legacy_masks:
            mask = torch.triu(torch.ones(size, size, device=x.device), diagonal=1)
            return mask.masked_fill(mask == 1, float("-inf"))
        causal = torch.tril(torch.ones(size, size, dtype=torch.bool, device=x.device))
        return causal[None, None] & self.padding_mask(x, attention_mask)

    # -- forward -------------------------------------------------------------

    def embed(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.positional_encoding(self.hook_embed(self.embedding(tokens)))

    def forward(self, src: Optional[torch.Tensor] = None, tgt: Optional[torch.Tensor] = None,
                src_mask: Optional[torch.Tensor] = None, tgt_mask: Optional[torch.Tensor] = None,
                memory_mask: Optional[torch.Tensor] = None, attention_mask: Optional[torch.Tensor] = None,
                input_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Logits [batch, seq, vocab] (decoder models) or final hidden states (encoder-only).

        Decoder-only models read tgt, encoder-only models src, encoder-decoder
        models both; input_ids stands for the one input of single-stack
        models. attention_mask [batch, seq] (1 for real tokens) replaces the
        pad-token test for the padding masks of the single input. Explicit
        masks are nonzero where attention is allowed.
        """
        if input_ids is not None:
            if self.model_type == "decoder_only":
                tgt = input_ids
            elif self.model_type == "encoder_only":
                src = input_ids
            else:
                raise ValueError("encoder-decoder models take src and tgt")
        if self.model_type == "encoder_only":
            if src is None:
                raise ValueError("encoder-only models need src")
            mask = src_mask if src_mask is not None else self.padding_mask(src, attention_mask)
            return self.output_projection(self.encoder(self.embed(src), mask)[0])
        if tgt is None:
            raise ValueError("decoder models need tgt")
        self_mask = tgt_mask if tgt_mask is not None else self.causal_mask(
            tgt, attention_mask if self.model_type == "decoder_only" else None)
        if self.model_type == "decoder_only":
            out = self.decoder(self.embed(tgt), None, self_mask, None)[0]
            return self.output_projection(out)
        if src is None:
            raise ValueError("encoder-decoder models need src")
        enc_mask = src_mask if src_mask is not None else self.padding_mask(src)
        cross = memory_mask if memory_mask is not None else self.padding_mask(src)
        src_embedded, tgt_embedded = self.embed(src), self.embed(tgt)   # original dropout order
        memory = self.encoder(src_embedded, enc_mask)[0]
        return self.output_projection(self.decoder(tgt_embedded, memory, self_mask, cross)[0])

    # -- layer access --------------------------------------------------------

    def layer_keys(self) -> List[Tuple[int, str]]:
        """(index, 'encoder' | 'decoder') for every layer, encoder first."""
        out = []
        if self.encoder is not None:
            out += [(i, "encoder") for i in range(len(self.encoder.layers))]
        if self.decoder is not None:
            out += [(i, "decoder") for i in range(len(self.decoder.layers))]
        return out

    def resid_hook(self, layer: int, stack: str = "decoder", position: str = "post") -> str:
        """Hook name of a layer's residual stream ('pre', 'mid' or 'post')."""
        return f"{stack}.layers.{layer}.hook_resid_{position}"

    # -- training helpers ----------------------------------------------------

    def get_grad(self, include_ffn: bool = True, layers: Optional[List[str]] = None) -> Dict[str, torch.Tensor]:
        """Flattened gradients by parameter name (optionally without the feed-forward sublayers,
        or only parameters whose names contain one of layers)."""
        out = {}
        for name, p in self.named_parameters():
            if not include_ffn and ("feed_forward" in name or "norm2" in name):
                continue
            if layers is not None and not any(layer in name for layer in layers):
                continue
            if p.grad is not None:
                out[name] = p.grad.detach().clone().flatten()
        return out

    def initialize_weights(self):
        """Xavier-uniform weights and zero biases."""
        for name, p in self.named_parameters():
            if "weight" in name:
                nn.init.xavier_uniform_(p)
            elif "bias" in name:
                nn.init.zeros_(p)

    def freeze_layer(self, layer_idx: int, freeze: bool = True, components: Optional[List[str]] = None):
        """Freeze (or unfreeze) layer layer_idx of every stack, optionally only parameters containing one of components."""
        for name, p in self.named_parameters():
            if f"layers.{layer_idx}." in name and (components is None or any(c in name for c in components)):
                p.requires_grad = not freeze

    def freeze_ffn(self, freeze: bool = True):
        for name, p in self.named_parameters():
            if "feed_forward" in name:
                p.requires_grad = not freeze

    def count_parameters(self, trainable_only: bool = True) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad or not trainable_only)

    def get_model_size(self) -> str:
        n = self.count_parameters(trainable_only=False)
        for scale, unit in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
            if n >= scale:
                return f"{n / scale:.1f}{unit} parameters"
        return f"{n} parameters"
