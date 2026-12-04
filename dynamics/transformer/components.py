"""Transformer building blocks with TransformerLens hook points.

Post-norm layers in the style of the original transformer: each sublayer's
output is added to its input and then layer-normalised. Hook points are
identities unless a hook is attached, so they change neither the
computation nor the parameters.

Hook names inside a layer (TransformerLens conventions):
    hook_resid_pre, hook_attn_out, hook_resid_mid, hook_cross_attn_out,
    hook_resid_mid_cross, hook_mlp_out, hook_resid_post
    self_attn./cross_attn.: hook_q, hook_k, hook_v, hook_attn_scores,
                            hook_pattern, hook_z
    feed_forward.: hook_pre (before the ReLU), hook_post (after it)
"""

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformer_lens.hook_points import HookPoint


def expand_mask(mask: torch.Tensor) -> torch.Tensor:
    """Broadcast a [q, k], [batch, q, k] or [batch, heads, q, k] mask to four dimensions."""
    if mask.ndim < 2:
        raise ValueError("masks need at least two dimensions")
    if mask.ndim == 3:
        mask = mask.unsqueeze(1)
    while mask.ndim < 4:
        mask = mask.unsqueeze(0)
    return mask


class PositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding, followed by dropout."""

    def __init__(self, d_model: int, n_ctx: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(n_ctx, d_model)
        position = torch.arange(0, n_ctx, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:, :x.size(1)])


class MultiHeadAttention(nn.Module):
    """Scaled dot-product attention over n_heads heads.

    mask: nonzero where a query may attend to a key, broadcastable to
    [batch, heads, query, key]; masked scores are set to -1e9.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model, self.n_heads, self.d_k = d_model, n_heads, d_model // n_heads
        self.q_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)
        self.output_linear = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.hook_q, self.hook_k, self.hook_v = HookPoint(), HookPoint(), HookPoint()
        self.hook_attn_scores, self.hook_pattern, self.hook_z = HookPoint(), HookPoint(), HookPoint()

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """(output [batch, query, d_model], attention weights [batch, heads, query, key])."""
        b = query.size(0)
        q = self.hook_q(self.q_linear(query).view(b, -1, self.n_heads, self.d_k)).transpose(1, 2)
        k = self.hook_k(self.k_linear(key).view(b, -1, self.n_heads, self.d_k)).transpose(1, 2)
        v = self.hook_v(self.v_linear(value).view(b, -1, self.n_heads, self.d_k)).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(expand_mask(mask) == 0, -1e9)
        scores = self.hook_attn_scores(scores)
        weights = self.hook_pattern(F.softmax(scores, dim=-1))
        z = self.hook_z(torch.matmul(self.dropout(weights), v).transpose(1, 2))
        return self.output_linear(z.contiguous().view(b, -1, self.d_model)), weights


class FeedForward(nn.Module):
    """Position-wise ReLU network."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.hook_pre, self.hook_post = HookPoint(), HookPoint()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.dropout(self.hook_post(F.relu(self.hook_pre(self.linear1(x))))))


class _Layer(nn.Module):
    """Shared parts of the three layer types."""

    def __init__(self, d_model: int, d_ff: int, dropout: float, no_fnn: bool):
        super().__init__()
        self.no_fnn = no_fnn
        self.dropout = nn.Dropout(dropout)
        self.hook_resid_pre, self.hook_attn_out, self.hook_resid_mid = HookPoint(), HookPoint(), HookPoint()
        self.hook_mlp_out, self.hook_resid_post = HookPoint(), HookPoint()
        self.d_model, self.d_ff, self.p = d_model, d_ff, dropout

    def _make_ffn(self):
        """Created after the attention modules, so seeded initialisation matches the original order."""
        self.feed_forward = None if self.no_fnn else FeedForward(self.d_model, self.d_ff, self.p)

    def _mlp(self, x: torch.Tensor, norm: nn.Module) -> torch.Tensor:
        if self.feed_forward is None:
            return self.hook_resid_post(x)
        return self.hook_resid_post(norm(x + self.dropout(self.hook_mlp_out(self.feed_forward(x)))))


class EncoderLayer(_Layer):
    """Self-attention and feed-forward sublayers."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1, no_fnn: bool = False):
        super().__init__(d_model, d_ff, dropout, no_fnn)
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self._make_ffn()
        if not no_fnn:
            self.norm2 = nn.LayerNorm(d_model)
        self.norm1 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.hook_resid_pre(x)
        attn, weights = self.self_attn(x, x, x, mask)
        x = self.hook_resid_mid(self.norm1(x + self.dropout(self.hook_attn_out(attn))))
        return self._mlp(x, getattr(self, "norm2", None)), weights


DecoderOnlyLayer = type("DecoderOnlyLayer", (EncoderLayer,), {
    "__doc__": "Decoder layer without cross-attention (the same computation as an encoder layer; "
               "causality comes from the mask)."})


class DecoderLayer(_Layer):
    """Self-attention, cross-attention over the encoder output, and feed-forward sublayers."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1, no_fnn: bool = False):
        super().__init__(d_model, d_ff, dropout, no_fnn)
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self._make_ffn()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.hook_cross_attn_out, self.hook_resid_mid_cross = HookPoint(), HookPoint()

    def forward(self, x: torch.Tensor, encoder_output: torch.Tensor, self_mask: Optional[torch.Tensor] = None,
                cross_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.hook_resid_pre(x)
        attn, self_weights = self.self_attn(x, x, x, self_mask)
        x = self.hook_resid_mid(self.norm1(x + self.dropout(self.hook_attn_out(attn))))
        cross, cross_weights = self.cross_attn(x, encoder_output, encoder_output, cross_mask)
        x = self.hook_resid_mid_cross(self.norm2(x + self.dropout(self.hook_cross_attn_out(cross))))
        return self._mlp(x, self.norm3), self_weights, cross_weights


class Encoder(nn.Module):
    """A stack of encoder layers."""

    def __init__(self, d_model: int, num_layers: int, n_heads: int, d_ff: int, dropout: float = 0.1,
                 no_fnn: bool = False):
        super().__init__()
        self.layers = nn.ModuleList([EncoderLayer(d_model, n_heads, d_ff, dropout, no_fnn) for _ in range(num_layers)])

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        weights = []
        for layer in self.layers:
            x, w = layer(x, mask)
            weights.append(w)
        return x, weights


class Decoder(nn.Module):
    """A stack of decoder layers, with (encoder-decoder) or without (decoder-only) cross-attention."""

    def __init__(self, d_model: int, num_layers: int, n_heads: int, d_ff: int, dropout: float = 0.1,
                 decoder_only: bool = False, no_fnn: bool = False):
        super().__init__()
        self.decoder_only = decoder_only
        layer = DecoderOnlyLayer if decoder_only else DecoderLayer
        self.layers = nn.ModuleList([layer(d_model, n_heads, d_ff, dropout, no_fnn) for _ in range(num_layers)])

    def forward(self, x: torch.Tensor, encoder_output: Optional[torch.Tensor] = None,
                self_mask: Optional[torch.Tensor] = None, cross_mask: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, List[torch.Tensor], List[Optional[torch.Tensor]]]:
        self_weights, cross_weights = [], []
        if not self.decoder_only and encoder_output is None:
            raise ValueError("an encoder-decoder model needs the encoder output")
        for layer in self.layers:
            if self.decoder_only:
                x, w = layer(x, self_mask)
                c = None
            else:
                x, w, c = layer(x, encoder_output, self_mask, cross_mask)
            self_weights.append(w)
            cross_weights.append(c)
        return x, self_weights, cross_weights
