"""Running batches through TRACE and TransformerLens models, and reading their residual streams.

Both kinds of model are TransformerLens HookedRootModules, so hidden states
come from run_with_cache in both cases. A layer is identified by
(index, stack), with stack 'encoder' or 'decoder' ('decoder' for every
TransformerLens layer). Its hidden state is the residual stream after the
layer: decoder.layers.{i}.hook_resid_post (TRACE) or
blocks.{i}.hook_resid_post (TransformerLens).
"""

from typing import Dict, Iterable, List, Optional, Tuple, Union

import torch
from tqdm import tqdm

from .transformer import Transformer

LayerKey = Tuple[int, str]
LayerSpec = Union[None, List[int], Dict[str, List[int]]]


def model_source(model) -> str:
    """'trace' for TRACE transformers, 'transformer_lens' for TransformerLens models."""
    if isinstance(model, Transformer):
        return "trace"
    if type(model).__module__.startswith("transformer_lens"):
        return "transformer_lens"
    raise TypeError(f"unsupported model {type(model).__name__}: use a TRACE Transformer or a TransformerLens model")


def model_type(model) -> str:
    """encoder_only, decoder_only or encoder_decoder (TransformerLens models are decoder-only)."""
    return model.model_type if model_source(model) == "trace" else "decoder_only"


def device_of(model) -> torch.device:
    return next(model.parameters()).device


def layer_keys(model, layers: LayerSpec = None) -> List[LayerKey]:
    """Layers to read: all (None), indices of the main stack (a list) or {stack: indices}.

    The main stack is the decoder, except for encoder-only models."""
    if isinstance(layers, dict):
        return [(i, stack) for stack, idx in layers.items() for i in idx]
    if model_source(model) == "transformer_lens":
        return [(i, "decoder") for i in (range(model.cfg.n_layers) if layers is None else layers)]
    if layers is None:
        return model.layer_keys()
    stack = "encoder" if model.model_type == "encoder_only" else "decoder"
    return [(i, stack) for i in layers]


def hook_name(model, key: LayerKey, position: str = "post") -> str:
    i, stack = key
    if model_source(model) == "transformer_lens":
        return f"blocks.{i}.hook_resid_{position}"
    return f"{stack}.layers.{i}.hook_resid_{position}"


def model_inputs(model, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,
                 decoder_input_ids: Optional[torch.Tensor] = None) -> Tuple[tuple, dict]:
    """Positional and keyword arguments for one forward pass on input_ids."""
    if model_source(model) == "transformer_lens":
        return (input_ids,), {"attention_mask": attention_mask}
    if model.model_type == "decoder_only":
        return (), {"tgt": input_ids}
    if model.model_type == "encoder_only":
        mask = None if attention_mask is None else attention_mask[:, None, None, :]
        return (), {"src": input_ids, "src_mask": mask}
    return (), {"src": input_ids, "tgt": input_ids if decoder_input_ids is None else decoder_input_ids}


def forward_batch(model, batch: Dict[str, torch.Tensor], device=None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """(model output, labels) for a training batch (input_ids, attention_mask, labels and,
    for encoder-decoder models, decoder_input_ids)."""
    device = device or device_of(model)
    get = lambda k: batch[k].to(device) if isinstance(batch.get(k), torch.Tensor) else None
    args, kwargs = model_inputs(model, get("input_ids"), get("attention_mask"), get("decoder_input_ids"))
    return model(*args, **kwargs), get("labels")


def hidden_states(model, batches: Iterable[Dict[str, torch.Tensor]], layers: LayerSpec = None,
                  device=None, desc: Optional[str] = None) -> Dict[LayerKey, torch.Tensor]:
    """{layer: [examples, seq, d_model]} on the CPU, over all batches."""
    device = device or device_of(model)
    keys = layer_keys(model, layers)
    names = {hook_name(model, k): k for k in keys}
    out: Dict[LayerKey, list] = {k: [] for k in keys}
    model.eval()
    with torch.no_grad():
        for batch in (tqdm(batches, desc=desc) if desc else batches):
            ids = batch["input_ids"].to(device)
            mask = batch.get("attention_mask")
            args, kwargs = model_inputs(model, ids, None if mask is None else mask.to(device))
            if model_source(model) == "trace":
                kwargs.pop("src_mask", None)   # the model's own padding mask, as in the original analyses
            _, cache = model.run_with_cache(*args, names_filter=lambda n: n in names, **kwargs)
            for name, key in names.items():
                out[key].append(cache[name].detach().cpu())
    return {k: torch.cat(v, dim=0) for k, v in out.items() if v}
