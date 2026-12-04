"""Direct logit attribution of circuit components and the logit lens.

Direct logit attribution (DLA) projects a component's output at the final
position through the unembedding and reads the answer logit:

    delta_v = mean over prompts of [h_v(x) W_U][y+]

The unembedding bias b_U is added once, to the full residual stream: it is
part of the logit lens values and of no component's score, so the direct
contributions of all components, the embeddings and the biases add up to the
logits.

The logit lens does the same for the residual stream after each layer, and
for each layer's attention and MLP output. With contrast, the mean logit of
the incorrect answer tokens is subtracted.

With apply_ln (the default), outputs go through the final layer norm before
the unembedding, as the model's own logits do: a component's output is
centred (for LayerNorm models) and divided by the final layer norm's scale of
the full residual stream at that prompt, and the residual stream of the logit
lens goes through the final layer norm itself. Without apply_ln the outputs
are projected as they are.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .config import DEFAULT_EPSILON
from .examples import answer_ids


@dataclass
class DLAResult:
    """Mean and per-prompt DLA of each circuit component."""

    scores: Dict[str, float] = field(default_factory=dict)
    scores_per_example: Dict[str, List[float]] = field(default_factory=dict)
    per_layer: Dict[int, Dict[str, float]] = field(default_factory=dict)  # mean per type
    epsilon: float = DEFAULT_EPSILON
    num_examples: int = 0

    def is_marginal(self, component: str) -> bool:
        """|delta_v| below epsilon: in the circuit, little direct effect on the answer."""
        return abs(self.scores.get(component, 0.0)) < self.epsilon

    def causal_components(self) -> List[str]:
        """Components with |delta_v| >= epsilon, largest first."""
        return sorted((c for c in self.scores if not self.is_marginal(c)),
                      key=lambda c: abs(self.scores[c]), reverse=True)


@dataclass
class LogitLensResult:
    """Answer logit of the residual stream after each layer, and per-layer DLA."""

    per_layer: List[float] = field(default_factory=list)
    per_layer_dla: List[Dict[str, float]] = field(default_factory=list)  # {"attn", "mlp"}
    curves: List[List[float]] = field(default_factory=list)              # per prompt
    num_examples: int = 0
    n_layers: int = 0

    def crossing_layer(self) -> Optional[int]:
        """First layer whose mean value is positive."""
        return next((i for i, v in enumerate(self.per_layer) if v > 0), None)


def circuit_components(graph) -> Dict[str, Tuple[str, int, Optional[int]]]:
    """{name: (type, layer, head)} of the in-circuit heads and MLPs."""
    out = {}
    for name, node in graph.nodes.items():
        if not node.in_graph:
            continue
        if name.startswith("a") and ".h" in name:
            out[name] = ("attn", node.layer, int(name.split(".h")[1]))
        elif name.startswith("m") and not graph.cfg.get("attn_only", False):
            out[name] = ("mlp", node.layer, None)
    return out


def _unembed(model):
    b_U = getattr(model, "b_U", None)
    return model.W_U, b_U


def _ln_scale_hook(model) -> Optional[str]:
    return "ln_final.hook_scale" if model.cfg.normalization_type is not None else None


def through_final_ln(model, h: torch.Tensor, scale: Optional[torch.Tensor]) -> torch.Tensor:
    """A component's output as it reaches the unembedding: centred (LayerNorm),
    divided by the final scale of the residual stream and multiplied by the
    final layer norm's weight, if it has one. The layer norm's bias is a
    constant of the whole stream and is not added."""
    if scale is None:
        return h
    if model.cfg.normalization_type in ("LN", "LNPre"):
        h = h - h.mean(-1, keepdim=True)
    h = h / scale
    w = getattr(model.ln_final, "w", None)
    return h * w if w is not None else h


def logit_score(h: torch.Tensor, W_U, b_U, correct: int, wrong: List[int]) -> float:
    """Logit of the correct token minus the mean logit of the wrong tokens (if any)."""
    logits = h @ W_U
    if b_U is not None:
        logits = logits + b_U
    foil = float(np.mean([logits[i].item() for i in wrong])) if wrong else 0.0
    return logits[correct].item() - foil


def compute_dla(model, graph, examples: List[Dict], tokenizer, epsilon: float = DEFAULT_EPSILON,
                answer: str = "token", contrast: bool = False, apply_ln: bool = True) -> DLAResult:
    """DLA of every head and MLP in the graph, averaged over the prompts.

    examples come from load_examples; answer and contrast are passed to
    answer_ids. Heads are read at blocks.<l>.attn.hook_result (one output
    per head), MLPs at blocks.<l>.hook_mlp_out. With the full graph
    (graph.reset(empty=False)) every head and MLP of the model is scored.
    """
    result = DLAResult(epsilon=epsilon)
    components = circuit_components(graph)
    if not components:
        return result
    W_U, _ = _unembed(model)
    hooks = sorted({f"blocks.{l}.attn.hook_result" if t == "attn" else f"blocks.{l}.hook_mlp_out"
                    for t, l, _ in components.values()})
    ln_hook = _ln_scale_hook(model) if apply_ln else None
    if ln_hook:
        hooks.append(ln_hook)

    values = {name: [] for name in components}
    for ex in examples:
        if not ex.get("clean"):
            continue
        correct, wrong = answer_ids(ex, tokenizer, answer, contrast)
        if correct is None:
            continue
        with torch.no_grad():
            _, cache = model.run_with_cache(model.to_tokens(ex["clean"]), names_filter=hooks)
        scale = cache[ln_hook][0, -1] if ln_hook else None
        for name, (kind, layer, head) in components.items():
            if kind == "attn":
                h = cache[f"blocks.{layer}.attn.hook_result"][0, -1, head, :]
            else:
                h = cache[f"blocks.{layer}.hook_mlp_out"][0, -1, :]
            h = through_final_ln(model, h, scale)
            values[name].append(logit_score(h, W_U, None, correct, wrong))

    for name, v in values.items():
        if v:
            result.scores[name] = float(np.mean(v))
            result.scores_per_example[name] = v
    result.num_examples = len(examples)

    by_layer: Dict[int, Dict[str, list]] = {}
    for name, (kind, layer, _) in components.items():
        by_layer.setdefault(layer, {"attn": [], "mlp": []})[kind].append(result.scores.get(name, 0.0))
    for layer, d in by_layer.items():
        result.per_layer[layer] = {k: float(np.mean(v or [0.0])) for k, v in d.items()}
    return result


def compute_logit_lens(model, examples: List[Dict], tokenizer, answer: str = "token",
                       contrast: bool = False, apply_ln: bool = True) -> LogitLensResult:
    """Answer logit of resid_post after each layer, and DLA of each layer's
    attention and MLP output, at the final position, averaged over prompts.

    With apply_ln, each layer's residual stream goes through the final layer
    norm (model.ln_final), and the attention and MLP outputs are scaled as in
    compute_dla."""
    n_layers = model.cfg.n_layers
    attn_only = bool(getattr(model.cfg, "attn_only", False))
    W_U, b_U = _unembed(model)
    hooks = ([f"blocks.{l}.hook_resid_post" for l in range(n_layers)]
             + [f"blocks.{l}.hook_attn_out" for l in range(n_layers)]
             + ([] if attn_only else [f"blocks.{l}.hook_mlp_out" for l in range(n_layers)]))
    ln_hook = _ln_scale_hook(model) if apply_ln else None
    if ln_hook:
        hooks.append(ln_hook)

    curves, attn_curves, mlp_curves = [], [], []
    for ex in examples:
        if not ex.get("clean"):
            continue
        correct, wrong = answer_ids(ex, tokenizer, answer, contrast)
        if correct is None:
            continue
        with torch.no_grad():
            _, cache = model.run_with_cache(model.to_tokens(ex["clean"]), names_filter=hooks)
        scale = cache[ln_hook][0, -1] if ln_hook else None

        def resid(key):
            h = cache[key][0, -1, :]
            if apply_ln:
                with torch.no_grad():
                    h = model.ln_final(h[None, None, :])[0, 0]
            return logit_score(h, W_U, b_U, correct, wrong)

        def output(key):
            h = through_final_ln(model, cache[key][0, -1, :], scale)
            return logit_score(h, W_U, None, correct, wrong)

        curves.append([resid(f"blocks.{l}.hook_resid_post") for l in range(n_layers)])
        attn_curves.append([output(f"blocks.{l}.hook_attn_out") for l in range(n_layers)])
        mlp_curves.append([0.0] * n_layers if attn_only
                          else [output(f"blocks.{l}.hook_mlp_out") for l in range(n_layers)])

    result = LogitLensResult(n_layers=n_layers, num_examples=len(curves))
    if curves:
        result.per_layer = [float(np.mean(c)) for c in zip(*curves)]
        result.curves = curves
        result.per_layer_dla = [
            {"attn": float(np.mean(a)), "mlp": float(np.mean(m))}
            for a, m in zip(zip(*attn_curves), zip(*mlp_curves))]
    return result
