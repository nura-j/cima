"""Activation patching and causal tracing over layers and positions.

Both run a prompt with part of its input changed and copy single activations
back from another run, one layer and position (or one head) at a time.

Activation patching uses the clean and the corrupted prompt of a pair. With
direction='denoise' the corrupted prompt is run and one clean activation is
copied in; with 'noise' the clean prompt is run and one corrupted activation
is copied in. The behaviour is the log-probability difference

    m = log P(y+) - log P(y-)

at the last position, and a patch is scored by the share of the clean
behaviour that the patched run shows:

    score = (m_patched - m_corrupted) / (m_clean - m_corrupted)

Denoising finds the activations that are enough to restore the behaviour
(score near 1); noising finds those it needs (score well below 1).

Causal tracing (Meng et al., 2022) corrupts the prompt itself: Gaussian
noise is added to the token embeddings of a span (by default the tokens in
which the clean and the corrupted prompt differ), over n_samples draws. One
clean activation, or for attention and MLP outputs a window of layers around
it, is restored at a time, and the score is the share of P(y+) that returns:

    score = (P_restored - P_noised) / (P_clean - P_noised)

Components: 'resid' (the residual stream entering each layer), 'attn' and
'mlp' (each layer's attention and MLP output) and 'heads' (each head's
output, hook_z, at every position or only the last one). Pairs whose clean
and corrupted prompts differ in length are skipped by activation patching.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

COMPONENTS = ("resid", "attn", "mlp", "heads")
DIRECTIONS = ("denoise", "noise")
HOOKS = {"resid": "blocks.{l}.hook_resid_pre", "attn": "blocks.{l}.hook_attn_out",
         "mlp": "blocks.{l}.hook_mlp_out", "heads": "blocks.{l}.attn.hook_z"}


@dataclass
class PatchingResult:
    """Scores of one analysis over prompts.

    per_prompt[i] has shape [n_layers, n_positions of prompt i] (or
    [n_layers, n_heads] for heads), normalised with that prompt's clean and
    corrupted behaviour. scores averages the unnormalised behaviour over the
    prompts and normalises it with the mean clean and corrupted behaviour,
    which keeps prompts with a small clean-corrupted gap from dominating.
    Prompts of different lengths are aligned at their last token and cut to
    the shortest.
    """

    method: str
    component: str
    scores: np.ndarray
    labels: List[str]
    per_prompt: List[np.ndarray] = field(default_factory=list)
    tokens: List[List[str]] = field(default_factory=list)
    clean: float = 0.0          # mean behaviour of the clean runs (m or P)
    corrupted: float = 0.0      # mean behaviour of the corrupted or noised runs
    settings: Dict = field(default_factory=dict)
    num_skipped: int = 0

    def top(self, n: int = 10) -> List[Tuple[int, str, float]]:
        """(layer, position or head label, score) of the n highest mean scores."""
        flat = np.argsort(-self.scores, axis=None)[:n]
        return [(int(i // self.scores.shape[1]), self.labels[i % self.scores.shape[1]],
                 float(self.scores.flat[i])) for i in flat]

    def to_dict(self) -> Dict:
        return {"method": self.method, "component": self.component,
                "scores": self.scores.tolist(), "labels": self.labels,
                "per_prompt": [p.tolist() for p in self.per_prompt], "tokens": self.tokens,
                "clean": self.clean, "corrupted": self.corrupted,
                "settings": self.settings, "num_skipped": self.num_skipped}

    @classmethod
    def from_dict(cls, d: Dict) -> "PatchingResult":
        return cls(method=d["method"], component=d["component"], scores=np.array(d["scores"]),
                   labels=d["labels"], per_prompt=[np.array(p) for p in d.get("per_prompt", [])],
                   tokens=d.get("tokens", []), clean=d.get("clean", 0.0),
                   corrupted=d.get("corrupted", 0.0), settings=d.get("settings", {}),
                   num_skipped=d.get("num_skipped", 0))


def _check(component: str):
    if component not in COMPONENTS:
        raise ValueError(f"component must be one of {COMPONENTS}, got {component!r}")


def _answer(example: Dict) -> Tuple[int, int]:
    return int(example["correct_idx"]), int(example["incorrect_idx"])


def _logit_diff(logits: torch.Tensor, correct: int, wrong: int) -> torch.Tensor:
    """log P(correct) - log P(wrong) at the last position, one value per batch row."""
    logp = torch.log_softmax(logits[:, -1, :].float(), dim=-1)
    return logp[:, correct] - logp[:, wrong]


def _prob(logits: torch.Tensor, correct: int) -> torch.Tensor:
    return torch.softmax(logits[:, -1, :].float(), dim=-1)[:, correct]


def _share(value: np.ndarray, high: float, low: float) -> np.ndarray:
    return (value - low) / (high - low) if high != low else np.zeros_like(value)


def _token_strs(model, tokens: torch.Tensor) -> List[str]:
    return [model.tokenizer.decode([t]) for t in tokens[0].tolist()]


def _mean(raw: List[np.ndarray], tokens: List[List[str]], component: str,
          high: List[float], low: List[float]) -> Tuple[np.ndarray, List[str]]:
    """Normalised mean of the raw behaviour, and its column labels."""
    if not raw:
        return np.zeros((0, 0)), []
    if component == "heads":
        mean = _share(np.mean(raw, axis=0), float(np.mean(high)), float(np.mean(low)))
        return mean, [f"h{h}" for h in range(raw[0].shape[1])]
    width = min(p.shape[1] for p in raw)
    mean = _share(np.mean([p[:, -width:] for p in raw], axis=0),
                  float(np.mean(high)), float(np.mean(low)))
    if all(len(t) == width for t in tokens):
        labels = list(tokens[0])
    else:
        labels = [f"t{i - width}" for i in range(width - 1)] + ["last"]
    return mean, labels


def _batched_runs(model, base: torch.Tensor, hook: str, source: torch.Tensor,
                  units: Sequence, write, batch_size: int = 32) -> List[torch.Tensor]:
    """Logits of base with one unit of `hook` replaced by source per run."""
    out = []
    for start in range(0, len(units), batch_size):
        chunk = units[start:start + batch_size]

        def patch(act, hook=None, chunk=chunk):
            for row, unit in enumerate(chunk):
                write(act, row, unit, source)
            return act

        batch = base.expand(len(chunk), *base.shape[1:])
        with torch.no_grad():
            out.append(model.run_with_hooks(batch, fwd_hooks=[(hook, patch)]))
    return out


def _write_position(act, row, pos, source):
    act[row, pos] = source[0, pos]


def _write_head(positions: str):
    def write(act, row, head, source):
        if positions == "last":
            act[row, -1, head] = source[0, -1, head]
        else:
            act[row, :, head] = source[0, :, head]
    return write


def activation_patching(model, examples: List[Dict], component: str = "resid",
                        direction: str = "denoise", head_positions: str = "all",
                        batch_size: int = 32) -> PatchingResult:
    """Activation patching of every layer and position (or head) on each pair.

    examples are rows of a pair file (load_examples) with clean, corrupted,
    correct_idx and incorrect_idx.
    """
    _check(component)
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {DIRECTIONS}")
    n_layers = model.cfg.n_layers
    raw, per_prompt, tokens, clean_m, corr_m, skipped = [], [], [], [], [], 0
    for ex in examples:
        clean = model.to_tokens(str(ex["clean"]))
        corrupted = model.to_tokens(str(ex["corrupted"]))
        if clean.shape != corrupted.shape:
            skipped += 1
            continue
        correct, wrong = _answer(ex)
        names = [HOOKS[component].format(l=l) for l in range(n_layers)]
        with torch.no_grad():
            clean_logits, clean_cache = model.run_with_cache(clean, names_filter=names)
            corr_logits, corr_cache = model.run_with_cache(corrupted, names_filter=names)
        m_clean = _logit_diff(clean_logits, correct, wrong).item()
        m_corr = _logit_diff(corr_logits, correct, wrong).item()
        base, source = (corrupted, clean_cache) if direction == "denoise" else (clean, corr_cache)

        n_pos = clean.shape[1]
        units = list(range(model.cfg.n_heads)) if component == "heads" else list(range(n_pos))
        write = _write_head(head_positions) if component == "heads" else _write_position
        grid = np.zeros((n_layers, len(units)))
        for l, name in enumerate(names):
            logits = torch.cat(_batched_runs(model, base, name, source[name], units, write,
                                             batch_size=batch_size))
            grid[l] = _logit_diff(logits, correct, wrong).cpu().numpy()
        raw.append(grid)
        per_prompt.append(_share(grid, m_clean, m_corr))
        tokens.append(_token_strs(model, clean))
        clean_m.append(m_clean)
        corr_m.append(m_corr)

    scores, labels = _mean(raw, tokens, component, clean_m, corr_m)
    return PatchingResult(method="patching", component=component, scores=scores, labels=labels,
                          per_prompt=per_prompt, tokens=tokens,
                          clean=float(np.mean(clean_m)) if clean_m else 0.0,
                          corrupted=float(np.mean(corr_m)) if corr_m else 0.0,
                          settings={"direction": direction, "head_positions": head_positions},
                          num_skipped=skipped)


def differing_positions(model, example: Dict) -> List[int]:
    """Token positions at which the clean and the corrupted prompt differ."""
    clean = model.to_tokens(str(example["clean"]))[0]
    corrupted = model.to_tokens(str(example.get("corrupted", "")))[0]
    if clean.shape != corrupted.shape:
        n = min(len(clean), len(corrupted))
        start = next((i for i in range(n) if clean[i] != corrupted[i]), n)
        return list(range(start, len(clean)))
    return [i for i in range(len(clean)) if clean[i] != corrupted[i]]


def causal_tracing(model, examples: List[Dict], component: str = "resid",
                   noise: float = 3.0, n_samples: int = 10, window: Optional[int] = None,
                   span: Optional[Sequence[int]] = None, head_positions: str = "all",
                   seed: int = 0) -> PatchingResult:
    """Causal tracing of every layer and position (or head) on each prompt.

    The token embeddings at the span (default: differing_positions) receive
    Gaussian noise with standard deviation noise * std(W_E). window is the
    number of consecutive layers restored around each layer for attn and mlp
    (default 10, as in Meng et al.); resid and heads restore one layer.
    """
    _check(component)
    n_layers = model.cfg.n_layers
    if window is None:
        window = 10 if component in ("attn", "mlp") else 1
    sigma = noise * model.W_E.float().std().item()
    gen = torch.Generator().manual_seed(seed)
    raw, per_prompt, tokens, clean_p, noised_p, skipped = [], [], [], [], [], 0
    for ex in examples:
        clean = model.to_tokens(str(ex["clean"]))
        positions = list(span) if span is not None else differing_positions(model, ex)
        if not positions:
            skipped += 1
            continue
        correct = int(ex["correct_idx"])
        draws = torch.randn(n_samples, len(positions), model.cfg.d_model, generator=gen) * sigma
        draws = draws.to(model.W_E.device, model.W_E.dtype)

        def add_noise(act, hook=None):
            act[:, positions] = act[:, positions] + draws[:act.shape[0]]
            return act

        names = [HOOKS[component].format(l=l) for l in range(n_layers)]
        base = clean.expand(n_samples, -1)
        with torch.no_grad():
            clean_logits, cache = model.run_with_cache(clean, names_filter=names)
            noised_logits = model.run_with_hooks(base, fwd_hooks=[("hook_embed", add_noise)])
        p_clean = _prob(clean_logits, correct).item()
        p_noised = _prob(noised_logits, correct).mean().item()

        n_pos = clean.shape[1]
        units = list(range(model.cfg.n_heads)) if component == "heads" else list(range(n_pos))
        grid = np.zeros((n_layers, len(units)))
        for l in range(n_layers):
            lo, hi = max(0, l - window // 2), min(n_layers, l - window // 2 + window)
            layers = range(lo, hi) if window > 1 else [l]
            for j, unit in enumerate(units):
                def restore(act, hook=None, unit=unit):
                    src = cache[hook.name]
                    if component == "heads":
                        if head_positions == "last":
                            act[:, -1, unit] = src[0, -1, unit]
                        else:
                            act[:, :, unit] = src[0, :, unit]
                    else:
                        act[:, unit] = src[0, unit]
                    return act
                hooks = [("hook_embed", add_noise)]
                hooks += [(HOOKS[component].format(l=k), restore) for k in layers]
                with torch.no_grad():
                    logits = model.run_with_hooks(base, fwd_hooks=hooks)
                grid[l, j] = _prob(logits, correct).mean().item()
        raw.append(grid)
        per_prompt.append(_share(grid, p_clean, p_noised))
        tokens.append(_token_strs(model, clean))
        clean_p.append(p_clean)
        noised_p.append(p_noised)

    scores, labels = _mean(raw, tokens, component, clean_p, noised_p)
    return PatchingResult(method="tracing", component=component, scores=scores, labels=labels,
                          per_prompt=per_prompt, tokens=tokens,
                          clean=float(np.mean(clean_p)) if clean_p else 0.0,
                          corrupted=float(np.mean(noised_p)) if noised_p else 0.0,
                          settings={"noise": noise, "n_samples": n_samples, "window": window,
                                    "span": list(span) if span is not None else "differing",
                                    "head_positions": head_positions, "seed": seed},
                          num_skipped=skipped)
