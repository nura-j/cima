"""Attention-role profiles of circuit heads.

For each head with |delta_v| >= epsilon, the attention from the final
position is summed by token role and normalised to one, then averaged over
the prompts: pi_v(r) in [0, 1].
"""

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from .config import DEFAULT_EPSILON
from .labellers import LINGUISTIC_ROLES, Labeller, linguistic_labeller


@dataclass
class AttentionProfileResult:
    profiles: Dict[str, Dict[str, float]] = field(default_factory=dict)  # head -> role -> weight
    roles: tuple = ()
    num_examples: int = 0


def compute_attention_profiles(model, graph, examples: List[Dict], tokenizer,
                               dla_scores: Optional[Dict[str, float]] = None,
                               epsilon: float = DEFAULT_EPSILON,
                               roles: Sequence[str] = LINGUISTIC_ROLES,
                               labeller: Labeller = linguistic_labeller) -> AttentionProfileResult:
    """Role profile of every circuit head whose |DLA| reaches epsilon.

    Without dla_scores every circuit head is profiled. labeller(prompt,
    token strings, row) gives one role per token; roles outside `roles` count
    as 'other'. Token strings are the decoded model tokens, BOS included.
    """
    roles = tuple(roles) if "other" in roles else tuple(roles) + ("other",)
    result = AttentionProfileResult(roles=roles)
    heads = {name: (node.layer, int(name.split(".h")[1]))
             for name, node in graph.nodes.items()
             if node.in_graph and name.startswith("a") and ".h" in name}
    if dla_scores is not None:
        heads = {n: lh for n, lh in heads.items() if abs(dla_scores.get(n, 0.0)) >= epsilon}
    if not heads:
        return result
    hooks = sorted({f"blocks.{layer}.attn.hook_pattern" for layer, _ in heads.values()})

    accum = {name: defaultdict(list) for name in heads}
    for ex in examples:
        prompt = ex.get("clean")
        if not prompt:
            continue
        tokens = model.to_tokens(prompt)
        n = tokens.shape[1]
        token_strs = [tokenizer.decode([t]) for t in tokens[0].tolist()]
        labels = (list(labeller(prompt, token_strs, ex)) + ["other"] * n)[:n]
        with torch.no_grad():
            _, cache = model.run_with_cache(tokens, names_filter=hooks)
        for name, (layer, head) in heads.items():
            attn = cache[f"blocks.{layer}.attn.hook_pattern"][0, head, -1, :].float().cpu().numpy()
            # Weighting by |delta| cancels in the normalisation; kept for exact
            # agreement with the stored profiles.
            w = abs(dla_scores.get(name, 1.0)) if dla_scores else 1.0
            by_role = defaultdict(float)
            for pos, r in enumerate(labels):
                by_role[r if r in roles else "other"] += float(attn[pos]) * w
            total = sum(by_role.values())
            for r in roles:
                accum[name][r].append(by_role.get(r, 0.0) / total if total > 0 else 0.0)

    for name in heads:
        result.profiles[name] = {r: float(np.mean(accum[name][r])) if accum[name][r] else 0.0
                                 for r in roles}
    result.num_examples = len(examples)
    return result
