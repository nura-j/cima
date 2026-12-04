"""The Causal Functional Signature of a circuit and its comparison vector.

    sigma = {<v, delta_v, pi_v^ling, pi_v^task> : v in circuit}

f(G) in [0, 1]^16 summarises a signature for comparison across circuits and #todo: think this is maybe the best way ?? or dimentsion?
models: the attention share of total |delta|, the share of attention and of
MLP |delta| in each quarter of relative depth, six role proportions over the
profiled heads (|delta|-weighted after per-head normalisation), and the share
of |delta| with negative sign. A zero-mass block is all zeros. With the
detailed shared roles the role block has thirteen entries (23 in all); a
detailed signature can also be summarised with the six simple roles.
"""

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from .attention import AttentionProfileResult, compute_attention_profiles
from .attribution import DLAResult, LogitLensResult, compute_dla, compute_logit_lens
from .config import DEFAULT_EPSILON
from .labellers import (LINGUISTIC_ROLES, LINGUISTIC_ROLES_DETAILED, get_linguistic_labeller,
                        get_task_labeller, to_simple_profile)


@dataclass
class ComponentCFS:
    name: str
    dla_score: float
    attention_profile: Dict[str, float]          # shared roles (zeros if not profiled)
    causally_marginal: bool
    task_profile: Optional[Dict[str, float]] = None

    def dominant_role(self) -> Optional[str]:
        """Shared role with the largest weight; None if the head was not profiled."""
        if not self.attention_profile or sum(self.attention_profile.values()) <= 0:
            return None
        return max(self.attention_profile, key=self.attention_profile.get)


@dataclass
class CFSResult:
    components: Dict[str, ComponentCFS] = field(default_factory=dict)
    epsilon: float = DEFAULT_EPSILON
    num_examples: int = 0
    linguistic_level: str = "simple"
    task_roles: Optional[tuple] = None
    dla: Optional[DLAResult] = None
    attention: Optional[AttentionProfileResult] = None
    logit_lens: Optional[LogitLensResult] = None

    def causal_components(self) -> List[ComponentCFS]:
        """Components with |delta_v| >= epsilon, largest first."""
        return sorted((c for c in self.components.values() if not c.causally_marginal),
                      key=lambda c: abs(c.dla_score), reverse=True)

    @property
    def linguistic_roles(self) -> tuple:
        return LINGUISTIC_ROLES_DETAILED if self.linguistic_level == "detailed" else LINGUISTIC_ROLES

    def to_dict(self) -> Dict[str, Any]:
        out = {"epsilon_dla": self.epsilon, "num_examples": self.num_examples,
               "linguistic_level": self.linguistic_level, "components": {}}
        for name, c in self.components.items():
            entry = {"dla_score": c.dla_score, "causally_marginal": c.causally_marginal,
                     "dominant_role": c.dominant_role(), "attention_profile": c.attention_profile}
            if c.task_profile is not None:
                entry["task_profile"] = c.task_profile
            out["components"][name] = entry
        if self.task_roles:
            out["task_roles"] = list(self.task_roles)
        if self.logit_lens is not None:
            out["logit_lens"] = {"num_examples": self.logit_lens.num_examples,
                                 "per_layer": self.logit_lens.per_layer,
                                 "per_layer_dla": self.logit_lens.per_layer_dla,
                                 "crossing_layer": self.logit_lens.crossing_layer()}
        return out

    def to_prolog_facts(self) -> List[str]:
        """dla_score(v, d). attends_to(v, role, w). causally_marginal(v), grouped
        by predicate; component names with '.' become '_' (a3.h2 -> a3_h2)."""
        names = list(self.components)
        v = {n: n.replace(".", "_") for n in names}
        facts = [f"dla_score({v[n]}, {self.components[n].dla_score:.6f})." for n in names]
        facts += [f"attends_to({v[n]}, {r}, {w:.6f})." for n in names
                  for r, w in self.components[n].attention_profile.items()]
        facts += [f"causally_marginal({v[n]})." for n in names if self.components[n].causally_marginal]
        return facts


def compute_cfs(model, graph, examples: List[Dict], tokenizer, epsilon: float = DEFAULT_EPSILON,
                task_family: Optional[str] = None, answer: str = "token",
                contrast: bool = False, logit_lens: bool = False,
                linguistic_level: str = "simple", apply_ln: bool = True) -> CFSResult:
    """DLA of every component, shared-role profiles ('simple' or 'detailed') of heads
    with |delta| >= epsilon, task-role profiles when task_family has a labeller, and
    optionally the logit lens. apply_ln: see components_analysis.attribution."""
    dla = compute_dla(model, graph, examples, tokenizer, epsilon, answer, contrast, apply_ln)
    ling_roles, ling_labeller = get_linguistic_labeller(linguistic_level)
    ling = compute_attention_profiles(model, graph, examples, tokenizer, dla.scores, epsilon,
                                      ling_roles, ling_labeller)
    task_roles, task_labeller = get_task_labeller(task_family) if task_family else (None, None)
    task = (compute_attention_profiles(model, graph, examples, tokenizer, dla.scores, epsilon,
                                       task_roles, task_labeller) if task_labeller else None)

    result = CFSResult(epsilon=epsilon, num_examples=dla.num_examples, dla=dla,
                       attention=ling, linguistic_level=linguistic_level,
                       task_roles=task.roles if task else None)
    for name in set(dla.scores) | set(ling.profiles):
        delta = dla.scores.get(name, 0.0)
        result.components[name] = ComponentCFS(
            name=name, dla_score=delta,
            attention_profile=ling.profiles.get(name, {r: 0.0 for r in ling.roles}),
            causally_marginal=abs(delta) < epsilon,
            task_profile=(task.profiles.get(name) if task else None))
    if logit_lens:
        result.logit_lens = compute_logit_lens(model, examples, tokenizer, answer, contrast,
                                               apply_ln)
    return result


# ---------------------------------------------------------------------------
# Comparison vector f(G)
# ---------------------------------------------------------------------------

def functional_features(level: str = "simple") -> List[str]:
    """Names of the entries of functional_vector at a role level."""
    roles = LINGUISTIC_ROLES_DETAILED if level == "detailed" else LINGUISTIC_ROLES
    return (["attention_absolute_dla_share"]
            + [f"attention_depth_q{i}" for i in range(4)]
            + [f"mlp_depth_q{i}" for i in range(4)]
            + [f"role_{r}" for r in roles]
            + ["negative_absolute_dla_share"])


FUNCTIONAL_FEATURES = functional_features("simple")

_COMPONENT = re.compile(r"(a|m)(\d+)(?:\.h\d+)?")


def _role_values(name: str, component: Dict, level: str) -> Optional[np.ndarray]:
    """Normalised shared-role profile of a profiled head, else None."""
    if not re.fullmatch(r"a\d+\.h\d+", name):
        return None
    profile = component.get("attention_profile", {})
    if level == "simple":
        roles = LINGUISTIC_ROLES
        if any(r not in LINGUISTIC_ROLES for r in profile):
            profile = to_simple_profile(profile)
    else:
        roles = LINGUISTIC_ROLES_DETAILED
        if any(r not in LINGUISTIC_ROLES_DETAILED for r in profile):
            raise ValueError(f"{name} has no detailed profile; compute it with linguistic_level='detailed'")
    values = np.asarray([profile.get(r, 0.0) for r in roles], dtype=float)
    return values / values.sum() if values.sum() > 0 else None


def functional_vector(components: Dict[str, Dict], n_layers: int, level: str = "simple") -> np.ndarray:
    """f(G) from the 'components' of a CFS record (CFSResult.to_dict()) and the
    model's number of layers; entries in the order of functional_features(level).
    level='simple' (16 entries) also accepts detailed profiles, summed into the
    simple roles; level='detailed' (23 entries) needs detailed profiles."""
    n_roles = len(LINGUISTIC_ROLES_DETAILED if level == "detailed" else LINGUISTIC_ROLES)
    attention, mlp, roles = np.zeros(4), np.zeros(4), np.zeros(n_roles)
    role_mass = negative = total = 0.0
    for name, component in components.items():
        score = float(component["dla_score"])
        if not math.isfinite(score):
            raise ValueError(f"non-finite DLA score for {name}")
        mass = abs(score)
        total += mass
        negative += mass if score < 0 else 0.0
        match = _COMPONENT.fullmatch(name)
        if not match:
            raise ValueError(f"not a component name: {name}")
        quarter = min(3, int(4 * int(match.group(2)) / n_layers))
        (attention if match.group(1) == "a" else mlp)[quarter] += mass
        values = _role_values(name, component, level)
        if values is not None:
            roles += mass * values
            role_mass += mass

    def share(v, d):
        return v / d if d > 0 else np.zeros_like(v)

    return np.concatenate([[attention.sum() / total if total else 0.0],
                           share(attention, attention.sum()), share(mlp, mlp.sum()),
                           share(roles, role_mass), [negative / total if total else 0.0]])
