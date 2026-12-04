"""Component analysis: direct logit attribution, the logit lens, attention-role
profiles, activation patching and causal tracing (see docs/components_analysis.md)."""

from .attention import AttentionProfileResult, compute_attention_profiles
from .attribution import DLAResult, LogitLensResult, compute_dla, compute_logit_lens
from .config import DEFAULT_EPSILON, CFSConfig
from .examples import answer_ids, load_examples
from .labellers import (FACTUAL_TASK_ROLES, GT_TASK_ROLES, IOI_TASK_ROLES, LINGUISTIC_LEVELS,
                        LINGUISTIC_ROLES, LINGUISTIC_ROLES_DETAILED, SEMROLE_TASK_ROLES,
                        SIMPLE_ROLE, SVA_TASK_ROLES, detailed_linguistic_labeller,
                        factual_labeller, get_linguistic_labeller, get_task_labeller,
                        gt_labeller, ioi_labeller, linguistic_labeller, register_task_labeller,
                        semrole_labeller, sva_labeller, to_simple_profile)
from .patching import (COMPONENTS, PatchingResult, activation_patching, causal_tracing,
                       differing_positions)
from .runner import CFSRunner
from .signature import (FUNCTIONAL_FEATURES, CFSResult, ComponentCFS, compute_cfs,
                        functional_features, functional_vector)

__all__ = [
    'CFSRunner',
    'CFSConfig',
    'DEFAULT_EPSILON',
    'compute_cfs',
    'CFSResult',
    'ComponentCFS',
    # Attribution
    'compute_dla',
    'compute_logit_lens',
    'DLAResult',
    'LogitLensResult',
    # Attention-role profiles and labellers
    'compute_attention_profiles',
    'AttentionProfileResult',
    'LINGUISTIC_LEVELS',
    'LINGUISTIC_ROLES',
    'LINGUISTIC_ROLES_DETAILED',
    'SIMPLE_ROLE',
    'SEMROLE_TASK_ROLES',
    'IOI_TASK_ROLES',
    'GT_TASK_ROLES',
    'SVA_TASK_ROLES',
    'FACTUAL_TASK_ROLES',
    'linguistic_labeller',
    'detailed_linguistic_labeller',
    'get_linguistic_labeller',
    'to_simple_profile',
    'semrole_labeller',
    'ioi_labeller',
    'gt_labeller',
    'sva_labeller',
    'factual_labeller',
    'get_task_labeller',
    'register_task_labeller',
    # Activation patching and causal tracing
    'activation_patching',
    'causal_tracing',
    'differing_positions',
    'PatchingResult',
    'COMPONENTS',
    # Comparison vector
    'functional_vector',
    'functional_features',
    'FUNCTIONAL_FEATURES',
    # Prompts
    'load_examples',
    'answer_ids',
]
