from dataclasses import dataclass
from typing import List, Literal, Optional

from .attribute import INTERVENTIONS, METHODS, PATCHING_ONLY

Method = Literal['EAP', 'EAP-IG-inputs', 'EAP-IG-inputs-vary-length', 'clean-corrupted',
                 'EAP-IG-activations', 'information-flow-routes', 'exact', 'ACDC']
Intervention = Literal['patching', 'zero', 'mean', 'mean-positional']


@dataclass
class EAPConfig:
    """Circuit discovery settings for EAPAnalyzer.

    Defaults: EAP-IG on the inputs with three integrated-gradient steps and
    batches of ten pairs. The discovery module sets top_k and k_sweep per
    model (the exported circuit uses the largest budget of the sweep) and
    chooses the budget k* afterwards from the measured faithfulness.
    """

    method: Method = 'EAP-IG-inputs'
    # What a removed edge receives, in attribution and in evaluation: the corrupted
    # activations ('patching'), zero, or the mean activations over the clean prompts
    # ('mean', or 'mean-positional' per position). With zero or mean, the empty circuit
    # is the fully ablated model.
    intervention: Intervention = 'patching'
    ig_steps: int = 3
    # ACDC: an edge is removed when it changes the metric by less than this share
    # of |metric(full) - metric(empty)|
    acdc_threshold: float = 0.01
    top_k: int = 200
    batch_size: int = 10
    # Edge budgets at which faithfulness is also measured. Attribution does not
    # depend on the budget and top-k circuits are nested, so each budget costs
    # one extra evaluation.
    k_sweep: Optional[List[int]] = None
    track_last_token_only: bool = False

    # Write the scored graph as <log_dir>/eap_graphs/<model>_graph_step_<step>.{json,pt}.
    log_dir: Optional[str] = None
    save_json: bool = True
    save_pt: bool = True

    # Validation statistics: epsilon-minimality and a size-matched permutation
    # test. Slow (about 1200 circuit evaluations); off by default.
    compute_validation: bool = False
    epsilon: float = 0.05
    n_permutations: int = 100
    validation_verbose: bool = True

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {self.method!r}")
        if self.intervention not in INTERVENTIONS:
            raise ValueError(f"intervention must be one of {INTERVENTIONS}, got {self.intervention!r}")
        if self.method in PATCHING_ONLY and self.intervention != 'patching':
            raise ValueError(f"{self.method} needs intervention='patching'")
        if self.acdc_threshold < 0:
            raise ValueError("acdc_threshold must be non-negative")
        if self.top_k <= 0:
            raise ValueError("top_k must be positive")
        if self.ig_steps <= 0 or self.batch_size <= 0:
            raise ValueError("ig_steps and batch_size must be positive")
        if self.k_sweep is not None and any(k <= 0 for k in self.k_sweep):
            raise ValueError("every k_sweep budget must be positive")
