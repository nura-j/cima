from dataclasses import asdict, dataclass, replace
from typing import Any, Dict, Tuple

ILP_VERSION = "1.1"


@dataclass(frozen=True)
class ILPConfig:
    """Settings of the clause learner.

    Pool A fills fixed templates with thresholds taken from the positive
    training circuits. Pool B is a beam search over relational clauses
    (edges, node types, depth bounds and depth gaps).

    ILPConfig.paper() is the setting of the paper; ILPConfig() equals it.
    The extensions are off by default:

    - train_splits='all' learns from every split of the training variants
      instead of the first one (more positive circuits per task);
    - ports=True adds which input of a head an edge feeds (query, key or
      value): composition motifs for Pool A, pb_port atoms for Pool B;
    - functional=True adds facts from the Causal Functional Signature of
      each circuit: functional motifs for Pool A, pb_dla and pb_role atoms
      for Pool B. It needs a signature for every circuit. Role facts
      describe the tokens a head attends to, so they also reflect how each
      task's prompts are worded; functional_roles=False keeps the DLA facts only.
    """

    preset: str = "paper"

    # Training data
    train_splits: str = "first"          # 'first' or 'all' splits of each training variant

    # Extensions
    ports: bool = False
    functional: bool = False
    functional_epsilon: float = 0.05     # |DLA| from which a component is signed pos / neg
    functional_roles: bool = True        # also attention roles (these depend on the prompts' wording)

    # Pool A
    motif_metric: str = "attr_ig"        # ranking of discriminative motifs
    max_ranked_motifs: int = 8
    template_motifs: int = 4             # top motifs that get their own template
    common_motif_templates: int = 2      # motifs shared by all positives that get a template
    layer_margin: int = 1                # Lmin >= min - margin, Lmax =< max + margin
    size_margin: int = 5                 # N < max size + margin
    ratio_margin: float = 0.10           # R > mean attention share - margin
    rel_size_margin: float = 0.05        # S =< max relative size + margin

    # Pool B
    beam_width: int = 8
    max_evaluations: int = 1200          # clauses scored per search
    max_candidates: int = 64             # clauses returned, best first
    max_edges: int = 3
    max_literals: int = 7
    depth_grid: Tuple[float, ...] = (0.25, 0.5, 0.75)   # bounds on relative depth
    gap_grid: Tuple[float, ...] = (0.0, 0.25, 0.5)      # bounds on depth gaps along an edge

    def __post_init__(self):
        for name in ("max_ranked_motifs", "template_motifs", "beam_width", "max_evaluations",
                     "max_candidates", "max_edges", "max_literals"):
            v = getattr(self, name)
            if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_edges > 3:
            raise ValueError("Pool B supports at most three edges")
        if self.train_splits not in ("first", "all"):
            raise ValueError("train_splits must be 'first' or 'all'")
        if self.functional_epsilon < 0:
            raise ValueError("functional_epsilon must be >= 0")
        if self.motif_metric not in ("ig", "gain_ratio", "gini_drop", "attr_ig"):
            raise ValueError("motif_metric must be ig, gain_ratio, gini_drop or attr_ig")

    @classmethod
    def paper(cls) -> "ILPConfig":
        """The settings of the paper (unchanged in every version)."""
        return cls(preset="paper")

    def with_(self, **changes) -> "ILPConfig":
        """A copy with some fields changed, e.g. ILPConfig.paper().with_(ports=True, preset="E2")."""
        return replace(self, **changes)

    def to_dict(self) -> Dict[str, Any]:
        return {"ilp_version": ILP_VERSION, **asdict(self)}
