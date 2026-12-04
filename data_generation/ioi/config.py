from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .templates import (VARIANT_TEMPLATES, VARIANT_NAMES, VARIANT_FOIL_NAMES,
                        VARIANT_OBJECTS, VARIANT_PLACES)


@dataclass
class IOIConfig:
    """Configuration for indirect-object-identification (IOI) minimal pairs."""

    out_path: str = "./data/ioi/ioi_pairs.csv"
    n_examples: int = 1000
    seed: int = 123
    # Template family: BABA, ABBA, mixed, ABC, BAC or "ABC mixed".
    prompt_type: str = "BABA"
    # Use only the first n templates of the family; None uses all.
    n_templates: Optional[int] = None
    # Also emit the A/B-swapped twin of each prompt.
    symmetric: bool = False
    # Corruption of the giver in the second clause:
    #   corrupted      -> a third name (the ABC corruption of Wang et al.)
    #   corrupted_hard -> the indirect object itself, so the cue flips to S
    hard_corruption: bool = True

    def __post_init__(self):
        from .templates import TEMPLATE_SETS
        if self.prompt_type not in TEMPLATE_SETS:
            raise ValueError(f"prompt_type must be one of {list(TEMPLATE_SETS)}, got {self.prompt_type!r}")
        if self.n_examples <= 0:
            raise ValueError("n_examples must be positive")

    @classmethod
    def default(cls, **kwargs) -> 'IOIConfig':
        defaults = {'prompt_type': 'BABA'}
        defaults.update(kwargs)
        return cls(**defaults)

    @classmethod
    def abc(cls, **kwargs) -> 'IOIConfig':
        """Three-name templates."""
        defaults = {'prompt_type': 'ABC mixed'}
        defaults.update(kwargs)
        return cls(**defaults)


@dataclass
class IOIVariantConfig:
    """Configuration for the three IOI prompt variants (one pool per framing).

    Defaults are the settings of the prompt-variant pools: 992 rows per
    variant, which is every ordered pair of the 32 names, seed 42.
    """

    n_rows: int = 992
    seed: int = 42
    # variant key -> (transform name, template with {A}, {B}, {place}, {obj})
    templates: Dict[str, Tuple[str, str]] = field(default_factory=lambda: dict(VARIANT_TEMPLATES))
    names: List[str] = field(default_factory=lambda: list(VARIANT_NAMES))
    foil_names: List[str] = field(default_factory=lambda: list(VARIANT_FOIL_NAMES))
    objects: List[str] = field(default_factory=lambda: list(VARIANT_OBJECTS))
    places: List[str] = field(default_factory=lambda: list(VARIANT_PLACES))

    def __post_init__(self):
        n_pairs = len(self.names) * (len(self.names) - 1)
        if not 0 < self.n_rows <= n_pairs:
            raise ValueError(f"n_rows must be in 1..{n_pairs} (ordered pairs of {len(self.names)} names)")
        if len(self.foil_names) < 3:
            raise ValueError("need at least three foil names (two may coincide with A and B)")
        for key, (_, template) in self.templates.items():
            if template.count("{A}") != 2 or template.count("{B}") != 1:
                raise ValueError(f"template {key!r} needs {{A}} twice and {{B}} once: {template!r}")

    @classmethod
    def small(cls, **kwargs) -> 'IOIVariantConfig':
        """Quick smoke-test setting."""
        defaults = {'n_rows': 20}
        defaults.update(kwargs)
        return cls(**defaults)
