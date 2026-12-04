from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from .templates import VARIANT_TEMPLATES, VARIANT_NOUNS


@dataclass
class GreaterThanConfig:
    """Configuration for the greater-than task (following EAP-IG Hanna et al., 2023).

    Prompts read "The <noun> lasted from the year XXYY to the year XX"; the
    model should put more probability on years above YY than at or below it.
    """

    out_path: str = "./data/numbers/greater_than.csv"
    n_examples: int = 1000
    seed: int = 0
    # Centuries XX to sample from (11 -> years 11YY).
    centuries: List[int] = field(default_factory=lambda: list(range(11, 18)))
    # Inclusive range of the two-digit start year YY.
    year_min: int = 2
    year_max: int = 98
    # The corrupted prompt replaces YY with this value, so every later year is
    # "greater" and the task carries no signal.
    corrupted_year: int = 1
    template: str = "The {noun} lasted from the year {century:02d}{year:02d} to the year {century:02d}"

    def __post_init__(self):
        if not 0 <= self.year_min <= self.year_max <= 99:
            raise ValueError("need 0 <= year_min <= year_max <= 99")
        if self.n_examples <= 0:
            raise ValueError("n_examples must be positive")

    @classmethod
    def default(cls, **kwargs) -> 'GreaterThanConfig':
        """Matches greater_than_data.csv from the EAP-IG release."""
        defaults = {}
        defaults.update(kwargs)
        return cls(**defaults)


@dataclass
class GreaterThanVariantConfig:
    """Configuration for the three greater-than prompt variants.

    Defaults are the settings of the prompt-variant pools: 960 rows per
    variant, seed 42, start years CCYY with CC in 11..17 and YY in 2..98, and a
    corruption that sets the start year to CC01.
    """

    n_rows: int = 960
    seed: int = 42
    # variant key -> (transform name, template with {noun}, {y}, {cc})
    templates: Dict[str, Tuple[str, str]] = field(default_factory=lambda: dict(VARIANT_TEMPLATES))
    nouns: List[str] = field(default_factory=lambda: list(VARIANT_NOUNS))
    century_min: int = 11
    century_max: int = 17
    year_min: int = 2
    year_max: int = 98
    corrupted_year: int = 1

    def __post_init__(self):
        if self.n_rows <= 0:
            raise ValueError("n_rows must be positive")
        if not 10 <= self.century_min <= self.century_max <= 99:
            raise ValueError("need 10 <= century_min <= century_max <= 99")
        if not 0 <= self.corrupted_year < self.year_min <= self.year_max <= 99:
            raise ValueError("need 0 <= corrupted_year < year_min <= year_max <= 99")
        for key, (_, template) in self.templates.items():
            for slot in ("{noun}", "{y}", "{cc}"):
                if slot not in template:
                    raise ValueError(f"template {key!r} lacks {slot}: {template!r}")

    @classmethod
    def small(cls, **kwargs) -> 'GreaterThanVariantConfig':
        """Quick smoke-test setting."""
        defaults = {'n_rows': 20}
        defaults.update(kwargs)
        return cls(**defaults)
