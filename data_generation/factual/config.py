from dataclasses import dataclass, field
from typing import List, Optional

# MIB's RAVEL dataset on the Hugging Face Hub, pinned to the revision the
# documented pools were built from; None follows the latest revision.
MIB_RAVEL_REPO = "mib-bench/ravel"
MIB_RAVEL_REVISION = "53dc7a4dbe84276567b895d8fb608b3f169b9276"
RAVEL_SPLITS = ["train", "val", "test"]
ATTRIBUTES = ["Country", "Continent", "Language"]

# Template framings behind each prompt variant.
FRAMINGS = {
    "v1": "sentence_example",   # "city to country: Paris is in France. %s is in"
    "v2": "json_example",       # '[{"city": "Rome", "country": "Italy"}, {"city": "%s", "country": "'
    "v3": "no_example",         # '[{"city": "%s", "country": "', "People in %s usually speak"
}


@dataclass
class FactualVariantConfig:
    """Factual recall variants built from the RAVEL city prompts of MIB.

    A pair asks for one attribute of two cities with the same template; the
    answers are the two cities' values, which differ.
    """

    # Local copy of the dataset: data_dir/data/<split>-*.parquet, the layout
    # of the Hub repository.
    data_dir: str = "./data/mib/ravel"
    # Download missing splits from the Hub (huggingface_hub) into data_dir.
    download: bool = True
    revision: Optional[str] = MIB_RAVEL_REVISION
    # MIB splits whose cities and templates are used (the private test set is not public).
    splits: List[str] = field(default_factory=lambda: list(RAVEL_SPLITS))
    # One task per attribute: Country, Continent, Language.
    attributes: List[str] = field(default_factory=lambda: ["Country"])
    n_rows: int = 1000            # rows per attribute and variant
    seed: int = 42
    # Draw the clean and the corrupted answer uniformly over the attribute's
    # values before drawing a city, so frequent countries do not dominate.
    balance_values: bool = True
    # Leave out pairs whose answer or foil, or either city, already appears
    # in the template's in-context example.
    exclude_in_context: bool = True
    # Keep only values of one word ("France", not "United States" or "Arabic,Somali"),
    # since target and foil must be single tokens for every model.
    single_word_values: bool = True
    patience: int = 20            # give up after n_rows * patience attempts

    def __post_init__(self):
        unknown = [a for a in self.attributes if a not in ATTRIBUTES]
        if unknown or not self.attributes:
            raise ValueError(f"attributes must be a non-empty subset of {ATTRIBUTES}, got {self.attributes}")
        bad = [s for s in self.splits if s not in RAVEL_SPLITS]
        if bad or not self.splits:
            raise ValueError(f"splits must be a non-empty subset of {RAVEL_SPLITS}, got {self.splits}")
        if self.n_rows <= 0 or self.patience <= 0:
            raise ValueError("n_rows and patience must be positive")

    @classmethod
    def all_attributes(cls, **kwargs) -> 'FactualVariantConfig':
        """Country, Continent and Language, one task each."""
        defaults = {'attributes': list(ATTRIBUTES)}
        defaults.update(kwargs)
        return cls(**defaults)

    @classmethod
    def small(cls, **kwargs) -> 'FactualVariantConfig':
        """20 rows per variant, for smoke tests."""
        defaults = {'n_rows': 20}
        defaults.update(kwargs)
        return cls(**defaults)
