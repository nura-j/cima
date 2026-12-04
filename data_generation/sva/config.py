from dataclasses import dataclass, field
from typing import Dict, List

# BLiMP paradigm files on GitHub, pinned to a commit of the BLiMP repository.
BLIMP_REVISION = "3e56b06fcabca9b30822fc66435fca6b1aa40bb1"
BLIMP_URL = "https://raw.githubusercontent.com/alexwarstadt/blimp/" + BLIMP_REVISION + "/data/{paradigm}.jsonl"

# BLiMP agreement paradigms behind each prompt variant.
SVA_PARADIGMS: Dict[str, List[str]] = {
    "v1": ["regular_plural_subject_verb_agreement_1", "irregular_plural_subject_verb_agreement_1",
           "regular_plural_subject_verb_agreement_2", "irregular_plural_subject_verb_agreement_2"],
    "v2": ["distractor_agreement_relational_noun"],
    "v3": ["distractor_agreement_relative_clause"],
}


@dataclass
class SVAVariantConfig:
    """Subject-verb agreement variants built from BLiMP minimal pairs.

    v1  simple subject              "The cups"
    v2  prepositional attractor     "The sketch of those trucks"
    v3  relative-clause attractor   "This boy that didn't question all guests"
    """

    blimp_dir: str = "./data/blimp"
    # Download missing paradigm files from BLIMP_URL into blimp_dir.
    download: bool = True
    seed: int = 42
    paradigms: Dict[str, List[str]] = field(default_factory=lambda: {k: list(v) for k, v in SVA_PARADIGMS.items()})

    def __post_init__(self):
        if not self.paradigms:
            raise ValueError("paradigms must name at least one variant")
