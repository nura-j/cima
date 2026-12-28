from dataclasses import dataclass, field
from typing import Dict, List, Optional

# CausalGym on the Hugging Face Hub (MIT licence), pinned; None follows the latest revision.
CAUSALGYM_REPO = "aryaman/causalgym"
CAUSALGYM_REVISION = "95349c3a5e53e2506e8b212482ea6dd784978156"
CAUSALGYM_SPLITS = ["train", "dev", "test"]

# CausalGym tasks by phenomenon.
CAUSALGYM_FAMILIES: Dict[str, List[str]] = {
    "agreement": ["agr_gender", "agr_sv_num_subj-relc", "agr_sv_num_obj-relc", "agr_sv_num_pp",
                  "agr_refl_num_subj-relc", "agr_refl_num_obj-relc", "agr_refl_num_pp"],
    "npi": ["npi_any_subj-relc", "npi_any_obj-relc", "npi_ever_subj-relc", "npi_ever_obj-relc"],
    "garden_path": ["garden_mvrr", "garden_mvrr_mod", "garden_npz_obj", "garden_npz_obj_mod",
                    "garden_npz_v-trans", "garden_npz_v-trans_mod"],
    "subordination": ["gss_subord", "gss_subord_subj-relc", "gss_subord_obj-relc", "gss_subord_pp"],
    "cleft": ["cleft", "cleft_mod"],
    "filler_gap": ["filler_gap_embed_3", "filler_gap_embed_4", "filler_gap_hierarchy", "filler_gap_obj",
                   "filler_gap_pp", "filler_gap_subj"],
}
CAUSALGYM_TASKS = [t for tasks in CAUSALGYM_FAMILIES.values() for t in tasks]


@dataclass
class CausalGymConfig:
    """Prompt pools from the CausalGym suites.

    Each CausalGym task becomes one pool task, cg_<task>, with a single prompt
    variant (v1): the template of the suite. Rows of the listed CausalGym splits are
    concatenated; base_id keeps the split and the row number.
    """

    data_dir: str = "./data/causalgym"
    # Download missing split files from the Hub (huggingface_hub) into data_dir.
    download: bool = True
    revision: Optional[str] = CAUSALGYM_REVISION
    splits: List[str] = field(default_factory=lambda: list(CAUSALGYM_SPLITS))
    # CausalGym task names, or family names from CAUSALGYM_FAMILIES (default: all tasks).
    tasks: List[str] = field(default_factory=lambda: list(CAUSALGYM_TASKS))
    # Keep at most n rows per task (None: all), the first n in file order.
    n_rows: Optional[int] = None

    def __post_init__(self):
        bad = [s for s in self.splits if s not in CAUSALGYM_SPLITS]
        if bad or not self.splits:
            raise ValueError(f"splits must be a non-empty subset of {CAUSALGYM_SPLITS}, got {self.splits}")
        self.tasks = expand_tasks(self.tasks)
        if self.n_rows is not None and self.n_rows <= 0:
            raise ValueError("n_rows must be positive")

    @classmethod
    def small(cls, **kwargs) -> 'CausalGymConfig':
        """The dev split, 20 rows per task, for smoke tests."""
        return cls(**{'splits': ['dev'], 'n_rows': 20, **kwargs})


def expand_tasks(names: List[str]) -> List[str]:
    """CausalGym task names, with family names replaced by their tasks, in order and without repeats."""
    out: List[str] = []
    for name in names:
        tasks = CAUSALGYM_FAMILIES.get(name, [name])
        for t in tasks:
            if t not in CAUSALGYM_TASKS:
                raise ValueError(f"unknown CausalGym task or family {name!r}; families: "
                                 f"{sorted(CAUSALGYM_FAMILIES)}")
            if t not in out:
                out.append(t)
    if not out:
        raise ValueError("tasks must name at least one CausalGym task or family")
    return out
