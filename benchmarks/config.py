"""Settings of the benchmark loaders."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

MIB_TASKS = ["ioi", "mcqa", "arithmetic_addition", "arithmetic_subtraction", "arc_easy", "arc_challenge"]
MIB_SPLITS = ["train", "validation", "test"]

# Hub dataset of each MIB task, the dataset config MIB loads, and the revision the
# documented pair files were built from (None follows the latest revision).
MIB_DATASETS: Dict[str, Dict[str, Optional[str]]] = {
    "ioi": {"repo": "mib-bench/ioi", "name": None,
            "revision": "e5f3468f3af4c0883be35cd3bced8c711c95d286"},
    "mcqa": {"repo": "mib-bench/copycolors_mcqa", "name": "4_answer_choices",
             "revision": "682676b0e80d3a80e847a21810157710c1f23e27"},
    "arithmetic_addition": {"repo": "mib-bench/arithmetic_addition", "name": None,
                            "revision": "d56d68b7b1d8f9c7e9a262ec1f89331ed52c7516"},
    "arithmetic_subtraction": {"repo": "mib-bench/arithmetic_subtraction", "name": None,
                               "revision": "9eeb7f0f69c2adc131d81200f501a7f83c06fa8b"},
    "arc_easy": {"repo": "mib-bench/arc_easy", "name": None,
                 "revision": "be6999b975e8348387cc9a21f3c8b6be8021e7d6"},
    "arc_challenge": {"repo": "mib-bench/arc_challenge", "name": None,
                      "revision": "ab946b6cf3e2543e590adbeebd531c52b8eb4ff8"},
}

# The counterfactual prompt of each task unless another is chosen. Arithmetic has
# one counterfactual; the others store several per row.
MIB_COUNTERFACTUALS = {
    "ioi": "s2_io_flip_counterfactual",
    "mcqa": "symbol_counterfactual",
    "arc_easy": "symbol_counterfactual",
    "arc_challenge": "symbol_counterfactual",
    "arithmetic_addition": "random_counterfactual",
    "arithmetic_subtraction": "random_counterfactual",
}

# The operator an arithmetic row must have to be kept.
MIB_OPERATORS = {"arithmetic_addition": "+", "arithmetic_subtraction": "-"}

# MIB's short model names and the Hugging Face models they stand for.
MIB_MODELS = {
    "gpt2": "gpt2",
    "qwen2.5": "Qwen/Qwen2.5-0.5B",
    "gemma2": "google/gemma-2-2b",
    "llama3": "meta-llama/Llama-3.1-8B",
}

# The task and model pairs of MIB's circuit localization leaderboard.
MIB_LEADERBOARD = [
    ("ioi", "gpt2"), ("ioi", "qwen2.5"), ("ioi", "gemma2"), ("ioi", "llama3"),
    ("mcqa", "qwen2.5"), ("mcqa", "gemma2"), ("mcqa", "llama3"),
    ("arithmetic_addition", "llama3"), ("arithmetic_subtraction", "llama3"),
    ("arc_easy", "gemma2"), ("arc_easy", "llama3"), ("arc_challenge", "llama3"),
]

# Attribution pairs per task in MIB's runs (replicate.sh): the first n of the train
# split, None for all of them.
MIB_ATTRIBUTION_EXAMPLES: Dict[str, Optional[int]] = {
    "ioi": 1000, "mcqa": None, "arithmetic_addition": 100, "arithmetic_subtraction": 100,
    "arc_easy": 100, "arc_challenge": 100,
}


@dataclass
class MIBConfig:
    """Pair files of MIB tasks for one model's tokenizer.

    The pairs, answer tokens and token-length filters are MIB's, so circuits found and
    scored on these files are comparable with MIB's circuit track. No pair is dropped
    for the model's answer; the filter of data_generation is not applied.
    """

    tasks: List[str] = field(default_factory=lambda: ["ioi"])
    split: str = "validation"
    # One counterfactual for every task (a column of the dataset); None uses each
    # task's own (MIB_COUNTERFACTUALS).
    counterfactual: Optional[str] = None
    # Keep the first n pairs left after filtering, in dataset order; None keeps all.
    n_examples: Optional[int] = None
    # Output folder; "{model}" is replaced by the model folder name.
    out_dir: str = "./data/mib/pairs/{model}"
    # Hugging Face datasets cache; None uses its default.
    cache_dir: Optional[str] = None
    revisions: Dict[str, Optional[str]] = field(
        default_factory=lambda: {t: d["revision"] for t, d in MIB_DATASETS.items()})

    def __post_init__(self):
        unknown = [t for t in self.tasks if t not in MIB_TASKS]
        if unknown or not self.tasks:
            raise ValueError(f"tasks must be a non-empty subset of {MIB_TASKS}, got {self.tasks}")
        if self.split not in MIB_SPLITS:
            raise ValueError(f"split must be one of {MIB_SPLITS}, got {self.split!r}")
        if self.n_examples is not None and self.n_examples <= 0:
            raise ValueError("n_examples must be positive")
        arithmetic = [t for t in self.tasks if t.startswith("arithmetic")]
        if self.counterfactual not in (None, "random_counterfactual") and arithmetic:
            raise ValueError(f"{arithmetic} have only random_counterfactual")

    def counterfactual_for(self, task: str) -> str:
        return self.counterfactual or MIB_COUNTERFACTUALS[task]
