"""Prompt pools from the CausalGym suites.

CausalGym gives each row as aligned spans of a base and a source prompt, the next
token each prompt predicts and its class:

    base   ["<|endoftext|>The", " managers", " that", " injured", " the", " pilot"]
    src    ["<|endoftext|>The", " customer", " that", " injured", " the", " pilot"]
    base_label " are", src_label " has", base_type "plural", src_type "singular"

A pair is built from one row:

    clean      the base spans joined, without the leading <|endoftext|>
    corrupted  the source spans joined
    target     the base label without its leading space ("are"); alternative: the source label ("has")
    target_space, foil_space   whether each answer follows a space (" are": yes, ".": no)
    target_role  the base class ("plural")

Some tasks change the number of words between the two prompts (garden_mvrr: "who was"
against nothing), and their pairs can differ in token count. The output is
model-independent text; token and behaviour checks are applied per model afterwards
(data_generation.filtering.variants).

Example:
    gen = CausalGymGenerator(CausalGymConfig(tasks=["agreement"]))
    pools = gen.generate()          # {"cg_agr_gender": {"v1": DataFrame}, ...}
"""

import json
import os
from typing import Dict, List

import pandas as pd

from .config import CAUSALGYM_FAMILIES, CAUSALGYM_REPO, CausalGymConfig

VARIANT_COLUMNS = ["clean", "corrupted", "target_word", "incorrect_word", "target_space", "foil_space",
                   "target_role", "base_id", "variant", "transform", "family"]
BOS = "<|endoftext|>"


def task_key(task: str) -> str:
    """Pool task name of a CausalGym task: 'agr_sv_num_pp' -> 'cg_agr_sv_num_pp'."""
    return f"cg_{task.lower()}"


def family_of(task: str) -> str:
    return next(f for f, tasks in CAUSALGYM_FAMILIES.items() if task in tasks)


def pair(row: Dict) -> Dict:
    """The pair of one CausalGym row (see the module docstring)."""
    def prompt(spans: List[str]) -> str:
        text = "".join(spans)
        return text[len(BOS):] if text.startswith(BOS) else text

    def answer(label: str):
        return (label[1:], True) if label.startswith(" ") else (label, False)

    target, t_space = answer(row["base_label"])
    foil, f_space = answer(row["src_label"])
    return {"clean": prompt(row["base"]), "corrupted": prompt(row["src"]), "target_word": target,
            "incorrect_word": foil, "target_space": t_space, "foil_space": f_space,
            "target_role": row["base_type"]}


class CausalGymGenerator:
    """Builds one pool per CausalGym task; stats counts rows per task."""

    def __init__(self, config: CausalGymConfig = None):
        self.config = config or CausalGymConfig()
        self.stats: Dict[str, Dict[str, int]] = {}

    def path(self, split: str) -> str:
        return os.path.join(self.config.data_dir, f"{split}.json")

    def read(self) -> Dict[str, List[Dict]]:
        """Rows of the configured splits, by split, downloading missing files."""
        cfg = self.config
        missing = [s for s in cfg.splits if not os.path.isfile(self.path(s))]
        if missing:
            if not cfg.download:
                raise FileNotFoundError(f"no {missing} files under {cfg.data_dir} (download=False)")
            from huggingface_hub import hf_hub_download
            for s in missing:
                hf_hub_download(CAUSALGYM_REPO, f"{s}.json", repo_type="dataset", revision=cfg.revision,
                                local_dir=cfg.data_dir)
        out = {}
        for s in cfg.splits:
            with open(self.path(s)) as f:
                out[s] = json.load(f)
        return out

    def generate(self) -> Dict[str, Dict[str, pd.DataFrame]]:
        cfg = self.config
        data = self.read()
        pools = {}
        for task in cfg.tasks:
            rows = []
            for split in cfg.splits:
                for i, r in enumerate(x for x in data[split] if x["task"] == task):
                    rows.append({**pair(r), "base_id": f"{task}_{split}_{i:05d}", "variant": "v1",
                                 "transform": "causalgym", "family": family_of(task)})
                    if cfg.n_rows is not None and len(rows) >= cfg.n_rows:
                        break
                if cfg.n_rows is not None and len(rows) >= cfg.n_rows:
                    break
            df = pd.DataFrame(rows, columns=VARIANT_COLUMNS)
            pools[task_key(task)] = {"v1": df}
            self.stats[task_key(task)] = {"rows": len(df),
                                          "unequal_words": int((df.clean.str.split().str.len()
                                                                != df.corrupted.str.split().str.len()).sum())}
        return pools
