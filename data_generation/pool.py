"""Prompt-variant pool on disk: layout, writing and content fingerprint.

Layout:  <pool_dir>/<task>/<variant>/prompts_raw.csv   e.g. data/variants/goal/v1/

The fingerprint (pool_id) hashes every prompts_raw.csv with its relative
path. The variant filter stores it in each model's coverage.json, so a
filtered pool can always be traced to the raw pool it was built from.
"""

import glob
import hashlib
import os
from typing import Dict

import pandas as pd

RAW_FILE = "prompts_raw.csv"


def pool_id(pool_dir: str = "./data/variants") -> str:
    h = hashlib.md5()
    for path in sorted(glob.glob(os.path.join(pool_dir, "*", "v*", RAW_FILE))):
        h.update(os.path.relpath(path, pool_dir).encode())
        with open(path, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:12]


def write_pool(tasks: Dict[str, Dict[str, pd.DataFrame]], pool_dir: str = "./data/variants") -> int:
    """Write {task: {variant: DataFrame}} as prompts_raw.csv files; returns the row count."""
    total = 0
    for task, variants in tasks.items():
        for vkey, df in variants.items():
            if df.empty:
                print(f"  {task}/{vkey}: empty, skipped")
                continue
            out_dir = os.path.join(pool_dir, task, vkey)
            os.makedirs(out_dir, exist_ok=True)
            path = os.path.join(out_dir, RAW_FILE)
            df.to_csv(path, index=False)
            total += len(df)
            print(f"  {task:<12} {vkey}  {len(df):5} rows -> {path}")
    return total


def model_short(model_name: str) -> str:
    """Folder name of a model: 'EleutherAI/pythia-1b' -> 'pythia1b', 'Qwen/Qwen2.5-7B' -> 'Qwen2.57B',
    and for a custom model's checkpoint its file name: 'models/toy/toy.pt' -> 'toy'."""
    name = model_name.replace("\\", "/").split("/")[-1]
    if name.endswith(".pt"):
        name = name[:-len(".pt")]
    return name.replace("-", "").replace("_", "")
