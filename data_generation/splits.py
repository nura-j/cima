"""Disjoint prompt splits for multi-circuit discovery.

Each filtered (task, variant) pool is shuffled once with a fixed seed and cut
into k consecutive blocks of at most split_size rows, so the splits of a pool
never share a prompt.

Reads : <filtered_dir>/<model>/<task>_<variant>/prompts.csv
Writes: <out_dir>/<task>_<variant>_s<i>.csv   (default analysis/<model>/splits_variants)
"""

import glob
import os
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd


@dataclass
class SplitConfig:
    """Default: three splits of at most 50 prompts, seed 42.

    With three prompt variants this gives at most 450 pairs per task and model.
    """

    k: int = 3
    split_size: int = 50
    # A split smaller than this is dropped, and so is every later split.
    min_split_rows: int = 20
    # Pools with fewer filtered rows than this are skipped.
    min_pool_rows: int = 20
    seed: int = 42
    filtered_dir: str = "./data/variants_filtered"
    # Output folder; "{model}" is replaced by the model folder name.
    out_dir: str = "./analysis/{model}/splits_variants"

    def __post_init__(self):
        if self.k <= 0 or self.split_size <= 0:
            raise ValueError("k and split_size must be positive")
        if self.min_split_rows > self.split_size:
            raise ValueError("min_split_rows cannot exceed split_size")


def split_frame(df: pd.DataFrame, k: int, split_size: int = 50,
                min_split_rows: int = 20, seed: int = 42) -> List[pd.DataFrame]:
    """Up to k disjoint blocks of a seeded permutation of df."""
    order = np.random.RandomState(seed).permutation(len(df))
    splits = []
    for i in range(k):
        start = i * split_size
        if start >= len(df):
            break
        block = order[start:start + split_size]
        if len(block) < min_split_rows:
            break
        splits.append(df.iloc[block].reset_index(drop=True))
    return splits


def split_model(model: str, config: Optional[SplitConfig] = None) -> int:
    """Split every filtered pool of one model; returns the number of files written."""
    cfg = config or SplitConfig()
    in_root = os.path.join(cfg.filtered_dir, model)
    out_dir = cfg.out_dir.format(model=model)
    pools = sorted(glob.glob(os.path.join(in_root, "*_v*", "prompts.csv")))
    if not pools:
        raise FileNotFoundError(f"No filtered pools under {in_root}; run filter_variants first")
    os.makedirs(out_dir, exist_ok=True)

    n_files = 0
    for path in pools:
        key = os.path.basename(os.path.dirname(path))
        # Answers stay text: the greater-than answer '02' must keep its zero.
        df = pd.read_csv(path, dtype={"target_word": str, "incorrect_word": str})
        if len(df) < cfg.min_pool_rows:
            print(f"  {key:<20} {len(df):4} rows, skipped (< {cfg.min_pool_rows})")
            continue
        splits = split_frame(df, cfg.k, cfg.split_size, cfg.min_split_rows, cfg.seed)
        for i, block in enumerate(splits):
            block.to_csv(os.path.join(out_dir, f"{key}_s{i}.csv"), index=False)
            n_files += 1
        print(f"  {key:<20} {len(df):4} rows -> {len(splits)} splits")
    return n_files
