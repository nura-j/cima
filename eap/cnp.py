"""Contrastive minimal-pair data and the CNP metric.

A pair file is a CSV or JSON table with the columns clean, corrupted,
correct_idx and incorrect_idx, as written by data_generation (filtered pools
and their splits).
"""

import json
from typing import List, Tuple

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

REQUIRED_COLUMNS = ["clean", "corrupted", "correct_idx", "incorrect_idx"]


def collate_cnp(xs):
    """Batch (clean, corrupted, [correct_idx, incorrect_idx]) items as (list, list, LongTensor [batch, 2])."""
    clean, corrupted, labels = zip(*xs)
    return list(clean), list(corrupted), torch.tensor(labels)


class PairDataset(Dataset):
    """Clean/corrupted prompt pairs with the token ids of the correct and incorrect answers.

    Example:
        loader = PairDataset("analysis/pythia1b/splits_variants/goal_v1_s0.csv").to_dataloader(10)
    """

    def __init__(self, path: str):
        if path.endswith(".csv"):
            self.df = pd.read_csv(path)
        elif path.endswith(".json"):
            with open(path) as f:
                self.df = pd.DataFrame(json.load(f))
        else:
            raise ValueError(f"Unsupported file format: {path}")
        missing = [c for c in REQUIRED_COLUMNS if c not in self.df.columns]
        if missing:
            raise ValueError(f"{path} is missing columns {missing}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index) -> Tuple[str, str, List[int]]:
        row = self.df.iloc[index]
        return row["clean"], row["corrupted"], [row["correct_idx"], row["incorrect_idx"]]

    def to_dataloader(self, batch_size: int) -> DataLoader:
        return DataLoader(self, batch_size=batch_size, collate_fn=collate_cnp)


def cnp_metric(logits: torch.Tensor, clean_logits: torch.Tensor,
               input_length: torch.Tensor, labels: torch.Tensor,
               mean=True, loss=False):
    """Log-probability gap log P(correct) - log P(incorrect) at each prompt's last token.

    With loss=True the sign is flipped (for attribution); with mean=True the
    batch mean is returned. clean_logits is unused; it is part of the metric
    signature expected by attribute and evaluate_graph.
    """
    batch_size = logits.size(0)
    idx = torch.arange(batch_size, device=logits.device)
    # input_length can arrive on a different device than the logits
    # (get_attention_mask returns CPU tensors in some TransformerLens
    # versions); mixed-device fancy indexing raises on CUDA.
    input_length = input_length.to(logits.device)
    target_logits = logits[idx, input_length - 1]

    log_probs = torch.log_softmax(target_logits, dim=-1)
    labels = torch.as_tensor(labels, dtype=torch.long, device=logits.device)
    target_probs = torch.gather(log_probs, -1, labels)
    cnp_scores = target_probs[:, 0] - target_probs[:, 1]

    if loss:
        cnp_scores = -cnp_scores
    if mean:
        cnp_scores = cnp_scores.mean()
    return cnp_scores
