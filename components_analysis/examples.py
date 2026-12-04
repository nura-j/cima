"""Prompts and answer tokens for CFS, read from a split file."""

from typing import Dict, List, Optional

import pandas as pd

ANSWER_MODES = ("token", "word")


def load_examples(path: str, max_examples: Optional[int] = 50) -> List[Dict]:
    """First max_examples rows of a pair file as dicts.

    Each dict keeps every column of the row (target_word, incorrect_word, ...)
    for the task labellers, with 'clean' as the prompt.
    """
    df = pd.read_csv(path)
    if max_examples is not None:
        df = df.head(max_examples)
    rows = df.to_dict("records")
    for row in rows:
        row["clean"] = str(row.get("clean", row.get("prompt", "")))
    return rows


def answer_ids(example: Dict, tokenizer, mode: str = "token", contrast: bool = False):
    """(correct token id, list of incorrect token ids) for one example.

    mode 'token' uses the stored answer tokens correct_idx / incorrect_idx,
    the tokens the model is scored on during filtering and discovery.
    mode 'word' encodes target_word (and incorrect_word) without a leading
    space and takes the first token, as in the stored CFS records.
    Without contrast the incorrect list is empty.
    """
    if mode not in ANSWER_MODES:
        raise ValueError(f"mode must be one of {ANSWER_MODES}")
    if mode == "token":
        correct = int(example["correct_idx"])
        wrong = [int(example["incorrect_idx"])] if contrast else []
        return correct, wrong
    word = example.get("target_word", example.get("correct", ""))
    ids = tokenizer.encode(str(word), add_special_tokens=False) if word != "" else []
    if not ids:
        return None, []
    wrong = []
    if contrast:
        foil = example.get("incorrect_word", "")
        wrong = tokenizer.encode(str(foil), add_special_tokens=False) if foil != "" else []
    return ids[0], wrong
