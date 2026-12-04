"""Tokenizers for custom models: a word-level vocabulary built from pair pools, or a pretrained one."""

import glob
import os
from typing import Iterable, List, Sequence

import pandas as pd

SPECIAL_TOKENS = {"pad_token": "[PAD]", "bos_token": "[BOS]", "eos_token": "[EOS]", "unk_token": "[UNK]"}
# Two-digit numbers, so that every greater-than answer is a word of the vocabulary.
TWO_DIGIT = [str(i).zfill(2) for i in range(100)]


def pool_files(pool_dir: str, tasks: Sequence[str] = (), variants: Sequence[str] = ()) -> List[str]:
    """prompts_raw.csv files of a pool folder (<pool_dir>/<task>/<variant>/), optionally of some tasks
    and framings only."""
    paths = sorted(glob.glob(os.path.join(pool_dir, "*", "v*", "prompts_raw.csv")))
    keep = []
    for p in paths:
        task, variant = p.split(os.sep)[-3:-1]
        if (not tasks or task in tasks) and (not variants or variant in variants):
            keep.append(p)
    return keep


def pair_texts(paths: Iterable[str]) -> List[str]:
    """Every clean and corrupted prompt and every answer word of the pair files."""
    texts = []
    for p in paths:
        df = pd.read_csv(p, dtype={"target_word": str, "incorrect_word": str})
        for col in ("clean", "corrupted", "target_word", "incorrect_word"):
            if col in df:
                texts.extend(str(v) for v in df[col].dropna())
    return texts


def build_word_tokenizer(texts: Iterable[str], out_dir: str):
    """A word-level Hugging Face tokenizer over the words and punctuation of texts, saved to out_dir.

    Words are split on whitespace and punctuation (\\w+ and runs of other characters),
    the two-digit numbers 00 to 99 are always in the vocabulary, and [PAD], [BOS],
    [EOS] and [UNK] are its special tokens. A word is one token with or without a
    leading space, which makes every single-word answer a single token.
    """
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    split = pre_tokenizers.Whitespace()
    vocab = {tok: i for i, tok in enumerate(SPECIAL_TOKENS.values())}
    for text in list(texts) + TWO_DIGIT:
        for word, _ in split.pre_tokenize_str(text):
            vocab.setdefault(word, len(vocab))
    core = Tokenizer(models.WordLevel(vocab, unk_token=SPECIAL_TOKENS["unk_token"]))
    core.pre_tokenizer = split
    core.decoder = decoders.WordPiece(prefix="##")    # joins words with spaces
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=core, **SPECIAL_TOKENS)
    os.makedirs(out_dir, exist_ok=True)
    tokenizer.save_pretrained(out_dir)
    return load_tokenizer(out_dir)


def load_tokenizer(name_or_dir: str):
    """A saved tokenizer folder or a Hugging Face tokenizer name, with a pad token."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name_or_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def is_word_tokenizer(tokenizer) -> bool:
    return tokenizer.bos_token == SPECIAL_TOKENS["bos_token"] and tokenizer.unk_token == SPECIAL_TOKENS["unk_token"]
