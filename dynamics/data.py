"""Datasets and loaders over ABSynth corpora and over data_generation pairs.

Three task modes:
- next_token: the sentence's ids with [SEP] appended; input_ids are all but
  the last id, labels all but the first, padded to max_length (labels with
  ignore_index);
- mlm: masked-language modelling on the sentence (BERT-style replacement);
- seq2seq: sentence to logical form, laid out by model_type
  (encoder_decoder: encoder input and shifted decoder input; decoder_only:
  [CLS] sentence [SEP] semantics [SEP] with the loss on the semantics only;
  encoder_only: the sentence).

Loading a corpus registers its semantic-role annotations for the 'absynth'
label source of the probes (taggers.register_absynth_corpus).

PairDataset reads the pair files of data_generation (raw pools, filtered
pools or splits): every clean prompt followed by its target is one
next-token sequence, with the loss on the target's tokens. Its probes and
output monitoring use the 'spacy' label source.
"""

import os
from typing import Dict, Optional, Tuple

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from .taggers import register_absynth_corpus
from .tokenizer import decode_unicode_escapes, load_corpus

IGNORE_INDEX = -100


class TextDataset(Dataset):
    def __init__(self, corpus_path: str, tokenizer, max_length: int = 128, model_type: str = "decoder_only",
                 task_mode: str = "next_token", mlm_prob: float = 0.25, mask_prob: float = 0.8,
                 random_prob: float = 0.0, keep_prob: float = 0.1):
        if task_mode not in ("next_token", "mlm", "seq2seq"):
            raise ValueError(f"unknown task_mode {task_mode!r}")
        self.corpus_path, self.corpus = corpus_path, load_corpus(corpus_path)
        register_absynth_corpus(self.corpus)
        self.tokenizer, self.max_length = tokenizer, max_length
        self.model_type, self.task_mode = model_type.replace("-", "_"), task_mode
        self.mlm_prob, self.mask_prob, self.random_prob, self.keep_prob = mlm_prob, mask_prob, random_prob, keep_prob
        self.pad_token_id = tokenizer.pad_token_id
        self.cls_token_id = tokenizer.cls_token_id
        self.sep_token_id = tokenizer.sep_token_id
        self.mask_token_id = tokenizer.mask_token_id
        self.vocab_size = len(tokenizer.get_vocab())
        self.ignore_index = IGNORE_INDEX

    def __len__(self) -> int:
        return len(self.corpus)

    def _pad(self, seq, pad_value=None):
        pad_value = self.pad_token_id if pad_value is None else pad_value
        return (seq + [pad_value] * (self.max_length - len(seq)))[:self.max_length]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.corpus[idx]
        sentence = item["sentence"]
        if self.task_mode == "next_token":
            return self._next_token(sentence)
        if self.task_mode == "mlm":
            return self._mlm(sentence)
        return self._seq2seq(sentence, decode_unicode_escapes(item["semantics"]))

    def _next_token(self, sentence: str) -> Dict[str, torch.Tensor]:
        tokens = self.tokenizer.encode(sentence)
        input_ids = tokens[:-1][:self.max_length]
        labels = tokens[1:][:self.max_length]
        pad = self.max_length - len(input_ids)
        input_ids = input_ids + [self.pad_token_id] * pad
        labels = labels + [self.ignore_index] * pad
        return {"input_ids": torch.tensor(input_ids),
                "attention_mask": torch.tensor([int(i != self.pad_token_id) for i in input_ids]),
                "labels": torch.tensor(labels)}

    def _mlm(self, sentence: str) -> Dict[str, torch.Tensor]:
        input_ids = torch.tensor(self.tokenizer.encode(sentence), dtype=torch.long)
        labels = input_ids.clone()
        special = torch.tensor([t in {self.pad_token_id, self.cls_token_id, self.sep_token_id} for t in input_ids])
        prob = torch.full(input_ids.shape, self.mlm_prob).masked_fill_(special, 0.0)
        masked = torch.bernoulli(prob).bool()
        if masked.sum() == 0:   # mask at least one token
            candidates = (~special).nonzero(as_tuple=False).squeeze()
            if candidates.numel() > 0:
                masked[candidates[torch.randint(0, len(candidates), (1,))]] = True
        labels[~masked] = self.ignore_index
        replaced = torch.bernoulli(torch.full(input_ids.shape, self.mask_prob)).bool() & masked
        randomised = (torch.bernoulli(torch.full(input_ids.shape, self.random_prob / (self.random_prob + self.keep_prob)))
                      .bool() & masked & ~replaced)
        input_ids[replaced] = self.mask_token_id
        if randomised.any():
            input_ids[randomised] = torch.randint(0, self.vocab_size, size=input_ids.shape)[randomised]
        pad = self.max_length - len(input_ids)
        if pad > 0:
            input_ids = torch.cat([input_ids, torch.tensor([self.pad_token_id] * pad)])
            labels = torch.cat([labels, torch.tensor([self.ignore_index] * pad)])
        else:
            input_ids, labels = input_ids[:self.max_length], labels[:self.max_length]
        return {"input_ids": input_ids, "attention_mask": (input_ids != self.pad_token_id).long(), "labels": labels}

    def _seq2seq(self, sentence: str, semantics: str) -> Dict[str, torch.Tensor]:
        long = lambda x: torch.tensor(x, dtype=torch.long)
        if self.model_type == "encoder_decoder":
            src = self.tokenizer.encode(sentence)[:self.max_length]
            sem = self.tokenizer.encode(semantics)[:self.max_length]
            dec = ([self.cls_token_id] + sem[:-1])[:self.max_length]
            return {"input_ids": long(self._pad(src)), "attention_mask": long(self._pad([1] * len(src))),
                    "decoder_input_ids": long(self._pad(dec)), "decoder_attention_mask": long(self._pad([1] * len(dec))),
                    "labels": long(self._pad(sem, self.ignore_index))}
        if self.model_type == "decoder_only":
            s = self.tokenizer.encode(sentence, add_special_tokens=False)
            m = self.tokenizer.encode(semantics, add_special_tokens=False)
            ids = ([self.cls_token_id] + s + [self.sep_token_id] + m + [self.sep_token_id])[:self.max_length]
            sep = ids.index(self.sep_token_id) if self.sep_token_id in ids else min(1 + len(s), len(ids) - 1)
            labels = [self.ignore_index] * (sep + 1) + ids[sep + 1:]
            return {"input_ids": long(self._pad(ids)), "attention_mask": long(self._pad([1] * len(ids))),
                    "labels": long(self._pad(labels, self.ignore_index))}
        ids = self.tokenizer.encode(sentence)[:self.max_length]
        return {"input_ids": long(self._pad(ids)), "attention_mask": long(self._pad([1] * len(ids))), "text": sentence}


def generate_corpus(num_sentences: int, out_dir: str = "./data") -> str:
    """Generate an ABSynth corpus with the default generator and save it; returns its path."""
    from absynth.corpus import SyntheticCorpusGenerator
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"synthetic_corpus_{num_sentences}.json")
    SyntheticCorpusGenerator()(num_sentences).save(path, indent=2)
    return path


def get_dataloader(corpus_path: Optional[str], tokenizer, batch_size: int = 32, max_length: int = 128,
                   model_type: str = "decoder_only", task_mode: str = "next_token", val_split: float = 0.1,
                   test_split: float = 0.1, seed: Optional[int] = None,
                   num_sentences: int = 50000) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Train (shuffled), validation and test loaders over a random split of the corpus.

    corpus_path None generates an ABSynth corpus of num_sentences. seed fixes
    the split (None draws it from NumPy's global random state)."""
    if not corpus_path:
        corpus_path = generate_corpus(num_sentences)
    dataset = TextDataset(corpus_path, tokenizer, max_length=max_length, model_type=model_type, task_mode=task_mode)
    held_out = val_split + test_split
    train, rest = train_test_split(dataset, test_size=held_out, random_state=seed)
    val, test = train_test_split(rest, test_size=test_split / held_out, random_state=seed)
    return (DataLoader(train, batch_size=batch_size, shuffle=True),
            DataLoader(val, batch_size=batch_size, shuffle=False),
            DataLoader(test, batch_size=batch_size, shuffle=False))


class PairDataset(Dataset):
    """Clean prompts of data_generation pair files with their targets, for next-token training.

    The sequence is the clean prompt followed by the target, tokenised with any
    Hugging Face tokenizer, with the tokenizer's BOS token first when it has one.
    The prompt and the answer are tokenised separately and joined, as the filter
    scores the answer: ' ' + target, or the target alone when the row's
    answer_space is false (the JSON templates of factual recall) and for
    greater-than, whose two-digit answer continues the century ('... the year 17'
    -> '08'). answer_space=True or False sets the space for every row. Answers
    are read as text, so that '08' keeps its zero. input_ids are all but the
    last id and labels all but the first; with answer_only the labels of the
    prompt are ignore_index, so that the loss falls on the target alone.
    """

    def __init__(self, paths, tokenizer, max_length: int = 64, answer_only: bool = True,
                 prepend_bos: bool = True, answer_space: Optional[bool] = None):
        paths = [paths] if isinstance(paths, str) else list(paths)
        frames = [pd.read_csv(p, dtype={"target_word": str, "incorrect_word": str}) for p in paths]
        self.rows = [r for df in frames for r in df.to_dict("records")]
        self.tokenizer, self.max_length, self.answer_only = tokenizer, max_length, answer_only
        pad = tokenizer.pad_token_id
        self.pad_token_id = pad if pad is not None else (tokenizer.eos_token_id or 0)
        self.bos = [tokenizer.bos_token_id] if prepend_bos and tokenizer.bos_token_id is not None else []
        self.answer_space = answer_space
        self.ignore_index = IGNORE_INDEX

    def __len__(self) -> int:
        return len(self.rows)

    def space(self, row: Dict) -> bool:
        """Whether the answer follows the prompt after a space."""
        if self.answer_space is not None:
            return self.answer_space
        value = row.get("answer_space")
        if value is not None and not pd.isna(value):
            return str(value).strip().lower() not in ("false", "0")
        return str(row.get("target_role", "")) != "GreaterThan"

    def answer(self, idx: int) -> str:
        row = self.rows[idx]
        target = str(row["target_word"])
        if str(row.get("target_role", "")) == "GreaterThan":
            target = target.zfill(2)   # split files written before answers were kept as text
        return (" " if self.space(row) else "") + target

    def text(self, idx: int) -> str:
        return str(self.rows[idx]["clean"]) + self.answer(idx)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        encode = lambda t: self.tokenizer(t, add_special_tokens=False)["input_ids"]
        prompt = self.bos + encode(str(self.rows[idx]["clean"]))
        ids = (prompt + encode(self.answer(idx)))[:self.max_length + 1]
        n_prompt = len(prompt)
        labels = ids[1:]
        if self.answer_only:
            labels = [self.ignore_index] * (n_prompt - 1) + labels[n_prompt - 1:]
        pad = self.max_length - (len(ids) - 1)
        return {"input_ids": torch.tensor(ids[:-1] + [self.pad_token_id] * pad),
                "attention_mask": torch.tensor([1] * (len(ids) - 1) + [0] * pad),
                "labels": torch.tensor(labels + [self.ignore_index] * pad)}


def get_pair_dataloader(paths, tokenizer, batch_size: int = 32, max_length: int = 64, answer_only: bool = True,
                        val_split: float = 0.1, test_split: float = 0.1, seed: Optional[int] = 0,
                        answer_space: Optional[bool] = None) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Train (shuffled), validation and test loaders over the pairs of one or more pair files."""
    dataset = PairDataset(paths, tokenizer, max_length=max_length, answer_only=answer_only,
                          answer_space=answer_space)
    held_out = val_split + test_split
    train, rest = train_test_split(dataset, test_size=held_out, random_state=seed)
    val, test = train_test_split(rest, test_size=test_split / held_out, random_state=seed)
    return (DataLoader(train, batch_size=batch_size, shuffle=True),
            DataLoader(val, batch_size=batch_size, shuffle=False),
            DataLoader(test, batch_size=batch_size, shuffle=False))
