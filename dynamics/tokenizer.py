"""Whitespace tokenizer for ABSynth sentences and their logical forms.

Words are split on whitespace; "∃", "∧" and parentheses become tokens of
their own. The vocabulary is built from a corpus (sentences, then
semantics, in corpus order) after five special tokens:
[PAD]=0, [UNK]=1, [CLS]=2, [SEP]=3, [MASK]=4. encode() appends [SEP].

    tok = LogicalFormTokenizer.from_corpus("data/corpus.json")
    tok.save_pretrained("tokenizers/absynth")
    tok = LogicalFormTokenizer.from_pretrained("tokenizers/absynth")
"""

import codecs
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

from transformers import PreTrainedTokenizer

SPECIAL_OPERATORS = ("∃", "∧")
VOCAB_FILE = "vocab.json"


@dataclass
class TokenizerConfig:
    unk_token: str = "[UNK]"
    pad_token: str = "[PAD]"
    cls_token: str = "[CLS]"
    sep_token: str = "[SEP]"
    mask_token: str = "[MASK]"
    max_vocab_size: int = 0   # 0: no limit

    def special_vocab(self) -> Dict[str, int]:
        return {self.unk_token: 1, self.pad_token: 0, self.cls_token: 2, self.sep_token: 3, self.mask_token: 4}


def load_corpus(path: str) -> List[Dict]:
    """A corpus file: a list of items, or a dict with the list under 'corpus' or 'results'."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = data.get("corpus", data.get("results"))
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a list of items or a dict with a 'corpus' list")
    return data


def decode_unicode_escapes(text: str) -> str:
    return codecs.decode(text.encode("utf-8"), "unicode_escape") if "\\u" in text else text


def split_tokens(text: str) -> List[str]:
    """Whitespace words, with ∃, ∧ and parentheses as separate tokens."""
    tokens = []

    def parens(part):
        current = ""
        for char in part:
            if char in "()":
                if current:
                    tokens.append(current)
                    current = ""
                tokens.append(char)
            else:
                current += char
        if current:
            tokens.append(current)

    for word in decode_unicode_escapes(text).split():
        special = next((s for s in SPECIAL_OPERATORS if s in word), None)
        if special is None:
            parens(word)
            continue
        for i, part in enumerate(word.split(special)):
            if i > 0:
                tokens.append(special)
            if part:
                parens(part)
    return tokens


class LogicalFormTokenizer(PreTrainedTokenizer):
    """A Hugging Face tokenizer over a fixed word vocabulary."""

    vocab_files_names = {"vocab_file": VOCAB_FILE}

    def __init__(self, vocab: Optional[Dict[str, int]] = None, config: Optional[TokenizerConfig] = None, **kwargs):
        self.config = config or TokenizerConfig()
        self.vocab = dict(vocab) if vocab is not None else self.config.special_vocab()
        self.ids_to_tokens = {i: t for t, i in self.vocab.items()}
        kwargs.pop("vocab_file", None)
        super().__init__(unk_token=self.config.unk_token, pad_token=self.config.pad_token,
                         cls_token=self.config.cls_token, sep_token=self.config.sep_token,
                         mask_token=self.config.mask_token, **kwargs)

    # -- construction --------------------------------------------------------

    @classmethod
    def from_corpus(cls, corpus_path: str, config: Optional[TokenizerConfig] = None) -> "LogicalFormTokenizer":
        """Vocabulary from the sentences and semantics of a corpus, in order of first occurrence."""
        tok = cls(config=config)
        text = ""
        for item in load_corpus(corpus_path):
            sentence = decode_unicode_escapes(item.get("sentence") or "")
            semantics = decode_unicode_escapes(item.get("semantics") or "")
            if sentence or semantics:
                text += sentence + " " + semantics + " "
        limit = tok.config.max_vocab_size
        for token in split_tokens(text):
            if token in tok.vocab:
                continue
            if limit and len(tok.vocab) >= limit:
                break
            tok.ids_to_tokens[len(tok.vocab)] = token
            tok.vocab[token] = len(tok.vocab)
        return tok

    @classmethod
    def from_pretrained(cls, path: str, *args, **kwargs) -> "LogicalFormTokenizer":
        """From a folder with vocab.json (save_pretrained) or a vocab.json file."""
        file = os.path.join(path, VOCAB_FILE) if os.path.isdir(path) else path
        with open(file, encoding="utf-8") as f:
            return cls(vocab=json.load(f), config=kwargs.pop("config", None))

    def save_vocabulary(self, save_directory: str, filename_prefix: Optional[str] = None):
        os.makedirs(save_directory, exist_ok=True)
        path = os.path.join(save_directory, (filename_prefix + "-" if filename_prefix else "") + VOCAB_FILE)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.vocab, f, ensure_ascii=False)
        return (path,)

    def save_pretrained(self, save_directory: str, **kwargs):
        return self.save_vocabulary(save_directory)

    # -- tokenizer interface -------------------------------------------------

    def _tokenize(self, text: str, **kwargs) -> List[str]:
        return split_tokens(text)

    def _convert_token_to_id(self, token: str) -> int:
        return self.vocab.get(token, self.vocab[self.config.unk_token])

    def _convert_id_to_token(self, index: int) -> str:
        return self.ids_to_tokens.get(index, self.config.unk_token)

    def convert_tokens_to_string(self, tokens: List[str]) -> str:
        return " ".join(tokens)

    def build_inputs_with_special_tokens(self, token_ids_0, token_ids_1=None):
        if token_ids_1 is None:
            return token_ids_0 + [self.sep_token_id]
        return [self.cls_token_id] + token_ids_0 + [self.sep_token_id] + token_ids_1 + [self.sep_token_id]

    def encode(self, text: str, add_special_tokens: bool = True, **kwargs) -> List[int]:
        """Token ids, with [SEP] appended when add_special_tokens (other keyword arguments are ignored)."""
        ids = [self._convert_token_to_id(t) for t in split_tokens(text)]
        return self.build_inputs_with_special_tokens(ids) if add_special_tokens else ids

    def decode(self, token_ids, skip_special_tokens: bool = True, **kwargs) -> str:
        if hasattr(token_ids, "tolist"):
            token_ids = token_ids.tolist()
        tokens = [self._convert_id_to_token(int(i)) for i in token_ids]
        if skip_special_tokens:
            special = set(self.all_special_tokens)
            tokens = [t for t in tokens if t not in special]
        return self.convert_tokens_to_string(tokens)

    def get_vocab(self) -> Dict[str, int]:
        return dict(self.vocab)

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def get_vocab_size(self) -> int:
        return len(self.vocab)


def create_tokenizer_from_data(vocab_file: str, config: Optional[TokenizerConfig] = None) -> LogicalFormTokenizer:
    """A tokenizer whose vocabulary is built from a corpus file (as LogicalFormTokenizer.from_corpus)."""
    return LogicalFormTokenizer.from_corpus(vocab_file, config)
