"""Subject-verb agreement prompt variants from BLiMP minimal pairs.

Each BLiMP item gives a prefix that ends before the verb and the verb form
that agrees with its subject. A pair is built from it as follows:

    clean      the prefix, e.g. "A sketch of those trucks"
    corrupted  the prefix with the head noun, a determiner that marks number
               and the verb of a subject relative clause in the other
               number: "Some sketches of those trucks",
               "The boys that aren't ..." -> "The boy that isn't ..."
    target     the agreeing verb ("has"); for a contraction, the auxiliary
               before n't ("hasn't" -> "hasn"), the token the model is scored on
    foil       the same verb in the other number ("have")
    target_role  "singular" or "plural", the number of the clean subject

A subject without a determiner gets "The" on both sides, so that the
singular stays grammatical ("Boys that ..." -> "The boys that ...").
Items are dropped when the verb or the head noun has no counterpart of the
other number among the forms BLiMP itself uses (proper-name subjects, for
example). For each item the side used as the clean prompt is chosen at
random, so both numbers are about equally frequent as clean subjects. The
output is model-independent text; token and behaviour checks are applied
per model afterwards (data_generation.filtering.variants).

Example:
    gen = SVAVariantGenerator(SVAVariantConfig())
    pools = gen.generate()          # {"v1": DataFrame, "v2": ..., "v3": ...}
    pools["v2"].loc[0, ["clean", "corrupted", "target_word", "incorrect_word"]]
"""

import json
import os
import random
import re
import urllib.request
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import pandas as pd

from .config import BLIMP_URL, SVAVariantConfig

VARIANT_COLUMNS = ["clean", "corrupted", "target_word", "incorrect_word", "target_role",
                   "base_id", "variant", "transform"]

AUX = {"is": "are", "was": "were", "has": "have", "does": "do",
       "isn't": "aren't", "wasn't": "weren't", "hasn't": "haven't", "doesn't": "don't"}
# Determiners that mark number, with their counterpart in the other number.
DET_SINGULAR = {"a": "some", "an": "some", "this": "these", "that": "those", "every": "all", "each": "all"}
DET_PLURAL = {"these": "this", "those": "that", "some": "a", "all": "every", "most": "the",
              "many": "the", "few": "the", "several": "the"}
# Words that end the subject's head noun phrase.
BOUNDARY = {"of", "about", "by", "from", "with", "to", "for", "on", "in", "who", "that", "which", "whom"}
# Relative pronouns that open a subject relative clause.
RELATIVE_PRONOUNS = {"who", "that", "which"}


def is_s_pair(singular: str, plural: str) -> bool:
    """Whether singular is plural with -s, -es or -ies (references/reference, flies/fly)."""
    return (singular in (plural + "s", plural + "es")
            or (plural.endswith("y") and singular == plural[:-1] + "ies"))


def scored_form(verb: str) -> str:
    """The auxiliary before n't, else the verb itself."""
    return verb[:-3] if verb.endswith("n't") else verb


def with_determiner(prefix: str) -> str:
    """Prefix 'The' to a subject without a determiner."""
    first = prefix.split()[0].lower()
    if first in DET_SINGULAR or first in DET_PLURAL or first == "the":
        return prefix
    return "The " + prefix[0].lower() + prefix[1:]


class AgreementLexicon:
    """Singular and plural forms of the verbs and nouns in the BLiMP agreement paradigms."""

    def __init__(self, items: List[Dict]):
        self.verb_plural: Dict[str, str] = dict(AUX)       # singular -> plural
        self.noun_plural: Dict[str, str] = {}              # singular -> plural
        words = set()
        for x in items:
            words.update(re.findall(r"[A-Za-z']+", x["sentence_good"] + " " + x["sentence_bad"]))
            if x.get("one_prefix_method"):
                good, bad = x["one_prefix_word_good"], x["one_prefix_word_bad"]
                for singular, plural in ((good, bad), (bad, good)):
                    if is_s_pair(singular, plural):
                        self.verb_plural[singular] = plural
            if x.get("two_prefix_method"):
                good, bad = x["two_prefix_prefix_good"].split(), x["two_prefix_prefix_bad"].split()
                diff = [(u, v) for u, v in zip(good, bad) if u != v]
                if len(good) == len(bad) and len(diff) == 1:
                    u, v = diff[0]
                    singular, plural = (u, v) if self._singular_first(u, v) else (v, u)
                    self.noun_plural[singular.lower()] = plural.lower()
        self.words = {w.lower() for w in words}
        self.verb_singular = {p: s for s, p in self.verb_plural.items()}
        self.noun_singular = {p: s for s, p in self.noun_plural.items()}

    @staticmethod
    def _singular_first(u: str, v: str) -> bool:
        if is_s_pair(v, u):
            return True
        if is_s_pair(u, v):
            return False
        if u.endswith("i"):                               # radii, alumni
            return False
        return len(u) <= len(v)                           # man/men, goose/geese, child/children

    def verb_number(self, verb: str) -> Optional[str]:
        if verb in self.verb_plural:
            return "singular"
        if verb in self.verb_singular:
            return "plural"
        return None

    def flip_verb(self, verb: str) -> Optional[str]:
        return self.verb_plural.get(verb) or self.verb_singular.get(verb)

    def flip_noun(self, noun: str, number: str) -> Optional[str]:
        """The noun in the other number, if BLiMP uses that form anywhere; else None."""
        low = noun.lower()
        if number == "singular":
            out = self.noun_plural.get(low) or _regular_plural(low)
        else:
            out = self.noun_singular.get(low) or _regular_singular(low)
        if out is None or out not in self.words:
            return None
        return out.capitalize() if noun[0].isupper() else out


def _regular_plural(w: str) -> str:
    if w.endswith("y") and w[-2:-1] not in "aeiou":
        return w[:-1] + "ies"
    if w.endswith(("s", "x", "z", "ch", "sh")):
        return w + "es"
    return w + "s"


def _regular_singular(w: str) -> Optional[str]:
    if w.endswith("ies"):
        return w[:-3] + "y"
    if w.endswith(("ches", "shes", "sses", "xes", "zes")):
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return None


def head_index(words: List[str]) -> Tuple[int, int]:
    """(index of the determiner or -1, index of the head noun) of a subject phrase."""
    first = words[0].lower()
    start = 1 if first in DET_SINGULAR or first in DET_PLURAL or first == "the" else 0
    end = len(words)
    for i in range(start + 1, len(words)):
        if words[i].lower() in BOUNDARY:
            end = i
            break
    return (0 if start == 1 else -1), end - 1


def flip_subject(prefix: str, number: str, lexicon: AgreementLexicon) -> Optional[str]:
    """The prefix with its head noun and a number-marked determiner in the other number.

    In a subject relative clause the verb after the relative pronoun agrees
    with the head noun ("The boys that aren't ..."), so it is flipped as well
    ("The boy that isn't ..."); a prefix whose clause verb does not agree with
    the head is left out.
    """
    words = prefix.split()
    det, head = head_index(words)
    if head <= det:
        return None
    new = lexicon.flip_noun(words[head], number)
    if new is None:
        return None
    out = list(words)
    out[head] = new
    if head + 2 < len(words) and words[head + 1].lower() in RELATIVE_PRONOUNS:
        clause_verb = words[head + 2]
        clause_number = lexicon.verb_number(clause_verb)
        if clause_number is not None:
            if clause_number != number:
                return None
            out[head + 2] = lexicon.flip_verb(clause_verb)
    if det == 0 and words[0].lower() != "the":
        table = DET_SINGULAR if number == "singular" else DET_PLURAL
        repl = table.get(words[0].lower())
        if repl is None:
            return None
        if repl == "a" and new[0].lower() in "aeiou":
            repl = "an"
        out[0] = repl.capitalize() if words[0][0].isupper() else repl
    return " ".join(out)


def _subject_and_verb(item: Dict) -> Optional[Tuple[str, str]]:
    if item.get("one_prefix_method"):
        return item["one_prefix_prefix"], item["one_prefix_word_good"]
    if item.get("two_prefix_method"):
        return item["two_prefix_prefix_good"], item["two_prefix_word"]
    return None


class SVAVariantGenerator:
    """Builds the three agreement variants; stats counts the items kept and dropped."""

    def __init__(self, config: SVAVariantConfig = None):
        self.config = config or SVAVariantConfig()
        self.stats: Dict[str, Dict[str, int]] = {}

    def read(self, paradigm: str) -> List[Dict]:
        cfg = self.config
        path = os.path.join(cfg.blimp_dir, paradigm + ".jsonl")
        if not os.path.exists(path):
            if not cfg.download:
                raise FileNotFoundError(f"{path} is missing (download=False)")
            os.makedirs(cfg.blimp_dir, exist_ok=True)
            urllib.request.urlretrieve(BLIMP_URL.format(paradigm=paradigm), path)
        with open(path) as f:
            return [json.loads(line) for line in f if line.strip()]

    def generate(self) -> Dict[str, pd.DataFrame]:
        cfg = self.config
        items = {p: self.read(p) for ps in cfg.paradigms.values() for p in ps}
        lexicon = AgreementLexicon([x for rows in items.values() for x in rows])
        rng = random.Random(cfg.seed)
        pools = {}
        for vkey, paradigms in cfg.paradigms.items():
            rows, seen, stats = [], set(), defaultdict(int)
            for paradigm in paradigms:
                for item in items[paradigm]:
                    pair = _subject_and_verb(item)
                    if pair is None:
                        continue
                    stats["items"] += 1
                    prefix, verb = with_determiner(pair[0]), pair[1]
                    number, foil = lexicon.verb_number(verb), lexicon.flip_verb(verb)
                    if number is None or foil is None:
                        stats["no_verb_pair"] += 1
                        continue
                    other = flip_subject(prefix, number, lexicon)
                    if other is None:
                        stats["no_noun_flip"] += 1
                        continue
                    # The same pair can come from two items, with the subjects in
                    # either order; it is kept once.
                    key = (frozenset((prefix, other)), frozenset((scored_form(verb), scored_form(foil))))
                    if key in seen:
                        stats["duplicate"] += 1
                        continue
                    seen.add(key)
                    clean, corrupted, target, wrong = prefix, other, verb, foil
                    if rng.random() < 0.5:
                        clean, corrupted, target, wrong = other, prefix, foil, verb
                        number = "plural" if number == "singular" else "singular"
                    rows.append({"clean": clean, "corrupted": corrupted,
                                 "target_word": scored_form(target), "incorrect_word": scored_form(wrong),
                                 "target_role": number, "base_id": f"sva_{vkey}_{len(rows):04d}",
                                 "variant": vkey, "transform": paradigm})
                    stats["kept"] += 1
            pools[vkey] = pd.DataFrame(rows, columns=VARIANT_COLUMNS)
            self.stats[vkey] = dict(stats)
        return pools
