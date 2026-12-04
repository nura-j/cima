"""Rule-based part-of-speech and semantic-role tags for ABSynth tokens, and their category sets.

ABSynth words carry their category in their name (noun12, transitive_verb3s,
location7, ...). POSTagger maps the name prefix to a tag; tokens without a
known prefix fall back to NLTK's tagger when its data is installed, else
OTHER. SemanticTagger assigns roles from prefixes and position (first nouns
are agents, nouns after a verb patients) and then adjusts them from context
(after a preposition: location or destination; after a communication verb:
result; after a motion verb and a preposition: destination).

Tags are then mapped to the category set of the chosen granularity
(basic or detailed); POS_CATEGORIES and SEMANTIC_CATEGORIES give each
set's class indices.

These rules are the label source 'trace', the taggers of the original
TRACE code. Two other sources are available through get_tagger and
label_categories:

- 'absynth' uses ABSynth's own annotations: parts of speech from the word
  class in each word's name, and semantic roles from the roles that the
  corpus records for each sentence (registered by dynamics.data when a
  corpus is loaded). Verbs are ACTION and prepositions RELATION. A word of
  a text that is not a corpus sentence (a prediction, a logical form)
  takes its most frequent role in the corpus.
- 'spacy' tags English text, such as the prompts of data_generation pairs,
  with spaCy: universal parts of speech, and the shared token roles of
  components_analysis (subject, object, verb, function, entity) as
  semantic categories.
"""

import re
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

POS_CATEGORIES = {
    "basic": {"NOUN": 0, "VERB": 1, "ADJ": 2, "ADV": 3, "PREP": 4, "CONJ": 5, "OTHER": 6},
    "detailed": {"NOUN": 0, "TRANSITIVE_VERB": 1, "INTRANSITIVE_VERB": 2, "COMMUNICATION_VERB": 3,
                 "MOTION_VERB": 4, "CHANGE_VERB": 5, "ADJ": 6, "ADV": 7, "LOCATION": 8, "TEMP": 9,
                 "PREP": 10, "RESULT": 11, "CONJ": 12},
}
SEMANTIC_CATEGORIES = {
    "basic": {"AGENT": 0, "PATIENT": 1, "ACTION": 2, "LOCATION": 3, "RELATION": 4, "CONNECTOR": 5,
              "RESULT": 6, "OTHER": 7},
    "detailed": {"AGENT": 0, "PATIENT": 1, "ACTION": 2, "MOTION": 3, "COMMUNICATION": 4, "CHANGE": 5,
                 "LOCATION": 6, "DESTINATION": 7, "TIME": 8, "RESULT": 9, "PROPERTY": 10, "MANNER": 11,
                 "RELATION": 12, "CONNECTOR": 13, "OTHER": 14},
}

_POS_RAW = ["NOUN", "TRANSITIVE_VERB", "INTRANSITIVE_VERB", "COMMUNICATION_VERB", "MOTION_VERB", "CHANGE_VERB",
            "ADJ", "ADV", "LOCATION", "TEMP", "PREP", "RESULT", "CONJ", "DET", "OTHER"]
POS_MAPPINGS = {
    "basic": {**{t: t for t in _POS_RAW}, "TRANSITIVE_VERB": "VERB", "INTRANSITIVE_VERB": "VERB",
              "COMMUNICATION_VERB": "VERB", "MOTION_VERB": "VERB", "CHANGE_VERB": "VERB",
              "LOCATION": "NOUN", "TEMP": "ADV", "RESULT": "NOUN"},
    "detailed": {t: t for t in _POS_RAW},
}
_POS_PREFIXES = [("noun", "NOUN"), ("transitive_verb", "TRANSITIVE_VERB"), ("intransitive_verb", "INTRANSITIVE_VERB"),
                 ("communication_verb", "COMMUNICATION_VERB"), ("motion_verb", "MOTION_VERB"),
                 ("change_verb", "CHANGE_VERB"), ("adjective", "ADJ"), ("adverb", "ADV"), ("location", "LOCATION"),
                 ("temporal", "TEMP"), ("determiner", "DET"), ("preposition", "PREP"), ("conjunction", "CONJ"),
                 ("comp", "COMP"), ("rel", "REL"), ("result", "RESULT")]

_ROLES = ["AGENT", "PATIENT", "ACTION", "MOTION", "COMMUNICATION", "CHANGE", "LOCATION", "DESTINATION", "TIME",
          "RESULT", "PROPERTY", "MANNER", "RELATION", "CONNECTOR", "OTHER"]
SEMANTIC_MAPPINGS = {
    "basic": {**{r: r for r in _ROLES}, "MOTION": "ACTION", "COMMUNICATION": "ACTION", "CHANGE": "ACTION",
              "DESTINATION": "LOCATION", "TIME": "OTHER", "PROPERTY": "OTHER", "MANNER": "OTHER"},
    "detailed": {r: r for r in _ROLES},
}
_VERB_ROLES = ("ACTION", "MOTION", "COMMUNICATION", "CHANGE")

_NLTK_STATE: Dict[str, object] = {}


def _nltk_tagger():
    """NLTK's pos_tag if its tagger data is installed (never downloads), else None."""
    if "tagger" not in _NLTK_STATE:
        tagger = None
        try:
            import nltk
            for resource in ("taggers/averaged_perceptron_tagger_eng", "taggers/averaged_perceptron_tagger"):
                try:
                    nltk.data.find(resource)
                    tagger = nltk.pos_tag
                    break
                except LookupError:
                    continue
        except ImportError:
            pass
        _NLTK_STATE["tagger"] = tagger
    return _NLTK_STATE["tagger"]


def _map_nltk(tag: str) -> str:
    if tag.startswith("NN"):
        return "NOUN"
    if tag.startswith("VB"):
        return "TRANSITIVE_VERB"
    if tag.startswith("JJ"):
        return "ADJ"
    if tag.startswith("RB"):
        return "ADV"
    return {"IN": "PREP", "DT": "DET", "CC": "CONJ", "PRP": "NOUN", "PRP$": "NOUN"}.get(tag, "OTHER")


class POSTagger:
    def __init__(self, granularity: str = "basic", use_nltk_fallback: bool = True,
                 custom_mapping: Optional[Dict[str, str]] = None):
        if granularity == "custom":
            if custom_mapping is None:
                raise ValueError("granularity 'custom' needs custom_mapping")
            self.mapping = custom_mapping
        elif granularity in POS_MAPPINGS:
            self.mapping = POS_MAPPINGS[granularity]
        else:
            raise ValueError(f"unknown granularity {granularity!r}")
        self.granularity = granularity
        self.use_nltk_fallback = use_nltk_fallback

    def raw_tag(self, token: str) -> str:
        base = re.sub(r"(s|ed|ing)$", "", token.lower().strip(",.!?;:"))
        for prefix, tag in _POS_PREFIXES:
            if base.startswith(prefix):
                return tag
        tagger = _nltk_tagger() if self.use_nltk_fallback else None
        if tagger is None:
            return "OTHER"
        try:
            return _map_nltk(tagger([token])[0][1])
        except Exception:
            return "OTHER"

    def tag_text(self, text: str) -> List[Tuple[str, str]]:
        return [(t, self.mapping.get(self.raw_tag(t), "OTHER")) for t in text.split()]

    def tag_tokens(self, tokens: List[str]) -> List[Tuple[str, str]]:
        return self.tag_text(" ".join(tokens))


class SemanticTagger:
    def __init__(self, granularity: str = "basic", custom_mapping: Optional[Dict[str, str]] = None):
        if granularity == "custom":
            if custom_mapping is None:
                raise ValueError("granularity 'custom' needs custom_mapping")
            self.mapping = custom_mapping
        else:
            self.mapping = SEMANTIC_MAPPINGS["basic" if granularity == "basic" else "detailed"]
        self.granularity = granularity

    @staticmethod
    def _initial_role(token: str, position: int, previous: List[Tuple[str, str]]) -> str:
        if token.startswith("noun") and (position == 0 or len(previous) < 2):
            return "AGENT"
        if token.startswith("noun") and any(role in _VERB_ROLES for _, role in previous):
            return "PATIENT"
        for prefixes, role in ((("transitive_verb", "intransitive_verb"), "ACTION"), (("motion_verb",), "MOTION"),
                               (("communication_verb",), "COMMUNICATION"), (("change_verb",), "CHANGE"),
                               (("location",), "LOCATION"), (("temporal",), "TIME"), (("result",), "RESULT"),
                               (("adj",), "PROPERTY"), (("adv",), "MANNER"), (("prep",), "RELATION"),
                               (("conj",), "CONNECTOR")):
            if token.startswith(prefixes):
                return role
        return "OTHER"

    @staticmethod
    def _adjust(tagged: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
        out = list(tagged)
        for i, (token, role) in enumerate(tagged):
            if role != "PATIENT" or i == 0:
                continue
            if tagged[i - 1][1] == "RELATION":
                out[i] = (token, "LOCATION" if "location" in token.lower() else "DESTINATION")
            if any(tagged[j][1] == "COMMUNICATION" for j in range(max(0, i - 3), i)):
                out[i] = (token, "RESULT")
            if i > 1 and tagged[i - 1][1] == "RELATION" and any(
                    tagged[j][1] == "MOTION" for j in range(max(0, i - 3), i - 1)):
                out[i] = (token, "DESTINATION")
        return out

    def tag_text(self, text: str) -> List[Tuple[str, str]]:
        tagged: List[Tuple[str, str]] = []
        for i, token in enumerate(text.split()):
            tagged.append((token, self._initial_role(token.lower().strip(",.!?;:"), i, tagged)))
        return [(t, self.mapping.get(r, "OTHER")) for t, r in self._adjust(tagged)]

    def tag_tokens(self, tokens: List[str]) -> List[Tuple[str, str]]:
        return self.tag_text(" ".join(tokens))



# ---------------------------------------------------------------------------
# Label sources: ABSynth annotations, spaCy, TRACE rules
# ---------------------------------------------------------------------------

LABEL_SOURCES = ("absynth", "spacy", "trace")

ABSYNTH_ROLE_CATEGORIES = {
    "basic": {"AGENT": 0, "PATIENT": 1, "ACTION": 2, "LOCATION": 3, "RELATION": 4, "OTHER": 5},
    "detailed": {"AGENT": 0, "EXPERIENCER": 1, "PATIENT": 2, "THEME": 3, "GOAL": 4, "SOURCE": 5, "LOCATION": 6,
                 "INSTRUMENT": 7, "TIME": 8, "ACTION": 9, "RELATION": 10, "OTHER": 11},
}
# Detailed ABSynth role -> basic category.
ABSYNTH_ROLE_BASIC = {"AGENT": "AGENT", "EXPERIENCER": "AGENT", "PATIENT": "PATIENT", "THEME": "PATIENT",
                      "GOAL": "LOCATION", "SOURCE": "LOCATION", "LOCATION": "LOCATION", "INSTRUMENT": "OTHER",
                      "TIME": "OTHER", "ACTION": "ACTION", "RELATION": "RELATION", "OTHER": "OTHER"}

_UPOS = ("ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN", "NUM", "PART", "PRON", "PROPN", "PUNCT",
         "SCONJ", "SYM", "VERB", "X")
SPACY_POS_CATEGORIES = {"basic": POS_CATEGORIES["basic"], "detailed": {t: i for i, t in enumerate(_UPOS)}}
# Universal part of speech -> basic category.
UPOS_BASIC = {"NOUN": "NOUN", "PROPN": "NOUN", "PRON": "NOUN", "VERB": "VERB", "AUX": "VERB", "ADJ": "ADJ",
              "ADV": "ADV", "ADP": "PREP", "CCONJ": "CONJ", "SCONJ": "CONJ"}


def _spacy_role_categories(granularity: str) -> Dict[str, int]:
    from components_analysis.labellers import LINGUISTIC_ROLES, LINGUISTIC_ROLES_DETAILED
    roles = LINGUISTIC_ROLES if granularity == "basic" else LINGUISTIC_ROLES_DETAILED
    return {r.upper(): i for i, r in enumerate(roles)}


def label_categories(kind: str, source: str = "absynth", granularity: str = "basic") -> Dict[str, int]:
    """{category: index} of the probe labels of a kind ('pos' or 'semantic'), source and granularity."""
    if source not in LABEL_SOURCES:
        raise ValueError(f"label source must be one of {LABEL_SOURCES}, got {source!r}")
    if granularity not in ("basic", "detailed"):
        raise ValueError(f"granularity must be 'basic' or 'detailed', got {granularity!r}")
    if kind == "pos":
        return SPACY_POS_CATEGORIES[granularity] if source == "spacy" else POS_CATEGORIES[granularity]
    if source == "spacy":
        return _spacy_role_categories(granularity)
    return ABSYNTH_ROLE_CATEGORIES[granularity] if source == "absynth" else SEMANTIC_CATEGORIES[granularity]


# ABSynth annotations: sentence -> one role per word, and word -> role counts.
_ABSYNTH_SENTENCES: Dict[str, List[str]] = {}
_ABSYNTH_LEXICON: Dict[str, Counter] = defaultdict(Counter)
_SPECIAL = re.compile(r"\[[A-Z]+\]")
_ABSYNTH_MAX_LEN = 0


def register_absynth_corpus(corpus: List[Dict]):
    """Record the semantic roles of every annotated sentence of an ABSynth corpus."""
    global _ABSYNTH_MAX_LEN
    for item in corpus:
        sentence = item.get("sentence")
        args = item.get("semantic_roles")
        if not sentence or not isinstance(args, dict):
            continue
        words = sentence.split()
        roles = ["OTHER"] * len(words)
        for arg in args.values():
            pos, role = arg.get("position"), str(arg.get("role", "")).upper()
            if isinstance(pos, int) and 0 <= pos < len(words) and words[pos] == arg.get("word"):
                roles[pos] = role
        _ABSYNTH_SENTENCES[" ".join(words)] = roles
        _ABSYNTH_MAX_LEN = max(_ABSYNTH_MAX_LEN, len(words))
        for w, r in zip(words, roles):
            if r != "OTHER":
                _ABSYNTH_LEXICON[w][r] += 1


class ABSynthPOSTagger(POSTagger):
    """Parts of speech from the word class in each ABSynth word's name."""

    def __init__(self, granularity: str = "basic"):
        super().__init__(granularity, use_nltk_fallback=False)


class ABSynthRoleTagger:
    """Semantic roles from the annotations of the registered ABSynth corpora."""

    def __init__(self, granularity: str = "basic"):
        self.granularity = granularity
        self.pos = POSTagger("detailed", use_nltk_fallback=False)

    def _word_role(self, word: str) -> str:
        raw = self.pos.raw_tag(word)
        if raw.endswith("VERB"):
            return "ACTION"
        if raw == "PREP":
            return "RELATION"
        counts = _ABSYNTH_LEXICON.get(word.strip(",.!?;:()\"'"))
        return counts.most_common(1)[0][0] if counts else "OTHER"

    def tag_text(self, text: str) -> List[Tuple[str, str]]:
        """Roles of the words of text: the annotated roles of every corpus sentence found in it
        (longest match first, e.g. the sentence before a logical form), the most frequent
        corpus role of any other word."""
        words = _SPECIAL.sub(" ", text).split()
        roles: List[Optional[str]] = [None] * len(words)
        i = 0
        while i < len(words):
            for j in range(min(len(words), i + _ABSYNTH_MAX_LEN), i, -1):
                gold = _ABSYNTH_SENTENCES.get(" ".join(words[i:j]))
                if gold is not None:
                    roles[i:j] = gold
                    i = j
                    break
            else:
                i += 1
        out = []
        for w, role in zip(words, roles):
            role = role if role not in (None, "OTHER") else self._word_role(w)
            out.append((w, role if self.granularity == "detailed" else ABSYNTH_ROLE_BASIC.get(role, "OTHER")))
        return out

    def tag_tokens(self, tokens: List[str]) -> List[Tuple[str, str]]:
        return self.tag_text(" ".join(tokens))


def _words(text: str) -> List[Tuple[int, int, str]]:
    return [(m.start(), m.end(), m.group()) for m in re.finditer(r"\S+", text)]


class SpacyPOSTagger:
    """Universal parts of speech from spaCy, one per whitespace word (its first spaCy token)."""

    def __init__(self, granularity: str = "basic"):
        from components_analysis.labellers import _spacy
        self.nlp = _spacy()
        if self.nlp is None:
            raise ImportError("the 'spacy' label source needs spaCy and en_core_web_sm")
        self.granularity = granularity

    def tag_text(self, text: str) -> List[Tuple[str, str]]:
        text = _SPECIAL.sub(" ", text)
        doc = self.nlp(text)
        out = []
        for start, end, word in _words(text):
            tok = next((t for t in doc if start <= t.idx < end), None)
            upos = tok.pos_ if tok is not None else "X"
            out.append((word, upos if self.granularity == "detailed" else UPOS_BASIC.get(upos, "OTHER")))
        return out

    def tag_tokens(self, tokens: List[str]) -> List[Tuple[str, str]]:
        return self.tag_text(" ".join(tokens))


class SpacyRoleTagger:
    """The shared token roles of components_analysis (spaCy dependencies), one per whitespace word."""

    def __init__(self, granularity: str = "basic"):
        from components_analysis.labellers import get_linguistic_labeller
        _, self.labeller = get_linguistic_labeller("simple" if granularity == "basic" else "detailed")
        self.granularity = granularity

    def tag_text(self, text: str) -> List[Tuple[str, str]]:
        text = " ".join(_SPECIAL.sub(" ", text).split())
        words = [w for _, _, w in _words(text)]
        return [(w, r.upper()) for w, r in zip(words, self.labeller(text, words, None))]

    def tag_tokens(self, tokens: List[str]) -> List[Tuple[str, str]]:
        return self.tag_text(" ".join(tokens))


def get_tagger(kind: str, source: str = "absynth", granularity: str = "basic"):
    """A tagger with tag_text(text) -> [(word, category)] for a kind ('pos' or 'semantic') and source."""
    label_categories(kind, source, granularity)   # validates the arguments
    if source == "trace":
        return POSTagger(granularity) if kind == "pos" else SemanticTagger(granularity)
    if source == "absynth":
        return ABSynthPOSTagger(granularity) if kind == "pos" else ABSynthRoleTagger(granularity)
    return SpacyPOSTagger(granularity) if kind == "pos" else SpacyRoleTagger(granularity)
