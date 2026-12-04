"""Token-role labellers for the attention profiles.

A labeller maps (prompt, token strings, row) to one role per token. Two kinds:

- the linguistic labeller assigns roles shared by all tasks, at two levels:
  'simple' (subject, object, verb, function, entity, other), used to compare
  circuits across tasks, and 'detailed', which splits each simple role into
  subtypes and collapses back to it exactly;
- one task labeller per task family assigns roles specific to that task
  (role filler and scaffold for semantic roles, the indirect object and
  the two subject mentions for IOI, the two numbers for greater-than, the head noun and the
  attractor for subject-verb agreement, the queried entity and the solved
  example for factual recall).

spaCy (en_core_web_sm) parses the prompt; word roles are aligned to model
tokens through character offsets. Without spaCy the linguistic labeller falls
back to function-word detection and capitalisation, and the task labellers
keep their pattern-based roles.
"""

import re
from functools import lru_cache
from typing import Callable, Dict, List, Optional, Tuple

Labeller = Callable[[str, List[str], Optional[Dict]], List[str]]

LINGUISTIC_LEVELS = ("simple", "detailed")

LINGUISTIC_ROLES = ("subject", "object", "verb", "function", "entity", "other")

LINGUISTIC_ROLES_DETAILED = (
    "subject_agent",        # subject of an action verb
    "subject_experiencer",  # subject of a stative verb, a copula or an adjective
    "object_patient",       # direct object
    "object_theme",         # object of a preposition, indirect object
    "verb_action",
    "verb_stative",         # be, have, last, remain, seem, know, ...
    "function_prep",        # prepositions
    "function_det",         # determiners
    "function_aux",         # auxiliaries
    "function_conj",        # coordinating and subordinating conjunctions
    "function_other",       # particles and other function words (to, not, that, so)
    "entity",
    "other",
)

# Detailed role -> simple role.
SIMPLE_ROLE = {r: r.split("_")[0] for r in LINGUISTIC_ROLES_DETAILED}
SIMPLE_ROLE.update({r: r for r in LINGUISTIC_ROLES})

STATIVE_LEMMAS = {"be", "have", "last", "remain", "stay", "seem", "appear", "exist",
                  "know", "believe", "want", "like", "love", "hate", "own", "belong"}

FUNCTION_WORDS = {
    "the", "a", "an", "to", "from", "in", "at", "on", "of", "for",
    "with", "by", "and", "or", "but", "that", "this", "is", "was",
    "were", "are", "been", "being", "have", "has", "had", "do", "does",
    "did", "will", "would", "could", "should", "may", "might", "shall",
    "not", "no", "nor", "into", "through", "near", "inside", "about",
    "than", "then", "so", "if", "as", "up", "out", "off", "over",
}


@lru_cache(maxsize=1)
def _spacy():
    """The spaCy pipeline, loaded once; None when spaCy or the model is missing."""
    try:
        import spacy
        return spacy.load("en_core_web_sm")
    except (ImportError, OSError):
        return None


def _clean(token_str: str) -> str:
    return token_str.replace("Ġ", " ").replace("▁", " ").lstrip()


def _token_starts(text: str, token_strs: List[str]) -> List[Tuple[int, int]]:
    """(start, end) character span of each token in text, searched left to right.
    A token not found in the text (e.g. BOS) gets an empty span at the current
    position and does not move it."""
    spans, pos = [], 0
    for tok in token_strs:
        clean = _clean(tok)
        idx = text.find(clean, pos) if clean else -1
        if idx == -1:
            spans.append((pos, pos))
            continue
        spans.append((idx, idx + len(clean)))
        pos = idx + len(clean)
    return spans


def mark_span(text: str, start: int, end: int, role: str, token_strs: List[str], roles: List[str]):
    """Set the role of every token overlapping the characters [start, end)."""
    for i, (s, e) in enumerate(_token_starts(text, token_strs)):
        if s < e and s < end and e > start:
            roles[i] = role


def align_word_roles(text: str, doc, word_roles: List[str], token_strs: List[str]) -> List[str]:
    """Role of each token: the role of the word covering the token's first character."""
    char_roles = ["other"] * len(text)
    for word, role in zip(doc, word_roles):
        for i in range(word.idx, min(word.idx + len(word.text), len(text))):
            char_roles[i] = role
    if not char_roles:
        return ["other"] * len(token_strs)
    return [char_roles[min(s, len(char_roles) - 1)] if e > s else "other"
            for s, e in _token_starts(text, token_strs)]


# ---------------------------------------------------------------------------
# Linguistic roles
# ---------------------------------------------------------------------------

def _word_role(word) -> str:
    if word.dep_ in ("nsubj", "nsubjpass"):
        return "subject"
    if word.dep_ in ("dobj", "pobj", "iobj", "dative"):
        return "object"
    if word.pos_ == "VERB":
        return "verb"
    if word.ent_type_:
        return "entity"
    if word.text.lower() in FUNCTION_WORDS or word.pos_ in ("DET", "ADP", "CCONJ", "SCONJ", "AUX", "PART"):
        return "function"
    return "other"


def _detailed_role(word) -> str:
    simple = _word_role(word)
    if simple == "subject":
        head = word.head
        stative = (head.lemma_.lower() in STATIVE_LEMMAS or head.pos_ in ("ADJ", "AUX")
                   or any(c.dep_ in ("acomp", "attr") for c in head.children))
        return "subject_experiencer" if stative else "subject_agent"
    if simple == "object":
        return "object_patient" if word.dep_ == "dobj" else "object_theme"
    if simple == "verb":
        return "verb_stative" if word.lemma_.lower() in STATIVE_LEMMAS else "verb_action"
    if simple == "function":
        return {"ADP": "function_prep", "DET": "function_det", "AUX": "function_aux",
                "CCONJ": "function_conj", "SCONJ": "function_conj"}.get(word.pos_, "function_other")
    return simple


_DETS = {"the", "a", "an", "this", "that"}
_AUX = {"is", "was", "were", "are", "been", "being", "have", "has", "had", "do", "does", "did",
        "will", "would", "could", "should", "may", "might", "shall"}
_CONJ = {"and", "or", "but", "nor", "if", "than", "so"}
_PREPS = {"to", "from", "in", "at", "on", "of", "for", "with", "by", "into", "through",
          "near", "inside", "about", "up", "out", "off", "over", "as"}


def heuristic_linguistic(token_strs: List[str], level: str = "simple") -> List[str]:
    """Function words, capitalised tokens as entities, everything else other."""
    roles = []
    for tok in token_strs:
        clean = tok.replace("Ġ", "").replace("▁", "").strip()
        low = clean.lower()
        if low in FUNCTION_WORDS:
            if level == "simple":
                roles.append("function")
            else:
                roles.append("function_det" if low in _DETS else "function_aux" if low in _AUX
                             else "function_conj" if low in _CONJ else "function_prep" if low in _PREPS
                             else "function_other")
        elif clean and clean[0].isupper():
            roles.append("entity")
        else:
            roles.append("other")
    return roles


def linguistic_labeller(text: str, token_strs: List[str], meta: Optional[Dict] = None) -> List[str]:
    """Simple shared roles: subject, object, verb, function, entity, other."""
    nlp = _spacy()
    if nlp is None:
        return heuristic_linguistic(token_strs)
    doc = nlp(text)
    return align_word_roles(text, doc, [_word_role(w) for w in doc], token_strs)


def detailed_linguistic_labeller(text: str, token_strs: List[str],
                                 meta: Optional[Dict] = None) -> List[str]:
    """Detailed shared roles (LINGUISTIC_ROLES_DETAILED); SIMPLE_ROLE maps each
    token's role to the role linguistic_labeller gives it."""
    nlp = _spacy()
    if nlp is None:
        return heuristic_linguistic(token_strs, "detailed")
    doc = nlp(text)
    return align_word_roles(text, doc, [_detailed_role(w) for w in doc], token_strs)


def get_linguistic_labeller(level: str = "simple") -> Tuple[tuple, Labeller]:
    """(roles, labeller) for the 'simple' or 'detailed' shared roles."""
    if level == "simple":
        return LINGUISTIC_ROLES, linguistic_labeller
    if level == "detailed":
        return LINGUISTIC_ROLES_DETAILED, detailed_linguistic_labeller
    raise ValueError(f"level must be one of {LINGUISTIC_LEVELS}")


def to_simple_profile(profile: Dict[str, float]) -> Dict[str, float]:
    """Sum a detailed profile into the simple roles (a simple profile is unchanged)."""
    out = {r: 0.0 for r in LINGUISTIC_ROLES}
    for role, w in profile.items():
        out[SIMPLE_ROLE.get(role, "other")] += w
    return out


# ---------------------------------------------------------------------------
# Semantic-role binding
# ---------------------------------------------------------------------------

SEMROLE_TASK_ROLES = ("role_filler", "scaffold_prep", "scaffold_det", "predicate_verb",
                      "agent", "theme", "modifier", "other")
SCAFFOLD_PREPS = {"in", "at", "near", "inside", "to", "for", "from", "with",
                  "using", "about", "of", "through", "into", "on"}
SCAFFOLD_PHRASES = {"in the", "at the", "near the", "inside the", "to the", "for the",
                    "from the", "with a", "with the", "using a", "about the", "of the",
                    "through the", "into the", "at", "on"}


def semrole_labeller(text: str, token_strs: List[str], meta: Optional[Dict] = None) -> List[str]:
    """Scaffold preposition and determiner, role filler (meta['target_word']),
    predicate verb, agent, theme and modifiers."""
    roles = ["other"] * len(token_strs)
    lower = text.lower()
    for phrase in SCAFFOLD_PHRASES:
        idx = lower.rfind(phrase)
        if idx == -1:
            continue
        pos = idx
        for part in phrase.split():
            p = lower.find(part, pos)
            if p == -1:
                continue
            if part in SCAFFOLD_PREPS:
                mark_span(text, p, p + len(part), "scaffold_prep", token_strs, roles)
            elif part in ("the", "a", "an"):
                mark_span(text, p, p + len(part), "scaffold_det", token_strs, roles)
            pos = p + len(part)

    target = str((meta or {}).get("target_word", "") or "")
    if target:
        idx = text.rfind(target)
        if idx != -1:
            mark_span(text, idx, idx + len(target), "role_filler", token_strs, roles)

    nlp = _spacy()
    if nlp is not None:
        # The parse labels the rest of the sentence; it does not overwrite the
        # scaffold tokens (spaCy can tag the 'using' of 'using a' as a verb).
        starts = _token_starts(text, token_strs)
        scaffold = [(s, e) for (s, e), r in zip(starts, roles) if s < e and r in ("scaffold_prep", "scaffold_det")]
        for w in nlp(text):
            span = (w.idx, w.idx + len(w.text))
            if any(s < span[1] and e > span[0] for s, e in scaffold):
                continue
            if w.pos_ == "VERB":
                mark_span(text, *span, "predicate_verb", token_strs, roles)
            elif w.dep_ in ("nsubj", "nsubjpass"):
                mark_span(text, *span, "agent", token_strs, roles)
            elif w.dep_ == "dobj":
                mark_span(text, *span, "theme", token_strs, roles)
            elif w.pos_ in ("ADJ", "ADV") and w.dep_ in ("amod", "advmod"):
                mark_span(text, *span, "modifier", token_strs, roles)
    return roles


# ---------------------------------------------------------------------------
# IOI
# ---------------------------------------------------------------------------

IOI_TASK_ROLES = ("io_name", "s1_name", "s2_name", "end_to", "context_verb", "other")


def ioi_labeller(text: str, token_strs: List[str], meta: Optional[Dict] = None) -> List[str]:
    """The indirect object (meta['target_word']), the first and the repeated
    mention of the subject (meta['incorrect_word']), the final 'to' and the
    root verb, in the terms of Wang et al. (2023): IO, S1, S2 and END."""
    roles = ["other"] * len(token_strs)
    meta = meta or {}
    io = str(meta.get("target_word", "") or "").strip()
    subject = str(meta.get("incorrect_word", "") or "").strip()
    word = lambda w: re.finditer(r"(?<!\w)" + re.escape(w) + r"(?!\w)", text)
    if io:
        for m in word(io):
            mark_span(text, m.start(), m.end(), "io_name", token_strs, roles)
    if subject:
        for m, role in zip(word(subject), ("s1_name", "s2_name")):
            mark_span(text, m.start(), m.end(), role, token_strs, roles)
    m = re.search(r"\bto\s*$", text)
    if m:
        mark_span(text, m.start(), m.end(), "end_to", token_strs, roles)
    nlp = _spacy()
    if nlp is not None:
        for w in nlp(text):
            if w.pos_ == "VERB" and w.dep_ == "ROOT":
                mark_span(text, w.idx, w.idx + len(w.text), "context_verb", token_strs, roles)
    return roles


# ---------------------------------------------------------------------------
# Greater-than
# ---------------------------------------------------------------------------

GT_TASK_ROLES = ("first_number", "second_number", "comparison_from", "comparison_to",
                 "year_marker", "subject_noun", "predicate_verb", "other")


def gt_labeller(text: str, token_strs: List[str], meta: Optional[Dict] = None) -> List[str]:
    """The start year, the final two-digit prefix, 'from' / 'to', 'the year',
    the subject noun and the root verb."""
    roles = ["other"] * len(token_strs)
    years = list(re.finditer(r"\b1[0-9]{3}\b", text))
    if years:
        mark_span(text, years[0].start(), years[0].end(), "first_number", token_strs, roles)
    m = re.search(r"the year (\d{2})$", text)
    if m:
        mark_span(text, m.start(1), m.end(1), "second_number", token_strs, roles)
    for pattern, role in ((r"\bfrom\b", "comparison_from"), (r"\bto\b", "comparison_to")):
        m = re.search(pattern, text)
        if m:
            mark_span(text, m.start(), m.end(), role, token_strs, roles)
    for m in re.finditer(r"\bthe year\b", text):
        mark_span(text, m.start(), m.end(), "year_marker", token_strs, roles)
    nlp = _spacy()
    if nlp is not None:
        for w in nlp(text):
            if w.dep_ in ("nsubj", "nsubjpass"):
                mark_span(text, w.idx, w.idx + len(w.text), "subject_noun", token_strs, roles)
            elif w.pos_ == "VERB" and w.dep_ == "ROOT":
                mark_span(text, w.idx, w.idx + len(w.text), "predicate_verb", token_strs, roles)
    return roles


# ---------------------------------------------------------------------------
# Subject-verb agreement
# ---------------------------------------------------------------------------

SVA_TASK_ROLES = ("subject_det", "head_noun", "connector", "clause_verb", "attractor", "other")
SVA_DETERMINERS = {"the", "a", "an", "this", "these", "that", "those", "some", "every", "all",
                   "each", "most", "many", "few", "several", "no"}
SVA_PREPOSITIONS = {"of", "about", "by", "from", "with", "to", "for", "on", "in"}
SVA_RELATIVE_PRONOUNS = {"who", "that", "which", "whom"}


def sva_labeller(text: str, token_strs: List[str], meta: Optional[Dict] = None) -> List[str]:
    """Subject determiner and head noun, the preposition or relative pronoun
    after it, the relative clause's verb and the attractor noun phrase.

    The head noun is the first non-determiner word that differs from the
    corrupted prompt (meta['corrupted']); without it, the word before the
    first preposition or relative pronoun, or the last word."""
    roles = ["other"] * len(token_strs)
    words = [(m.start(), m.end(), m.group()) for m in re.finditer(r"\S+", text)]
    if not words:
        return roles
    lower = [w.lower() for _, _, w in words]
    other = str((meta or {}).get("corrupted", "") or "").split()
    changed = ([a != b for a, b in zip(lower, (w.lower() for w in other))]
               if len(other) == len(words) else [False] * len(words))

    connectors = SVA_PREPOSITIONS | SVA_RELATIVE_PRONOUNS
    head = next((i for i, w in enumerate(lower) if changed[i] and w not in SVA_DETERMINERS), None)
    if head is None:
        first = next((i for i, w in enumerate(lower) if i > 0 and w in connectors), None)
        head = first - 1 if first is not None else len(words) - 1
    conn = next((i for i in range(head + 1, len(words)) if lower[i] in connectors), None)

    def mark(i, role):
        mark_span(text, words[i][0], words[i][1], role, token_strs, roles)

    for i in range(head):
        if lower[i] in SVA_DETERMINERS:
            mark(i, "subject_det")
    mark(head, "head_noun")
    if conn is None:
        return roles
    mark(conn, "connector")
    last = len(words) - 1
    if last > conn:
        attractor_start = last - 1 if last - 1 > conn and lower[last - 1] in SVA_DETERMINERS else last
        for i in range(attractor_start, last + 1):
            mark(i, "attractor")
        if lower[conn] in SVA_RELATIVE_PRONOUNS:
            for i in range(conn + 1, attractor_start):
                if lower[i] not in SVA_PREPOSITIONS:
                    mark(i, "clause_verb")
    return roles


# ---------------------------------------------------------------------------
# Factual recall
# ---------------------------------------------------------------------------

FACTUAL_TASK_ROLES = ("query_entity", "relation", "example_entity", "example_value",
                      "attribute", "other")


def _changed_span(a: str, b: str) -> Optional[Tuple[int, int]]:
    """Character span of a that differs from b (common prefix and suffix removed)."""
    if not b or a == b:
        return None
    start = 0
    while start < min(len(a), len(b)) and a[start] == b[start]:
        start += 1
    end = 0
    while end < min(len(a), len(b)) - start and a[-1 - end] == b[-1 - end]:
        end += 1
    return start, len(a) - end


def factual_labeller(text: str, token_strs: List[str], meta: Optional[Dict] = None) -> List[str]:
    """The queried entity (the span that differs from meta['corrupted']), the
    relation after it, the solved example's entity and value, and mentions of
    the attribute (meta['target_role'], e.g. 'Country').

    The example is found through the relation: the text after the queried
    entity (' is in', '", "country": "') also follows the example's entity in
    the solved example, and is followed by its value."""
    roles = ["other"] * len(token_strs)
    meta = meta or {}
    attribute = str(meta.get("target_role", "") or "").lower()
    span = _changed_span(text, str(meta.get("corrupted", "") or ""))
    if span is None:
        return roles
    q_start, q_end = span
    # Extend to whole words: the two cities can share their first or last letters.
    while q_start > 0 and text[q_start - 1].isalnum():
        q_start -= 1
    while q_end < len(text) and text[q_end].isalnum():
        q_end += 1
    prefix, relation = text[:q_start], text[q_end:]

    if attribute:
        for m in re.finditer(r"(?<!\w)" + re.escape(attribute) + r"(?!\w)", prefix, flags=re.I):
            mark_span(text, m.start(), m.end(), "attribute", token_strs, roles)
    key = relation.strip() if '"' not in relation else relation
    i = prefix.rfind(key) if key else -1
    if i > 0:
        def after_boundary(end: int) -> int:
            found = [j + len(sep) for sep in (": ", ". ", '"') if (j := prefix.rfind(sep, 0, end)) != -1]
            return max(found, default=0)

        e_start = after_boundary(i)
        while e_start < i and text[e_start] == " ":
            e_start += 1
        # The words before the queried entity ("People in ") also open the example.
        context = prefix[after_boundary(len(prefix)):].lstrip()
        if context and text.startswith(context, e_start):
            e_start += len(context)
        if e_start < i:
            mark_span(text, e_start, i, "example_entity", token_strs, roles)
        v_start = i + len(key)
        while v_start < len(prefix) and text[v_start] == " ":
            v_start += 1
        v_end = min([j for j in (prefix.find(".", v_start), prefix.find('"', v_start)) if j != -1]
                    or [len(prefix)])
        if v_start < v_end:
            mark_span(text, v_start, v_end, "example_value", token_strs, roles)
    mark_span(text, q_start, q_end, "query_entity", token_strs, roles)
    if relation.strip():
        mark_span(text, q_end, len(text), "relation", token_strs, roles)
    return roles


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

TASK_LABELLERS: Dict[str, Tuple[tuple, Labeller]] = {
    "SemanticRoles": (SEMROLE_TASK_ROLES, semrole_labeller),
    "IOI": (IOI_TASK_ROLES, ioi_labeller),
    "GreaterThan": (GT_TASK_ROLES, gt_labeller),
    "SVA": (SVA_TASK_ROLES, sva_labeller),
    "Factual": (FACTUAL_TASK_ROLES, factual_labeller),
}


def get_task_labeller(task_family: str) -> Tuple[Optional[tuple], Optional[Labeller]]:
    """(roles, labeller) of a task family; (None, None) if the family has none."""
    return TASK_LABELLERS.get(task_family, (None, None))


def register_task_labeller(task_family: str, roles: tuple, labeller: Labeller):
    """Add a labeller for a new task family. roles should end with 'other'."""
    TASK_LABELLERS[task_family] = (tuple(roles), labeller)
