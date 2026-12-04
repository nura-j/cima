"""Mine a role's lexicon from filtered role-cross pairs."""

import os
from typing import Dict, List

import pandas as pd

SOURCE_COLUMNS = ["clean", "corrupted", "target_word", "incorrect_word", "target_role"]
DETERMINERS = ("a", "an", "the")


def load_source_pool(role: str, source_dirs: List[str], split: str = "both_correct") -> pd.DataFrame:
    """Union of a role's filtered pairs across source folders, deduplicated by clean text."""
    frames = []
    for base in source_dirs:
        path = os.path.join(base, role, split, "prompts.csv")
        if os.path.isfile(path):
            df = pd.read_csv(path)
            cols = SOURCE_COLUMNS + (["foil_pool"] if "foil_pool" in df.columns else [])
            frames.append(df[cols])
    if not frames:
        return pd.DataFrame()
    pool = pd.concat(frames, ignore_index=True)
    pool = pool.drop_duplicates(subset=["clean", "target_word"])
    # A pair whose corruption equals the clean prompt carries no contrast.
    return pool[pool["clean"] != pool["corrupted"]].reset_index(drop=True)


def split_ending(text: str):
    """(preposition, determiner) of a prompt ending '... PREP [the|a|an]'."""
    words = str(text).split()
    if not words:
        return "", ""
    if words[-1].lower() in DETERMINERS:
        return (words[-2] if len(words) >= 2 else ""), words[-1]
    return words[-1], ""


def mine_role_lexicon(pool: pd.DataFrame, nlp) -> Dict:
    """Extract agents (subjects), verbs (roots), themes (direct objects), the
    validated (clean scaffold, corrupt scaffold, target, foils) bindings,
    fillers and foils from a role's source pool.
    """
    agents, verbs, themes = set(), set(), set()
    prep_pairs = {}
    fillers, foils = set(), set()
    bindings = []

    for _, r in pool.iterrows():
        clean = str(r["clean"])
        prep_c, det_c = split_ending(clean)
        prep_x, det_x = split_ending(str(r["corrupted"]))
        if not prep_c or not prep_x or prep_c == prep_x:
            continue
        doc = nlp(clean)
        subj = [t.text for t in doc if t.dep_ in ("nsubj", "nsubjpass")]
        root = [t.text for t in doc if t.dep_ == "ROOT"]
        dobj = [t.text for t in doc if t.dep_ == "dobj" and t.text.lower() not in DETERMINERS]
        if not subj or not root:
            continue
        agents.add(subj[0].lower())
        verbs.add(root[0].lower())
        if dobj:
            themes.add(dobj[0].lower())
        prep_pairs.setdefault((prep_c, det_c), set()).add((prep_x, det_x))
        fillers.add(str(r["target_word"]))
        foils.add(str(r["incorrect_word"]))
        foil2 = (str(r["foil_pool"]).strip()
                 if "foil_pool" in r and str(r.get("foil_pool", "")).strip() else "")
        if foil2:
            foils.add(foil2)
        # The scaffold pair licenses this target against these foils
        # (e.g. Time: "on" -> Friday against "at" -> midnight).
        bindings.append({
            "prep_c": prep_c, "det_c": det_c, "prep_x": prep_x, "det_x": det_x,
            "target": str(r["target_word"]), "foil": str(r["incorrect_word"]), "foil2": foil2,
        })

    seen, unique = set(), []
    for b in bindings:
        key = tuple(b.values())
        if key not in seen:
            seen.add(key)
            unique.append(b)

    return {
        "agents": sorted(agents), "verbs": sorted(verbs), "themes": sorted(themes),
        "prep_pairs": {k: sorted(v) for k, v in prep_pairs.items()},
        "fillers": sorted(fillers), "foils": sorted(foils - fillers),
        "bindings": unique,
    }
