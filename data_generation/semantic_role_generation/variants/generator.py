"""Semantic-role prompt variants built from a mined role lexicon.

Example:
    import spacy
    gen = RoleVariantGenerator(RoleVariantConfig())
    pools = gen.generate("Goal", spacy.load("en_core_web_sm"))
    pools["v1"].loc[0, "clean"]
"""

import random
from typing import Dict

import pandas as pd

from .config import RoleVariantConfig
from .frames import role_frames
from .mining import DETERMINERS, load_source_pool, mine_role_lexicon

VARIANT_COLUMNS = ["clean", "corrupted", "target_word", "incorrect_word", "foil_word2",
                   "target_role", "base_id", "variant", "transform"]


class RoleVariantGenerator:
    """Builds new role prompts in three frames around validated scaffold pairs.

    Each row samples one binding (clean scaffold, corrupt scaffold, target,
    foils) mined from the source pool and fills a frame with a sampled agent,
    verb and theme; the corrupted prompt swaps the scaffold only.
    """

    def __init__(self, config: RoleVariantConfig = None):
        self.config = config or RoleVariantConfig()

    def lexicon(self, role: str, nlp) -> dict:
        cfg = self.config
        return mine_role_lexicon(load_source_pool(role, cfg.source_dirs, cfg.split), nlp)

    def generate(self, role: str, nlp) -> Dict[str, pd.DataFrame]:
        cfg = self.config
        rng = random.Random(cfg.seed + cfg.role_seed_offsets.get(role, 0))
        lex = self.lexicon(role, nlp)
        if not lex["agents"] or not lex["fillers"] or not lex["prep_pairs"]:
            print(f"  {role}: source lexicon too sparse, skipped")
            return {}

        out = {}
        # One generator drives every frame of the role, in frame order.
        for vkey, frame_name, uses_agent, build in role_frames(role, lex, rng):
            rows, seen, agents_used = [], set(), []
            attempts = 0
            while len(rows) < cfg.n_rows and attempts < cfg.n_rows * cfg.patience:
                attempts += 1
                b = rng.choice(lex["bindings"])
                agent = rng.choice(lex["agents"])
                verb = rng.choice(lex["verbs"])
                theme = rng.choice(lex["themes"]) if lex["themes"] else ""
                built = build(agent, verb, theme, b)
                if built is None or built[0] == built[1]:
                    continue
                clean, corrupted = built
                if (clean, b["target"]) in seen:
                    continue
                seen.add((clean, b["target"]))
                agents_used.append(agent)
                rows.append({
                    "clean": clean, "corrupted": corrupted,
                    "target_word": b["target"], "incorrect_word": b["foil"],
                    "foil_word2": b["foil2"], "target_role": role,
                    "base_id": f"{role.lower()}_{len(rows):05d}",
                    "variant": vkey, "transform": frame_name,
                })
            df = pd.DataFrame(rows, columns=VARIANT_COLUMNS)
            if cfg.drop_determiner_agents and uses_agent and len(df):
                keep = [a not in DETERMINERS for a in agents_used]
                df = df[keep].reset_index(drop=True)
            out[vkey] = df
        return out
