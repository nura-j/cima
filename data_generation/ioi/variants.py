"""IOI prompt variants: three syntactic framings of the same BABA task.

Each variant fills one template with the same shuffled name pairs, so a
circuit can be discovered per framing and pooled across framings. The output
is model-independent text; single-token and behaviour checks are applied per
model afterwards (data_generation.filtering.variants).

Example:
    gen = IOIVariantGenerator(IOIVariantConfig())
    pools = gen.generate()          # {"v1": DataFrame, "v2": ..., "v3": ...}
    pools["v1"].loc[0, "clean"]
    # 'Afterwards, Rachel and Linda went to the office. Rachel decided to give a ball to'
"""

import itertools
import random
from typing import Dict

import pandas as pd

from .config import IOIVariantConfig

VARIANT_COLUMNS = ["clean", "corrupted", "target_word", "incorrect_word",
                   "target_role", "base_id", "variant", "transform"]


class IOIVariantGenerator:
    """Builds clean prompts ending before the indirect object B.

    clean:     "Afterwards, {A} and {B} went to the {place}. {A} decided to give a {obj} to"
    corrupted: the second mention of A is replaced by a foil name C
    target = B (indirect object), incorrect = A (subject).
    """

    def __init__(self, config: IOIVariantConfig = None):
        self.config = config or IOIVariantConfig()

    def generate(self) -> Dict[str, pd.DataFrame]:
        cfg = self.config
        rng = random.Random(cfg.seed)
        combos = list(itertools.permutations(cfg.names, 2))
        rng.shuffle(combos)
        out = {}
        # One generator is shared by every variant, so the order of variants
        # and of draws within a row fixes the output.
        for vkey, (name, template) in cfg.templates.items():
            rows = []
            for i, (a, b) in enumerate(combos[:cfg.n_rows]):
                place = rng.choice(cfg.places)
                obj = rng.choice(cfg.objects)
                c = rng.choice([n for n in cfg.foil_names if n not in (a, b)])
                clean = template.format(A=a, B=b, place=place, obj=obj)
                rows.append({
                    "clean": clean,
                    "corrupted": self._replace_second(clean, a, c),
                    "target_word": b,
                    "incorrect_word": a,
                    "target_role": "IOI",
                    "base_id": f"ioi_{i:04d}",
                    "variant": vkey,
                    "transform": name,
                })
            out[vkey] = pd.DataFrame(rows, columns=VARIANT_COLUMNS)
        return out

    @staticmethod
    def _replace_second(text: str, name: str, new_name: str) -> str:
        """Replace the second occurrence of `name` (the subject of the giving clause)."""
        first = text.find(name)
        second = text.find(name, first + len(name))
        return text[:second] + new_name + text[second + len(name):]
