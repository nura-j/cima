"""Factual recall prompt variants from the RAVEL city prompts of MIB.

MIB distributes RAVEL as rows of (template, city, attribute) with the city's
Country, Continent and Language. A pair is built from one template and two
cities whose values for the asked attribute differ:

    clean      the template with city A, e.g. "city to country: Paris is in France. Biu is in"
    corrupted  the same template with city B: "city to country: Paris is in France. Okha is in"
    target     A's value ("Nigeria"); foil: B's value ("Russia")
    target_role  the attribute ("Country")

The templates fall into three framings, one per prompt variant:

    v1  a sentence with one solved example    "city to country: Paris is in France. %s is in"
    v2  a JSON list with one solved example   '[{"city": "Rome", "country": "Italy"}, {"city": "%s", "country": "'
    v3  no example                            '[{"city": "%s", "country": "', "People in %s usually speak"

A few MIB templates fit none of these (truncated JSON fragments, an example
with other keys) and are left out, and so, by default, are values of more than
one word ("United States"), which cannot be single answer tokens. After a JSON template the answer follows a
quote, so it is written without a leading space; answer_space records this for
the filter. Cities and values are drawn with a fixed seed per attribute and
variant, by default uniformly over the attribute's values. The output is
model-independent text; token and behaviour checks are applied per model
afterwards (data_generation.filtering.variants).

Example:
    gen = FactualVariantGenerator(FactualVariantConfig())
    pools = gen.generate()          # {"factual_country": {"v1": DataFrame, ...}}
"""

import glob
import os
import random
import re
from collections import defaultdict
from typing import Dict, List, Optional

import pandas as pd

from .config import FRAMINGS, MIB_RAVEL_REPO, FactualVariantConfig

VARIANT_COLUMNS = ["clean", "corrupted", "target_word", "incorrect_word", "target_role",
                   "base_id", "variant", "transform", "answer_space", "template"]

_JSON_EXAMPLE = re.compile(r'^\[\{"city": "[^"%]+", "([a-z ]+)": "[^"]+"\}, \{"city": "%s", "\1": "$')
_JSON_NO_EXAMPLE = re.compile(r'^\[\{"city": "%s", "[a-z ]+": "$')
_SENTENCE_EXAMPLE = re.compile(r'^[^{}"]+\. [^{}"]*%s[^{}"]*$')
_SENTENCE = re.compile(r'^[^{}"]*%s[^{}"]*$')


def framing(template: str) -> Optional[str]:
    """The framing of a RAVEL template (see FRAMINGS), or None if it fits none."""
    if template.count("%s") != 1:
        return None
    if _JSON_EXAMPLE.match(template):
        return "json_example"
    if _JSON_NO_EXAMPLE.match(template):
        return "no_example"
    if _SENTENCE_EXAMPLE.match(template):
        return "sentence_example"
    if _SENTENCE.match(template):
        return "no_example"
    return None


def answer_space(template: str) -> bool:
    """False when the answer follows a quote (JSON templates), True after a word."""
    return not template.endswith('"')


def in_context(word: str, template: str) -> bool:
    """Whether word appears as a whole word in the template's fixed text."""
    return re.search(r"(?<!\w)" + re.escape(word) + r"(?!\w)", template.replace("%s", " ")) is not None


class FactualVariantGenerator:
    """Builds the factual recall variants; stats counts templates and pairs per pool."""

    def __init__(self, config: FactualVariantConfig = None):
        self.config = config or FactualVariantConfig()
        self.stats: Dict[str, Dict[str, Dict[str, int]]] = {}

    def split_files(self, split: str) -> List[str]:
        """Parquet files of one split under data_dir, in order (a split may have several shards)."""
        return sorted(glob.glob(os.path.join(self.config.data_dir, "data", f"{split}-*.parquet")))

    def download(self, splits: List[str]):
        """Fetch the given splits of the dataset from the Hub into data_dir."""
        from huggingface_hub import snapshot_download

        cfg = self.config
        snapshot_download(repo_id=MIB_RAVEL_REPO, repo_type="dataset", revision=cfg.revision,
                          local_dir=cfg.data_dir, allow_patterns=[f"data/{s}-*.parquet" for s in splits])

    def read(self) -> pd.DataFrame:
        """The rows of the configured MIB splits, downloading missing splits."""
        cfg = self.config
        missing = [s for s in cfg.splits if not self.split_files(s)]
        if missing:
            if not cfg.download:
                raise FileNotFoundError(f"no parquet files for {missing} under {cfg.data_dir}/data (download=False)")
            self.download(missing)
        columns = ["template", "entity", "attribute", "Country", "Continent", "Language"]
        frames = [pd.read_parquet(path, columns=columns) for s in cfg.splits for path in self.split_files(s)]
        return pd.concat(frames, ignore_index=True)

    def generate(self) -> Dict[str, Dict[str, pd.DataFrame]]:
        cfg = self.config
        data = self.read()
        cities = data.drop_duplicates("entity").set_index("entity")
        pools = {}
        for attribute in cfg.attributes:
            values = cities[attribute].dropna().astype(str).str.strip()
            values = values[values != ""]
            n_values = values.nunique()
            if cfg.single_word_values:
                values = values[values.str.fullmatch(r"[^\s,]+")]
            by_value: Dict[str, List[str]] = defaultdict(list)
            for city, value in sorted(values.items()):
                by_value[value].append(city)
            templates = sorted(data.loc[data["attribute"] == attribute, "template"].unique())
            by_framing: Dict[str, List[str]] = defaultdict(list)
            for t in templates:
                by_framing[framing(t)].append(t)
            task = f"factual_{attribute.lower()}"
            pools[task], self.stats[task] = {}, {}
            for vkey, name in FRAMINGS.items():
                rows, stats = self._pairs(attribute, vkey, name, by_framing.get(name, []), dict(values), by_value)
                stats["templates_left_out"] = len(by_framing.get(None, []))
                stats["values"], stats["values_used"] = int(n_values), len(by_value)
                pools[task][vkey] = pd.DataFrame(rows, columns=VARIANT_COLUMNS)
                self.stats[task][vkey] = stats
        return pools

    def _pairs(self, attribute: str, vkey: str, name: str, templates: List[str],
               value_of: Dict[str, str], by_value: Dict[str, List[str]]):
        cfg = self.config
        stats = defaultdict(int)
        stats["templates"] = len(templates)
        rows: List[Dict] = []
        if not templates or len(by_value) < 2:
            return rows, dict(stats)
        rng = random.Random(f"{cfg.seed}-{attribute}-{vkey}")
        values, cities = sorted(by_value), sorted(value_of)
        seen = set()
        for _ in range(cfg.n_rows * cfg.patience):
            if len(rows) >= cfg.n_rows:
                break
            template = rng.choice(templates)
            if cfg.balance_values:
                v = rng.choice(values)
                a = rng.choice(by_value[v])
                w = rng.choice([x for x in values if x != v])
                b = rng.choice(by_value[w])
            else:
                a, b = rng.choice(cities), rng.choice(cities)
                v, w = value_of[a], value_of[b]
                if v == w:
                    stats["same_value"] += 1
                    continue
            if (a, template) in seen:
                stats["duplicate"] += 1
                continue
            if cfg.exclude_in_context and any(in_context(x, template) for x in (a, b, v, w)):
                stats["in_context"] += 1
                continue
            seen.add((a, template))
            rows.append({"clean": template.replace("%s", a), "corrupted": template.replace("%s", b),
                         "target_word": v, "incorrect_word": w, "target_role": attribute,
                         "base_id": f"factual_{attribute.lower()}_{vkey}_{len(rows):04d}",
                         "variant": vkey, "transform": name, "answer_space": answer_space(template),
                         "template": template})
            stats["kept"] += 1
        return rows, dict(stats)
