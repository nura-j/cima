# Greater-Than Data

This module generates the greater-than task of Hanna et al. (2023), as released with EAP-IG. Each prompt names a span of years and the model should continue it with a year later than the start.

The module is imported as `data_generation.numbers`. The nouns come from the [lexicon](lexicon.md) (`GREATER_THAN_NOUNS`).

## Example

| Field | Value |
| --- | --- |
| clean | `The contract lasted from the year 1352 to the year 13` |
| label | `52` |
| corrupted | `The contract lasted from the year 1301 to the year 13` |

The correct continuations are the two-digit years above the label (`53`…`99`). The corrupted prompt sets the start year to `01`, so almost every continuation is valid and the prompt carries no greater-than signal.

## Configuration

```python
from data_generation.numbers import GreaterThanConfig

config = GreaterThanConfig(
    out_path="./data/numbers/greater_than.csv",
    n_examples=1000,
    seed=0,
    centuries=[11, 12, 13, 14, 15, 16, 17],   # XX in 1352
    year_min=2,                               # YY range, inclusive
    year_max=98,
    corrupted_year=1,                         # YY in the corrupted prompt
    template="The {noun} lasted from the year {century:02d}{year:02d} to the year {century:02d}",
)
```

`GreaterThanConfig.default()` matches `greater_than_data.csv` from the EAP-IG release.

## Generating prompts

```python
from data_generation.lexicon import Lexicon, LexiconConfig
from data_generation.numbers import GreaterThanGenerator, GreaterThanConfig

lexicon = Lexicon(LexiconConfig(tokenizer_name="gpt2", include_names=False))
generator = GreaterThanGenerator(lexicon, GreaterThanConfig.default())

df = generator.generate_all()      # writes the CSV and a .report.json next to it
```

Or from the command line, from the repository root:

```bash
python -m data_generation.scripts.generate_greater_than \
    --tokenizer gpt2 --out ./data/numbers/greater_than.csv --n 1000
```

| Argument | Purpose |
| --- | --- |
| `--prompt_type` | `eap_ig` (default) or `variants` (the three framings of the prompt-variant pools, see below). |
| `--tokenizer` | Tokenizer used to check that every two-digit year is one token. |
| `--out` | Output CSV path, or the pool folder for `variants` (default: `./data/variants`). |
| `--n` | Number of prompts (default: `1000`; `960` for `variants`). |
| `--seed` | Random seed (default: `0`; `42` for `variants`). |

The generator raises a `ValueError` if any of the years `00`…`99` is more than one token for the tokenizer. GPT-2 and Pythia tokenizers pass this check.

## Output

```text
clean, corrupted, label
```

There is no single target token, so the CSV has no `correct_idx`/`incorrect_idx` columns and the role [filtering](filtering.md) module does not apply. The prompt-variant pools have their own greater-than rule in the [variant filter](variants.md).

## Prompt variants

The prompt-variant pools use three framings of the task, one pool per framing:

| Variant | Template |
| --- | --- |
| `v1` | `The {noun} went on from the year {y} until the year {cc}` |
| `v2` | `The {noun} continued from the year {y} through the year {cc}` |
| `v3` | `Historical records date the {noun} from the year {y} to the year {cc}` |

`{y}` is the start year CCYY and `{cc}` the century prefix of the end year. No two rows of a variant share the century, start year and noun. The corrupted prompt sets the start year to CC01:

| Field | Value |
| --- | --- |
| clean | `The contract went on from the year 1387 until the year 13` |
| corrupted | `The contract went on from the year 1301 until the year 13` |
| target_word | `87` |

```python
from data_generation.numbers import GreaterThanVariantGenerator, GreaterThanVariantConfig

config = GreaterThanVariantConfig(
    n_rows=960,
    seed=42,
    century_min=11,        # CC in 11..17
    century_max=17,
    year_min=2,            # YY in 2..98
    year_max=98,
    corrupted_year=1,      # YY of the corrupted start year
)
pools = GreaterThanVariantGenerator(config).generate()   # {"v1": DataFrame, "v2": ..., "v3": ...}
```

`templates` and `nouns` are configuration fields too, with these templates and fifteen nouns as defaults (`VARIANT_TEMPLATES`, `VARIANT_NOUNS` in `numbers/templates.py`); a template must contain `{noun}`, `{y}` and `{cc}`. `incorrect_word` is left empty: the [variant filter](variants.md) keeps a row when the model's top two-digit continuation (the unspaced token `DD`, see [variants.md](variants.md#2-filter)) is at least YY on the clean prompt and below YY on the corrupted one, and records that corrupted continuation as the foil.

From the command line:

```bash
python -m data_generation.scripts.generate_greater_than --prompt_type variants --out ./data/variants --n 960
```

## Metric

The task is scored by the probability mass on years above the label minus the mass on years at or below it, read at the last token:

```python
from functools import partial
from data_generation.numbers import make_prob_diff

prob_diff = make_prob_diff(generator.year_token_ids())
metric = partial(prob_diff, loss=True, mean=True)      # for attribution
evaluation = partial(prob_diff, loss=False, mean=False)   # for faithfulness
```

`prob_diff` has the `(logits, clean_logits, input_length, labels, mean, loss)` signature that the `eap` attribution and evaluation functions expect. `labels` is the `label` column as a tensor.
