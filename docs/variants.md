# Prompt Variants

This guide covers the prompt pools of five task families: eight semantic roles, indirect object identification (IOI), greater-than, subject-verb agreement (SVA) and factual recall, each in three syntactic framings `v1`, `v2` and `v3`. Circuits are discovered per framing and per prompt split, so that a finding can be tested on a framing it was not found on.

The pipeline has three steps:

1. **Generate** model-independent prompt pools for every task and framing.
2. **Filter** each pool for one model, keeping the pairs the model answers correctly.
3. **Split** each filtered pool into disjoint prompt sets for circuit discovery.

The generators are `data_generation.semantic_role_generation.variants`, `data_generation.ioi`, `data_generation.numbers`, `data_generation.sva` and `data_generation.factual`, the filter is `data_generation.filtering.VariantFilter`, and the pool layout and splits are in `data_generation.pool` and `data_generation.splits`.

## Examples

| Task | Variant | Clean | Corrupted | Target / incorrect |
| --- | --- | --- | --- | --- |
| Beneficiary | `v1` | `The driver prepared the package for the` | `The driver prepared the package to the` | `buyer` / `farmer` |
| Goal | `v1` | `The chef gave the package to the` | `The chef gave the package about the` | `guard` / `idea` |
| IOI | `v1` | `Afterwards, Sarah and Mary went to the store. Sarah decided to give a book to` | `... Crystal decided to give a book to` | `Mary` / `Sarah` |
| Greater-than | `v1` | `The contract went on from the year 1387 until the year 13` | `... from the year 1301 until the year 13` | `87` / filter decides |
| SVA | `v2` | `The sketches of those trucks` | `The sketch of those trucks` | `have` / `has` |
| Factual recall | `v1` | `city to country: Paris is in France. Gimbi is in` | `... Rezekne is in` | `Ethiopia` / `Latvia` |

## 1. Generate

```bash
python -m data_generation.scripts.generate_variants --out ./data/variants
```

| Argument | Purpose |
| --- | --- |
| `--out` | Pool folder (default: `./data/variants`). |
| `--source_dirs` | Folders with `<Role>/both_correct/prompts.csv`, the filtered role-cross pairs the role lexicons are mined from (default: `./data/semroles_filtered`). |
| `--tasks` | Task families to generate: `ioi`, `greaterthan`, `sva`, `factual` (default: these four) and `roles`. |
| `--roles` | Subset of the eight roles. |
| `--seed` | Base seed (default: `42`). |
| `--n_role` | Rows per role and variant (default: `2000`). |
| `--n_ioi` | IOI rows per variant (default: `992`). |
| `--n_gt` | Greater-than rows per variant (default: `960`). |
| `--blimp_dir` | BLiMP paradigm files for `sva` (default: `./data/blimp`; missing files are downloaded). |
| `--ravel_dir` | MIB RAVEL files for `factual` (default: `./data/mib/ravel`; missing files are downloaded). |
| `--factual_attributes` | `Country` (default), `Continent`, `Language`: one factual recall task each. |
| `--n_factual` | Factual recall rows per attribute and variant (default: `1000`). |

The default families need no earlier step: IOI and greater-than are generated from templates, and SVA and factual recall from public datasets that are downloaded on first use. The semantic roles need filtered role-cross pairs first (see [Semantic-role variants](#semantic-role-variants)). The script prints the pool id at the end, a hash of every file in the pool folder; the same inputs and seed always give the same pool id.

IOI and greater-than need no source data; their framings are described in [ioi.md](ioi.md) and [greater_than.md](greater_than.md) and can also be generated on their own with `--prompt_type variants`.

### Subject-verb agreement

```bash
python -m data_generation.scripts.generate_variants --tasks sva --out ./data/variants
```

The agreement pools are built from the BLiMP minimal pairs (Warstadt et al., 2020; CC BY 4.0), six paradigm files that are downloaded into `--blimp_dir` when missing, from a fixed commit of the BLiMP repository (`BLIMP_REVISION`). Each BLiMP item gives a subject that ends before the verb and the verb form that agrees with it:

| Variant | BLiMP paradigms | Example clean / corrupted | Rows |
| --- | --- | --- | ---: |
| `v1` | regular and irregular plural agreement (four paradigms) | `A foot` / `Some feet` | 1,736 |
| `v2` | distractor agreement, relational noun | `The sketches of those trucks` / `The sketch of those trucks` | 942 |
| `v3` | distractor agreement, relative clause | `The boys that aren't disturbing Natalie` / `The boy that isn't disturbing Natalie` | 758 |

The corrupted prompt puts the head noun, and a determiner that marks number (*this/these*, *a/some*, *every/all*), in the other number; the target is the agreeing verb and the foil the same verb in the other number. In a subject relative clause (`v3`) the clause verb agrees with the head noun too, so it is put in the other number with it (*aren't* / *isn't*), and the 24 BLiMP items whose clause verb does not agree with the head are left out. For a contraction the scored token is the auxiliary before *n't* (`isn` / `aren`). A subject without a determiner gets *The* on both sides, so that its singular stays grammatical. Items are dropped when the verb or the head noun has no form of the other number among the forms BLiMP uses (proper-name subjects, for example), and a pair that two items give, with the subjects in either order, is kept once. The clean side is chosen at random per item (seed 42), so the clean subject is singular in about half of the rows (`target_role` is `singular` or `plural`). The pools are deterministic (pool id `6b62aadb0247` for the `sva` folder on its own).

```python
from data_generation.sva import SVAVariantConfig, SVAVariantGenerator

generator = SVAVariantGenerator(SVAVariantConfig(blimp_dir="./data/blimp"))
pools = generator.generate()        # {"v1": DataFrame, "v2": ..., "v3": ...}
generator.stats                     # per variant: items, kept, duplicate, no_verb_pair, no_noun_flip
```

`SVAVariantConfig(download=False)` raises an error instead of downloading a missing paradigm file, and `paradigms` maps each variant to other BLiMP agreement paradigms. SVA is filtered like the semantic roles and IOI (below).

### Factual recall

```bash
python -m data_generation.scripts.generate_variants --tasks factual --out ./data/variants
python -m data_generation.scripts.generate_variants --tasks factual --out ./data/variants \
    --factual_attributes Country Continent Language
```

The factual recall pools are built from RAVEL (Huang et al., 2024; MIT licence) as distributed by MIB (Mueller et al., 2025): prompts that ask for the country, continent or language of a city, about 2,300 cities in all. The public MIB splits (`train`, `val`, `test`) are read from `--ravel_dir/data/<split>-*.parquet`. A missing split is downloaded from the Hugging Face Hub with `huggingface_hub` (installed with `transformers`), at a fixed revision of the dataset (`FactualVariantConfig.revision`, by default `MIB_RAVEL_REVISION`; `None` follows the latest). Each attribute is one task, `factual_country`, `factual_continent` or `factual_language`; the default is `Country` alone.

A pair uses one template and two cities whose values differ: the clean prompt asks about city A, the corrupted prompt is the same template with city B, the target is A's value and the foil B's value (`target_role` is the attribute). The MIB templates fall into three framings, one per variant:

| Variant | Framing | Example template (Country) | Templates (Country / Continent / Language) |
| --- | --- | --- | --- |
| `v1` | sentence with one solved example | `city to country: Paris is in France. %s is in` | 9 / 11 / 7 |
| `v2` | JSON list with one solved example | `[{"city": "Rome", "country": "Italy"}, {"city": "%s", "country": "` | 11 / 9 / 8 |
| `v3` | no example | `[{"city": "%s", "country": "` | 1 / 1 / 4 |

One template per attribute fits no framing (a truncated JSON fragment, or an example with other keys) and is left out. After a JSON template the answer follows a quote, so it is scored without a leading space (`Madagascar`, not ` Madagascar`); the pool's `answer_space` column records this, and the filter reads it. By default:

- the clean value and then a city are drawn uniformly over the attribute's values, and likewise for the corrupted city, so frequent countries do not dominate (`balance_values`);
- values of more than one word (`United States`, `North America`, `Arabic,Somali`) are left out, since they cannot be single tokens (`single_word_values`); 129 of 153 countries, 4 of 6 continents and 89 of 155 languages remain;
- pairs whose cities or values already appear in the template's solved example are left out (`exclude_in_context`), so the answer cannot be copied from the prompt;
- each city is used at most once per template.

With the defaults every attribute gets 1,000 rows per variant; the pools are deterministic (pool id `e3c1da31d8fe` for the three attributes on their own).

```python
from data_generation.factual import FactualVariantConfig, FactualVariantGenerator

generator = FactualVariantGenerator(FactualVariantConfig(data_dir="./data/mib/ravel"))
pools = generator.generate()        # {"factual_country": {"v1": DataFrame, "v2": ..., "v3": ...}}
generator.stats                     # per task and variant: templates, kept, duplicate, in_context, values used
FactualVariantConfig.all_attributes()   # Country, Continent and Language
```

The raw pools also carry the `template` of each row. Factual recall is filtered like the semantic roles and IOI (below).

### CausalGym

```bash
python -m data_generation.scripts.generate_variants --tasks causalgym --out ./data/variants
python -m data_generation.scripts.generate_variants --tasks causalgym --out ./data/variants \
    --causalgym_tasks agreement npi filler_gap
```

The CausalGym pools come from the CausalGym suites (Arora et al., 2024; MIT licence), which turn SyntaxGym test suites into pairs of prompts that differ in one cue and predict different next tokens. The `train`, `dev` and `test` files are read from `--causalgym_dir/<split>.json`; a missing file is downloaded from the Hugging Face Hub at a fixed revision (`CausalGymConfig.revision`, by default `CAUSALGYM_REVISION`; `None` follows the latest). Each of the 29 CausalGym tasks is one pool task, `cg_<task>` (discovery task `CG_<task>`), with one variant, `v1`: the template of the suite. `--causalgym_tasks` takes task names or the families below (default: every family); `--causalgym_splits` chooses the CausalGym splits whose rows are pooled (default: all three), and `--n_causalgym` caps the rows per task.

| Family | CausalGym tasks | Example (clean / corrupted → target / alternative) |
| --- | --- | --- |
| `agreement` | `agr_gender`, `agr_sv_num_{subj-relc,obj-relc,pp}`, `agr_refl_num_{subj-relc,obj-relc,pp}` | "The managers that injured the pilot" / "The customer that injured the pilot" → are / has |
| `npi` | `npi_any_{subj-relc,obj-relc}`, `npi_ever_{subj-relc,obj-relc}` | "No customer that liked the teachers has failed" / "The customer that ..." → any / some |
| `garden_path` | `garden_mvrr`, `garden_mvrr_mod`, `garden_npz_obj`, `garden_npz_obj_mod`, `garden_npz_v-trans`, `garden_npz_v-trans_mod` | "When the class asked, the woman" / "When the class asked the woman" → was / for |
| `subordination` | `gss_subord`, `gss_subord_{subj-relc,obj-relc,pp}` | "Before the lawyers did not like the material" / "The lawyers did not like the material" → they / . |
| `cleft` | `cleft`, `cleft_mod` | "What the people accused was" / "What the people did was" → for / make |
| `filler_gap` | `filler_gap_{embed_3,embed_4,hierarchy,obj,pp,subj}` | "I do not know that the restaurant prepared" / "I do not know what the restaurant prepared" → him / . |

A pair joins the base and source spans of one CausalGym row (without the leading `<|endoftext|>`) as the clean and the corrupted prompt; the target and the alternative are the base and source labels, and `target_role` is the base class (`plural`, `he`, `wh`, ...). Some labels follow a space and some do not (" by" against "."); the pools record this per answer in `target_space` and `foil_space`, which the filter reads in place of `answer_space`. Every task has 600 rows (400 train, 100 dev, 100 test), 17,400 in all (pool id `daf5e66d60a0` for the 29 tasks). In eight tasks the two prompts of every pair differ in token count: `garden_mvrr` and `garden_mvrr_mod` ("who was bought" against "bought"), `garden_npz_obj` and `garden_npz_obj_mod` (a comma) and the four `gss_subord` tasks ("Before"). The default token-count check of the filter therefore removes all their pairs (with the Pythia tokenizer); filter them with `--allow_unequal_length` and discover their circuits with `EAP-IG-inputs-vary-length`.

```python
from data_generation.causalgym import CausalGymConfig, CausalGymGenerator

generator = CausalGymGenerator(CausalGymConfig(tasks=["agreement", "filler_gap_obj"]))
pools = generator.generate()        # {"cg_agr_gender": {"v1": DataFrame}, ...}
generator.stats                     # rows and pairs with unequal word counts, per task
```

### Semantic-role variants

The role sentences are new, but every contrast in them was validated by a model. They are mined from role-cross pairs that a model has already answered correctly, so they take two earlier steps, described in [generation.md](generation.md) and [filtering.md](filtering.md):

```bash
python -m data_generation.scripts.generate_dataset --tokenizer EleutherAI/pythia-1b --out_dir ./data/semroles
python -m data_generation.scripts.filter_dataset --data_root ./data/semroles --out_dir ./data/semroles_filtered \
    --model_name EleutherAI/pythia-1b --device cuda
python -m data_generation.scripts.generate_variants --tasks roles --source_dirs ./data/semroles_filtered
```

Pairs filtered with several models can be pooled by passing several folders to `--source_dirs`, which gives a larger lexicon. For each role, the generator:

1. **Loads the source pairs:** the union of `<source_dir>/<Role>/both_correct/prompts.csv` over the source folders, deduplicated by clean prompt and target. Pairs whose corrupted prompt equals the clean one are dropped.
2. **Mines the lexicon** with spaCy (`en_core_web_sm`): subjects become agents, sentence roots verbs, direct objects themes. Each pair contributes a *binding*: the clean scaffold, the corrupt scaffold, the target and its foils.
3. **Builds new sentences** by sampling a binding and an agent, verb and theme, in three frames:

| Variant | Frame | Example |
| --- | --- | --- |
| `v1` | active | `The {agent} {verb} the {theme} {prep} {det}` |
| `v2` | passive, or an event subject for roles without a theme | `The {theme} was {participle} {prep} {det}` / `The meeting took place at the` |
| `v3` | relative clause | `The {agent} we saw {verb} the {theme} {prep} {det}` |

The corrupted prompt is the same sentence with the binding's corrupt scaffold, so a pair differs only in the role cue; in the event-subject frame, the event subject and verb are drawn once per pair.

```python
import spacy
from data_generation.semantic_role_generation.variants import RoleVariantGenerator, RoleVariantConfig

config = RoleVariantConfig(
    source_dirs=["./data/semroles_filtered"],
    split="both_correct",
    n_rows=2000,                   # rows per role and variant
    seed=42,
    patience=20,                   # give up after n_rows * patience attempts
    drop_determiner_agents=True,
    spacy_model="en_core_web_sm",
)
generator = RoleVariantGenerator(config)
pools = generator.generate("Goal", spacy.load(config.spacy_model))   # {"v1": DataFrame, ...}
lexicon = generator.lexicon("Goal", spacy.load(config.spacy_model))  # agents, verbs, themes, bindings, ...
```

`RoleVariantConfig()` uses the source folder above and the eight roles; `RoleVariantConfig.small()` gives 20 rows per variant. Each role is seeded with `seed + role_seed_offsets[role]`, with a fixed offset per role (`ROLE_SEED_OFFSETS`), so a rerun gives the same pool whatever Python's hash seed. `drop_determiner_agents` removes the few rows whose mined agent is a determiner ("The the saved the package for the"), keeping the other rows' base ids.

### Pool layout

```text
data/variants/
└── <task>/<variant>/prompts_raw.csv     # task: beneficiary, ..., topic, ioi, greaterthan, sva, factual_country, ...
```

Columns: `clean`, `corrupted`, `target_word`, `incorrect_word`, `target_role`, `base_id`, `variant`, `transform`; for the roles also `foil_word2`, a second foil from the source pair, and for factual recall `answer_space` and `template`. `base_id` numbers the rows within a task and variant.

```python
from data_generation.pool import pool_id, write_pool, model_short

pool_id("./data/variants")          # 12-character hash of the pool files
model_short("Qwen/Qwen2.5-7B")      # 'Qwen2.57B', the folder name used below
```

## 2. Filter

```bash
python -m data_generation.scripts.filter_variants --model EleutherAI/pythia-1b --device cuda
```

| Argument | Purpose |
| --- | --- |
| `--model` | Hugging Face model name, loaded as a TransformerLens `HookedTransformer`. |
| `--pool_dir` | Raw pools (default: `./data/variants`). |
| `--out` | Filtered pools, one folder per model (default: `./data/variants_filtered`). |
| `--device` | `auto` (default), `cpu`, `cuda[:n]` or `mps`. |
| `--batch_size` | Prompts per forward pass (default: `16`). |
| `--tasks` | Task folders to filter, for example `--tasks goal ioi`. |
| `--max_rows` | Debug cap on raw rows per pool. |
| `--require_argmax` | Also require the target to be the top token over the whole vocabulary. |
| `--allow_unequal_length` | Skip the token-count check. |
| `--clean_only [TASK ...]` | Keep rows on the clean condition alone, for the given task folders or, with no task, for every task (see below). |

A row is kept when:

1. **Tokens:** the clean and corrupted prompts have the same number of tokens for the model's tokenizer, so circuit discovery can compare them position by position without padding one side; ` target` and at least one foil are single tokens (`target` and the foil without the space where the pool's `answer_space` is false). Prompt lengths depend on the tokenizer (a filler, a year or a city name can split into one or two tokens), so the check runs per model. `--allow_unequal_length` turns it off; circuit discovery then skips the batches whose prompts differ in length.
2. **Behaviour**, read at the last position:
   - semantic roles, IOI, SVA and factual recall: P(target) > P(foil) on the clean prompt and P(foil) > P(target) on the corrupted prompt, where the foil is the stronger of `incorrect_word` and `foil_word2` on the clean prompt;
   - greater-than: the most probable two-digit continuation is at least YY on the clean prompt and below YY on the corrupted prompt; that corrupted continuation is recorded as the foil.

   With `--clean_only` the corrupted condition is not required for the listed tasks (all tasks when none is listed). This suits corruptions that leave no answer to prefer: the corrupted IOI prompt names the subject and the indirect object once each, and small models (Pythia-14M, or a custom model) rarely prefer the subject there, which leaves almost no IOI pairs. The kept rows record `corr_win`, and the coverage report records `corrupted_check` per pool.

**Greater-than answer tokens.** The prompts end in the century (`... until the year 13`), so the answer continues the number without a space: the two-digit values are looked up as `DD` first and as ` DD` only when `DD` is not a single token (`two_digit_token_ids(tokenizer)`). For the GPT-2 and Pythia tokenizers both forms are single tokens, and only `DD` continues the prompt.

```python
from data_generation.filtering import VariantFilter, VariantFilterConfig

config = VariantFilterConfig(
    model_name="EleutherAI/pythia-1b",
    pool_dir="./data/variants",
    filtered_dir="./data/variants_filtered",
    device="auto",
    batch_size=16,
    tasks=None,                  # None filters every pool
    max_rows=None,
    require_argmax=False,
    equal_token_length=True,
    clean_only=False,            # True, or a list of task folders such as ["ioi"]
)
report = VariantFilter(config).run()      # also writes coverage.json
```

`VariantFilterConfig.unchecked()` turns the token-count check off. `token_count(tokenizer, text)` and `same_length(tokenizer, clean, corrupted)` are the check itself; counts exclude special tokens, since circuit discovery prepends the same BOS token to both prompts. A loaded model and tokenizer can be passed as `VariantFilter(config, model=model, tokenizer=tokenizer)`; `load_hooked_model(name, device)` loads both with right padding. The single filters are importable as `filter_contrastive` and `filter_greater_than`.

Outputs:

```text
data/variants_filtered/<model>/
├── coverage.json                 # model, device, pool id, and per pool: n_raw, n_length_mismatch,
│                                 #   n_single_token, n_clean_only, n_both_correct, n_kept, corrupted_check
│                                 #   (and n_argmax_correct);
│                                 #   with --tasks, the counts of the other tasks are kept
└── <task>_<variant>/prompts.csv  # kept rows with correct_idx, incorrect_idx and probabilities
```

`<model>` is `model_short(model_name)`, for example `pythia1b` or `Llama3.21B`.

## 3. Split

```bash
python -m data_generation.scripts.split_variants --model pythia1b
```

| Argument | Purpose |
| --- | --- |
| `--model` | Model folder under the filtered pools, for example `pythia1b`. |
| `--k` | Splits per pool (default: `3`). |
| `--split_size` | Prompts per split (default: `50`). |
| `--min_rows` | Skip pools with fewer rows, and stop at a split with fewer rows (default: `20`). |
| `--seed` | Shuffle seed (default: `42`). |
| `--filtered_dir` | Filtered pools (default: `./data/variants_filtered`). |
| `--out` | Output folder; `{model}` is replaced (default: `./analysis/{model}/splits_variants`). |

Each pool is shuffled once with the seed and cut into consecutive blocks, so the splits of a pool share no prompt. Three splits of 50 over three framings give at most 450 pairs per task and model.

```python
import pandas as pd
from data_generation.splits import SplitConfig, split_frame, split_model

split_model("pythia1b", SplitConfig(k=3, split_size=50, min_split_rows=20, min_pool_rows=20, seed=42))
blocks = split_frame(pd.read_csv("./data/variants_filtered/pythia1b/goal_v1/prompts.csv"), k=3)
```

Outputs: `analysis/<model>/splits_variants/<task>_<variant>_s<i>.csv`, the rows of the filtered pool in split order.

## Reproducibility

- **Generation** is deterministic: the same inputs, seed and settings give the same pool id, whatever Python's hash seed. The downloaded datasets are pinned (`BLIMP_REVISION`, `MIB_RAVEL_REVISION`).
- **Filtering** depends on the model's numerics: rows whose target and foil probabilities are almost tied can switch between CPU and GPU. `coverage.json` records the model, device and pool id of every filtered pool.
- **Splits** are exact for a given filtered pool.
