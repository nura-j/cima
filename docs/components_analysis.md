# Component Analysis

This module describes what the components of a circuit, or of the whole model, do. For every attention head and MLP block it records

- the **direct logit attribution** δv: the component's final-position output, through the final layer norm, projected through the unembedding onto the answer token;
- for heads with |δv| ≥ ε, an **attention-role profile**: where the head attends from the final position, grouped into shared token roles (six simple roles or thirteen detailed ones) and into the roles of the task.

The **logit lens** gives the same projection for the residual stream after each layer. **Activation patching** and **causal tracing** locate the layers, positions and heads that carry the behaviour by copying activations between runs. The comparison vector f(G) summarises a signature in 16 numbers that are comparable across circuits and models.

The module is imported as `components_analysis`. Its results for one circuit form the circuit's Causal Functional Signature (CFS), which the ILP, retrieval and export modules read. It reads the circuit records and split files of [discovery](discovery.md).

## Command line

```bash
python -m components_analysis.scripts.compute_cfs --model EleutherAI/pythia-1b --device cuda --logit_lens
```

For each task this takes the k* circuit of variant `v1`, split 0 (`analysis/<model>-k<k*>_multi/results/<task>_v1_s0_results.json`) and the first 50 prompts of the same split, and writes `analysis/cfs_scaled/<model>/<task>.json`. Existing files are kept unless `--overwrite` is given.

| Argument | Purpose |
| --- | --- |
| `--model` | Hugging Face model name. |
| `--kstar` | Edge budget of the circuits (default: the single `<model>-k*_multi` folder). |
| `--tasks` | Task keys, for example `goal ioi` (default: every task with a record). |
| `--variant`, `--split` | Which circuit of each task (default: `v1`, `0`). |
| `--all_circuits` | Every variant and split instead, written as `<task>_v<i>_s<j>.json` (needed by the functional facts of [ILP](ilp.md)). |
| `--max_examples` | Prompts per circuit (default: `50`). |
| `--epsilon` | \|δv\| from which a head gets attention-role profiles (default: `0.05`). |
| `--answer` | `token` scores the stored answer token (`correct_idx`); `word` encodes `target_word` without a leading space (see [Answer token](#answer-token)). |
| `--contrast` | Score the correct minus the incorrect answer logit. |
| `--no_ln` | Project the outputs without the final layer norm. |
| `--linguistic_level` | `simple` (six shared roles, default) or `detailed` (thirteen subtypes). |
| `--no_task_profiles` | Shared roles only. |
| `--logit_lens` | Also store the logit lens. |
| `--device`, `--dtype` | Model loading. |
| `--records_dir`, `--splits_dir`, `--out` | Input and output folders (`{model}` and `{kstar}` are replaced). |

## Direct logit attribution

```python
from components_analysis import compute_dla, load_examples
from discovery import load_model, reconstruct_graph

model = load_model("EleutherAI/pythia-1b")
graph = reconstruct_graph(model, "./analysis/pythia1b-k200_multi/results/goal_v1_s0_results.json")
examples = load_examples("./analysis/pythia1b/splits_variants/goal_v1_s0.csv", max_examples=50)

dla = compute_dla(model, graph, examples, model.tokenizer, epsilon=0.05, answer="token")
dla.scores["a10.h3"]          # mean over the prompts
dla.causal_components()       # |delta| >= epsilon, largest first
dla.per_layer[10]             # {"attn": mean delta of the layer's heads, "mlp": ...}
```

For a component v and prompts D,

δv = mean over x in D of [LN(hv(x)) W_U] at the answer token,

where hv(x) is the head's output (`blocks.<l>.attn.hook_result`) or the MLP output (`blocks.<l>.hook_mlp_out`) at the final position, in a clean forward pass of the full model. LN applies the final layer norm as the model's own logits see it: the output is centred (LayerNorm models), divided by the final layer norm's scale of the full residual stream at that prompt and multiplied by its weight. The direct contributions of all components, the embeddings and the biases then add up to the model's logits; the unembedding bias b_U is counted once, with the full residual stream (the logit lens), and is not part of any component's δv. With `apply_ln=False` (`--no_ln`) the output is projected as it is. δv is a direct-effect measure, not an intervention. With `contrast=True` the incorrect answer's logit is subtracted. Components with |δv| < ε stay in the signature with `causally_marginal=True`.

DLA of every head and MLP of the model, without a circuit:

```python
from eap import Graph

full = Graph.from_model(model)
full.reset(empty=False)
dla = compute_dla(model, full, examples, model.tokenizer, contrast=True)
```

## Logit lens

```python
from components_analysis import compute_logit_lens

ll = compute_logit_lens(model, examples, model.tokenizer, answer="token")
ll.per_layer          # answer logit of resid_post after each layer, through the final layer norm
ll.per_layer_dla      # [{"attn": ..., "mlp": ...}] DLA of each layer's attention and MLP output
ll.crossing_layer()   # first layer with a positive mean (meaningful with contrast=True)
ll.curves             # one curve per prompt
```

## Attention-role profiles and labellers

```python
from components_analysis import LINGUISTIC_ROLES, compute_attention_profiles, get_task_labeller

profiles = compute_attention_profiles(model, graph, examples, model.tokenizer,
                                      dla_scores=dla.scores, epsilon=0.05)
profiles.profiles["a10.h3"]          # {"subject": 0.1, "object": 0.6, ...}

roles, labeller = get_task_labeller("SemanticRoles")
task_profiles = compute_attention_profiles(model, graph, examples, model.tokenizer,
                                           dla_scores=dla.scores, roles=roles, labeller=labeller)
```

A head's profile is its attention from the final position, summed by token role, normalised to one and averaged over the prompts. Token strings are the decoded model tokens, BOS included.

| Labeller | Roles |
| --- | --- |
| `linguistic_labeller` (all tasks, simple) | subject, object, verb, function, entity, other |
| `detailed_linguistic_labeller` (all tasks, detailed) | subject_agent, subject_experiencer, object_patient, object_theme, verb_action, verb_stative, function_prep, function_det, function_aux, function_conj, function_other, entity, other |
| `semrole_labeller` (SemanticRoles) | role_filler, scaffold_prep, scaffold_det, predicate_verb, agent, theme, modifier, other |
| `ioi_labeller` (IOI) | io_name, s1_name, s2_name, end_to, context_verb, other |
| `sva_labeller` (SVA) | subject_det, head_noun, connector, clause_verb, attractor, other |
| `factual_labeller` (Factual) | query_entity, relation, example_entity, example_value, attribute, other |
| `gt_labeller` (GreaterThan) | first_number, second_number, comparison_from, comparison_to, year_marker, subject_noun, predicate_verb, other |

The linguistic labellers use spaCy (`en_core_web_sm`) dependency and part-of-speech tags with explicit function words, aligned to model tokens through character offsets; without spaCy they fall back to function words and capitalisation.

The detailed level splits each simple role: every detailed label maps to the simple label of the same token (`SIMPLE_ROLE`), and `to_simple_profile` sums a detailed profile into the simple one exactly:

| Simple | Detailed |
| --- | --- |
| subject | `subject_experiencer` when the governing word is a stative verb (be, have, last, remain, seem, know, ...), a copula, an adjective or has an adjectival or nominal complement; otherwise `subject_agent` |
| object | `object_patient` for direct objects; `object_theme` for objects of prepositions and indirect objects |
| verb | `verb_stative` for the stative lemmas; otherwise `verb_action` |
| function | `function_prep` (ADP), `function_det` (DET), `function_aux` (AUX), `function_conj` (CCONJ, SCONJ), `function_other` (particles such as infinitival *to* and *not*, and other listed function words) |
| entity, other | unchanged |

```python
from components_analysis import get_linguistic_labeller, to_simple_profile

roles, labeller = get_linguistic_labeller("detailed")
detailed = compute_attention_profiles(model, graph, examples, model.tokenizer,
                                      dla_scores=dla.scores, roles=roles, labeller=labeller)
to_simple_profile(detailed.profiles["a10.h3"])     # equals the simple profile
``` The task labellers mark spans from the prompt and the row's `target_word`, `incorrect_word` and `corrupted`. The IOI roles follow Wang et al. (2023): the indirect object (the target), the first and the repeated mention of the subject, and the final *to*. The SVA head noun is the first non-determiner word that differs in the corrupted prompt; the connector is the preposition or relative pronoun after it, the attractor the final noun phrase and the clause verb the words of a relative clause before it. The factual queried entity is the span that differs in the corrupted prompt, the relation is the text after it, and the solved example's entity and value are found where the same relation occurs earlier in the prompt. A labeller is a function `(prompt, token_strings, row) -> roles`; a new task family is added with `register_task_labeller(family, roles, labeller)`.

## The signature

```python
from components_analysis import compute_cfs

cfs = compute_cfs(model, graph, examples, model.tokenizer, epsilon=0.05,
                  task_family="SemanticRoles", answer="token", logit_lens=True,
                  linguistic_level="simple")
c = cfs.components["a10.h3"]
c.dla_score, c.attention_profile, c.task_profile, c.causally_marginal, c.dominant_role()
cfs.to_dict()            # what the runner writes
cfs.to_prolog_facts()    # dla_score/2, attends_to/3, causally_marginal/1
```

The runner can also be used from Python:

```python
from components_analysis import CFSConfig, CFSRunner

config = CFSConfig(tasks=["goal", "ioi"], logit_lens=True)
paths = CFSRunner(config).run(model, "pythia1b")      # {"goal": ".../goal.json", ...}
```

| `CFSConfig` field | Default | Meaning |
| --- | --- | --- |
| `epsilon`, `max_examples` | `0.05`, `50` | Profiling threshold and prompts per circuit |
| `answer`, `contrast` | `token`, `False` | Answer token and contrast, as above |
| `apply_ln` | `True` | Final layer norm before the unembedding |
| `linguistic_level` | `simple` | Shared roles: `simple` or `detailed` |
| `task_profiles`, `logit_lens` | `True`, `False` | Extra parts of the signature |
| `variant`, `split`, `tasks`, `kstar` | `v1`, `0`, `None`, `None` | Which circuits |
| `all_circuits` | `False` | Every variant and split, one file per circuit |
| `records_dir`, `splits_dir`, `out_dir` | see the command line | Folders |
| `overwrite` | `False` | Recompute existing signatures |

`CFSConfig.stored()` gives the settings of earlier records: `answer="word"`, simple shared roles only, no final layer norm. `DEFAULT_EPSILON` (0.05) is the default threshold everywhere.

## Comparison vector

```python
import json
from components_analysis import FUNCTIONAL_FEATURES, functional_vector

record = json.load(open("./analysis/cfs_scaled/pythia1b/goal.json"))
f = functional_vector(record["components"], n_layers=16)     # 16 values in [0, 1]
dict(zip(FUNCTIONAL_FEATURES, f))
f23 = functional_vector(record["components"], n_layers=16, level="detailed")  # detailed records
```

f(G) holds the attention share of the total |δv|, the share of attention and of MLP |δv| in each quarter of relative depth (quarter `min(3, floor(4 * layer / n_layers))`), the six shared-role proportions over the profiled heads, |δv|-weighted after per-head normalisation, and the share of |δv| with a negative sign. A block with no mass is all zeros. Records written by the runner keep `n_layers` in `meta`.

With `level="simple"` (16 entries) a detailed record is first summed into the simple roles, and simple and detailed signatures of the same circuit give the same vector. `level="detailed"` (23 entries, names from `functional_features("detailed")`) uses the thirteen detailed roles and needs a detailed record.

## Storage and figures

```python
from components_analysis.utils import (add_cfs_to_record, load_cfs_json, load_cfs_records,
                       save_cfs_json, save_cfs_prolog, save_logit_lens_json)
from components_analysis.utils.plotting import (plot_attention_profiles, plot_cfs_summary, plot_dla,
                                plot_dla_comparison, plot_logit_lens, plot_logit_lens_overlay)

cfs = load_cfs_json("./analysis/cfs_scaled/pythia1b/goal.json")
records = load_cfs_records("./analysis/cfs_scaled")      # {model: {task: saved dict}}
save_cfs_prolog(cfs, "goal_cfs.pl")
add_cfs_to_record("./analysis/pythia1b-k200_multi/results/goal_v1_s0_results.json", cfs)  # layer2.cfs

plot_dla(cfs, "goal_dla.png")
plot_attention_profiles(cfs, "goal_roles.png")
plot_attention_profiles(cfs, "goal_task_roles.png", task=True)
plot_logit_lens(cfs.logit_lens, "goal_logit_lens.png")
```

`plot_cfs_summary` colours the DLA bars by each head's dominant role, `plot_dla_comparison` sets several signatures side by side, and `plot_logit_lens_overlay` draws several logit lenses against relative depth.

Every plot function saves to its path, as PNG, PDF or SVG from the extension, and returns the path; without a path it returns the figure, which a notebook shows (`plot_dla(cfs)`). The figures share one style (`viz.style`): blue for components that favour the target, maroon for those that favour the alternative, grey for marginal ones, and components named `H5.2` and `MLP3`. `plot_dla(cfs, highlight=["a5.h2"])` draws the listed components in the component colour and the rest in grey, `max_components` keeps the largest, and `horizontal=True` draws one row per component.

## Answer token

`token` (the default) scores the answer token stored in the pair file (`correct_idx`), the token the model is filtered and its circuit discovered on. `word` encodes `target_word` without a leading space and takes the first token: `doctor` rather than ` doctor`, which for semantic roles and IOI is not the token the model is scored on.

## Activation patching and causal tracing

```python
from components_analysis import activation_patching, causal_tracing, load_examples
from components_analysis.utils.plotting import plot_patching

examples = load_examples("./analysis/pythia1b/splits_variants/ioi_v1_s0.csv", max_examples=20)
res = activation_patching(model, examples, component="resid", direction="denoise")
res.scores          # [n_layers, n_positions], mean over the prompts
res.top(5)          # [(layer, token, score), ...]
plot_patching(res, "ioi_resid.png")
plot_patching(res, "ioi_resid_0.png", prompt=0)    # one prompt with its own tokens

tr = causal_tracing(model, examples, component="mlp", noise=3.0, n_samples=10)
```

Both run the model once per layer and position (or head) with one activation copied in from another run.

- **Activation patching** uses the pair. With `direction="denoise"` the corrupted prompt is run and one clean activation is copied in; with `"noise"` the clean prompt is run and one corrupted activation is copied in. The behaviour is m = log P(y+) − log P(y−) at the last position, and the score is (m_patched − m_corrupted) / (m_clean − m_corrupted): near 1 when the activation restores (denoise) or keeps (noise) the clean behaviour. Pairs whose prompts differ in length are skipped.
- **Causal tracing** (Meng et al., 2022) adds Gaussian noise with standard deviation `noise` × std(W_E) to the token embeddings of a span, by default the tokens in which the clean and the corrupted prompt differ (`span=` sets other positions), over `n_samples` draws. One clean activation is restored at a time, and for attention and MLP outputs a `window` of layers around it (10 by default). The score is (P_restored − P_noised) / (P_clean − P_noised) for the target y+.

`component` is `resid` (the residual stream entering each layer), `attn` or `mlp` (each layer's output) or `heads` (each head's output, `hook_z`, at every position or with `head_positions="last"` only at the last one). `res.per_prompt` holds each prompt's scores normalised with its own clean and corrupted behaviour; `res.scores` averages the unnormalised behaviour over the prompts first, which keeps prompts with a small gap from dominating, and aligns prompts of different lengths at their last token.

```bash
python -m components_analysis.scripts.patch --model EleutherAI/pythia-1b --device cuda \
    --pairs ./analysis/pythia1b/splits_variants/ioi_v1_s0.csv --component resid heads --plot
python -m components_analysis.scripts.patch --model EleutherAI/pythia-1b --device cuda \
    --pairs ./analysis/pythia1b/splits_variants/factual_country_v1_s0.csv --method tracing \
    --component resid mlp attn --plot
```

| Argument | Purpose |
| --- | --- |
| `--model`, `--pairs` | Model and pair file. |
| `--method` | `patching` (default) or `tracing`. |
| `--component` | One or more of `resid`, `attn`, `mlp`, `heads` (default `resid`). |
| `--max_examples` | Pairs to analyse (default `20`). |
| `--direction` | Patching: `denoise` (default) or `noise`. |
| `--head_positions` | Heads: `all` (default) or `last`. |
| `--noise`, `--n_samples`, `--window`, `--seed` | Tracing: noise scale (default `3.0`), draws (`10`), layers restored together (`10` for attn and mlp, `1` otherwise), seed (`0`). |
| `--batch_size` | Patching: patched runs per forward pass (default `32`). |
| `--device`, `--dtype` | Model loading. |
| `--out` | Folder for `<pairs>_<method>_<component>.json` (default `./analysis/patching/{model}`). |
| `--plot`, `--plot_prompts` | Save the mean heatmap, and the heatmaps of the first n prompts. |
