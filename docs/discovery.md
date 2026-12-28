# Circuit Discovery Runs

This module runs [EAP-IG](eap.md) for one model over every task, prompt variant and split, writes one record per circuit, and chooses the edge budget k* from the measured faithfulness.

The module is imported as `discovery`. It reads the split files written by [data_generation](variants.md) and writes the circuit records that the later stages read.

## Command line

```bash
python -m discovery.scripts.discover --model EleutherAI/pythia-1b --device cuda
python -m discovery.scripts.select_kstar --model pythia1b
```

`discover` reads `analysis/<model>/splits_variants/<task>_<variant>_s<i>.csv` and writes `analysis/<model>_multi/results/<task>_<variant>_s<i>_results.json`. A circuit that already has a record is skipped, which lets an interrupted run continue where it stopped.

| Argument | Purpose |
| --- | --- |
| `--model` | Hugging Face model name. |
| `--tasks` | Tasks to run, case ignored (default: all tasks; see [Tasks](#tasks)). |
| `--variants` | Prompt variants (default: `v1 v2 v3`). |
| `--n_splits` | Splits per task and variant (default: `3`). |
| `--top_k` | Edges in the exported circuit (default: the largest budget of the sweep). |
| `--k_sweep` | Comma-separated budgets at which faithfulness is measured (default: per model). |
| `--method` | Edge scoring method (default: `EAP-IG-inputs`); every method of [eap](eap.md#methods), ACDC included. |
| `--intervention` | What a removed edge receives: `patching` (default), `zero`, `mean` or `mean-positional`. |
| `--ig_steps`, `--acdc_threshold` | Integrated-gradient steps (default: `3`) and the ACDC threshold (default: `0.01`). |
| `--batch_size`, `--dtype` | Pairs per batch and model dtype (default: per model). |
| `--device` | `auto`, `cpu`, `cuda[:n]` or `mps`. `auto` selects MPS on a Mac; use `cpu` there for the gradient-based methods (see below). |
| `--splits_dir`, `--out` | Input and output folders; `{model}` is replaced by the model folder name. |
| `--overwrite` | Discover circuits again even if they have a record. |

`select_kstar` reads the records of one model, prints the median faithfulness at each budget, and writes every circuit trimmed to k* edges to `analysis/<model>-k<k*>_multi/results/`, with the same file names.

| Argument | Purpose |
| --- | --- |
| `--model` | Model name or folder name, for example `pythia1b`. |
| `--tau` | Median faithfulness that k* must reach (default: `0.5`). |
| `--results_dir`, `--out` | Input and output folders (`{model}` and `{kstar}` are replaced). |
| `--dry_run` | Print the curve and k* without writing the trimmed records. |

On several GPUs, pin one card (`CUDA_VISIBLE_DEVICES=0`); TransformerLens otherwise spreads the model over the cards.

## Per-model settings

`DiscoveryConfig.for_model(name)` sets the batch size, dtype and budgets by model size. The exported circuit has as many edges as the largest budget, and the smaller budgets are measured within the same run.

| Models | Batch | Dtype | Budgets |
| --- | --- | --- | --- |
| Pythia-14M | 10 | float32 | 50, 100, 200 |
| GPT-2, Pythia-410M, Qwen2.5-0.5B | 10 | float32 | 100, 200, 500, 1000 |
| GPT-2-large | 10 | float32 | 200, 500, 1000, 2000, 4000 |
| Pythia-1B, Qwen2.5-1.5B, Llama-3.2-1B | 8 | float32 | 100, 200, 500, 1000 |
| Pythia-2.8B | 4 | float32 | 100, 200, 500, 1000 |
| Qwen2.5-3B | 4 | float32 | 500, 1000, 2000, 4000 |
| Llama-3.2-3B | 4 | float32 | 200, 500, 1000, 2000 |
| Pythia-6.9B, Qwen2.5-7B | 2 | bfloat16 | 200, 500, 1000, 2000, 4000 |

Other models fall into the same size classes by name (`7B`, `6.9b`, `8B`; `3B`, `2.8b`; `1.5B`, `1B`; the rest). Any setting can be overridden:

```python
from discovery import DiscoveryConfig

config = DiscoveryConfig.for_model("EleutherAI/pythia-6.9b", dtype="float32", batch_size=1)
```

## Python use

```python
from discovery import CircuitDiscovery, DiscoveryConfig, load_model

config = DiscoveryConfig.for_model("EleutherAI/pythia-1b", tasks=["Goal", "IOI"], device="cuda")
model = load_model(config.model, config.device, config.dtype)
paths = CircuitDiscovery(config).run(model)     # {"goal_v1_s0": ".../goal_v1_s0_results.json", ...}
```

`load_model` returns a TransformerLens `HookedTransformer` with the hook points that EAP needs (`prepare_for_eap` sets them on a model you load yourself). All parameters keep `requires_grad`, since freezing them changes the EAP-IG scores.

`DiscoveryConfig` fields:

| Field | Default | Meaning |
| --- | --- | --- |
| `model` | `EleutherAI/pythia-14m` | Hugging Face name |
| `tasks` | `None` | Task names, case ignored; `None` runs all tasks |
| `variants` | `("v1", "v2", "v3")` | Variant suffixes; empty for unsuffixed split files |
| `n_splits` | `3` | Splits per task and variant |
| `top_k`, `k_sweep` | `200`, `None` | Exported budget and measured budgets |
| `batch_size`, `ig_steps`, `method` | `10`, `3`, `EAP-IG-inputs` | Passed to `EAPConfig` |
| `intervention`, `acdc_threshold` | `patching`, `0.01` | Passed to `EAPConfig` |
| `dtype`, `device` | `float32`, `auto` | Model loading |
| `splits_dir`, `out_dir` | `./analysis/{model}/splits_variants`, `./analysis/{model}_multi/results` | `{model}` is the model folder name |
| `overwrite` | `False` | Discover circuits again even if they have a record |

## Tasks

```python
from discovery import TASKS, get_task, select_tasks

get_task("goal")                     # Task(name='Goal', family='SemanticRoles', role='Goal', ...)
select_tasks(["IOI"], ["v1", "v2"])  # IOI_v1, IOI_v2
```

A task reads the split files whose stem is its lower-cased name with the variant and split suffix, for example `factual_country_v1_s0.csv` for `Factual_Country`.

| Task | Family | Operation type | Logical category |
| --- | --- | --- | --- |
| IOI | IOI | selection | PREDICATE |
| GreaterThan | GreaterThan | comparison | OPERATOR |
| Location, Time, Path, Beneficiary, Goal, Instrument, Source, Topic | SemanticRoles | binding | ROLE |
| SVA | SVA | agreement | none |
| Factual_Country, Factual_Continent, Factual_Language | Factual | recall | none |
| CG_\<task\> for the 29 CausalGym tasks (`CG_agr_sv_num_pp`, `CG_filler_gap_obj`, ...) | CausalGym | the CausalGym family: agreement, npi, garden_path, subordination, cleft, filler_gap | none |

The operation type and logical category are labels stored with each record for the later stages. A new task is one more `Task(name, family, role)` in `discovery/tasks.py`, whose lower-cased name matches its split files.

## Circuit records

Each record is a JSON file:

| Key | Contents |
| --- | --- |
| `meta` | Task (with variant), family, role, model folder name, operation type, logical category, registry id, OWL path |
| `layer0` | The same labels with the attribution method, the intervention, `top_k` and checkpoint step |
| `layer1.circuit` | `nodes` (`name`, `layer`, `type`: `attn` or `mlp`, sorted by layer) and `edges` (`name`, `source`, `target`, `score`, sorted by score), with counts, `n_layers` and `n_heads` |
| `layer1.metrics` | The [EAP results](eap.md) (`faithfulness`, `baseline_performance`, `circuit_performance`, `ablated_performance`, `k_sweep`, sizes), `acdc` for ACDC, `AccT` (circuit performance) and `DeltaT` (full model minus empty graph) |
| `layer1.validation` | Epsilon-minimality and permutation p-value (`null` unless `compute_validation` is set) |
| `inputs` | The prompt `pairs` (texts, answers and answer token ids) with `n_pairs`, the split file they come from (`pairs_file`) and its SHA-256, and the discovery `settings` (model, method, intervention, budgets, `ig_steps`, `acdc_threshold`, batch size, dtype); absent in records of schema 1.0 |
| `layer2`, `layer3` | `null`; filled by the CFS and ILP stages and kept when a circuit is discovered again |

The circuit's node list leaves out the `logits` node, while edges into `logits` are kept.

```python
from discovery import circuit_record, load_records, reconstruct_graph, write_record

records = load_records("./analysis/pythia1b_multi/results")   # {"goal_v1_s0": {...}, ...}
graph = reconstruct_graph(model, records["goal_v1_s0"])        # or the path of a record
```

`reconstruct_graph` builds the model's EAP graph with the stored nodes and edges switched on and the stored edge scores, ready for `eap.evaluate_graph`. `circuit_record(task, model_name, results, graph)` and `write_record(record, path)` write a record for a circuit discovered with `eap` directly; pass `inputs=discovery_inputs(pairs_path, settings)` to store its prompts and settings. In a trimmed record, `inputs.settings.top_k` is the budget of the discovery run.

## Choosing k*

k* is the smallest budget at which the median faithfulness over all circuits of the model reaches `tau`. If no budget does, k* is the largest budget. Circuits whose full model does not score above the empty circuit (`contrast_valid` false) are left out of the median, and `select_kstar` names them; they are still trimmed and written.

```python
from discovery import select_kstar

sel = select_kstar("./analysis/pythia14m_multi/results", tau=0.5,
                   out_dir="./analysis/pythia14m-k{kstar}_multi/results")
sel["kstar"], sel["curve"], sel["excluded"]    # 50, {50: 0.56, 100: 0.73, 200: 0.88}, [...]
```

`select_kstar` returns k*, its median faithfulness, whether `tau` was reached, the median curve, the number of circuits and those left out of the median, and the folder it wrote (none without `out_dir`). The script `select_kstar` calls it. Its steps are also available on their own: `records_with_sweep`, `contrast_valid`, `median_curve`, `choose_kstar` and `derive_pool`.

Top-k circuits are nested: trimming a circuit to its k* edges of highest absolute score gives the circuit that a run at k* would export. In a trimmed record, faithfulness and circuit performance are the values measured at k*. `DeltaT` does not depend on the budget; `delta_t_budget` keeps the size of the exported circuit. `layer3` is cleared so that the ILP stage learns again on the trimmed circuit.

The sweep assumes that evaluation leaves the following attributions unchanged. `check_backend` tests this on a device and exits with a non-zero code if it fails:

```bash
python -m discovery.scripts.check_backend --device cuda
```

The check passes on CPU. On Apple MPS, attributions drift after evaluations, and the gradient-based methods (EAP, the EAP-IG methods and clean-corrupted) can give scores far from those on the CPU: on the Pythia-14M splits, the top edges and the circuits' faithfulness changed. `attribute` warns when one of these methods runs on MPS; discover on the CPU or on CUDA.

## Comparing circuits

`discovery.compare` reads the records of one folder and compares the circuits at a budget `k` (the `k` edges of largest absolute score):

```python
from discovery import load_records, faithfulness_curves, overlap_by_relation, overlap_by_framing
from discovery import shared_edges, edge_frequency, edge_presence, accuracy_vs_faithfulness

recs = load_records("./analysis/pythia14m_multi/results")
faithfulness_curves(recs, by="task")        # {task: {budget: [q25, median, q75]}}
overlap_by_relation(recs, k=40)              # Jaccard overlaps of circuit pairs: same task and
                                             # framing (other splits), same task in another
                                             # framing, or another task
overlap_by_framing(recs, "sva", k=40)        # {framing: {framing: mean overlap}} for one task
overlap_by_framing(recs, "sva", k=40, unit="nodes")   # the same on components (heads and MLPs)
shared_edges({k: r for k, r in recs.items() if k.startswith("sva_")}, k=40)
edge_frequency(recs, k=40)                   # {edge: number of circuits that contain it}
edge_presence(recs, k=40)                    # {edge: {circuit: whether it contains the edge}}
accuracy_vs_faithfulness(recs, coverage, k=40)  # share of valid pairs the model gets right
                                                 # against faithfulness at k, with Spearman's rho
```

The overlap of two circuits is the Jaccard index of their edge sets, |A ∩ B| / |A ∪ B|, or with `unit="nodes"` of their component sets, without the input and the logits that every circuit has. `coverage` is the `coverage` block of the filter's `coverage.json`. `top_edges`, `top_nodes`, `jaccard` and `edge_overlap` (every pair of circuits) are also in `discovery.compare`.

Overlap compares the structure of circuits; `transfer_faithfulness` compares what they do. It runs every circuit on the pairs of every other split, with the edges outside the circuit patched as in discovery, and returns its faithfulness there:

```python
from discovery import load_model, transfer_by_framing, transfer_faithfulness

model = load_model("EleutherAI/pythia-14m", "cpu")
sva = {k: r for k, r in load_records("./analysis/pythia14m-k40_multi/results").items() if k.startswith("sva_")}
scores = transfer_faithfulness(model, sva, "./analysis/pythia14m/splits_variants")
transfer_by_framing(scores, task="sva")      # {circuit framing: {pairs framing: mean faithfulness}}
```

The split of a circuit's key is its pair file, `<splits_dir>/<key>.csv`. A circuit is not run on its own split, so the diagonal of `transfer_by_framing` is measured on held-out pairs of the same framing.

Two summaries describe one circuit from its record, with no model run:

```python
from discovery import circuit_composition, faithfulness_area, group_values

faithfulness_area(recs["sva_v1_s0"])        # {'area': 0.64, 'distance': 0.36}
circuit_composition(recs["sva_v1_s0"], k=40)
# {'edges': 40, 'components': 14, 'heads': 8, 'mlps': 6, 'first_layer': 0, 'last_layer': 5,
#  'into_q': 1, 'into_k': 0, 'into_v': 12, 'into_mlp': 19, 'into_logits': 8, 'from_input': 3}
areas = group_values({key: faithfulness_area(r)["area"] for key, r in recs.items()}, by="task")
```

`faithfulness_area` is the area under the circuit's faithfulness curve over the budgets of its sweep, with the budget axis rescaled to [0, 1] (log scale by default, `scale="linear"` for a linear one): 1 for a circuit that recovers the full model at every budget. `distance` is the area between the curve and 1, which also counts faithfulness above 1. The area summarises a circuit over all sizes, with no choice of `k*`; compare it only between records swept over the same budgets. `circuit_composition` counts what the circuit's `k` edges join: components, heads and MLPs, the layers they span, and the edges by where they end (a head's query, key or value, an MLP, the logits) and by whether they leave the input. `group_values` groups any such per-circuit value by task or framing, for `viz.plot_by_group`.

## CPU and GPU

Discovery on CPU and on GPU gives the same circuits up to small numerical differences. On five Pythia-14M circuits, the nodes and edges agree, the edge scores and performance values differ by less than 6e-3 and faithfulness by less than 4e-5; two edges with nearly equal scores can swap places in the edge list.
