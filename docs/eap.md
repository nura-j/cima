# Circuit Discovery (EAP)

This module finds circuits with edge attribution patching (EAP) and its integrated-gradients variant EAP-IG (Hanna et al., 2024), and with six other scoring methods, ACDC (Conmy et al., 2023) among them. Every edge between model components is scored by how much of the difference between a clean and a corrupted prompt passes through it. The highest-scoring edges form the circuit, which is then evaluated by patching every other edge with corrupted activations (or with zero or mean activations).

The module is imported as `eap`. It works with TransformerLens `HookedTransformer` models and reads the pair files written by [data_generation](variants.md).

## Model setup

```python
import transformer_lens as tl

model = tl.HookedTransformer.from_pretrained("EleutherAI/pythia-1b", device="cuda")
model.cfg.use_attn_result = True
model.cfg.use_split_qkv_input = True
model.cfg.use_hook_mlp_in = True
model.cfg.ungroup_grouped_query_attention = True    # needed for Qwen2.5 and Llama-3.2
```

`attribute` raises an `AssertionError` if any of these is missing.

## Configuration

```python
from eap import EAPConfig

config = EAPConfig(
    method="EAP-IG-inputs",     # see the methods table below
    intervention="patching",    # or "zero", "mean", "mean-positional"
    ig_steps=3,                 # integrated-gradient steps
    acdc_threshold=0.01,        # ACDC only
    top_k=200,                  # edges in the exported circuit
    batch_size=10,              # pairs per batch
    k_sweep=[100, 200, 500],    # also measure faithfulness at these budgets
    track_last_token_only=False,
    log_dir=None,               # set to write <log_dir>/eap_graphs/<model>_graph_step_<step>.json/.pt
    save_json=True,
    save_pt=True,
    compute_validation=False,   # epsilon-minimality and permutation test (slow)
    epsilon=0.05,
    n_permutations=100,
    validation_verbose=True,
)
```

The defaults are EAP-IG on the inputs, three steps and batches of ten pairs. The [discovery](discovery.md) module sets `top_k` and `k_sweep` per model.

## Discovering a circuit

```python
from eap import EAPAnalyzer, EAPConfig

analyzer = EAPAnalyzer(EAPConfig(top_k=500, k_sweep=[100, 200, 500]))
results, graph = analyzer.analyze(model, "./analysis/pythia1b/splits_variants/goal_v1_s0.csv",
                                  model_name="pythia1b")

results["faithfulness"]                  # recovered share of the full-minus-empty contrast
results["k_sweep"]["200"]["faithfulness"]
graph.count_included_edges()             # at most 500 after pruning
```

The pair file needs the columns `clean`, `corrupted`, `correct_idx` and `incorrect_idx`. The analyzer:

1. scores every edge with `attribute`, using the CNP metric (the log-probability gap between the correct and incorrect answer at the last token);
2. keeps the `top_k` edges by absolute score, then prunes components that have lost all incoming or all outgoing edges; a circuit can therefore have fewer than `top_k` edges;
3. evaluates the full model, the circuit and the empty graph on the same pairs, and computes faithfulness as `(circuit - empty) / (full - empty)`;
4. evaluates each budget of `k_sweep`. Scores do not depend on the budget and top-k circuits are nested: each budget costs one evaluation.

Results:

| Key | Meaning |
| --- | --- |
| `baseline_performance` | Mean CNP of the full model |
| `circuit_performance` | Mean CNP with only the circuit's edges passing clean activations |
| `ablated_performance` | Mean CNP of the empty graph |
| `faithfulness`, `faithfulness_simple` | `(circuit - empty) / (full - empty)` and `circuit / full` |
| `contrast_gap`, `contrast_valid` | `full - empty`, and whether it is positive. Faithfulness means something only when the full model prefers the target more than the corrupted run does; otherwise the analyzer prints a warning. |
| `k_sweep` | `{budget: {circuit_performance, faithfulness}}` when `k_sweep` is set |
| `num_edges_in_circuit`, `num_nodes_in_circuit` | Size of the circuit |
| `performance_drop`, `performance_drop_pct` | `full - circuit`, absolute and in percent |
| `method`, `intervention` | The scoring method and the intervention |
| `acdc` | ACDC only: the threshold (relative and absolute), the edges kept, removed and dropped, the number of evaluations, and the performance and faithfulness of the ACDC circuit |
| `epsilon_minimal`, `permutation_pvalue`, `statistically_significant` | Only with `compute_validation` |

For an attention-only model (`model.cfg.attn_only`), the MLP nodes of the graph keep their place but have no edges, which leaves them out of every circuit.

## Lower-level use

```python
from functools import partial
from eap import Graph, PairDataset, attribute, cnp_metric, evaluate_graph, evaluate_baseline

loader = PairDataset("./analysis/pythia1b/splits_variants/goal_v1_s0.csv").to_dataloader(10)
graph = Graph.from_model(model)
attribute(model, graph, loader, partial(cnp_metric, loss=True, mean=True),
          method="EAP-IG-inputs", ig_steps=3)
graph.apply_topn(200, True)                     # by absolute score, then pruned
circuit = evaluate_graph(model, graph, loader, partial(cnp_metric, loss=False, mean=False))
full = evaluate_baseline(model, loader, partial(cnp_metric, loss=False, mean=False))
graph.to_json("goal_v1_s0.json")                # Graph.from_json reloads it
```

`graph.apply_threshold`, `graph.apply_greedy` and `graph.prune` are the other selection rules; `graph.to_image(path)` draws the circuit (needs `pygraphviz`).

## Methods

| Method | Scores |
| --- | --- |
| `EAP-IG-inputs` | Gradients averaged over `ig_steps` interpolations of the input embeddings from corrupted to clean (the default) |
| `EAP-IG-inputs-vary-length` | For pairs whose clean and corrupted prompts differ in length: the activation differences, the gradients and the interpolation are taken at each prompt's last token only. On pairs of equal length it approximates `EAP-IG-inputs` (Spearman 0.97 on the SVA pairs of the custom test model) |
| `EAP` | One gradient at the clean input times the activation difference |
| `EAP-IG-activations` | Integrated gradients over interpolated activations instead of input embeddings |
| `clean-corrupted` | Gradients averaged over the clean and the corrupted input |
| `information-flow-routes` | Information flow routes (Ferrando et al., 2024); no metric needed |
| `exact` | Patching each edge in turn on the whole graph; one evaluation per edge, for small models |
| `ACDC` | Automatic circuit discovery (Conmy et al., 2023), below |

`intervention` sets what a removed edge receives: `patching` (the corrupted activations, the default), `zero`, `mean` or `mean-positional` (the mean activations over the clean prompts, overall or per position). It applies in attribution and in evaluation, so with `zero` or `mean` the empty circuit is the fully ablated model. `EAP-IG-inputs`, its unequal-length variant and `clean-corrupted` need `patching`; `EAPConfig` rejects the other combinations. With `attribute` directly, the mean interventions need an `intervention_dataloader`; `EAPAnalyzer` uses the pairs themselves.

### ACDC

ACDC visits the nodes from the logits back to the input and removes each incoming edge in turn, starting from the full graph. A removal is kept when it changes the metric by less than `acdc_threshold` times `|metric(full) - metric(empty)|`; otherwise the edge is restored. An edge's score is the change of the metric when it was removed, which ranks the edges for the budgets of `k_sweep`. Every edge ends up in one of three groups:

* **kept**: tested and restored, so it changes the metric by at least the threshold;
* **removed**: its removal changed the metric by less than the threshold;
* **dropped**: its parent or child left the circuit. When every input of a node is removed, the node outputs its corrupted activation, and its outputs leave the circuit even if they were kept.

The circuit left at the end is ACDC's own circuit. The analyzer reports its size and faithfulness under `results["acdc"]`, next to the top-k circuits of `k_sweep`, and `graph.acdc_circuit` holds it after `attribute`. ACDC costs one evaluation per tested edge, about as much as `exact`: a few minutes for Pythia-14M on a CPU, and hours for GPT-2 small. Larger thresholds give smaller circuits:

```python
results, graph = EAPAnalyzer(EAPConfig(method="ACDC", acdc_threshold=0.03, top_k=100,
                                       k_sweep=[25, 50, 100])).analyze(model, "sva_v1_s0.csv")
results["acdc"]["edges"], results["acdc"]["faithfulness"]
```

`notebooks/discovery_methods_check.ipynb` runs every method and intervention on one split and checks them against direct computations: each exact score against removing that edge alone, the three groups of ACDC, and the full and empty model of each intervention.

## Prompt length

Activations are compared position by position, and clean and corrupted prompts are therefore padded to the longest prompt of their batch. With `EAP-IG-inputs`, a batch whose clean and corrupted prompts pad to different lengths is skipped with a message, and the scores average over the remaining batches. Pools filtered with the default token-count check have no such batches. Pools filtered with `--allow_unequal_length` can: in a Pythia-14M split of the path role in framing v2, for example, two of five batches are skipped. `EAP-IG-inputs-vary-length` keeps such batches.

## Validation statistics

```python
from functools import partial
from eap import compute_validation_statistics, cnp_metric

stats = compute_validation_statistics(graph=graph, model=model, dataloader=loader,
                                      metric_fn=partial(cnp_metric, loss=False, mean=False),
                                      baseline_performance=full.mean().item(),
                                      epsilon=0.05, n_permutations=100)
stats["epsilon_minimal"], stats["permutation_pvalue"]
```

Epsilon-minimality removes each circuit edge in turn and checks that performance drops by more than `epsilon`; the permutation test compares the circuit with random circuits of the same size.
