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
| `information-flow-routes` | Information flow routes (Ferrando et al., 2024); no metric needed. A position where no source contributes to a node's input (as for the inputs of layer 0, whose residual also holds the positional embedding) adds no importance; EAP-IG's version leaves those scores NaN |
| `exact` | Patching each edge in turn on the whole graph, without pruning, so that each score is that edge alone; one evaluation per edge, for small models |
| `ACDC` | Automatic circuit discovery (Conmy et al., 2023), below |

`intervention` sets what a removed edge receives: `patching` (the corrupted activations, the default), `zero`, `mean`, `mean-positional` or `mean-legacy`. `mean` gives each node's mean output over every real (non-padding) token of the clean prompts; `mean-positional` gives it per position, each position averaged over the prompts that reach it, so prompts of different lengths are fine. `mean-legacy` is the mean of EAP-IG and MIB, kept for comparisons with MIB's results: one vector for every node, the mean over nodes of each node's output at the last token divided by the prompt length. The intervention applies in attribution and in evaluation, so with `zero` or a mean the empty circuit is the fully ablated model. `EAP-IG-inputs`, its unequal-length variant and `clean-corrupted` need `patching`; `EAPConfig` rejects the other combinations. With `attribute` directly, the mean interventions need an `intervention_dataloader`; `EAPAnalyzer` uses the pairs themselves.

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

## Circuit hypothesis tests

```python
from eap import Graph, PairDataset, HypothesisTestConfig, circuit_hypothesis_tests

graph = Graph.from_json("importances.json")      # a scored graph
graph.apply_topn(100, absolute=True)             # the circuit to test
loader = PairDataset("sva_v1_s1.csv").to_dataloader(20)
result = circuit_hypothesis_tests(model, graph, loader, HypothesisTestConfig())
result["sufficiency"]["passed"], result["minimality"]["n_unnecessary"]
```

`circuit_hypothesis_tests` scores the circuit set in `graph.in_graph` against the model on held-out pairs and returns one entry per test, each with its p-value and `passed`. Scores are the per-prompt log-probability gaps of `cnp_metric`; every edge outside the circuit receives the configured intervention (default `patching`), and the complement keeps every edge except the circuit's.

| Test | Question | Passes when |
| --- | --- | --- |
| `equivalence` | Does the circuit score above the model on about half of the prompts? The null hypothesis is \|P(circuit > model) − 1/2\| < `epsilon`; a binomial test at its boundary | the null is not rejected |
| `independence` | With the circuit knocked out, are the complement's scores unrelated to the model's? HSIC with Gaussian kernels (width: the median distance), permutation test | independence is not rejected |
| `sufficiency` | Is the circuit closer to the model than random circuits of its size? Distance: mean squared per-prompt difference | it beats random circuits in more than a share `quantile` of draws (binomial test) |
| `partial_necessity` | Does knocking out the circuit move the scores further from the model than knocking out random circuits of its size? | as for sufficiency |
| `minimality` | Does removing each circuit edge change the circuit's scores more than removing a random edge from the circuit grown by one random path? | no edge is found unnecessary (binomial test per edge, Bonferroni over edges) |

Random circuits grow by random walks from the input to the logits, uniform over each node's outgoing edges, until they hold at least the requested number of edges; `eap.grow_circuit` and `eap.random_path` draw them. A circuit is evaluated after pruning, as `evaluate_graph` does.

| `HypothesisTestConfig` | Default | Meaning |
| --- | --- | --- |
| `tests` | all five | Subset of `HYPOTHESIS_TESTS` |
| `intervention` | `patching` | What an edge outside the circuit receives |
| `epsilon` | 0.1 | Equivalence tolerance |
| `quantile` | 0.9 | Share of random circuits to beat (sufficiency, partial necessity, minimality) |
| `alpha` | 0.05 | Significance level |
| `n_random_circuits` | 100 | Random circuits per test |
| `n_permutations` | 1000 | HSIC permutations |
| `distance` | `l2` | `l2` (squared) or `l1` per-prompt difference |
| `max_edges` | `None` | Minimality: test only the first n circuit edges |
| `seed` | 0 | Random circuits and permutations |

`HypothesisTestConfig.quick()` uses 50 random circuits and 200 permutations. With `quantile` 0.9 and `alpha` 0.05 a circuit that beats every random circuit is significant only from 29 draws on, and with fewer random circuits sufficiency and partial necessity cannot pass. A test costs about one circuit evaluation per random circuit (two per draw for minimality, plus one per tested edge).

## Faithfulness under each intervention

```python
from eap import ablation_report, ablation_table

report = ablation_report(model, graph, loader)   # patching, zero, mean, mean-positional
print(ablation_table(report))
report["zero"]["per_prompt"]                     # median, q25, q75, p5, worst, best, n
```

For each intervention the circuit, the model and the empty circuit (every edge ablated) are scored per prompt. Faithfulness is (circuit − empty) / (model − empty), on the means and per prompt; prompts whose model and empty scores differ by less than `min_gap` are left out of the per-prompt values. Under `patching` the empty circuit is the corrupted run. Under `zero` and the mean interventions the logits still read what belongs to no node: the positional embedding (the input node is the token embedding, `hook_embed`) and the attention output biases. The mean interventions average over `intervention_dataloader` (default: the pairs themselves).

## Testing a stored circuit

```bash
python -m discovery.scripts.test_circuit --model EleutherAI/pythia-14m \
    --graph analysis/pythia14m_multi/results/sva_v1_s0_results.json \
    --pairs analysis/pythia14m/splits_variants/sva_v1_s1.csv --out results/circuit_tests/sva_v1_s0
```

The script runs the hypothesis tests and the ablation report on one circuit, a circuit record of `discovery` or a scored graph, and writes `<out>.json`. Scoring a circuit on another split of the same pool, as above, tests it on prompts it was not found on.

| Option | Meaning |
| --- | --- |
| `--model` | Hugging Face name, a custom checkpoint (`.pt`) or `interpbench` |
| `--graph` | Circuit record of `discovery` (`*_results.json`), scored graph (`.json` or `.pt`), or `reference` for the known InterpBench IOI circuit |
| `--pairs`, `--n_pairs` | Pairs to score the circuit on, and how many of them (default: all) |
| `--top_k` | Keep the top k edges by \|score\| (default: all the circuit's edges) |
| `--tests` | Hypothesis tests (default: all; none skips them) |
| `--interventions` | Interventions of the ablation report (default: all; none skips it) |
| `--test_intervention` | Intervention of the hypothesis tests (default: `patching`) |
| `--n_random`, `--n_permutations`, `--max_edges`, `--quick`, `--seed` | As in `HypothesisTestConfig` |
| `--batch_size`, `--device`, `--dtype` | Evaluation settings (default: 20, `cpu`, `float32`) |

`notebooks/evaluation_check.ipynb` checks the mean interventions, the hypothesis tests and the ablation report against direct computations, and reruns the tests of the SVA circuits reported in the paper.
