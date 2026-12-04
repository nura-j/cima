# Architectural Signatures (ILP)

This module learns, for each task, a Horn clause that describes what the task's circuits look like structurally, from positive circuits (the task's) and negative circuits (the other tasks'). A learned clause is an executable hypothesis: it can be run on any circuit, returns the components that satisfy it, and can be compared with other clauses.

The module is imported as `ilp`. It reads the circuit records of [discovery](discovery.md).

## Version

`ILPConfig.paper()` is the learner of the paper. With the stored paper circuits it gives the same clauses as the paper run for every fold and task, and the preset does not change between versions. Every file the module writes records `ilp_version` and the full configuration.

| Version | Changes |
| --- | --- |
| 1.0 | The learner of the paper, in modules, with configurable limits and the witness. |
| 1.1 | Opt-in extensions: more training circuits (`train_splits="all"`), query/key/value inputs of edges (`ports`), facts from the Causal Functional Signature (`functional`); the held-out evaluation `ilp.evaluate`; Prolog export `ilp.prolog`. `paper()` is unchanged. |

## Command line

```bash
python -m ilp.scripts.learn_signatures --model pythia1b
python -m ilp.scripts.learn_signatures --model pythia1b --variants 1 2
```

The script reads `analysis/<model>-k<k*>_multi/results/` and writes `analysis/<model>-k<k*>_multi/signatures.json`, with the Pool A, Pool B and A+B clause of every task, the Pool B search statistics and the training circuits.

| Argument | Purpose |
| --- | --- |
| `--model` | Model name or folder name. |
| `--kstar` | Edge budget of the circuits (default: the single `<model>-k*_multi` folder). |
| `--variants` | Prompt variants to learn from (default: all). |
| `--tasks` | Task keys (default: all). |
| `--splits` | `first` (the first split of each variant, as in the paper) or `all`. |
| `--results_dir`, `--out` | Input and output paths (`{model}` and `{kstar}` are replaced). |

The held-out evaluation of the paper (train on two variants, test on the third) is also available here, for the Pool A, Pool B and A+B clauses; the baselines and other controls of the paper are in the learning module.

```bash
python -m ilp.scripts.evaluate_heldout --model pythia1b                              # the paper
python -m ilp.scripts.evaluate_heldout --model pythia1b --train_splits all --ports   # extensions
```

It writes `analysis/<model>-k<k*>_multi/heldout_<preset>.json` with the macro-F1 of each pool, per-task counts and every fold (the learned clauses, their training and test counts, the Pool B search statistics). The preset name is built from the flags unless `--preset` is given.

| Argument | Purpose |
| --- | --- |
| `--train_splits` | `first` (the paper) or `all` splits of the training variants. |
| `--test_splits` | `first` (the paper; keeps the test set fixed) or `all`. |
| `--ports` | Query/key/value inputs of edges. |
| `--functional`, `--cfs_dir` | Facts from each circuit's Causal Functional Signature, read from `<cfs_dir>/<task>_v<i>_s<j>.json`. |
| `--preset` | Name stored with the results. |

## Learning a signature

```python
from ilp import ILPConfig, SignatureLearner, load_examples, witness

data = load_examples("./analysis/pythia1b-k200_multi/results")   # {task: {variant: [examples]}}
examples = [e for vs in data.values() for es in vs.values() for e in es]
positives = [e for e in examples if e.task == "ioi"]
negatives = [e for e in examples if e.task != "ioi"]

sig = SignatureLearner(ILPConfig.paper()).fit("ioi", positives, negatives)
sig.best.clause, sig.best.pool, sig.best.train_f1    # the A+B clause
sig.A, sig.B                                         # the best clause of each pool
witness(sig.best.clause, positives[0])               # {"V0": "a10.h7", "V1": "a14.h2", ...}
```

Each pool proposes candidate clauses from the training circuits. A pool's clause is the candidate with the highest training F1; ties go to the clause with fewer atoms, then to the clause text. A+B takes the better of the two clauses in the same way.

`covers(clause, example)` tests membership, `coverage(clause, examples)` gives a boolean array, and `witness` returns the components that satisfy a Pool B clause (`{}` for a satisfied Pool A clause, `None` if the circuit is not in the clause's class). `CircuitExample.from_record(record, task)` turns any circuit record into an example.

## Pool A

Pool A fills fixed templates with thresholds from the positive circuits, and adds one template per discriminative motif:

```
arch_t(C) :- size(C, N), N < max_size + 5.
arch_t(C) :- layer_span(C, Lmin, Lmax), Lmin >= lo - 1, Lmax =< hi + 1, size(C, N), N < ...
arch_t(C) :- layer_span(...), component_ratio(C, attention, R), R > mean_ratio - 0.10.
arch_t(C) :- rel_size(C, S), S =< max_rel_size + 0.05, component_ratio(C, attention, R), R > ...
arch_t(C) :- has_motif(C, m), layer_span(...), component_ratio(...), size(...).    # top 4 motifs
arch_t(C) :- has_motif(C, m), component_ratio(C, attention, R), R > ...           # 2 shared motifs
arch_t(C) :- has_skip_connections(C), size(C, N), N < ...
arch_t(C) :- has_hub_node(C), layer_span(...).
arch_t(C) :- has_motif(C, m1), has_motif(C, m2), layer_span(...), component_ratio(...), size(...).
```

Motifs are ranked by information gain over the training circuits, weighted by the motif's mean edge attribution in the positives (`motif_metric="attr_ig"`; `ig`, `gain_ratio` and `gini_drop` are the alternatives). `evaluate_pool_a(clause, features, raw)` evaluates the language; it also accepts graph atoms (`edge`, `type`, `layer`, `node`) under one existential assignment.

### Features and motifs

`circuit_features(circuit)` computes, from a record's `layer1.circuit`: node and edge counts, attention and MLP counts, relative depths (layer / n_layers: minimum, maximum, mean, span), the attention share, the relative size (nodes / (n_layers × n_heads)), the density (edges / nodes), the number of layer-skipping edges, the number of hub nodes (degree ≥ mean + one standard deviation), mean edge attribution per edge-type pair and path, and the motifs:

| Motif | Condition |
| --- | --- |
| `attn_to_attn` | at least two attention → attention edges |
| `attn_feeds_mlp`, `mlp_gates_attn` | an attention → MLP edge; an MLP → attention edge |
| `attn_chain_3`, `attn_mlp_attn_sandwich`, `scaffold_event_entity` | a path attention → attention → attention; attention → MLP → attention; attention → attention → MLP |
| `early_circuit`, `late_circuit` | minimum depth below 0.33; maximum depth above 0.67 |
| `deep_span`, `shallow_span` | depth span above 0.5; below 0.33 |
| `attn_dominant`, `balanced_mix`, `mlp_heavy` | attention share above 0.75; 0.33 to 0.67; below 0.5 with at least two MLPs |
| `has_skip_connections`, `has_hub_node` | a layer-skipping edge; a hub node |
| `early_attn_peak`, `mid_layer_attn_peak`, `late_attn_peak` | the layer with most heads at (layer + 1) / n_layers ≤ 0.3, in (0.3, 0.7), or ≥ 0.7 |

## Pool B

Pool B searches relational clauses over the circuit graph:

| Atom | Meaning |
| --- | --- |
| `pb_edge(C, U, V)` | a stored edge from U to V |
| `pb_type(U, t)` | U is an attention head (`attn`) or an MLP block (`mlp`) |
| `pb_depth_ge(U, d)`, `pb_depth_le(U, d)` | relative depth of U at least / at most d |
| `pb_gap_ge(U, V, g)`, `pb_gap_le(U, V, g)` | depth(V) − depth(U) at least / at most g |
| `pb_distinct(U, V)` | U and V are different nodes |

A clause holds if some assignment of nodes to its variables satisfies every atom; different variables may take the same node unless `pb_distinct` says otherwise. Every node variable must occur in an edge, and edges whose ends are not both stored nodes (edges into the readout) are ignored.

The search starts from one edge and refines a beam of clauses one atom at a time: a new or joining edge, a type, a depth bound from `depth_grid`, a gap bound on an edge from `gap_grid`, or an inequality. Clauses are scored by training F1 (ties: fewer false positives, fewer atoms, canonical form), and clauses that cover no positive are dropped. Alpha-equivalent clauses are identified. `generate_pool_b(..., stats=d)` reports the clauses scored, the beam levels and whether the evaluation budget ran out.

```python
from ilp import circuit_graph, find_witness, parse

pattern = parse("arch_ioi(C) :- pb_edge(C, U, V), pb_type(U, attn), pb_type(V, attn), pb_depth_ge(V, 0.75).")
find_witness(pattern, positives[0].graph)
```

## Extensions

All three are off in `ILPConfig.paper()` and combine freely, e.g. `ILPConfig.paper().with_(train_splits="all", ports=True, preset="E1_E2")`. With all of them off, every candidate clause is identical to the paper's.

**More training circuits** (`train_splits="all"`). The paper learns from the first split of each training variant, which leaves two positive circuits per task. Every split of the training variants gives up to six, from different prompt sets of the same variants. The test set is unchanged.

**Query, key and value inputs** (`ports=True`). An edge into an attention head enters through its query, key or value input, which the circuit records keep in the edge name (`a0.h1->a1.h2<k>`). Pool A gets six motifs: `q_composition`, `k_composition`, `v_composition` (at least one attention → attention edge into that input) and `q_dominant`, `k_dominant`, `v_dominant` (the most frequent of the three). Pool B can add `pb_port(U, V, p)` to an edge U → V: the edge enters input p of head V. Q- and K-composition are the classic inputs of induction and name-mover circuits.

**Functional facts** (`functional=True`). From each circuit's Causal Functional Signature ([components_analysis](components_analysis.md), computed with `--all_circuits`), Pool A gets `dla_attn_dominant` (attention heads carry more than half of the total |DLA|), `dla_negative_mass` (at least a quarter of it is negative) and `role_peak_<r>` (the shared role with most |DLA|-weighted attention). Pool B can add `pb_dla(U, pos|neg)` (|DLA| ≥ `functional_epsilon` with that sign) and `pb_role(U, r)` (a profiled head attending mostly to shared role r). This joins what components do to how they are connected.

The extensions change only which facts and refinements exist. The search limits, the selection rule and the evaluation are the same as in the paper.

Role facts describe the tokens a head attends to, so they also carry how each task's prompts are worded: in greater-than prompts spaCy tags the years as entities, which other tasks' prompts lack. `functional_roles=False` (`--no_roles`) keeps only the DLA facts.

### Measured effect

Held-out macro-F1 (train on two variants, test on the first split of the third), Pythia-14M at k\*=100 and GPT-2 at k\*=500, 27 class folds each. The depth-2 tree is the strongest control of the paper, refitted on the same training circuits.

| Setting | Pythia-14M A / B / A+B | GPT-2 A / B / A+B |
| --- | --- | --- |
| Paper | 0.253 / 0.307 / 0.312 | 0.151 / 0.229 / 0.221 |
| E1: all splits | 0.286 / 0.408 / 0.399 | 0.298 / 0.332 / 0.336 |
| E2: ports | 0.267 / 0.352 / 0.337 | 0.159 / 0.162 / 0.169 |
| E1 + E2 | 0.307 / 0.450 / **0.441** | 0.332 / 0.359 / **0.377** |
| E4: functional | 0.421 / 0.483 / 0.483 | (needs model weights) |
| E4 without roles | 0.309 / 0.278 / 0.280 | |
| E1 + E2 + E4 | 0.429 / 0.563 / 0.563 | |
| E1 + E2 + E4 without roles | 0.362 / 0.412 / 0.412 | |
| Depth-2 tree, paper data / all splits | 0.313 / 0.267 | 0.282 / 0.334 |

- More training circuits help most on both models, and the A+B gain holds against the tree refitted on the same circuits.
- Ports alone raise the training fit (GPT-2 Pool B training F1 0.36 to 0.60) but overfit two positives per task; with all splits they add 0.04 to 0.05.
- The functional gain comes from the role facts; DLA signs alone do not help. Because role facts partly encode prompt wording, E4 is not evidence of better structural description.
- Two models, one run each, and no significance test: a full comparison runs every model with the same settings and uses the model as the unit, as in the paper.
## Running clauses in Prolog

Learned clauses are Prolog. `ilp.prolog` writes circuits as facts in the vocabulary of both pools, with rules for the Pool B bounds, so a clause can be run in any Prolog system:

```python
from ilp import write_program

circuits = {"goal_v1_s0": data["goal"][1][0], "ioi_v1_s0": data["ioi"][1][0]}
write_program("circuits.pl", circuits, clauses=[sig.best.clause])
```

```bash
swipl -g "forall((circuit(C), once(arch_ioi(C))), writeln(C))" -t halt circuits.pl
```

Without `once`, Prolog returns a circuit once for every satisfying assignment of the clause's variables. Node atoms are qualified by the circuit (`'goal_v1_s0/a3.h2'`), so many circuits share one database. Facts: `circuit/1`, `size/2`, `rel_size/2`, `component_ratio/3`, `layer_span/3`, `has_motif/2`, `skip_connections/2`, `hub_count/2`, `has_skip_connections/1`, `has_hub_node/1`, `node/2`, `type/2`, `layer/2`, `edge/3`, `pb_edge/3`, `pb_type/2`, `depth/2`, and with the extensions `pb_port/3`, `pb_dla/2`, `pb_role/2`. `pb_depth_ge/le`, `pb_gap_ge/le` and `pb_distinct` are rules over `depth/2`. In the program, the edge atoms of a Pool B clause come first, so that Prolog binds nodes through the circuit's edges; the meaning is unchanged.

In SWI-Prolog 9, every stored paper clause and every extension clause of Pythia-14M and GPT-2 (430 clauses on 151 circuits, 32,177 checks) holds for exactly the circuits for which the Python evaluator returns true.

## Configuration

```python
from ilp import ILPConfig

ILPConfig.paper()                       # the paper (equal to ILPConfig())
ILPConfig(beam_width=16, max_literals=9, preset="wider_search")
```

| Field | Paper | Meaning |
| --- | --- | --- |
| `motif_metric` | `attr_ig` | Ranking of discriminative motifs |
| `max_ranked_motifs`, `template_motifs`, `common_motif_templates` | 8, 4, 2 | Motifs ranked; motifs with their own template; shared motifs with a template |
| `layer_margin`, `size_margin`, `ratio_margin`, `rel_size_margin` | 1, 5, 0.10, 0.05 | Margins of the Pool A thresholds |
| `beam_width` | 8 | Clauses kept per search level |
| `max_evaluations` | 1,200 | Clauses scored per search |
| `max_candidates` | 64 | Clauses returned, best first (only the best is selected) |
| `max_edges`, `max_literals` | 3, 7 | Size limits of a Pool B clause |
| `depth_grid`, `gap_grid` | (0.25, 0.5, 0.75), (0, 0.25, 0.5) | Bounds used by depth and gap atoms |
| `train_splits` | `first` | Splits of the training variants learned from |
| `ports`, `functional` | off | Extensions |
| `functional_epsilon` | 0.05 | \|DLA\| from which a component is signed |
| `preset` | `paper` | Name stored with the outputs |

`config.to_dict()` (with `ilp_version`) is what the outputs record.

## Syntactic summary and distance

```python
from ilp import clause_summary, nearest_summary, syntactic_distance

s1 = clause_summary(sig.best.clause, motifs=["attn_to_attn"])
s2 = clause_summary("arch_goal(C) :- pb_edge(C, U, V), pb_type(U, attn).")
syntactic_distance(s1, s2)
nearest_summary(s1, {"goal": s2})                  # ("goal", distance)
```

A summary is (n, d, P, ℓ, M, c): one clause, the nesting depth of the body, the predicate set, the body length, the given motif identifiers, and complexity ℓd/10. The distance is

d_syn = 0.10 |n₁ − n₂| + 0.10 Δ(d₁, d₂) + 0.20 [1 − J(P₁, P₂)] + 0.10 Δ(ℓ₁, ℓ₂) + 0.10 Δ(c₁, c₂) + 0.40 [1 − J(M₁, M₂)],

with Δ(a, b) = |a − b| / max(a, b, 1) and J the Jaccard similarity, J(∅, ∅) = 1. `syntactic_distance_terms` gives the six terms, and `weights` changes their weights.

## Reproducing the paper

With the stored k* circuits, `ILPConfig.paper()` reproduces the paper run exactly for Pythia-14M and GPT-2 (27 fold–task cases each, train on two variants and test on the third): the same Pool A and Pool B candidate lists, the same A, B, A+B and A-without-motifs clauses with the same training F1, and the same descriptive refit on all variants. Clause summaries and d_syn equal the original on all 558 distinct stored clauses.

Things to know about the paper version (kept as they are):

- The circuit records store the input node with type `mlp` at layer 0, so it counts as an MLP block in the features, input → head edges count as MLP → attention edges, and `pb_type(U, mlp)` can bind it.
- Edges into the readout count in the density and the degrees, and the readout counts as layer 0 for skip connections, which inflates `skip_connections` (Pythia-14M: mean 58.6, against 45.1 without the input node and the readout edges).
- On the 344 k* circuits of the twelve models (the first split of each task and variant), 15 of the 18 motifs occur; eight hold for every circuit (`attn_feeds_mlp`, `attn_mlp_attn_sandwich`, `deep_span`, `early_circuit`, `has_hub_node`, `has_skip_connections`, `late_circuit`, `mlp_gates_attn`) and `attn_to_attn` for all but three. The minimum depth is 0 for every circuit. These motifs and the `Lmin` bound do not discriminate.
- The attention-peak motifs place a layer at (layer + 1) / n_layers, the other depth features at layer / n_layers.
- Learning uses the first split of each variant, so each training fold has two positive circuits per task.

## Differences from the original code

- One module per part (features, Pool A, Pool B, clause language, learner, records) instead of one 2,000-line file that also held an older OWL-based learner and a learner class the paper does not use; the semantic-ILP pipeline (`ilp_integration`, `predicate_extraction`, `task_config`, the CSV adapter and the missing `ilp_sem`) is not part of the module.
- All search limits and template margins are fields of `ILPConfig`, and the Pool B search reports its statistics.
- The matcher returns the satisfying assignment (`witness`), not only whether one exists.
- The loader groups circuits by variant number, so a task with variants 1 and 3 only no longer stops the run.
- The syntactic distance is computed by the same function as in the original, with named weights.
- Version 1.1 adds the extensions and the held-out evaluation; with them off, the learner is unchanged.
