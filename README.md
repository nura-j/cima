# <picture><source media="(prefers-color-scheme: dark)" srcset="docs/figures/cima_icon_dark.svg"><img src="docs/figures/cima_icon.svg" alt="" height="40"></picture> CIMA: A Toolkit for Circuit Investigation and Model Analysis

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)

CIMA links the stages of a mechanistic interpretability study in one pipeline: it generates minimal prompt pairs, filters them for each model, discovers and evaluates circuits, and analyses their components and the model's representations, for pre-trained TransformerLens models and for models trained in the toolkit, after training or on checkpoints saved during training. Every stage stores its output with the prompts and settings that produced it, so a circuit can be rerun, compared across tasks, framings and models, and checked.

![The modules of CIMA and the files they exchange](docs/figures/cima_architecture.png)

| Module | What it does | Guide |
| --- | --- | --- |
| `data_generation` | Minimal pairs for 43 tasks: 14 generated in three framings each (indirect object identification, greater-than, subject-verb agreement, three factual recall tasks and eight semantic roles) and the 29 syntactic suites of CausalGym; per-model filtering with a coverage report; disjoint splits | [variants](docs/variants.md), [filtering](docs/filtering.md) |
| `eap`, `discovery` | Eight circuit discovery methods (EAP, EAP-IG, ACDC, exact patching and others), faithfulness over a sweep of edge budgets, selection of one budget k\* per model, functions that compare stored circuits, five hypothesis tests of a circuit and its faithfulness under patching, zero and mean ablation | [eap](docs/eap.md), [discovery](docs/discovery.md) |
| `components_analysis` | Direct logit attribution, the logit lens and attention-role profiles of a circuit's components or of the whole model; activation patching and causal tracing | [components_analysis](docs/components_analysis.md) |
| `dynamics` | Intrinsic dimension, linguistic probes, the Hessian spectrum and output monitoring while a model trains; probes on any labels of a pre-trained model | [dynamics](docs/dynamics.md) |
| `custom_models` | Small TransformerLens models defined and trained on the generated pools, whose checkpoints go through the same filtering, discovery and analyses | [custom_models](docs/custom_models.md) |
| `export` | Circuit and component records as OWL graphs in a store queried with SPARQL across models | [export](docs/export.md) |
| `viz` | One figure style for the toolkit, and plots of filtering coverage, faithfulness by circuit size, circuit overlap and circuits over training | [viz](docs/viz.md) |
| `benchmarks` | The tasks of MIB's circuit localization track as pair files, circuits scored as MIB scores them (CPR, CMD) and saved in its submission layout, and edge AUROC of every method against the known circuits of InterpBench's IOI model and 84 Tracr models | [benchmarks](docs/benchmarks.md) |

`ilp` provides the circuit features and architectural signatures that `export` writes into the graphs ([ilp](docs/ilp.md)).

## Setup

With conda, which also installs Graphviz for circuit graph images:

```bash
conda env create -f environment.yml
conda activate cima
```

With pip only (Python 3.11):

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Gated models such as Llama-3.2 need their licence accepted on the Hugging Face Hub and `huggingface-cli login`. Gradient-based discovery methods give wrong scores on Apple MPS; use the CPU or CUDA (`--device cpu`).

## Quick start: subject-verb agreement on Pythia-14M

Run all commands from the repository root. Each command has a Python equivalent, described in the guides.

```bash
# 1. Pairs: generate once, filter for the model, split into disjoint sets
python -m data_generation.scripts.generate_variants --tasks sva
python -m data_generation.scripts.filter_variants --model EleutherAI/pythia-14m --tasks sva
python -m data_generation.scripts.split_variants --model pythia14m

# 2. Circuits: discover on every split, then choose k* (20 for these circuits) and trim every circuit to it
python -m discovery.scripts.discover --model EleutherAI/pythia-14m --tasks SVA --device cpu \
    --k_sweep 5,10,20,30,40,50,75,100,150,200,300,400
python -m discovery.scripts.select_kstar --model pythia14m

# 3. Evaluation: hypothesis tests and ablations of one circuit on pairs it was not found on
python -m discovery.scripts.test_circuit --model EleutherAI/pythia-14m \
    --graph analysis/pythia14m-k20_multi/results/sva_v1_s0_results.json \
    --pairs analysis/pythia14m/splits_variants/sva_v1_s1.csv --quick --out results/sva_v1_s0_test

# 4. Components: DLA, role profiles and the logit lens of the circuit; causal tracing over MLPs
python -m components_analysis.scripts.compute_cfs --model EleutherAI/pythia-14m --tasks sva \
    --contrast --logit_lens
python -m components_analysis.scripts.patch --model EleutherAI/pythia-14m \
    --pairs ./analysis/pythia14m/splits_variants/sva_v1_s0.csv --method tracing --component mlp --plot
```

The outputs are plain CSV and JSON files: pools in `data/variants`, filtered pairs and coverage reports in `data/variants_filtered/<model>`, splits in `analysis/<model>/splits_variants`, circuit records in `analysis/<model>_multi/results` and, trimmed to k\*, in `analysis/<model>-k<k*>_multi/results`, and component analyses in `analysis/cfs_scaled/<model>` and `analysis/patching/<model>`. BLiMP and the RAVEL prompts of MIB are downloaded on first use.

Circuits of several runs can then be compared, for instance their edge overlap within and across framings:

```python
from discovery import load_records, overlap_by_relation

records = load_records("analysis/pythia14m-k20_multi/results")   # the folder select_kstar wrote
overlap_by_relation(records)   # overlaps for: same task and framing, same task other framing, other task
```

## Custom models and training dynamics

```bash
python -m custom_models.scripts.train --tasks sva --variants v1 v2 --out models/tiny \
    --save_checkpoints all --track probes id
python -m data_generation.scripts.filter_variants --model models/tiny/tiny.pt --tasks sva
python -m data_generation.scripts.split_variants --model tiny
python -m discovery.scripts.discover --model models/tiny/tiny.pt --tasks SVA
```

The checkpoint path replaces the model name in every script. With `--save_checkpoints all`, discovery and component analysis can follow a circuit across the saved checkpoints ([custom_models](docs/custom_models.md)); `dynamics.scripts.train` trains models on ABSynth corpora with the same analyses ([dynamics](docs/dynamics.md)).

## Export and queries

```bash
python -m export.scripts.export_owl --model pythia14m --cfs_dir analysis/cfs_scaled --merge
python -m export.scripts.query_store load analysis/export
python -m export.scripts.query_store query components --model pythia14m --kind AttentionHead --min_abs_dla 0.5
```

## Benchmarks

```bash
python -m benchmarks.scripts.run_mib --models gpt2 --tasks ioi --eval_examples 100
python -m benchmarks.scripts.run_mib --models interpbench --tasks ioi
```

The first command scores EAP-IG circuits of GPT-2 on MIB's IOI task, the second scores the method against the known circuit of the InterpBench model. Scores go to `results/mib/results`, and the edge scores to `results/mib/circuits` in the layout of a MIB submission. `benchmarks.scripts.run_interpbench` scores the methods on InterpBench's Tracr models, whose inputs are written once in a separate environment ([benchmarks](docs/benchmarks.md)).

## Demo notebook

`notebooks/demo.ipynb` is a short tour of the case study of the paper, subject-verb agreement in Pythia-14M, on a laptop CPU: it generates and filters the pairs, discovers, compares and tests the circuits, analyses their components and optionally follows a custom model's circuit over training. `notebooks/demo_full.ipynb` runs the same study with every analysis, and exports and queries the records. Their outputs go to `demo_run/`.

## Checks

`notebooks/` holds one notebook per module that runs it end to end and checks its output against a direct computation, for instance the full and empty circuits against the clean and corrupted runs, exact patching against single-edge removal, and DLA against the decomposition of TransformerLens.

## Extending

A new task is added as a generator configured by a dataclass, or as a file of pairs in the same format; filtering, discovery and the analyses then apply unchanged. New token-role labellers are registered with the attention-role profiles. Models are reached through TransformerLens.

## License

GPLv3; see [LICENSE](LICENSE). The datasets and models that CIMA downloads keep their licences: BLiMP (CC BY 4.0), RAVEL via MIB (MIT), CausalGym (MIT), MIB's pairs and InterpBench's models ([benchmarks](docs/benchmarks.md)).
