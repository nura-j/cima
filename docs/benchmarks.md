# Benchmarks

This module runs the toolkit's circuit discovery on the tasks of MIB's circuit localization track and scores the circuits as MIB does, so the results are comparable with the MIB leaderboard. It also scores discovery methods against known circuits: that of the InterpBench IOI model included in MIB, and those of InterpBench's 84 models of Tracr programs.

The module is imported as `benchmarks`. It reads MIB's datasets and the InterpBench model from the Hugging Face Hub, pinned to fixed revisions, and uses the [eap](eap.md) module for attribution and evaluation.

## Command line

```bash
python -m benchmarks.scripts.mib_pairs --model gpt2 --tasks all
python -m benchmarks.scripts.run_mib --models gpt2 --tasks ioi --eval_examples 100
python -m benchmarks.scripts.run_mib --models interpbench --tasks ioi --method EAP
python -m benchmarks.scripts.run_mib --models qwen2.5 gemma2 --tasks ioi mcqa --dtype bfloat16 --device cuda
```

`mib_pairs` writes the pair files of MIB tasks for one model's tokenizer to `data/mib/pairs/<model>/<task>_<split>.csv`, with `report_<split>.json` beside them (rows read, pairs kept, counterfactual, dataset revision).

| Argument | Purpose |
| --- | --- |
| `--model` | Tokenizer: one of MIB's model names (`gpt2`, `qwen2.5`, `gemma2`, `llama3`) or a Hugging Face model name. |
| `--tasks` | `ioi`, `mcqa`, `arithmetic_addition`, `arithmetic_subtraction`, `arc_easy`, `arc_challenge`, or `all` (default: `ioi`). |
| `--split` | `train`, `validation` (default) or `test`, MIB's public test set. |
| `--counterfactual` | Counterfactual column for every task (default: each task's own, below). |
| `--n_examples` | Keep the first n pairs after filtering (default: all). |
| `--out_dir`, `--cache_dir` | Output folder (`{model}` is replaced by the model folder name) and Hugging Face datasets cache. |

`run_mib` does, for each model and task: write the pairs of the attribution and the evaluation split; score every edge on the attribution pairs with a discovery method; save the scores in MIB's layout; and score the circuits on the evaluation pairs. Task and model pairs outside MIB's leaderboard are skipped unless `--any_pair` is given. The defaults are those of MIB's own runs: EAP-IG on the inputs with 5 steps, patching, batches of 20, and the first training pairs for attribution in MIB's numbers (`MIB_ATTRIBUTION_EXAMPLES`: 1,000 for IOI, all for MCQA, 100 for the other tasks).

| Argument | Purpose |
| --- | --- |
| `--models` | MIB's model names, `interpbench`, or Hugging Face model names. |
| `--tasks`, `--any_pair` | Tasks, or `all`; run pairs that are not on MIB's leaderboard. |
| `--method`, `--ig_steps` | Edge scoring method, any of [eap](eap.md#methods) (default: `EAP-IG-inputs`), and its integrated-gradient steps (default: `5`). |
| `--intervention` | What a removed edge receives: `patching` (default), `zero`, `mean`, `mean-positional` or `mean-legacy` ([eap](eap.md#methods)). MIB's `mean` runs used `mean-legacy`, whose circuits are saved under MIB's name `mean`. MIB's `optimal` ablation is not available. |
| `--attribution_split`, `--attribution_examples` | Pairs for attribution: a number or `all` (default: MIB's number for the task, from `train`). |
| `--eval_split`, `--eval_examples` | Pairs for scoring: a number or `all` (default: all of `validation`). |
| `--importances` | Score these importance files, one per model and task in order, instead of running attribution, e.g. files of another method or of MIB's examples. |
| `--batch_size`, `--device`, `--dtype` | Pairs per batch (default: `20`), device (default: `cpu`), and `float32` (default) or `bfloat16`, as MIB runs Qwen2.5, Gemma-2 and Llama-3.1. |
| `--out_dir` | Output folder (default: `./results/mib`). |

Under `--out_dir`, the run writes the pair files to `pairs/<model>/n<examples>/`, the edge scores to `circuits/<method>_<intervention>_edge/<task>_<model>/importances.json` and the scores to `results/<method>_<intervention>_edge/<task>_<model>_<split>.json`. The circuits folder has the layout of a MIB submission: one folder per task and model, named like `ioi_gpt2` or `arc-easy_llama3`.

## MIB tasks

| Task | Hub dataset | Counterfactual | Answers |
| --- | --- | --- | --- |
| `ioi` | `mib-bench/ioi` | `s2_io_flip_counterfactual` | Indirect object and subject, each with a leading space |
| `mcqa` | `mib-bench/copycolors_mcqa` (4 choices) | `symbol_counterfactual` | Answer symbols of the clean and the corrupted prompt |
| `arithmetic_addition`, `arithmetic_subtraction` | `mib-bench/arithmetic_addition`, `mib-bench/arithmetic_subtraction` | `random_counterfactual` | The two results |
| `arc_easy`, `arc_challenge` | `mib-bench/arc_easy`, `mib-bench/arc_challenge` | `symbol_counterfactual` | Answer symbols of the clean and the corrupted prompt |

A pair is kept when its answers have the same number of tokens (IOI: the indirect object, the subject and a third name; MCQA and ARC: the two answer symbols), and arithmetic keeps rows of the task's operator whose two results are single tokens. The first token of each answer is scored. Pairs are not filtered by the model's answer, unlike the pools of [data_generation](filtering.md): the files hold MIB's examples, in MIB's order.

```python
from transformers import AutoTokenizer
from benchmarks import MIBConfig, load_mib, mib_pairs, write_mib_pairs

tokenizer = AutoTokenizer.from_pretrained("gpt2")
pairs = mib_pairs("ioi", tokenizer, load_mib("ioi", "validation"), "s2_io_flip_counterfactual", n_examples=100)
write_mib_pairs(MIBConfig(tasks=["ioi", "mcqa"], split="validation"), tokenizer, "gpt2")
```

`pairs` has the columns `clean`, `corrupted`, `correct_idx`, `incorrect_idx` read by [eap.PairDataset](eap.md), and `target_word`, `incorrect_word` and `mib_index`, the row's position in the split.

## Scores

`mib_curve` scores a graph whose edges carry scores. At each share of all edges in `MIB_PERCENTAGES` (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50 and 100%), it keeps the top-n edges by score, prunes edges that do not reach the logits, and measures faithfulness with every other edge replaced. Faithfulness is the share of the gap between the full model and the empty circuit that the circuit recovers, on the mean over the pairs, as in [eap](eap.md). `mib_areas` gives the trapezoid areas over the shares: CPR, under the faithfulness curve (higher is better), and CMD, between the curve and 1 (lower is better). MIB reports CPR from the signed scores (`absolute=False`) and CMD from the absolute scores (`absolute=True`).

```python
from functools import partial
from eap import Graph, PairDataset, attribute, cnp_metric
from discovery import load_model
from benchmarks import export_importances, mib_curve

model = load_model("gpt2", "cpu")
graph = Graph.from_model(model)
loader = PairDataset("data/mib/pairs/gpt2/ioi_train.csv").to_dataloader(20)
attribute(model, graph, loader, partial(cnp_metric, loss=True, mean=True), method="EAP-IG-inputs", ig_steps=5)
path = export_importances(graph, "results/mib/circuits", "EAP-IG-inputs", "ioi", "gpt2")

evaluation = PairDataset("data/mib/pairs/gpt2/ioi_validation.csv").to_dataloader(20)
cpr = mib_curve(model, Graph.from_json(path), evaluation, absolute=False)["cpr"]
cmd = mib_curve(model, Graph.from_json(path), evaluation, absolute=True)["cmd"]
```

`mib_curve` returns the shares, the n asked for at each, the edges left after pruning (`weighted_edge_counts`), the faithfulness at each share, the full and empty scores, and CPR, CMD and the mean faithfulness. Pruning in [eap](eap.md) repeats until no edge or node changes; MIB's version can leave an edge whose node has no other path, so its edge counts can be higher by one or two. The faithfulness is the same.

## InterpBench

`load_interpbench` returns the InterpBench IOI model (6 layers of 4 heads) as a HookedTransformer ready for EAP, and `interpbench_reference` its known circuit as an `eap.Graph`. `edge_roc` takes, at each share of edges, the circuit chosen greedily from the logits by edge score, as MIB does, and compares its edges with the known circuit; `auroc` is the area under the resulting ROC points, with the false positive rates divided by the last.

```python
from benchmarks import edge_roc, interpbench_reference

roc = edge_roc(interpbench_reference(), Graph.from_json("results/mib/circuits/EAP-IG-inputs_patching_edge/ioi_interpbench/importances.json"))
roc["auroc"], roc["TPR"], roc["FPR"]
```

### Tracr cases

InterpBench also trains small transformers to implement compiled RASP programs (Tracr), one per case, with each case's circuit stored as edges between TransformerLens hooks. The models and circuits are on the Hub (`cybershiptrooper/InterpBench`, CC-BY 4.0, revision `INTERPBENCH_CASES_REVISION`); `interpbench_cases()` lists the 84 cases with a model. Their inputs are generated by the circuits-benchmark package from each case's program, which needs tracr, JAX and TransformerLens 1.19; a separate environment writes them once:

```bash
# in a separate environment with circuits-benchmark (github.com/FlyingPumba/circuits-benchmark) installed
python benchmarks/scripts/interpbench_inputs.py --out data/interpbench/inputs
# then, in CIMA's environment
python -m benchmarks.scripts.run_interpbench --inputs_dir data/interpbench/inputs
```

`interpbench_inputs.py` writes `<case>.json` per case: the vocabulary of the case's input encoder, 100 clean and 100 corrupted inputs as token ids (the clean and corrupted data of circuits-benchmark, seeds 42 and 43), and the clean targets per position. It imports nothing from CIMA and runs as a file. `run_interpbench` loads each model with a word-level tokenizer over that vocabulary, so the inputs go through `eap` as text, scores every edge with each method, and writes `results/interpbench/auroc.csv`.

| Argument | Purpose |
| --- | --- |
| `--inputs_dir` | Folder of `<case>.json` files. |
| `--cases` | Case ids (default: every case with a model and an input file). |
| `--methods` | Discovery methods (default: `EAP`, `EAP-IG-inputs`, `clean-corrupted`, `EAP-IG-activations`, `information-flow-routes`, `exact`). |
| `--intervention`, `--ig_steps` | As for `run_mib` (default: `patching`, 5 steps). |
| `--n_inputs`, `--batch_size`, `--device` | Inputs per case (default: all), batch size (25), device (`cpu`). |
| `--min_accuracy` | Cases whose model gives the clean targets less often than this are left out of the printed summary (default: 0.9). |
| `--out` | Output folder (default: `./results/interpbench`). |

The metric follows the EAP runs of circuits-benchmark: the cross-entropy of the clean targets for categorical cases, the absolute error for numerical ones, over every position after BOS (`tracr_metric`). Edges between hooks become `eap` edges with `hook_edge_name`: the positional embedding counts as the input node, an edge into any layer's residual output is an edge into the logits, and edges inside a node (q input to q, MLP input to MLP output) are left out. `edge_auroc` is the area under the ROC curve over every edge of the graph (the Mann-Whitney statistic), leaving out the edges from the embeddings, which the known circuits of several cases omit; eight cases have no known edge outside the embeddings and get no AUROC.

```python
from functools import partial
from benchmarks import (TracrPairs, edge_auroc, interpbench_case_reference, load_interpbench_case,
                        tracr_metric)
from eap import Graph, attribute

model, inputs = load_interpbench_case("11", "data/interpbench/inputs/11.json")
reference = interpbench_case_reference("11", model)          # 5 of the graph's 110 edges
graph = Graph.from_model(model)
attribute(model, graph, TracrPairs(inputs).to_dataloader(25),
          partial(tracr_metric, categorical=inputs["categorical"]), method="EAP-IG-inputs", ig_steps=5)
edge_auroc(reference, graph, exclude_input=True)
```

On CPU in float32, with 100 inputs per case, the mean edge AUROC over the 75 cases with an AUROC is: `exact` 0.976, `ACDC` 0.975 (threshold 0.01), `EAP-IG-activations` 0.973, `EAP-IG-inputs` 0.970, `clean-corrupted` 0.969, `EAP` 0.944 and `information-flow-routes` 0.756 (median 1.000 for every method but `EAP`, 0.998, and `information-flow-routes`, 0.780). `ACDC` is not in the default `--methods`; it runs with `--methods ACDC`. Every model gives its clean targets at every position except two: case 21 at 99.9% of positions, and case 13 at 14%, which is left out.

`notebooks/evaluation_check.ipynb` rebuilds the MIB pairs from MIB's dataset rows, reruns the edge AUROC of each method on InterpBench's IOI model and the CPR and CMD of EAP on GPT-2, and checks the Tracr inputs and `edge_auroc` against direct computations.

## Datasets and licences

The six task datasets, the InterpBench IOI model and the Tracr cases are downloaded from the Hub on first use, at the revisions in `MIB_DATASETS`, `INTERPBENCH_REVISION` and `INTERPBENCH_CASES_REVISION` (`None` follows the latest). The Tracr models and circuits are CC-BY 4.0; circuits-benchmark, which writes their inputs, is MIT. Each MIB dataset on the Hub has a licence of its own; the IOI dataset, for example, is MIT. Llama-3.1 and Gemma-2 are gated on the Hub: accept their licences and log in with `huggingface-cli login`.
