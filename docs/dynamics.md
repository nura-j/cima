# Training dynamics

`dynamics` is the TRACE toolkit: small transformers trained on ABSynth corpora, and the analyses that follow them through training. These are intrinsic dimension, POS and semantic-role probes, the Hessian spectrum and the linguistic accuracy of the model's outputs. The analyses run on TRACE models and on TransformerLens models (`HookedTransformer`).

| Part | Module | Contents |
| --- | --- | --- |
| Model | `dynamics.transformer` | `Transformer` (encoder-only, decoder-only, encoder-decoder) with TransformerLens hook points; `TransformerConfig` |
| Tokenizer | `dynamics.tokenizer` | `LogicalFormTokenizer`: word-level vocabulary of sentences and logical forms (Hugging Face `PreTrainedTokenizer`) |
| Data | `dynamics.data` | `TextDataset` (next-token, MLM, seq2seq), `get_dataloader`, `generate_corpus` |
| Activations | `dynamics.activations` | Residual-stream states of any supported model, by layer |
| Intrinsic dimension | `dynamics.intrinsic_dimension` | TwoNN, MLE or PCA estimate per layer (scikit-dimension), over the distinct examples |
| Probes | `dynamics.probes` | Train POS / semantic-role probes per layer; their confidence on new states |
| Hessian | `dynamics.hessian` | Top eigenvalues of the loss Hessian (full and per component), spectrum metrics, gradient alignment, train/validation divergence |
| Output monitoring | `dynamics.output_monitoring` | POS and semantic-role accuracy of the predicted tokens |
| Training | `dynamics.training` | `Trainer` that runs the analyses every `track_interval` steps |

## Model

```python
from dynamics.transformer import Transformer, TransformerConfig

cfg = TransformerConfig.decoder_only(vocab_size=7020, d_model=64, n_heads=4, num_decoder_layers=2, d_ff=128, n_ctx=16)
model = Transformer(cfg)
logits = model(input_ids=batch["input_ids"])
logits, cache = model.run_with_cache(input_ids=batch["input_ids"])
```

The model is a TransformerLens `HookedRootModule`, so `run_with_cache`, `run_with_hooks` and `hooks()` work as on a TransformerLens model. The hooks are:

- `hook_embed`;
- per layer `encoder.layers.{i}.` or `decoder.layers.{i}.` followed by `hook_resid_pre`, `hook_attn_out`, `hook_resid_mid`, `hook_mlp_out` and `hook_resid_post` (decoder layers of an encoder-decoder also have `hook_cross_attn_out` and `hook_resid_mid_cross`);
- inside attention, `self_attn.hook_q`, `hook_k`, `hook_v`, `hook_attn_scores`, `hook_pattern` and `hook_z`;
- inside the feed-forward block, `feed_forward.hook_pre` and `hook_post`.

Parameter names and initialisation order are those of the original TRACE model, so its checkpoints load directly. Encoder-only models now also have the output projection, so they can be trained with MLM. An encoder-only checkpoint without it loads with `strict=False`.

**Masks.** Both original TRACE models built inverted masks: the causal mask let each position attend only to later positions, and the padding mask hid the real tokens. `TransformerConfig(legacy_masks=True)` reproduces that behaviour exactly, for checkpoints trained with it. The default builds the standard masks. The original hooked model also let `attention_mask` replace the causal mask; here it is combined with it.

## Tokenizer and data

```python
from dynamics.data import get_dataloader
from dynamics.tokenizer import LogicalFormTokenizer

tokenizer = LogicalFormTokenizer.from_corpus("data/corpus.json")
tokenizer.save_pretrained("models/tokenizer")
train, val, test = get_dataloader("data/corpus.json", tokenizer, batch_size=128, max_length=16,
                                  model_type="decoder_only", task_mode="next_token", seed=0)
```

The vocabulary is identical to the original tokenizer's (special ids PAD 0, UNK 1, CLS 2, SEP 3, MASK 4). `from_pretrained` reads a folder written by `save_pretrained` or a `vocab.json`.

Decoder-only next-token items are `[CLS] sentence [SEP] logical form [SEP]`, with the loss on the logical form. Encoder-only MLM items mask tokens of the sentence. Encoder-decoder seq2seq items map the sentence to its logical form. `seed` fixes the split; without it the split follows NumPy's global state, as before. `corpus_path=None` generates an ABSynth corpus.

### Pairs from data_generation

`get_pair_dataloader` trains or analyses a model on the pair files of `data_generation` (raw pools, filtered pools or splits) with any Hugging Face tokenizer, such as the model's own:

```python
from dynamics.data import get_pair_dataloader

train, val, test = get_pair_dataloader(["analysis/pythia14m/splits_variants/ioi_v1_s0.csv",
                                        "analysis/pythia14m/splits_variants/sva_v1_s0.csv"],
                                       model.tokenizer, batch_size=32, max_length=64, seed=0)
```

Each item is the clean prompt followed by its target, with the tokenizer's BOS token first when it has one. The prompt and the target are tokenised separately and joined, as the filter scores the answer: the target follows after a space, except when the row's `answer_space` is false (factual recall after a JSON template) and for greater-than, whose two-digit answer continues the century (`... the year 17` then `08`). Targets are read as text, which keeps the zero of `08`. `input_ids` are all but the last token and `labels` all but the first, and with `answer_only=True` (the default) only the target's tokens carry a label. Use `label_source="spacy"` for the probes and output monitoring of such runs (see below).

## Analyses

Every analysis reads the residual stream after each layer (`hook_resid_post`) through `dynamics.activations.hidden_states`, so TRACE and TransformerLens models go through the same path. Layers are `None` (all), a list of indices, or `{"encoder": [...], "decoder": [...]}`. Results are keyed by `(layer, stack)`, e.g. `(1, "decoder")`.

```python
from dynamics.hessian import HessianAnalyzer, HessianConfig
from dynamics.intrinsic_dimension import IntrinsicDimensionAnalyzer, IntrinsicDimensionConfig
from dynamics.probes import POSAnalyzer, ProbeConfig, ProbeTrainer, probe_paths

ids = IntrinsicDimensionAnalyzer(IntrinsicDimensionConfig(id_method="TwoNN", log_dir="results")).analyze(model, batches)

trainer = ProbeTrainer(ProbeConfig(probe_type="multilabel", save_path="probes"), tokenizer)
trained = trainer.train_all_probes(model, batches)
pos = POSAnalyzer(ProbeConfig(log_dir="results"))
pos.load_probes(probe_paths("probes", "pos"))
confidence = pos.analyze(model, batches)

hessian = HessianAnalyzer(HessianConfig(n_components=5)).analyze_step(model, train_batch, val_batch, step=0)
```

- **Intrinsic dimension.** One point per example, the layer's states flattened over positions. `analyze` returns `{(layer, stack): dimension}`.
- **Probes.** A sentence's label is the set of categories that occur in it (`basic` or `detailed`), and every position of the sentence is trained on that set. The labels come from one of three sources (`label_source`, see the table below). `multilabel` probes are an MLP with two hidden layers and `linear` probes a single linear layer, both with sigmoid outputs and BCE. Confidence is the mean probability per category over all positions. `load_probes(None)` uses randomly initialised probes, as a baseline.
- **Hessian.** `hessian_eigen` finds the eigenvalues of largest magnitude with ARPACK on exact Hessian-vector products. Components are `attention`, `ffn`, `hidden_states` and `output_projection`, for TRACE and TransformerLens parameter names. `analyze_step` returns the spectrum metrics, each component's spectrum, the alignment of the gradient g with Hg, and train/validation divergence signals.
- **Output monitoring.** Decodes the argmax predictions and the labels at the labelled positions, tags both with the same label source and compares their POS or semantic-role tags per category of the reference.

| `label_source` | For | Parts of speech | Semantic roles |
| --- | --- | --- | --- |
| `absynth` (default) | ABSynth corpora | The word class in each word's name (`noun12`, `transitive_verb3s`) | The roles the corpus records for each sentence (Agent, Experiencer, Patient, Theme, Goal, Source, Location, Instrument, Time), verbs as ACTION and prepositions as RELATION; `basic` merges them into AGENT, PATIENT, ACTION, LOCATION, RELATION, OTHER. A word of a text that is not a corpus sentence (a prediction, a logical form) takes its most frequent role in the corpus. |
| `spacy` | English text, such as `data_generation` pairs | spaCy universal parts of speech: `basic` maps them to NOUN, VERB, ADJ, ADV, PREP, CONJ, OTHER, `detailed` keeps the 17 tags | The shared token roles of `components_analysis`: subject, object, verb, function, entity, other (`basic`) or their 13 subtypes (`detailed`) |
| `trace` | Reproducing the original TRACE runs | The word-class rules, with NLTK as a fallback for other words | Rules from the word classes, the positions and the preceding preposition or verb |

Loading an ABSynth corpus with `TextDataset` or `get_dataloader` registers its annotations for the `absynth` source. Probes are trained and used with the same label source, since the category sets differ.

### Probes on any labels

`dynamics.label_probes` trains probes on labels you supply, for any TransformerLens model (a Hugging Face name or a custom checkpoint, through `discovery.models.load_model`). The texts and labels are two columns of a table (CSV, JSON or JSONL): a column of the data_generation pair files such as `target_role`, or a file of your own. Each text is run once with `run_with_cache`, in batches padded on the right with BOS prepended, keeping only the hooks of the chosen layers; the activation at the chosen position is one example. The examples are split once into training and test sets, stratified by class, and one probe is trained per layer.

```python
from discovery.models import load_model
from dynamics.label_probes import LabelProbeConfig, probe_labels, probe_table

model = load_model("EleutherAI/pythia-14m", "cpu")
config = LabelProbeConfig(label_column="target_role", layers=None, hook="resid_post", position="last",
                          save_path="results/probes/sva")
report = probe_labels(model, "analysis/pythia14m/splits_variants/sva_v1_s0.csv", config)
print(probe_table(report))
```

| Option | Values |
| --- | --- |
| `text_column`, `label_column` | Columns of the table (defaults `clean` and `label`) |
| `layers` | `None` (every layer) or a list of layer indices |
| `hook` | `resid_pre`, `resid_mid`, `resid_post` (default), `attn_out`, `mlp_out`, read at `blocks.<layer>.hook_<name>`, or any hook name with `{layer}` in it |
| `position` | `last` (last real token, default), `mean` (mean over the real tokens), `first` (first token after BOS), an int (that token, BOS at 0; negative counts from the end) or `all` (every real token) |
| `multilabel` | `False`: one class per example, softmax and cross-entropy; `True`: `\|`-separated label sets, sigmoid and binary cross-entropy |
| `probe_type`, `hidden_dim` | `linear` (default), or `mlp` with one hidden ReLU layer of `hidden_dim` units |
| `test_size`, `seed` | Share of examples held out (0.2) and the seed of the split and the probe |
| `epochs`, `lr`, `weight_decay` | Full-batch Adam on standardised activations (100, 0.01, 1e-4) |
| `batch_size` | Texts per forward pass when caching (64) |
| `save_path` | Folder for `probe_layer<i>.pt` and `report.json` |

With `position="all"` the label column holds one label per token of the text (BOS excluded), as a space-separated string or a JSON list; a row whose count differs from the model's tokens is refused with its text, and the split keeps the tokens of one text on one side. The report gives, per layer, the hook name, the test and training accuracy, the accuracy of always predicting the most frequent training class (or set) and the test accuracy per class. `cache_activations(model, texts, layers, hook, position)` returns the activations alone, for other analyses.

## Training

```python
from dynamics.training import Trainer, TrainingConfig

config = TrainingConfig(model_type="decoder_only", vocab_size=tokenizer.vocab_size, epochs=30, track_interval=1000,
                        probe_load_paths=probe_paths("probes", "pos"), save_path="models/dec.pt",
                        plots_path="results/dec")
model = Transformer(config.transformer_config())
best_val_loss, results = Trainer(config, tokenizer, model).train(train, val, test)
```

Training uses Adam with weight decay, linear warmup over `warmup_steps`, and cross-entropy over the labelled positions. Every `track_interval` steps the enabled analyses run on the current batch, in eval mode. They run after the backward pass and before the optimiser step, and the Hessian also uses the next validation batch. The analyses leave the gradients and the random generators as they were, so a run gives the same model with the analyses on or off. A failing analysis is recorded in `analysis_errors.json` and training continues.

After each epoch the trainer validates and saves the best checkpoint to `save_path` (`model_state_dict`, `optimizer_state_dict`, `epoch`, `step`, `best_val_loss`, `model_type`, `model_source`, `model_config`, `hyperparameters`). With a test loader it also reports exact match, token accuracy, BLEU and perplexity. With an active `wandb` run, the losses and test metrics are logged to it.

### Checkpoints over training

`save_checkpoints="best"` (the default) keeps only the best checkpoint. `save_checkpoints="all"` also writes `<save_path stem>_step<N>.pt` at step 0 and every `checkpoint_interval` steps, or at the end of every epoch when `checkpoint_interval` is `None`; the best checkpoint is still written to `save_path`.

`load_model(path, tokenizer=...)` rebuilds the model of any checkpoint: a TRACE `Transformer`, or a TransformerLens `HookedTransformer` with the tokenizer attached. A TransformerLens checkpoint goes straight into circuit discovery and component analysis, for example to follow a circuit over a run trained on `data_generation` pairs:

```python
from discovery import prepare_for_eap
from dynamics.training import list_checkpoints, load_model
from eap import EAPAnalyzer, EAPConfig

analyzer = EAPAnalyzer(EAPConfig(top_k=200, k_sweep=[50, 100, 200]))
for step, path in list_checkpoints("models/toy.pt"):
    model = prepare_for_eap(load_model(path, tokenizer=tokenizer))
    results, graph = analyzer.analyze(model, "ioi_v1_s0.csv")
    print(step, results["faithfulness"], results["k_sweep"]["100"]["faithfulness"])
```

The pair file's `correct_idx` and `incorrect_idx` must be ids of the model's tokenizer, which holds when the model is trained with the tokenizer of the model the pairs were filtered for.

| Output under `plots_path` | Contents |
| --- | --- |
| `training_history.json` | Train and validation loss per epoch, test metrics |
| `intrinsic_dimensions/intrinsic_dimension_history.json` | Dimension per layer and step |
| `pos_probe_analysis/`, `semantic_probe_analysis/` | Probe confidence per layer, category and step |
| `hessian/hessian_history.json` | Spectrum, components, alignment and divergence per step |
| `output_pos_performance/`, `output_semantic_roles_performance/` | Output tag accuracy per step |
| `intrinsic_dimensions/`, `pos_probes/`, `semantic_probes/`, `hessian/`, `output_monitoring/` | Figures over training steps |

## Command line

```bash
python -m dynamics.scripts.train --corpus data/corpus.json --model_type decoder_only --epochs 30 \
    --track_interval 1000 --split_seed 0 --save_path models/dec.pt --plots_path results/dec
python -m dynamics.scripts.train_probes --checkpoint models/dec.pt --corpus data/corpus.json --out probes/dec
python -m dynamics.scripts.train --corpus data/corpus.json --probe_dir probes/dec --save_path models/dec2.pt \
    --plots_path results/dec2
```

`train` accepts every `TrainingConfig` field as an option (booleans as `true`/`false`), plus `--layers`, `--components`, `--probe_dir`, `--semantic_probe_dir`, `--legacy_masks` and `--device`. It saves the tokenizer next to the model. `train_probes` takes the same `--label_source`, reads that tokenizer and the checkpoint, and writes `pos_layer{i}_{stack}.pt`, `semantic_layer{i}_{stack}.pt` and `training_results.json`. With `--pairs` in place of `--corpus` it trains the probes on data_generation pair files with spaCy labels, for a custom model's checkpoint (tokenizer from its folder) or a pre-trained TransformerLens model by name:

```bash
python -m dynamics.scripts.train_probes --checkpoint models/toy/toy.pt \
    --pairs data/variants/ioi/v1/prompts_raw.csv data/variants/sva/v1/prompts_raw.csv --out models/toy/probes
python -m dynamics.scripts.train_probes --checkpoint EleutherAI/pythia-14m \
    --pairs analysis/pythia14m/splits_variants/*_v1_s0.csv --out probes/pythia14m
```

A saved probe is loaded with its own type and hidden size, whatever the settings of the run that loads it.

`probe_labels` takes the options of `LabelProbeConfig`, plus `--model`, `--data`, `--dtype` and `--out`, and prints the accuracy per layer:

```bash
python -m dynamics.scripts.probe_labels --model EleutherAI/pythia-14m \
    --data analysis/pythia14m/splits_variants/sva_v1_s0.csv --label_column target_role --out results/probes/sva
python -m dynamics.scripts.probe_labels --model gpt2 --data my_texts.csv --text_column text \
    --label_column tags --position all --layers 3 6 9 --hook mlp_out --out results/probes/tags
```

## Differences from the original TRACE code

The analyses reproduce the original values on the same inputs: intrinsic dimension, probe labels, training and confidence, output accuracy and Hessian eigenvalues (on Pythia-14M within ARPACK tolerance). Training with the analyses off gives identical weights and validation losses to the original trainer with `legacy_masks=True`. Turning the analyses on does not change training either: they draw no random numbers and put the gradients back, so a run gives the same weights with them on or off when PyTorch runs deterministically (`torch.use_deterministic_algorithms(True)` and one CPU thread). Without that, multithreaded floating-point sums make any two runs differ by about 1e-5. The following were fixed:

1. Inverted causal and padding masks (kept behind `legacy_masks`).
2. `Transformer.eval()` was a no-op, so dropout stayed on during validation, testing and every analysis.
3. The tokenizer could not be saved and loaded back; `TokenizerConfig` defaults were tuples.
4. The data split had no seed and ignored `task_mode`.
5. The gradient alignment's "Hg" was the gradient of the summed gradient, not the Hessian-vector product.
6. The `output_projection` component matched the attention output layers, and the query, key and value components matched nothing.
7. A failed eigenvalue computation returned the fixed values [1, 0.5]; errors now propagate.
8. The linear probe could be neither trained nor loaded; it now has a sigmoid and BCE like the MLP probe.
9. The hooked model let `attention_mask` replace the causal mask.
10. Encoder-decoder training passed arguments the model does not accept and crashed.
11. A decoder layer without a feed-forward block crashed.
12. The Hessian analysis zeroed the gradients between the backward pass and the optimiser step, so the update of every tracked step was lost.
13. The train/validation divergence compared the training batch with itself.
14. Encoder-only models had no output projection and could not be trained with MLM.
15. Output monitoring compared the predictions at every position with the labels without their ignored positions, which misaligned the two whenever the loss covered part of the sequence (the logical form of decoder-only seq2seq items); it now compares the labelled positions only.

The default label source is now `absynth`, the corpus's own annotations; `label_source="trace"` gives the original taggers.

Not ported: circuit discovery and OWL export during training (CIMA's `eap` and `export` cover these on saved checkpoints), the separate hooked model, and the intervention helpers of `hook_utils` (TransformerLens `run_with_hooks` does the same).
