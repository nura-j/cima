# Custom Models

`custom_models` defines a small TransformerLens model, trains it on the pair pools of [data_generation](variants.md) and saves it so that every other stage takes it as it takes a pre-trained model. The same filter, splits, circuit discovery, component analysis and training-dynamics analyses then run on a model whose architecture, data and training are fully known.

The module is imported as `custom_models`. It trains with the trainer of [dynamics](dynamics.md).

## Quick start

```bash
python -m custom_models.scripts.train --tasks ioi sva --out models/toy
python -m data_generation.scripts.filter_variants --model models/toy/toy.pt --tasks ioi sva
python -m data_generation.scripts.split_variants --model toy
python -m discovery.scripts.discover --model models/toy/toy.pt --tasks IOI SVA
python -m discovery.scripts.select_kstar --model toy
python -m components_analysis.scripts.compute_cfs --model models/toy/toy.pt --logit_lens --contrast
```

The first command trains a two-layer model on the raw IOI and SVA pools and writes `models/toy/toy.pt`. Every later script takes that path as `--model`, and its outputs use the file name without the extension (`toy`) as the model's folder name.

## Training

```bash
python -m custom_models.scripts.train --tasks ioi sva --variants v1 v2 --n_layers 4 --d_model 256 \
    --epochs 30 --save_checkpoints all --checkpoint_interval 200 --track id probes --out models/ioi4l
```

Each training item is a clean prompt of the pools followed by its target, with the loss on the target's tokens (`--all_tokens` puts it on every token). The raw pools do not depend on any model, which lets the same pools train the model and, once filtered for it, test it. Training on some framings (`--variants v1 v2`) leaves the others as held-out phrasings of the same tasks.

| Option | Default | Purpose |
| --- | --- | --- |
| `--pool_dir` | `./data/variants` | Raw pools |
| `--tasks`, `--variants` | all | Task folders (`ioi`, `sva`, `factual_country`, ...) and framings to train on |
| `--pairs` | none | Pair files to train on instead of the pools |
| `--tokenizer` | `word` | `word`: a word-level vocabulary built from the pairs; otherwise a pretrained tokenizer name or folder |
| `--all_tokens` | off | Loss on every token instead of the target only |
| `--n_layers`, `--d_model`, `--n_heads` | `2`, `128`, `4` | Depth, width and heads |
| `--d_head`, `--d_mlp` | `d_model / n_heads`, `4 * d_model` | Head and MLP widths |
| `--n_ctx` | `64` | Context length, raised to the longest training sequence when needed |
| `--act_fn` | `gelu` | MLP activation |
| `--norm` | `LN` | Normalisation: `LN`, `RMS` or `none` |
| `--attn_only` | off | Attention-only model, without MLPs |
| `--positional_embedding` | `standard` | `standard` (learned), `rotary` or `shortformer` |
| `--seed` | `0` | Seed of the initialisation and of the data split |
| `--epochs`, `--batch_size` | `20`, `64` | Training length and batch size |
| `--learning_rate`, `--weight_decay`, `--warmup_steps` | `1e-3`, `0.01`, `100` | Adam with weight decay and linear warm-up |
| `--save_checkpoints`, `--checkpoint_interval` | `best`, every epoch | `all` also saves `<name>_step<N>.pt` at step 0 and every interval |
| `--track` | none | Training-dynamics analyses: `id`, `probes`, `hessian`, `outputs` |
| `--track_interval` | `100` | Steps between two analyses |
| `--probe_dir` | none | Trained probes for `--track probes` (random probes otherwise), e.g. from `dynamics.scripts.train_probes --checkpoint <model>.pt --pairs ...` |
| `--device` | `cuda` if available | Device |
| `--out` | required | Output folder; its name is the model's name |

The pairs are split 80/10/10 into training, validation and test sets with the seed. The trainer validates after every epoch, keeps the best checkpoint and reports test loss, token accuracy and perplexity. The analyses of `--track` label their data with spaCy (`label_source="spacy"`).

### Tokenizer

The word-level tokenizer splits on whitespace and punctuation (`\w+` and runs of other characters), always holds the two-digit numbers `00` to `99`, and has the special tokens `[PAD]`, `[BOS]`, `[EOS]` and `[UNK]`. A word is one token with or without a leading space, which makes every single-word target a single token; the target is always a separate token after the prompt (greater-than: `... the year 13`, then `87`). A pretrained tokenizer (`--tokenizer EleutherAI/pythia-14m`) is copied into the model's folder and tokenises as that model does.

### Outputs

```text
models/toy/toy.pt                 # best checkpoint (lowest validation loss)
models/toy/toy_step<N>.pt         # with --save_checkpoints all
models/toy/tokenizer/             # the tokenizer, loaded with every checkpoint of the folder
models/toy/analysis/              # training history and the analyses of --track
models/toy/custom_model.json      # architecture, tokenizer, pair files and training settings
```

## Using a custom model

A checkpoint path works wherever a Hugging Face name does: `--model` of `filter_variants`, `discover`, `compute_cfs` and `patch`, and `load_model` in Python. Filtering a pool for the custom model computes its answer token ids with the model's tokenizer, which the later stages read.

Circuit discovery drops the edge budgets of the sweep that exceed the model's graph. When fewer than two remain, the sweep becomes 5, 10, 25 and 50 per cent of its edges; a two-layer model with four heads and MLPs has 110 edges, and the same model without MLPs (`--attn_only`) 81. In an attention-only model the MLP nodes of the graph have no edges, and DLA and the logit lens leave the MLPs out.

To follow a circuit over training, train with `--save_checkpoints all` and run discovery on every checkpoint:

```python
from custom_models import load_checkpoint
from discovery import prepare_for_eap
from dynamics.training import list_checkpoints
from eap import EAPAnalyzer, EAPConfig

analyzer = EAPAnalyzer(EAPConfig(top_k=55, k_sweep=[11, 28, 55]))
for step, path in list_checkpoints("models/toy/toy.pt"):
    model, tokenizer = load_checkpoint(path)
    results, graph = analyzer.analyze(prepare_for_eap(model), "analysis/toy/splits_variants/sva_v1_s0.csv")
    print(step, results["faithfulness"])
```

## Python interface

```python
from custom_models import CustomModelConfig, pool_files, train_custom_model, training_config

paths = pool_files("./data/variants", tasks=["ioi", "sva"], variants=["v1", "v2"])
checkpoint = train_custom_model(
    paths, "models/toy",
    CustomModelConfig(n_layers=2, d_model=128, n_heads=4, attn_only=False),
    training_config(["id", "outputs"], epochs=20, save_checkpoints="all", checkpoint_interval=200),
    tokenizer="word")
```

`CustomModelConfig` holds the architecture and `build_model(config, tokenizer)` returns the untrained `HookedTransformer`. `training_config(track, **settings)` returns a `dynamics` `TrainingConfig` with only the named analyses on and spaCy labels; every other `TrainingConfig` field can be set through `settings`. `build_word_tokenizer(texts, out_dir)` and `load_tokenizer(name_or_dir)` give the tokenizers, and `load_checkpoint(path)` returns the model and its tokenizer.
