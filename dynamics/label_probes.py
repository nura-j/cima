"""Probes on any labels, trained on activations cached from a TransformerLens model.

The texts and labels come from a table (CSV or JSON), such as the pair files of
data_generation with a column of labels (target_role, for example) or a file of your
own. For each text the model is run once with run_with_cache; the activation of the
chosen hook at the chosen position becomes one example:

    position 'last'   the last real token of the text (the default)
             'mean'   the mean over the real tokens
             'first'  the first token after BOS
             an int  that index among the text's tokens, BOS being 0 (negative counts
                      from the last real token)
             'all'    every real token; the label column then holds one label per token,
                      as a space-separated string or a JSON list, aligned with the
                      model's tokens without BOS

The hook is a TransformerLens hook name per layer: 'resid_pre', 'resid_mid',
'resid_post', 'attn_out', 'mlp_out' (blocks.<layer>.hook_<name>), or a full hook name
with '{layer}' in it. Labels are classes (one per example; softmax and cross-entropy) or,
with multilabel, '|'-separated sets (sigmoid and binary cross-entropy). The examples
are split into training and test sets once, with a fixed seed and stratified by class;
the report gives, per layer, the test accuracy, the accuracy of always predicting the
most frequent training class, and the accuracy per class.

    config = LabelProbeConfig(label_column="target_role", layers=[0, 2, 4], hook="resid_post")
    report = probe_labels(model, "splits/pythia14m/sva_v1_s0.csv", config)
    report["layers"]["2"]["test_accuracy"]
"""

import json
import os
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
from torch import nn

HOOK_SHORT = ("resid_pre", "resid_mid", "resid_post", "attn_out", "mlp_out")
POSITIONS = ("last", "mean", "first", "all")


@dataclass
class LabelProbeConfig:
    """Settings of probe_labels (see the module docstring)."""

    label_column: str = "label"
    text_column: str = "clean"
    layers: Optional[List[int]] = None          # None: every layer
    hook: str = "resid_post"
    position: Union[str, int] = "last"
    multilabel: bool = False
    probe_type: str = "linear"                  # 'linear', or 'mlp' (one hidden ReLU layer)
    hidden_dim: int = 128
    test_size: float = 0.2
    epochs: int = 100
    lr: float = 0.01
    weight_decay: float = 1e-4
    batch_size: int = 64                        # texts per forward pass when caching
    seed: int = 0
    device: str = "cpu"
    save_path: Optional[str] = None             # probes and report.json

    def __post_init__(self):
        if not (isinstance(self.position, int) or self.position in POSITIONS):
            raise ValueError(f"position must be an int or one of {POSITIONS}, got {self.position!r}")
        if self.probe_type not in ("linear", "mlp"):
            raise ValueError(f"probe_type must be 'linear' or 'mlp', got {self.probe_type!r}")
        if not 0 < self.test_size < 1:
            raise ValueError("test_size must be in (0, 1)")
        if self.multilabel and self.position == "all":
            raise ValueError("multilabel probes take one label set per text; use a position other than 'all'")
        if self.hook not in HOOK_SHORT and "{layer}" not in self.hook:
            raise ValueError(f"hook must be one of {HOOK_SHORT} or a hook name with '{{layer}}'")


def hook_name(hook: str, layer: int) -> str:
    """The TransformerLens hook name of `hook` at `layer`."""
    return f"blocks.{layer}.hook_{hook}" if hook in HOOK_SHORT else hook.format(layer=layer)


def read_table(data: Union[str, pd.DataFrame]) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        return data.reset_index(drop=True)
    if data.endswith(".csv"):
        return pd.read_csv(data, keep_default_na=False)
    if data.endswith(".json"):
        with open(data) as f:
            return pd.DataFrame(json.load(f))
    if data.endswith(".jsonl"):
        return pd.read_json(data, lines=True)
    raise ValueError(f"unsupported file format: {data}")


def token_labels(value) -> List[str]:
    """Per-token labels of one text: a JSON list or a space-separated string."""
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    value = str(value).strip()
    if value.startswith("["):
        return [str(v) for v in json.loads(value)]
    return value.split()


def cache_activations(model, texts: Sequence[str], layers: Sequence[int], hook: str,
                      position: Union[str, int] = "last", batch_size: int = 64
                      ) -> Tuple[Dict[int, torch.Tensor], List[int]]:
    """Activations of the hook at each layer, one row per text (or per real token for 'all').

    Texts are run in batches with run_with_cache, padded on the right, with BOS
    prepended. Returns {layer: (examples, d)} and the number of real tokens of each
    text (BOS excluded).
    """
    names = {hook_name(hook, l): l for l in layers}
    out = {l: [] for l in layers}
    lengths = []
    device = next(model.parameters()).device
    for i in range(0, len(texts), batch_size):
        batch = list(texts[i:i + batch_size])
        tokens = model.to_tokens(batch, prepend_bos=True, padding_side="right").to(device)
        n_real = [len(model.to_tokens(t, prepend_bos=True)[0]) for t in batch]
        with torch.no_grad():
            _, cache = model.run_with_cache(tokens, names_filter=lambda n: n in names)
        for name, layer in names.items():
            acts = cache[name].detach().float().cpu()          # (batch, pos, d)
            for j, n in enumerate(n_real):
                a = acts[j, :n]
                if position == "last":
                    out[layer].append(a[-1:])
                elif position == "mean":
                    out[layer].append(a[1:].mean(0, keepdim=True) if n > 1 else a[-1:])
                elif position == "first":
                    out[layer].append(a[1:2])
                elif position == "all":
                    out[layer].append(a[1:])
                else:
                    if not -n <= position < n:
                        raise IndexError(f"position {position} is outside a text of {n} tokens")
                    out[layer].append(a[position:position + 1] if position != -1 else a[-1:])
        lengths += [n - 1 for n in n_real]
    return {l: torch.cat(v) for l, v in out.items()}, lengths


def stratified_split(y: np.ndarray, test_size: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Indices of a training and a test set; each class is split in the given proportion."""
    rng = np.random.default_rng(seed)
    train, test = [], []
    keys = [tuple(r) for r in y] if y.ndim > 1 else list(y)
    for c in sorted(set(keys), key=str):
        idx = np.array([i for i, k in enumerate(keys) if k == c])
        rng.shuffle(idx)
        n_test = int(round(len(idx) * test_size)) if len(idx) > 1 else 0
        test += idx[:n_test].tolist()
        train += idx[n_test:].tolist()
    return np.array(sorted(train)), np.array(sorted(test))


def make_probe(input_dim: int, n_out: int, probe_type: str = "linear", hidden_dim: int = 128) -> nn.Module:
    if probe_type == "linear":
        return nn.Linear(input_dim, n_out)
    return nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, n_out))


def fit_probe(x: torch.Tensor, y: torch.Tensor, n_out: int, config: LabelProbeConfig) -> nn.Module:
    """Full-batch Adam on standardised activations; the scaling is folded into the probe."""
    torch.manual_seed(config.seed)
    mu, sd = x.mean(0), x.std(0).clamp(min=1e-6)
    probe = make_probe(x.shape[1], n_out, config.probe_type, config.hidden_dim)
    opt = torch.optim.Adam(probe.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    loss_fn = nn.BCEWithLogitsLoss() if config.multilabel else nn.CrossEntropyLoss()
    xs = (x - mu) / sd
    for _ in range(config.epochs):
        opt.zero_grad()
        loss_fn(probe(xs), y).backward()
        opt.step()
    return _Standardised(probe, mu, sd)


class _Standardised(nn.Module):
    def __init__(self, probe, mu, sd):
        super().__init__()
        self.probe = probe
        self.register_buffer("mu", mu)
        self.register_buffer("sd", sd)

    def forward(self, x):
        return self.probe((x - self.mu) / self.sd)


def encode_labels(values: List, multilabel: bool) -> Tuple[np.ndarray, List[str]]:
    """Class ids (or multi-hot rows) and the sorted class names."""
    if multilabel:
        sets = [[s for s in str(v).split("|") if s] for v in values]
        names = sorted({s for row in sets for s in row})
        y = np.zeros((len(sets), len(names)), dtype=np.float32)
        for i, row in enumerate(sets):
            for s in row:
                y[i, names.index(s)] = 1
        return y, names
    names = sorted({str(v) for v in values})
    return np.array([names.index(str(v)) for v in values]), names


def probe_labels(model, data: Union[str, pd.DataFrame], config: Optional[LabelProbeConfig] = None) -> Dict:
    """Train and test one probe per layer on the labels of `data` (see the module docstring)."""
    config = config or LabelProbeConfig()
    df = read_table(data)
    for col in (config.text_column, config.label_column):
        if col not in df.columns:
            raise ValueError(f"column {col!r} is not in the data; columns: {list(df.columns)}")
    layers = list(range(model.cfg.n_layers)) if config.layers is None else list(config.layers)
    texts = list(df[config.text_column].astype(str))
    acts, lengths = cache_activations(model, texts, layers, config.hook, config.position, config.batch_size)

    if config.position == "all":
        values, owner = [], []
        for i, (v, n) in enumerate(zip(df[config.label_column], lengths)):
            labs = token_labels(v)
            if len(labs) != n:
                raise ValueError(f"row {i}: {len(labs)} labels for {n} tokens ({texts[i]!r})")
            values += labs
            owner += [i] * n
        owner = np.array(owner)
    else:
        values, owner = list(df[config.label_column]), np.arange(len(df))
    y, names = encode_labels(values, config.multilabel)
    # split by text, so the tokens of one text stay on one side (stratified by class
    # when each text has one label)
    text_y = np.zeros(len(df), dtype=int) if config.position == "all" else y
    tr_texts, te_texts = stratified_split(text_y, config.test_size, config.seed)
    tr, te = np.isin(owner, tr_texts), np.isin(owner, te_texts)

    target = torch.tensor(y, dtype=torch.float32 if config.multilabel else torch.long)
    report = {"config": {k: v for k, v in asdict(config).items() if k != "save_path"},
              "classes": names, "n_texts": len(df), "n_train": int(tr.sum()), "n_test": int(te.sum()),
              "model": getattr(model.cfg, "model_name", ""), "layers": {}}
    if config.multilabel:
        base = (target[tr].mean(0) > 0.5).float()
        baseline = float((target[te] == base).float().mean())
    else:
        major = int(np.bincount(y[tr], minlength=len(names)).argmax())
        baseline = float((y[te] == major).mean())
    for layer in layers:
        x = acts[layer]
        probe = fit_probe(x[tr], target[tr], len(names), config)
        with torch.no_grad():
            out = probe(x[te])
        if config.multilabel:
            pred = (out > 0).float()
            acc = float((pred == target[te]).float().mean())
            per = {n: float((pred[:, k] == target[te][:, k]).float().mean()) for k, n in enumerate(names)}
            train_acc = float(((probe(x[tr]) > 0).float() == target[tr]).float().mean())
        else:
            pred = out.argmax(-1).numpy()
            acc = float((pred == y[te]).mean())
            per = {n: float((pred[y[te] == k] == k).mean()) for k, n in enumerate(names) if (y[te] == k).any()}
            train_acc = float((probe(x[tr]).argmax(-1).numpy() == y[tr]).mean())
        report["layers"][str(layer)] = {"hook": hook_name(config.hook, layer), "test_accuracy": acc,
                                        "train_accuracy": train_acc, "baseline_accuracy": baseline,
                                        "per_class_accuracy": per}
        if config.save_path:
            os.makedirs(config.save_path, exist_ok=True)
            torch.save(probe.state_dict(), os.path.join(config.save_path, f"probe_layer{layer}.pt"))
    if config.save_path:
        with open(os.path.join(config.save_path, "report.json"), "w") as f:
            json.dump(report, f, indent=1)
    return report


def probe_table(report: Dict) -> str:
    """The per-layer accuracies of a report as plain text."""
    rows = [f"{'layer':>5s} {'hook':28s} {'test':>6s} {'train':>6s} {'base':>6s}"]
    for layer, r in report["layers"].items():
        rows.append(f"{layer:>5s} {r['hook']:28s} {r['test_accuracy']:6.3f} {r['train_accuracy']:6.3f} "
                    f"{r['baseline_accuracy']:6.3f}")
    return "\n".join(rows)
