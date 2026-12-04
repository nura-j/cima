"""Linguistic probes on hidden states: part of speech and semantic roles.

Labels are per sentence: a multi-hot vector of the categories (taggers)
that occur in the sentence. Probes are trained on token positions, each
position carrying its sentence's label vector (padding positions included).

- ProbeTrainer trains one probe per layer (and per label type) and saves it
  as <save_path>/<type>_layer<i>_<stack>.pt with training_results.json.
- POSAnalyzer and SemanticAnalyzer load such probes (or use randomly
  initialised ones when none are given) and report, per layer, each
  category's mean predicted probability over all token positions of the
  batches; this is the confidence tracked during training.

Probe types: 'multilabel' (two hidden ReLU layers and a sigmoid output) and
'linear' (one linear layer with a sigmoid on its outputs); both are trained
with binary cross-entropy, optionally class-weighted.
"""

import json
import os
import re
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from matplotlib.lines import Line2D
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from viz.style import SERIES, styled

from .activations import LayerKey, LayerSpec, hidden_states
from .plotting import finish, output_dir, plt
from .taggers import LABEL_SOURCES, get_tagger, label_categories

ProbePaths = Dict[LayerKey, str]


@dataclass
class ProbeConfig:
    probe_type: str = "multilabel"            # 'multilabel' or 'linear'
    hidden_dim: int = 128
    dropout: float = 0.1
    lr: float = 0.001
    epochs: int = 10
    batch_size: int = 32
    pos_granularity: str = "basic"
    semantic_granularity: str = "basic"
    # Labels: 'absynth' (ABSynth's own annotations), 'spacy' (English text such as
    # data_generation pairs) or 'trace' (the rules of the original TRACE code).
    label_source: str = "absynth"
    track_pos: bool = True
    track_semantic: bool = True
    layers: LayerSpec = None
    use_class_weights: bool = True
    penalized_classes: Optional[List[int]] = field(default_factory=lambda: [0, 1])
    penalization_scale: float = 0.1
    save_path: Optional[str] = None           # trained probes and training_results.json
    log_dir: Optional[str] = None             # figures under <log_dir>/pos_probes, semantic_probes
    save_visualizations: bool = True
    show_plots: bool = False
    device: str = "cpu"

    def __post_init__(self):
        if self.probe_type not in ("multilabel", "linear"):
            raise ValueError(f"probe_type must be 'multilabel' or 'linear', got {self.probe_type!r}")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.label_source not in LABEL_SOURCES:
            raise ValueError(f"label_source must be one of {LABEL_SOURCES}, got {self.label_source!r}")

    def categories(self, kind: str) -> Dict[str, int]:
        granularity = self.pos_granularity if kind == "pos" else self.semantic_granularity
        return label_categories(kind, self.label_source, granularity)

    def label_names(self, kind: str) -> List[str]:
        return [n for n, _ in sorted(self.categories(kind).items(), key=lambda x: x[1])]


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------

def sentence_labels(input_ids: torch.Tensor, tokenizer, kind: str, granularity: str,
                    ignore_index: int = -100, source: str = "absynth") -> torch.Tensor:
    """[batch, categories]: 1 for every category tagged in the sentence (unknown tags count as OTHER)."""
    categories = label_categories(kind, source, granularity)
    tagger = get_tagger(kind, source, granularity)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    out = np.zeros((len(input_ids), len(categories)), dtype=np.float32)
    for row, ids in enumerate(input_ids):
        text = tokenizer.decode([t for t in ids.detach().cpu().tolist() if t not in (pad, ignore_index)])
        for _, tag in tagger.tag_text(text):
            if tag in categories:
                out[row, categories[tag]] = 1
            elif "OTHER" in categories:
                out[row, categories["OTHER"]] = 1
    return torch.tensor(out)


def states_and_labels(model, batches, tokenizer, config: ProbeConfig, layers: LayerSpec = None
                      ) -> Tuple[Dict[LayerKey, torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """(hidden states by layer, POS labels, semantic labels) over all batches."""
    batches = list(batches)
    states = hidden_states(model, batches, layers if layers is not None else config.layers)
    pos = sem = None
    if tokenizer is not None:
        ids = [b["input_ids"] for b in batches]
        if config.track_pos:
            pos = torch.cat([sentence_labels(x, tokenizer, "pos", config.pos_granularity,
                                             source=config.label_source) for x in ids])
        if config.track_semantic:
            sem = torch.cat([sentence_labels(x, tokenizer, "semantic", config.semantic_granularity,
                                             source=config.label_source) for x in ids])
    return states, pos, sem


def token_dataset(states: torch.Tensor, labels: torch.Tensor, batch_size: int = 32, shuffle: bool = True) -> DataLoader:
    """Every token position as one example, labelled with its sentence's vector."""
    b, t, d = states.shape
    return DataLoader(TensorDataset(states.reshape(b * t, d), labels.repeat_interleave(t, dim=0)),
                      batch_size=batch_size, shuffle=shuffle)


# ---------------------------------------------------------------------------
# Probes
# ---------------------------------------------------------------------------

class LinearProbe(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, config: Optional[ProbeConfig] = None):
        super().__init__()
        self.num_classes = num_classes
        self.classifier = nn.Linear(input_dim, num_classes)
        self.criterion = nn.BCEWithLogitsLoss()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(x)

    def loss(self, outputs, targets, weights=None):
        return nn.functional.binary_cross_entropy_with_logits(outputs, targets, weight=weights)

    def probabilities(self, outputs):
        return torch.sigmoid(outputs)


class MultiLabelProbe(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, config: Optional[ProbeConfig] = None):
        super().__init__()
        config = config or ProbeConfig()
        self.num_classes = num_classes
        self.probe = nn.Sequential(
            nn.Linear(input_dim, config.hidden_dim), nn.ReLU(), nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.hidden_dim), nn.ReLU(),
            nn.Linear(config.hidden_dim, num_classes), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.probe(x)

    def loss(self, outputs, targets, weights=None):
        return nn.functional.binary_cross_entropy(outputs, targets, weight=weights)

    def probabilities(self, outputs):
        return outputs


def make_probe(config: ProbeConfig, input_dim: int, num_classes: int) -> nn.Module:
    cls = MultiLabelProbe if config.probe_type == "multilabel" else LinearProbe
    return cls(input_dim, num_classes, config).to(config.device)


def load_probe(path: str, config: ProbeConfig, input_dim: int, num_classes: int) -> nn.Module:
    """A saved probe (state dicts from the original implementation load too).

    The probe's type and hidden size are read from the file, so a probe trained
    with other settings than config's loads as it was saved."""
    state = torch.load(path, map_location=config.device)
    state = {k: v for k, v in state.items() if not k.startswith("criterion.")}
    if "probe.0.weight" in state:
        config = replace(config, probe_type="multilabel", hidden_dim=state["probe.0.weight"].shape[0])
    elif "classifier.weight" in state:
        config = replace(config, probe_type="linear")
    probe = make_probe(config, input_dim, num_classes)
    probe.load_state_dict(state, strict=False)
    return probe.eval()


def class_weights(loader: DataLoader, num_classes: int, penalized: Optional[List[int]] = None,
                  scale: float = 0.1) -> torch.Tensor:
    """Inverse-frequency weights, with penalized classes scaled down, normalised to mean one."""
    counts = torch.zeros(num_classes)
    for _, y in loader:
        counts += y.sum(dim=0)
    w = 1.0 / (counts + 1e-6)
    w = w / w.sum()
    for c in penalized or []:
        if c < len(w):
            w[c] *= scale
    return w / w.sum() * len(w)


def train_probe(probe: nn.Module, loader: DataLoader, config: ProbeConfig) -> List[float]:
    """Adam training for config.epochs; returns the mean loss per epoch.

    Gradients are switched on here, so that a caller running under
    torch.no_grad() (or with gradients disabled globally) can still train."""
    weights = (class_weights(loader, probe.num_classes, config.penalized_classes, config.penalization_scale)
               .to(config.device) if config.use_class_weights else None)
    optimizer = torch.optim.Adam(probe.parameters(), lr=config.lr)
    probe.train()
    losses = []
    with torch.enable_grad():
        return _train_epochs(probe, loader, config, optimizer, weights, losses)


def _train_epochs(probe, loader, config, optimizer, weights, losses):
    for epoch in range(config.epochs):
        total, n = 0.0, 0
        for x, y in tqdm(loader, desc=f"probe epoch {epoch + 1}", leave=False):
            x, y = x.to(config.device), y.to(config.device)
            optimizer.zero_grad()
            loss = probe.loss(probe(x), y, weights)
            loss.backward()
            optimizer.step()
            total, n = total + loss.item(), n + 1
        losses.append(total / max(n, 1))
    return losses


def evaluate_probe(probe: nn.Module, loader: DataLoader, label_names: List[str]) -> Dict:
    """Element accuracy and per-category count, accuracy (recall), precision, recall and F1 at 0.5."""
    probe.eval()
    k = len(label_names)
    tp, fp, fn, counts = torch.zeros(k), torch.zeros(k), torch.zeros(k), torch.zeros(k)
    correct = total = 0
    device = next(probe.parameters()).device
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = (probe.probabilities(probe(x)) > 0.5).float()
            correct += (pred == y).sum().item()
            total += y.numel()
            counts += y.sum(0).cpu()
            tp += ((pred == 1) & (y == 1)).sum(0).cpu()
            fp += ((pred == 1) & (y == 0)).sum(0).cpu()
            fn += ((pred == 0) & (y == 1)).sum(0).cpu()
    per_label = {}
    for i, name in enumerate(label_names):
        p = tp[i] / (tp[i] + fp[i] + 1e-6)
        r = tp[i] / (tp[i] + fn[i] + 1e-6)
        per_label[name] = {"count": int(counts[i]), "accuracy": float(tp[i] / (counts[i] + 1e-6)),
                           "precision": float(p), "recall": float(r), "f1": float(2 * p * r / (p + r + 1e-6))}
    return {"overall_accuracy": correct / max(total, 1), "per_label_metrics": per_label, "label_names": label_names}


def probe_filename(kind: str, key: LayerKey) -> str:
    return f"{kind}_layer{key[0]}_{key[1]}.pt"


def probe_paths(folder: str, kind: str = "pos") -> ProbePaths:
    """{(layer, stack): path} of the probe files ProbeTrainer saved in folder."""
    pattern = re.compile(rf"{kind}_layer(\d+)_(\w+)\.pt$")
    found = {}
    for name in sorted(os.listdir(folder)):
        m = pattern.match(name)
        if m:
            found[(int(m.group(1)), m.group(2))] = os.path.join(folder, name)
    return found


class ProbeTrainer:
    """Train POS and/or semantic probes for every requested layer of a model."""

    def __init__(self, config: ProbeConfig, tokenizer):
        self.config, self.tokenizer = config, tokenizer
        if config.save_path:
            os.makedirs(config.save_path, exist_ok=True)

    def train_all_probes(self, model, batches, layers: LayerSpec = None) -> Dict[LayerKey, Dict]:
        states, pos, sem = states_and_labels(model, batches, self.tokenizer, self.config, layers)
        results = {}
        for key, h in states.items():
            results[key] = {}
            for kind, labels in (("pos", pos), ("semantic", sem)):
                if labels is None:
                    continue
                names = self.config.label_names(kind)
                probe = make_probe(self.config, h.shape[2], len(names))
                loader = token_dataset(h, labels, self.config.batch_size)
                losses = train_probe(probe, loader, self.config)
                metrics = evaluate_probe(probe, loader, names)
                if self.config.save_path:
                    torch.save(probe.state_dict(), os.path.join(self.config.save_path, probe_filename(kind, key)))
                results[key][kind] = {"probe": probe, "losses": losses, "metrics": metrics,
                                      "accuracy": metrics["overall_accuracy"]}
        if self.config.save_path:
            summary = {str(k): {kind: {"overall_accuracy": r["metrics"]["overall_accuracy"],
                                       "per_label_metrics": r["metrics"]["per_label_metrics"]}
                                for kind, r in v.items()} for k, v in results.items()}
            with open(os.path.join(self.config.save_path, "training_results.json"), "w") as f:
                json.dump(summary, f, indent=2)
        return results


# ---------------------------------------------------------------------------
# Confidence analysis
# ---------------------------------------------------------------------------

class ProbeAnalyzer:
    """Mean probe probability per category and layer; see the module docstring."""

    kind = "pos"

    def __init__(self, config: Optional[ProbeConfig] = None):
        self.config = config or ProbeConfig()
        self.paths: Optional[ProbePaths] = None
        self.probes: Dict[LayerKey, nn.Module] = {}
        self.folder = output_dir(self.config.log_dir, f"{self.kind}_probes")

    def label_names(self) -> List[str]:
        return self.config.label_names(self.kind)

    def load_probes(self, paths: Optional[ProbePaths] = None):
        """Probe files by layer key; None uses randomly initialised probes."""
        self.paths, self.probes = (dict(paths) if paths else None), {}

    def _probe(self, key: LayerKey, input_dim: int) -> Optional[nn.Module]:
        if key not in self.probes:
            n = len(self.label_names())
            if self.paths is None:
                self.probes[key] = make_probe(self.config, input_dim, n).eval()
            elif key in self.paths:
                self.probes[key] = load_probe(self.paths[key], self.config, input_dim, n)
            else:
                return None
        return self.probes[key]

    def analyze(self, model, batches, tokenizer=None, model_name: str = "") -> Dict[LayerKey, Dict[str, float]]:
        states = hidden_states(model, batches, self.config.layers)
        names = self.label_names()
        results = {}
        for key, h in states.items():
            probe = self._probe(key, h.shape[2])
            if probe is None:
                continue
            with torch.no_grad():
                b, t, d = h.shape
                mean = probe.probabilities(probe(h.reshape(b * t, d).to(self.config.device))).mean(0).cpu().numpy()
            results[key] = {name: float(mean[i]) for i, name in enumerate(names) if i < len(mean)}
        return results

    def plot_history(self, history: Dict[int, Dict[LayerKey, Dict[str, float]]], model_name: str = ""):
        if self.config.save_visualizations:
            plot_confidence(history, self.label_names(), model_name, self.folder, self.kind, self.config.show_plots)


class POSAnalyzer(ProbeAnalyzer):
    kind = "pos"


class SemanticAnalyzer(ProbeAnalyzer):
    kind = "semantic"


def confidence_series(history: Dict[int, Dict[LayerKey, Dict[str, float]]]) -> Dict[str, Dict[str, list]]:
    """{layer_<i>_<stack>: {category: [(step, confidence), ...]}} sorted by step."""
    out: Dict[str, Dict[str, list]] = {}
    for step, layers in history.items():
        for key, values in layers.items():
            name = f"layer_{key[0]}_{key[1]}" if isinstance(key, tuple) else f"layer_{key}"
            for tag, value in values.items():
                out.setdefault(name, {}).setdefault(tag, []).append((step, value))
    for tags in out.values():
        for series in tags.values():
            series.sort()
    return out


@styled
def plot_confidence(history, label_names: List[str], model_name: str = "", folder: Optional[str] = None,
                    kind: str = "pos", show: bool = False):
    """Per layer: all categories over steps; per category: all layers; and one overview figure."""
    series = confidence_series(history)
    if not series or folder is None:
        return
    title = "POS" if kind == "pos" else "Semantic role"
    for layer, tags in series.items():
        fig = plt.figure(figsize=(6.4, 3.2))
        for tag in label_names:
            if tags.get(tag):
                steps, values = zip(*tags[tag])
                plt.plot(steps, values, label=tag)
        plt.title(f"{title} probe confidence - {layer}")
        plt.xlabel("Step")
        plt.ylabel("Confidence")
        plt.legend(loc="lower left")
        finish(fig, folder, f"{model_name}_{layer}_all_tags_combined")
    for i, tag in enumerate(label_names):
        fig = plt.figure(figsize=(6.4, 3.2))
        for layer, tags in series.items():
            if tags.get(tag):
                steps, values = zip(*tags[tag])
                plt.plot(steps, values, label=layer)
        plt.title(f"{title} {tag} - confidence across layers")
        plt.xlabel("Step")
        plt.ylabel("Confidence")
        plt.legend(loc="lower left")
        finish(fig, folder, f"{model_name}_all_layers_tag{i}_{tag}")
    fig, ax = plt.subplots(figsize=(8, 4))
    colours, styles = (lambda i: SERIES[i % len(SERIES)]), ["-", "--", "-.", ":"]
    layers = sorted(series)
    for i, tag in enumerate(label_names):
        for j, layer in enumerate(layers):
            if series[layer].get(tag):
                steps, values = zip(*series[layer][tag])
                ax.plot(steps, values, color=colours(i % 10), linestyle=styles[j % 4], linewidth=2)
    first = ax.legend([Line2D([0], [0], color=colours(i % 10), lw=3) for i in range(len(label_names))], label_names,
                      title="Category", loc="lower left")
    ax.legend([Line2D([0], [0], color="black", lw=2, linestyle=styles[j % 4]) for j in range(len(layers))], layers,
              title="Layer", loc="lower right")
    ax.add_artist(first)
    ax.set_xlabel("Training step")
    ax.set_ylabel("Confidence")
    ax.set_title(f"{title} probe confidence (colour = category, line style = layer)")
    finish(fig, folder, f"{model_name}_all_tags_all_layers", show)
