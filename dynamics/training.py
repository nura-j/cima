"""Training with the TRACE analyses run at fixed step intervals.

Every track_interval steps (after the backward pass, before the optimiser
step) the enabled analyses run on the current batch: intrinsic dimension,
POS and semantic probe confidence, the Hessian (with a validation batch for
the train/validation comparison), and the POS and semantic-role accuracy of
the batch's predictions. Results are kept by step, written to
<plots_path>/<analysis>/*.json at the end, and plotted.

    trainer = Trainer(TrainingConfig(epochs=3, track_interval=500, plots_path="results"), tokenizer, model)
    best_val_loss, results = trainer.train(train_loader, val_loader, test_loader)
"""

import glob
import json
import math
import os
import random
import re
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm

from .activations import LayerSpec, forward_batch, model_source, model_type
from .hessian import STANDARD_COMPONENTS, HessianAnalyzer, HessianConfig
from .intrinsic_dimension import IntrinsicDimensionAnalyzer, IntrinsicDimensionConfig
from .intrinsic_dimension import plot_over_steps as plot_id_over_steps
from .output_monitoring import OutputMonitor, OutputMonitorConfig
from .probes import POSAnalyzer, ProbeConfig, SemanticAnalyzer
from .taggers import LABEL_SOURCES
from .transformer import TransformerConfig


@dataclass
class TrainingConfig:
    # model (used by transformer_config())
    model_type: str = "decoder_only"
    vocab_size: int = 7000
    d_model: int = 64
    n_heads: int = 4
    num_encoder_layers: int = 6
    num_decoder_layers: int = 2
    n_ctx: int = 16
    dropout: float = 0.1
    pad_idx: int = 0
    d_ff: int = 128
    no_fnn: bool = False
    # optimisation
    epochs: int = 30
    learning_rate: float = 1e-3
    batch_size: int = 128
    warmup_steps: Optional[int] = 1000
    weight_decay: Optional[float] = 0.01
    task_mode: str = "next_token"           # next_token, mlm or seq2seq
    ignore_index: int = -100
    seed: int = 42
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")
    # logging and outputs
    log_steps: int = 100
    save_path: str = "./models/model.pt"
    # 'best': only the checkpoint with the lowest validation loss, at save_path.
    # 'all': also <save_path stem>_step<N>.pt at step 0 and every checkpoint_interval
    # steps (at the end of every epoch when checkpoint_interval is None).
    save_checkpoints: str = "best"
    checkpoint_interval: Optional[int] = None
    plots_path: str = "./analysis_results"
    save_visualization: bool = True
    show_plots: bool = False
    # analyses
    track_interval: int = 1000
    track_intrinsic_dimensions: bool = True
    id_method: str = "TwoNN"
    id_selected_layers: LayerSpec = None
    track_hessian: bool = True
    hessian_n_components: int = 5
    track_component_hessian: bool = True
    component_list: Optional[List[str]] = None
    track_gradient_alignment: bool = True
    track_train_val_landscape_divergence: bool = True
    track_linguistic_probes: bool = True
    probe_layers: LayerSpec = None
    probe_load_paths: Optional[Dict[Tuple[int, str], str]] = None   # None: random probes
    probe_tag_level: str = "basic"
    probe_hidden_dim: int = 256
    probe_type: str = "multilabel"
    track_semantic_probes: bool = True
    semantic_probe_layers: LayerSpec = None
    semantic_probe_load_paths: Optional[Dict[Tuple[int, str], str]] = None
    semantic_probe_tag_level: str = "basic"
    semantic_probe_hidden_dim: int = 256
    semantic_probe_type: str = "multilabel"
    track_pos_performance: bool = True
    pos_granularity: str = "basic"
    track_semantic_roles_performance: bool = False
    semantic_granularity: str = "basic"
    # Labels of the probes and of output monitoring: 'absynth' (the corpus's own annotations),
    # 'spacy' (English text, such as data_generation pairs) or 'trace' (the original TRACE rules).
    label_source: str = "absynth"

    def __post_init__(self):
        self.model_type = self.model_type.replace("-", "_")
        if self.model_type not in ("encoder_only", "decoder_only", "encoder_decoder"):
            raise ValueError(f"invalid model_type {self.model_type!r}")
        if self.task_mode not in ("mlm", "next_token", "seq2seq"):
            raise ValueError(f"invalid task_mode {self.task_mode!r}")
        if self.save_checkpoints not in ("best", "all"):
            raise ValueError(f"save_checkpoints must be 'best' or 'all', got {self.save_checkpoints!r}")
        if self.checkpoint_interval is not None and self.checkpoint_interval <= 0:
            raise ValueError("checkpoint_interval must be positive")
        if self.label_source not in LABEL_SOURCES:
            raise ValueError(f"label_source must be one of {LABEL_SOURCES}, got {self.label_source!r}")
        if self.component_list is None:
            self.component_list = ["attention", "hidden_states"] if self.no_fnn else list(STANDARD_COMPONENTS)

    @classmethod
    def from_args(cls, args) -> "TrainingConfig":
        """From an argparse namespace whose attribute names are field names (others are ignored)."""
        return cls(**{f.name: getattr(args, f.name) for f in fields(cls) if hasattr(args, f.name)})

    def transformer_config(self, **overrides) -> TransformerConfig:
        keys = ("model_type", "vocab_size", "d_model", "n_heads", "num_encoder_layers", "num_decoder_layers",
                "n_ctx", "dropout", "pad_idx", "d_ff", "no_fnn")
        return TransformerConfig(**{**{k: getattr(self, k) for k in keys}, "device": self.device, **overrides})


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def isolated_rng():
    """Context in which torch random numbers are drawn without advancing the global generators,
    so that the analyses leave the training run (dropout, shuffling) unchanged."""
    return torch.random.fork_rng(devices=[torch.cuda.current_device()] if torch.cuda.is_available() else [])


def _loss(outputs: torch.Tensor, labels: torch.Tensor, criterion) -> torch.Tensor:
    return criterion(outputs.reshape(-1, outputs.size(-1)), labels.reshape(-1))


def wandb_log(metrics: Dict[str, Any]):
    """Log to Weights & Biases when a run is active (started with wandb.init by the caller)."""
    try:
        import wandb
    except ImportError:
        return
    if wandb.run is not None:
        wandb.log(metrics)


def jsonable(obj):
    if isinstance(obj, (np.generic, np.ndarray)):
        return obj.tolist()
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(x) for x in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return str(obj)
    return obj if isinstance(obj, (int, float, str, bool)) or obj is None else str(obj)


def load_model(path: str, device: Optional[str] = None, tokenizer=None):
    """The model saved in a Trainer checkpoint (one with model_config): a TRACE Transformer, or a
    TransformerLens HookedTransformer (with tokenizer attached, if given) for checkpoints of one."""
    from .transformer import Transformer
    ckpt = torch.load(path, map_location=device or "cpu", weights_only=False)
    if not ckpt.get("model_config"):
        raise ValueError(f"{path} has no model_config; build the model and load model_state_dict yourself")
    if ckpt.get("model_source") == "transformer_lens":
        import transformer_lens as tl
        init = {f.name for f in fields(tl.HookedTransformerConfig) if f.init}
        cfg = tl.HookedTransformerConfig(**{k: v for k, v in ckpt["model_config"].items()
                                            if k in init and k != "device"},
                                         **({"device": device} if device else {}))
        model = tl.HookedTransformer(cfg, tokenizer=tokenizer)
        model.load_state_dict(ckpt["model_state_dict"])
        return model.to(cfg.device)
    init = {f.name for f in fields(TransformerConfig) if f.init}
    cfg = TransformerConfig(**{k: v for k, v in ckpt["model_config"].items() if k in init and k != "device"},
                            **({"device": device} if device else {}))
    model = Transformer(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(cfg.device)


def list_checkpoints(save_path: str) -> List[Tuple[int, str]]:
    """(step, path) of the checkpoints a run with save_checkpoints='all' wrote next to save_path,
    by increasing step."""
    stem, ext = os.path.splitext(save_path)
    found = []
    for path in glob.glob(f"{glob.escape(stem)}_step*{ext or '.pt'}"):
        m = re.fullmatch(re.escape(stem) + r"_step(\d+)" + re.escape(ext or ".pt"), path)
        if m:
            found.append((int(m.group(1)), path))
    return sorted(found)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def bleu(pred: List[int], true: List[int]) -> float:
    if not true:
        return 0.0
    from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
    return float(sentence_bleu([[str(t) for t in true]], [str(t) for t in pred],
                               smoothing_function=SmoothingFunction().method1))


def _targets(kind: str, input_ids, pred, true, tokenizer, ignore_index) -> Tuple[List[int], List[int]]:
    """Predicted and reference ids compared for one example (see evaluate)."""
    pad = tokenizer.pad_token_id
    if kind == "decoder_only":
        start = next((j for j, t in enumerate(true) if t != ignore_index), 0)
        p = [t for t in pred[start:] if t != pad]
        r = [t for t in true[start:] if t not in (ignore_index, pad)]
    elif kind == "encoder_only":
        keep = [j for j, t in enumerate(true) if t != ignore_index]
        p, r = [pred[j] for j in keep if j < len(pred)], [true[j] for j in keep]
    else:
        p = [t for t in pred if t not in (pad, ignore_index)]
        r = [t for t in true if t not in (pad, ignore_index)]
    return p, r


def evaluate(model, loader, tokenizer, ignore_index: int = -100, device=None) -> Dict[str, float]:
    """Loss, perplexity, exact match (decoded text), token accuracy and BLEU over a loader.

    Decoder-only models are scored from the first labelled position on;
    encoder-only models at the labelled (masked) positions."""
    criterion = nn.CrossEntropyLoss(ignore_index=ignore_index)
    kind = model_type(model)
    model.eval()
    totals = {"loss": 0.0, "exact_match": 0.0, "token_accuracy": 0.0, "bleu": 0.0}
    n = 0
    with torch.no_grad():
        for batch in tqdm(loader, desc="Testing", leave=False):
            outputs, labels = forward_batch(model, batch, device)
            totals["loss"] += _loss(outputs, labels, criterion).item() * labels.size(0)
            pred, true = outputs.argmax(-1).cpu().tolist(), labels.cpu().tolist()
            for i in range(labels.size(0)):
                p, r = _targets(kind, batch["input_ids"][i].tolist(), pred[i], true[i], tokenizer, ignore_index)
                same = (not p and not r) or (bool(p) and bool(r) and
                                             tokenizer.decode(p).strip() == tokenizer.decode(r).strip())
                totals["exact_match"] += int(same)
                k = min(len(p), len(r))
                totals["token_accuracy"] += sum(a == b for a, b in zip(p[:k], r[:k])) / len(r) if r and k else 0.0
                totals["bleu"] += bleu(p, r)
                n += 1
    loss = totals["loss"] / n if n else 0.0
    return {"test_loss": loss, "exact_match": totals["exact_match"] / max(n, 1),
            "token_accuracy": totals["token_accuracy"] / max(n, 1), "bleu_score": totals["bleu"] / max(n, 1),
            "perplexity": math.exp(min(loss, 100))}


def validate(model, loader, ignore_index: int = -100, device=None) -> float:
    criterion = nn.CrossEntropyLoss(ignore_index=ignore_index)
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for batch in tqdm(loader, desc="Validation", leave=False):
            outputs, labels = forward_batch(model, batch, device)
            total += _loss(outputs, labels, criterion).item() * labels.size(0)
            n += labels.size(0)
    return total / n if n else float("inf")


# ---------------------------------------------------------------------------
# Analyses during training
# ---------------------------------------------------------------------------

RESULT_FILES = {"intrinsic_dimensions": ("intrinsic_dimensions", "intrinsic_dimension_history.json"),
                "linguistic_probes": ("pos_probe_analysis", "pos_probe_history.json"),
                "semantic_probes": ("semantic_probe_analysis", "semantic_probe_history.json"),
                "hessian": ("hessian", "hessian_history.json"),
                "output_pos_performance": ("output_pos_performance", "output_pos_performance.json"),
                "output_semantic_roles_performance": ("output_semantic_roles_performance",
                                                      "output_semantic_roles_performance.json")}


class TrainingCallbacks:
    """Builds the enabled analyzers and runs them on a batch. Neither step draws from the global
    random generators, so a run gives the same model with the analyses on or off."""

    def __init__(self, config: TrainingConfig, tokenizer):
        with isolated_rng():
            self._build(config, tokenizer)

    def _build(self, config: TrainingConfig, tokenizer):
        c = self.config = config
        self.tokenizer = tokenizer
        log = c.plots_path if c.save_visualization else None
        self.id = (IntrinsicDimensionAnalyzer(IntrinsicDimensionConfig(
            id_method=c.id_method, layers=c.id_selected_layers, log_dir=log, save_visualizations=False,
            show_plots=c.show_plots)) if c.track_intrinsic_dimensions else None)
        self.pos = self.semantic = None
        if c.track_linguistic_probes:
            self.pos = POSAnalyzer(ProbeConfig(probe_type=c.probe_type, hidden_dim=c.probe_hidden_dim,
                                               pos_granularity=c.probe_tag_level, layers=c.probe_layers,
                                               label_source=c.label_source,
                                               log_dir=log, show_plots=c.show_plots, device=c.device))
            self.pos.load_probes(c.probe_load_paths)
        if c.track_semantic_probes:
            self.semantic = SemanticAnalyzer(ProbeConfig(
                probe_type=c.semantic_probe_type, hidden_dim=c.semantic_probe_hidden_dim,
                semantic_granularity=c.semantic_probe_tag_level, layers=c.semantic_probe_layers, log_dir=log,
                label_source=c.label_source,
                show_plots=c.show_plots, device=c.device))
            self.semantic.load_probes(c.semantic_probe_load_paths)
        self.hessian = (HessianAnalyzer(HessianConfig(
            n_components=c.hessian_n_components, track_component_hessian=c.track_component_hessian,
            component_list=c.component_list, track_gradient_alignment=c.track_gradient_alignment,
            track_train_val_landscape_divergence=c.track_train_val_landscape_divergence,
            ignore_index=c.ignore_index, log_dir=log, show_plots=c.show_plots)) if c.track_hessian else None)
        self.pos_output = (OutputMonitor(OutputMonitorConfig(track_pos=True, pos_granularity=c.pos_granularity,
                                                             label_source=c.label_source, log_dir=log,
                                                             show_plots=c.show_plots))
                           if c.track_pos_performance else None)
        self.semantic_output = (OutputMonitor(OutputMonitorConfig(
            track_pos=False, track_semantic=True, semantic_granularity=c.semantic_granularity,
            label_source=c.label_source, log_dir=log,
            show_plots=c.show_plots)) if c.track_semantic_roles_performance else None)
        self.results: Dict[str, Dict[int, Any]] = {k: {} for k in RESULT_FILES}
        self.errors: Dict[int, Dict[str, str]] = {}
        self.tracked_steps: List[int] = []

    def should_track(self, step: int) -> bool:
        return step > 0 and step % self.config.track_interval == 0

    def run(self, model, batch, step: int, outputs: Optional[torch.Tensor] = None, val_batch=None):
        """Run every enabled analysis on batch, in eval mode; a failing analysis is recorded in
        self.errors. The parameters' .grad (the pending training update) is left as it was."""
        with isolated_rng():
            self._run(model, batch, step, outputs, val_batch)

    def _run(self, model, batch, step, outputs, val_batch):
        self.tracked_steps.append(step)
        was_training = model.training
        saved = [(p, None if p.grad is None else p.grad.detach().clone()) for p in model.parameters()]
        model.eval()
        jobs = [("linguistic_probes", self.pos, lambda a: a.analyze(model, [batch])),
                ("semantic_probes", self.semantic, lambda a: a.analyze(model, [batch])),
                ("intrinsic_dimensions", self.id, lambda a: a.analyze(model, [batch])),
                ("hessian", self.hessian, lambda a: a.analyze_step(model, batch, val_batch, step)),
                ("output_pos_performance", self.pos_output,
                 lambda a: a.analyze(batch, outputs, self.tokenizer, step)),
                ("output_semantic_roles_performance", self.semantic_output,
                 lambda a: a.analyze(batch, outputs, self.tokenizer, step))]
        for name, analyzer, call in jobs:
            if analyzer is None or (outputs is None and name.startswith("output_")):
                continue
            try:
                self.results[name][step] = call(analyzer)
            except Exception as e:   # one failing analysis must not stop training
                self.errors.setdefault(step, {})[name] = f"{type(e).__name__}: {e}"
        for p, g in saved:
            p.grad = g
        model.train(was_training)

    def plot(self, model_name: str):
        r, c = self.results, self.config
        if not c.save_visualization:
            return
        if self.id and r["intrinsic_dimensions"]:
            plot_id_over_steps(r["intrinsic_dimensions"], model_name, self.id.folder, c.show_plots)
        if self.pos and r["linguistic_probes"]:
            self.pos.plot_history(r["linguistic_probes"], model_name)
        if self.semantic and r["semantic_probes"]:
            self.semantic.plot_history(r["semantic_probes"], model_name)
        if self.hessian and r["hessian"]:
            self.hessian.plot_history(r["hessian"], model_name)
        if self.pos_output and r["output_pos_performance"]:
            self.pos_output.plot_history(r["output_pos_performance"], model_name)
        if self.semantic_output and r["output_semantic_roles_performance"]:
            self.semantic_output.plot_history(r["output_semantic_roles_performance"], model_name)

    def save(self, root: str):
        for name, (folder, filename) in RESULT_FILES.items():
            if self.results[name]:
                os.makedirs(os.path.join(root, folder), exist_ok=True)
                with open(os.path.join(root, folder, filename), "w") as f:
                    json.dump(jsonable(self.results[name]), f, indent=2)
        if self.errors:
            with open(os.path.join(root, "analysis_errors.json"), "w") as f:
                json.dump(jsonable(self.errors), f, indent=2)

    def summary(self) -> Dict[str, Any]:
        return {"steps_analyzed": self.tracked_steps, "num_steps": len(self.tracked_steps),
                "results": self.results, "errors": self.errors}


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class Trainer:
    def __init__(self, config: TrainingConfig, tokenizer, model):
        set_seed(config.seed)
        self.config, self.tokenizer, self.model = config, tokenizer, model
        self.device = config.device
        self.criterion = nn.CrossEntropyLoss(ignore_index=config.ignore_index)
        self.callbacks = TrainingCallbacks(config, tokenizer)
        self.optimizer = self.scheduler = None
        self.step = 0
        self.best_val_loss = float("inf")
        self.history = {k: [] for k in ("train_loss", "val_loss", "test_loss", "token_accuracy", "exact_match",
                                        "bleu_score", "perplexity", "epochs")}
        for path in (config.plots_path, os.path.dirname(config.save_path)):
            if path:
                os.makedirs(path, exist_ok=True)

    def _setup_optimizer(self):
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config.learning_rate,
                                          weight_decay=self.config.weight_decay or 0.0)
        if self.config.warmup_steps:
            warm = self.config.warmup_steps
            self.scheduler = LambdaLR(self.optimizer, lr_lambda=lambda s: min(1.0, s / warm))

    def train(self, train_loader, val_loader, test_loader=None) -> Tuple[float, Dict[str, Any]]:
        """Train for config.epochs; returns (best validation loss, analysis results with the history)."""
        self.model.to(self.device)
        self._setup_optimizer()
        if self.config.save_checkpoints == "all" and self.step == 0:
            self.save_checkpoint(0, self.step_path(0))
        val_iter = iter(val_loader) if val_loader is not None else None
        for epoch in range(self.config.epochs):
            train_loss, val_iter = self._train_epoch(train_loader, val_loader, val_iter, epoch)
            val_loss = validate(self.model, val_loader, self.config.ignore_index, self.device)
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["epochs"].append(epoch + 1)
            print(f"Epoch {epoch + 1} | train loss {train_loss:.4f} | val loss {val_loss:.4f}")
            wandb_log({"train/epoch_loss": train_loss, "val/loss": val_loss, "epoch": epoch + 1})
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint(epoch)
            if self.config.save_checkpoints == "all" and self.config.checkpoint_interval is None:
                self.save_checkpoint(epoch, self.step_path(self.step))
            if test_loader is not None:
                metrics = evaluate(self.model, test_loader, self.tokenizer, self.config.ignore_index, self.device)
                for k in ("test_loss", "exact_match", "token_accuracy", "bleu_score", "perplexity"):
                    self.history[k].append(metrics[k])
                print("Test | " + " | ".join(f"{k} {v:.4f}" for k, v in metrics.items()))
                wandb_log({**{f"test/{k}": v for k, v in metrics.items()}, "epoch": epoch + 1})
        name = os.path.splitext(os.path.basename(self.config.save_path))[0]
        self.callbacks.plot(name)
        self.callbacks.save(self.config.plots_path)
        results = self.callbacks.summary()
        results["training_history"] = self.history
        with open(os.path.join(self.config.plots_path, "training_history.json"), "w") as f:
            json.dump(jsonable(self.history), f, indent=2)
        return self.best_val_loss, results

    def _train_epoch(self, loader, val_loader, val_iter, epoch: int):
        self.model.train()
        total, n = 0.0, 0
        bar = tqdm(loader, desc=f"Epoch {epoch + 1}")
        for batch in bar:
            self.optimizer.zero_grad()
            outputs, labels = forward_batch(self.model, batch, self.device)
            loss = _loss(outputs, labels, self.criterion)
            loss.backward()
            if self.callbacks.should_track(self.step):
                val_batch, val_iter = self._next_val(val_loader, val_iter)
                self.callbacks.run(self.model, batch, self.step, outputs.detach(), val_batch)
            self.optimizer.step()
            if self.scheduler:
                self.scheduler.step()
            size = batch["input_ids"].size(0)
            total, n = total + loss.item() * size, n + size
            self.step += 1
            interval = self.config.checkpoint_interval
            if self.config.save_checkpoints == "all" and interval and self.step % interval == 0:
                self.save_checkpoint(epoch, self.step_path(self.step))
            if self.step % self.config.log_steps == 0:
                bar.set_postfix({"loss": loss.item()})
                wandb_log({"train/step_loss": loss.item(), "train/step": self.step})
        return (total / n if n else float("inf")), val_iter

    @staticmethod
    def _next_val(loader, it):
        if loader is None:
            return None, it
        try:
            return next(it), it
        except StopIteration:
            it = iter(loader)
            return next(it), it

    def step_path(self, step: int) -> str:
        """<save_path stem>_step<step>.pt, next to save_path."""
        stem, ext = os.path.splitext(self.config.save_path)
        return f"{stem}_step{step}{ext or '.pt'}"

    def save_checkpoint(self, epoch: int, path: Optional[str] = None):
        """The model, optimiser and settings at path (default: save_path, the best checkpoint)."""
        c = self.config
        cfg = getattr(self.model, "cfg", None)
        source = model_source(self.model)
        if source == "transformer_lens":
            config = cfg.to_dict()
        else:
            config = jsonable(asdict(cfg)) if hasattr(cfg, "__dataclass_fields__") else None
        torch.save({"model_state_dict": self.model.state_dict(), "optimizer_state_dict": self.optimizer.state_dict(),
                    "epoch": epoch, "step": self.step, "best_val_loss": self.best_val_loss,
                    "model_type": c.model_type, "model_source": source, "model_config": config,
                    "hyperparameters": {"batch_size": c.batch_size, "epochs": c.epochs, "learning_rate": c.learning_rate,
                                        "warmup_steps": c.warmup_steps, "weight_decay": c.weight_decay}},
                   path or c.save_path)

    def load_checkpoint(self, path: str) -> Dict[str, Any]:
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        if self.optimizer is not None:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        return {k: ckpt.get(k) for k in ("epoch", "best_val_loss", "hyperparameters")}
