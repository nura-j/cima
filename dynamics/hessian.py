"""Hessian of the training loss: top eigenvalues, per-component spectra, gradient alignment
and train/validation landscape divergence.

The eigenvalues of largest magnitude come from ARPACK (scipy eigsh) on
Hessian-vector products computed by double backpropagation on one batch.
The loss is token-level cross-entropy on the batch labels (padding labels
ignored).

Components (subsets of parameters, weights without biases by default):
attention, attention_query/key/value, ffn, embeddings, norm,
hidden_states (each layer's last layer norm; the final layer norm for
TransformerLens models), output_projection, all, and for TransformerLens
models also attention_all, ffn_all, input_components, output_components.

    analyzer = HessianAnalyzer(HessianConfig(n_components=10, log_dir="results"))
    result = analyzer.analyze_step(model, train_batch, val_batch, step=500)
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional

import numpy as np
import scipy.stats
import torch
import torch.nn as nn
from scipy.sparse.linalg import LinearOperator, eigsh
from torch.autograd import grad

from viz.style import SEQUENTIAL, styled

from .activations import device_of, model_inputs, model_source
from .plotting import finish, output_dir, plt

STANDARD_COMPONENTS = ["attention", "ffn", "hidden_states", "output_projection"]

TRACE_COMPONENTS: Dict[str, Callable[[str], bool]] = {
    "attention": lambda n: "attn" in n,
    "attention_query": lambda n: "q_linear" in n,
    "attention_key": lambda n: "k_linear" in n,
    "attention_value": lambda n: "v_linear" in n,
    "ffn": lambda n: "feed_forward" in n,
    "embeddings": lambda n: n.startswith("embedding"),
    "norm": lambda n: "norm" in n,
    "output_projection": lambda n: n.startswith("output_projection"),
    "all": lambda n: True,
}
TL_COMPONENTS: Dict[str, Callable[[str], bool]] = {
    "attention": lambda n: "attn.W_O" in n and "blocks." in n,
    "attention_query": lambda n: "attn.W_Q" in n and "blocks." in n,
    "attention_key": lambda n: "attn.W_K" in n and "blocks." in n,
    "attention_value": lambda n: "attn.W_V" in n and "blocks." in n,
    "ffn": lambda n: "mlp.W_out" in n and "blocks." in n,
    "embeddings": lambda n: "embed.W_E" in n,
    "norm": lambda n: any(x in n for x in ("ln1", "ln2", "ln_final")) and n.rsplit(".", 1)[-1] in ("w", "b", "weight", "bias", "scale"),
    "hidden_states": lambda n: "ln_final" in n,
    "output_projection": lambda n: "unembed.W_U" in n,
    "all": lambda n: True,
    "attention_all": lambda n: "blocks." in n and any(f"attn.{x}" in n for x in ("W_Q", "W_K", "W_V", "W_O")),
    "ffn_all": lambda n: "blocks." in n and any(f"mlp.{x}" in n for x in ("W_in", "W_out")),
    "input_components": lambda n: "blocks." in n and (any(f"attn.{x}" in n for x in ("W_Q", "W_K", "W_V")) or "mlp.W_in" in n),
    "output_components": lambda n: "blocks." in n and ("attn.W_O" in n or "mlp.W_out" in n),
}
_TL_BIASES = ("b_Q", "b_K", "b_V", "b_O", "b_in", "b_out", "b_U")


@dataclass
class HessianConfig:
    n_components: int = 10
    track_component_hessian: bool = True
    component_list: Optional[List[str]] = field(default_factory=lambda: list(STANDARD_COMPONENTS))
    track_gradient_alignment: bool = True
    track_train_val_landscape_divergence: bool = True
    include_bias: bool = False
    tol: float = 1e-3                   # ARPACK convergence tolerance
    max_iterations: Optional[int] = None
    ignore_index: int = -100
    log_dir: Optional[str] = None       # figures under <log_dir>/hessian
    save_visualizations: bool = True
    show_plots: bool = False

    def __post_init__(self):
        if self.n_components <= 0:
            raise ValueError("n_components must be positive")
        if self.tol <= 0:
            raise ValueError("tol must be positive")


# ---------------------------------------------------------------------------
# Loss and parameters
# ---------------------------------------------------------------------------

def batch_loss(model, batch: Dict[str, torch.Tensor], ignore_index: int = -100,
               loss_fn: Optional[nn.Module] = None) -> torch.Tensor:
    """Token-level cross-entropy of the model on a batch (label id pad_idx also ignored for
    decoder-only TRACE models, as in the original implementation)."""
    loss_fn = loss_fn or nn.CrossEntropyLoss(ignore_index=ignore_index)
    device = device_of(model)
    get = lambda k: batch[k].to(device) if isinstance(batch.get(k), torch.Tensor) else None
    args, kwargs = model_inputs(model, get("input_ids"), get("attention_mask"), get("decoder_input_ids"))
    if model_source(model) == "trace" and model.model_type == "encoder_only":
        kwargs.pop("src_mask", None)
    outputs = model(*args, **kwargs)
    labels = get("labels")
    if labels is None:
        return torch.tensor(0.0, device=device)
    if model_source(model) == "trace" and model.model_type == "decoder_only":
        labels = labels.clone()
        labels[labels == model.pad_idx] = ignore_index
    return loss_fn(outputs.reshape(-1, outputs.size(-1)), labels.reshape(-1))


def available_components(model) -> List[str]:
    filters = TL_COMPONENTS if model_source(model) == "transformer_lens" else TRACE_COMPONENTS
    names = [n for n, _ in model.named_parameters()]
    out = [c for c, f in filters.items() if any(f(n) for n in names)]
    if model_source(model) == "trace" and "norm" in out:
        out.append("hidden_states")
    return out


def component_parameters(model, component: str, include_bias: bool = False) -> List[torch.nn.Parameter]:
    """Trainable parameters of a component (see the module docstring)."""
    if model_source(model) == "transformer_lens":
        if component not in TL_COMPONENTS:
            raise ValueError(f"unknown component {component!r}; available: {available_components(model)}")
        keep = TL_COMPONENTS[component]
        is_bias = lambda n: n.endswith(_TL_BIASES)
    else:
        if component == "hidden_states":
            last = "norm1" if model.no_fnn else None
            keep = (lambda n: last in n) if last else _last_layer_norm(model)
        elif component in TRACE_COMPONENTS:
            keep = TRACE_COMPONENTS[component]
        else:
            raise ValueError(f"unknown component {component!r}; available: {available_components(model)}")
        is_bias = lambda n: n.endswith("bias")
    params = [p for n, p in model.named_parameters()
              if p.requires_grad and keep(n) and (include_bias or not is_bias(n))]
    if not params:
        raise ValueError(f"no parameters for component {component!r}")
    return params


def _last_layer_norm(model) -> Callable[[str], bool]:
    """The norm closing each layer: norm2 in encoder and decoder-only layers, norm3 in cross-attention layers."""
    def keep(name: str) -> bool:
        if model.model_type == "encoder_decoder" and name.startswith("decoder."):
            return ".norm3." in name
        return ".norm2." in name
    return keep


# ---------------------------------------------------------------------------
# Eigenvalues
# ---------------------------------------------------------------------------

def hessian_eigen(model, batch, params: Optional[Iterable[torch.nn.Parameter]] = None, k: int = 10,
                  tol: float = 1e-3, maxiter: Optional[int] = None, ignore_index: int = -100,
                  loss_fn: Optional[nn.Module] = None):
    """(eigenvalues in decreasing order, eigenvectors as rows) of largest magnitude, for the
    Hessian with respect to params (all trainable parameters by default)."""
    candidates = [p for p in (params if params is not None else model.parameters()) if p.requires_grad]
    grads = grad(batch_loss(model, batch, ignore_index, loss_fn), candidates, create_graph=True, allow_unused=True)
    used = [p for p, g in zip(candidates, grads) if g is not None]
    if not used:
        raise ValueError("the loss does not depend on the given parameters")
    n = sum(p.numel() for p in used)
    device = used[0].device

    def matvec(v):
        g = grad(batch_loss(model, batch, ignore_index, loss_fn), used, create_graph=True)
        flat = torch.cat([x.reshape(-1) for x in g])
        hv = grad(torch.dot(flat, torch.as_tensor(v, dtype=flat.dtype, device=device).reshape(-1)), used)
        return torch.cat([x.contiguous().reshape(-1) for x in hv]).detach().cpu().numpy()

    values, vectors = eigsh(LinearOperator((n, n), matvec=matvec), k=min(k, n - 1), tol=tol, which="LM",
                            maxiter=maxiter, return_eigenvectors=True)
    return values[::-1], vectors.T[::-1]


def spectrum_metrics(eigenvalues) -> Dict:
    """Summary statistics of a set of eigenvalues."""
    ev = np.asarray(eigenvalues, dtype=float)
    a = np.abs(ev)
    m = {"top_eigenvalues": ev.tolist(), "max_eigenvalue": float(ev.max()), "min_eigenvalue": float(ev.min()),
         "mean_eigenvalue": float(ev.mean()), "median_eigenvalue": float(np.median(ev)),
         "negative_count": int((ev < 0).sum()), "positive_count": int((ev > 0).sum()),
         "zero_count": int((a < 1e-6).sum()), "hessian_trace_estimate": float(ev.sum()),
         "condition_number": float(a.max() / a.min()) if a.min() > 0 else float("inf"),
         "eigenvalue_std": float(ev.std()) if len(ev) > 1 else 0.0,
         "eigenvalue_skew": float(scipy.stats.skew(ev)) if len(ev) > 1 else 0.0}
    decay = 0.0
    if len(a) > 2:
        logs = np.log(np.sort(a)[::-1] + 1e-10)
        if not np.all(logs == logs[0]):
            decay = float(-scipy.stats.linregress(np.arange(len(logs)), logs).slope)
    m["eigenvalue_decay_rate"] = decay
    if a.sum() > 0:
        energy = np.cumsum(np.sort(a)[::-1]) / a.sum()
        p = a / a.sum()
        m["effective_rank_95"] = int(np.searchsorted(energy, 0.95) + 1)
        m["effective_rank_entropy"] = float(np.exp(-np.sum(p * np.log(p + 1e-10))))
    else:
        m["effective_rank_95"], m["effective_rank_entropy"] = 0, 0.0
    m["complexity_score"] = (m["hessian_trace_estimate"] / m["effective_rank_entropy"]
                             if m["effective_rank_entropy"] > 0 else float("inf"))
    return m


def divergence_signals(train: Dict, val: Dict, train_ev, val_ev) -> Dict[str, float]:
    """Train/validation comparison of two spectra, with an overall divergence score."""
    s = {"trace_ratio": train["hessian_trace_estimate"] / (val["hessian_trace_estimate"] + 1e-10),
         "max_eigenvalue_ratio": train["max_eigenvalue"] / (val["max_eigenvalue"] + 1e-10),
         "negative_eigenvalue_diff": train["negative_count"] - val["negative_count"],
         "effective_rank_diff": train["effective_rank_95"] - val["effective_rank_95"],
         "effective_rank_entropy_diff": train["effective_rank_entropy"] - val["effective_rank_entropy"],
         "train_decay_rate": train["eigenvalue_decay_rate"], "val_decay_rate": val["eigenvalue_decay_rate"],
         "decay_rate_ratio": train["eigenvalue_decay_rate"] / (val["eigenvalue_decay_rate"] + 1e-10),
         "train_complexity_score": train["complexity_score"], "val_complexity_score": val["complexity_score"]}
    norm = lambda x: np.sort(np.abs(x)) / (np.abs(x).max() if np.abs(x).max() > 0 else 1)
    edges = np.linspace(0, 1, 20)
    th = np.histogram(norm(train_ev), bins=edges, density=True)[0]
    vh = np.histogram(norm(val_ev), bins=edges, density=True)[0]
    s["eigenvalue_distribution_overlap"] = float(np.minimum(th, vh).sum() / th.sum())
    s["train_val_landscape_divergence_score"] = float(np.mean([
        np.log1p(s["trace_ratio"]), np.log1p(s["max_eigenvalue_ratio"]), abs(s["negative_eigenvalue_diff"]),
        1 - s["eigenvalue_distribution_overlap"]]))
    return s


def gradient_alignment(model, batch, eigenvalues, eigenvectors, ignore_index: int = -100,
                       loss_fn: Optional[nn.Module] = None) -> Dict:
    """Gradient g against the Hessian: |cos(g, Hg)|, the eigenvalue-weighted |cos| with the top
    eigenvectors, and the norms of g and Hg."""
    params = [p for p in model.parameters() if p.requires_grad]
    grads = grad(batch_loss(model, batch, ignore_index, loss_fn), params, create_graph=True, allow_unused=True)
    pairs = [(p, g) for p, g in zip(params, grads) if g is not None]
    flat = torch.cat([g.reshape(-1) for _, g in pairs])
    g_norm = flat.norm()
    hg = grad(torch.dot(flat, flat.detach()), [p for p, _ in pairs], allow_unused=True)
    hg = torch.cat([h.reshape(-1) if h is not None else torch.zeros_like(p).reshape(-1)
                    for h, (p, _) in zip(hg, pairs)])
    hg_norm = hg.norm()
    unit = (flat / (g_norm + 1e-10)).detach().cpu().numpy()
    cos = [abs(float(np.dot(unit, v / np.linalg.norm(v)))) for v in eigenvectors]
    w = np.abs(eigenvalues) / np.abs(eigenvalues).sum()
    return {"grad_Hg_alignment": abs(float(torch.dot(flat / (g_norm + 1e-10), hg / (hg_norm + 1e-10)))),
            "weighted_alignment": float(np.sum(np.array(cos) * w)), "grad_norm": float(g_norm),
            "Hg_norm": float(hg_norm), "grad_Hg_ratio": float(hg_norm / (g_norm + 1e-10)),
            "top_eigenvalues": list(map(float, eigenvalues))}


# ---------------------------------------------------------------------------
# Analyzer
# ---------------------------------------------------------------------------

class HessianAnalyzer:
    def __init__(self, config: Optional[HessianConfig] = None):
        self.config = config or HessianConfig()
        self.folder = output_dir(self.config.log_dir, "hessian")

    def _eigen(self, model, batch, params=None):
        c = self.config
        return hessian_eigen(model, batch, params, c.n_components, c.tol, c.max_iterations, c.ignore_index)

    def analyze_step(self, model, train_batch: Dict[str, torch.Tensor], val_batch: Optional[Dict] = None,
                     step: int = 0) -> Dict:
        """{'step', 'hessian', 'components', 'alignment', 'train_val_divergence'} (as configured)."""
        c = self.config
        out = {"step": step}
        values, vectors = self._eigen(model, train_batch)
        out["hessian"] = spectrum_metrics(values)
        if c.track_component_hessian:
            out["components"] = {}
            available = available_components(model)
            for name in c.component_list or STANDARD_COMPONENTS:
                if name not in available:
                    continue
                params = component_parameters(model, name, c.include_bias)
                metrics = spectrum_metrics(self._eigen(model, train_batch, params)[0])
                metrics.update(num_params=sum(p.numel() for p in params), component_name=name)
                out["components"][name] = metrics
        if c.track_gradient_alignment:
            out["alignment"] = gradient_alignment(model, train_batch, values, vectors, c.ignore_index)
        if c.track_train_val_landscape_divergence and val_batch is not None:
            val_values = self._eigen(model, val_batch)[0]
            out["train_val_divergence"] = divergence_signals(out["hessian"], spectrum_metrics(val_values),
                                                             values, val_values)
        return out

    def plot_history(self, history: Dict[int, Dict], model_name: str = ""):
        if self.config.save_visualizations and self.folder:
            plot_history(history, model_name, self.folder, self.config.show_plots)


@styled
def plot_history(history: Dict[int, Dict], model_name: str = "", folder: Optional[str] = None, show: bool = False):
    """Spectrum summaries, eigenvalue heatmap, components, alignment and divergence over steps."""
    steps = sorted(s for s, r in history.items() if "hessian" in r)
    if not steps or folder is None:
        return
    h = [history[s]["hessian"] for s in steps]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.8))
    for ax, key, label in zip(axes.flat, ("max_eigenvalue", "hessian_trace_estimate", "condition_number",
                                          "effective_rank_entropy"),
                              ("max eigenvalue", "trace estimate", "condition number", "effective rank (entropy)")):
        ax.plot(steps, [m[key] for m in h], marker="o")
        ax.set_title(label)
        ax.set_xlabel("Step")
    fig.tight_layout()
    finish(fig, folder, f"{model_name}_eigenvalue_evolution")

    width = max(len(m["top_eigenvalues"]) for m in h)
    grid = np.full((width, len(steps)), np.nan)
    for j, m in enumerate(h):
        grid[:len(m["top_eigenvalues"]), j] = m["top_eigenvalues"]
    fig = plt.figure(figsize=(6.4, 3.2))
    plt.imshow(grid, aspect="auto", cmap=SEQUENTIAL)
    plt.grid(False)
    plt.colorbar(label="eigenvalue")
    plt.xticks(range(len(steps)), steps, rotation=45)
    plt.xlabel("Step")
    plt.ylabel("Eigenvalue rank")
    finish(fig, folder, f"{model_name}_eigenvalue_heatmap")

    comps = sorted({c for s in steps for c in history[s].get("components", {})})
    if comps:
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
        for c in comps:
            xs = [s for s in steps if c in history[s].get("components", {})]
            for ax, key in zip(axes, ("max_eigenvalue", "hessian_trace_estimate")):
                ax.plot(xs, [history[s]["components"][c][key] for s in xs], marker="o", label=c)
                ax.set_title(key.replace("_", " "))
                ax.set_xlabel("Step")
        axes[0].legend()
        finish(fig, folder, f"{model_name}_component_comparison")

    for key, title, metrics in (("alignment", "gradient_alignment",
                                 ("grad_norm", "Hg_norm", "grad_Hg_alignment", "weighted_alignment")),
                                ("train_val_divergence", "memorization_metrics",
                                 ("trace_ratio", "max_eigenvalue_ratio", "eigenvalue_distribution_overlap",
                                  "train_val_landscape_divergence_score"))):
        xs = [s for s in steps if key in history[s]]
        if not xs:
            continue
        fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.8))
        for ax, m in zip(axes.flat, metrics):
            ax.plot(xs, [history[s][key][m] for s in xs], marker="o")
            ax.set_title(m.replace("_", " "))
            ax.set_xlabel("Step")
        fig.tight_layout()
        finish(fig, folder, f"{model_name}_{title}", show)
