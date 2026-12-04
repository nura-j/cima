"""Intrinsic dimension of each layer's hidden representations.

Every example is one point: its residual stream after the layer, flattened
over positions and dimensions ([seq * d_model]). The intrinsic dimension of
the point cloud is estimated with scikit-dimension (TwoNN by default; MLE or
local PCA). Repeated points are dropped before the estimate.

    analyzer = IntrinsicDimensionAnalyzer(IntrinsicDimensionConfig(log_dir="results"))
    ids = analyzer.analyze(model, loader, model_name="step_500")   # {(layer, stack): id}
"""

import os
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import torch
import pandas as pd

from viz.style import INK, MUTED, TRAINING, styled

from .activations import LayerKey, LayerSpec, hidden_states
from .plotting import finish, layer_label, output_dir, plt

ESTIMATORS = ("TwoNN", "MLE", "PCA")


@dataclass
class IntrinsicDimensionConfig:
    id_method: str = "TwoNN"
    layers: LayerSpec = None          # None: every layer; a list: main stack; or {stack: indices}
    log_dir: Optional[str] = None     # figures and CSV under <log_dir>/intrinsic_dimensions
    save_visualizations: bool = True
    show_plots: bool = False

    def __post_init__(self):
        if self.id_method not in ESTIMATORS:
            raise ValueError(f"id_method must be one of {ESTIMATORS}")

    def estimator(self):
        import skdim
        return {"TwoNN": skdim.id.TwoNN, "MLE": skdim.id.MLE, "PCA": skdim.id.lPCA}[self.id_method]()


def intrinsic_dimensions(states: Dict[LayerKey, torch.Tensor], config: IntrinsicDimensionConfig
                         ) -> Dict[LayerKey, float]:
    """The estimate for each layer, with one point per distinct example.

    Repeated points are dropped first: the estimators divide by distances to
    the nearest neighbours, which are zero for a repeated point (pair data
    repeats a prompt when it has several targets)."""
    out = {}
    for key, h in states.items():
        x = h.detach().cpu().numpy()
        x = np.unique(x.reshape(x.shape[0], -1), axis=0)
        out[key] = float(config.estimator().fit_transform(x)) if len(x) > 2 else float("nan")
    return out


def average(ids: Dict[LayerKey, float]) -> float:
    return float(np.mean(list(ids.values()))) if ids else 0.0


class IntrinsicDimensionAnalyzer:
    def __init__(self, config: Optional[IntrinsicDimensionConfig] = None):
        self.config = config or IntrinsicDimensionConfig()
        self.folder = output_dir(self.config.log_dir, "intrinsic_dimensions")

    def analyze(self, model, batches, layers: LayerSpec = None, model_name: str = "") -> Dict[LayerKey, float]:
        """{(layer, stack): intrinsic dimension} over all examples of batches."""
        states = hidden_states(model, batches, layers if layers is not None else self.config.layers)
        ids = intrinsic_dimensions(states, self.config)
        if self.config.save_visualizations and self.folder:
            plot_by_layer(ids, model_name, self.folder, self.config.show_plots)
            plot_distribution(ids, model_name, self.folder, self.config.show_plots)
            save_csv(ids, model_name, self.folder)
        return ids


@styled
def plot_by_layer(ids: Dict[LayerKey, float], model_name: str = "", folder: Optional[str] = None,
                  show: bool = False) -> Optional[str]:
    """Intrinsic dimension against layer index, one line per stack."""
    if not ids:
        return None
    fig = plt.figure(figsize=(6.4, 3.2))
    stacks: Dict[str, list] = {}
    for key, value in ids.items():
        stack, index, _ = layer_label(key)
        stacks.setdefault(stack, []).append((index, value))
    for (stack, points), marker in zip(sorted(stacks.items()), "osD^"):
        points.sort()
        plt.plot([p[0] for p in points], [p[1] for p in points], marker=marker, label=f"{stack} layers")
        for x, y in points:
            plt.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7,
                         color=MUTED)
    plt.xlabel("Layer index")
    plt.ylabel("Intrinsic dimension")
    plt.title(f"Intrinsic dimension by layer ({model_name})")
    if len(stacks) > 1:
        plt.legend()
    return finish(fig, folder, f"{model_name}_id_by_layer", show)


@styled
def plot_distribution(ids: Dict[LayerKey, float], model_name: str = "", folder: Optional[str] = None,
                      show: bool = False) -> Optional[str]:
    """Histogram of the layers' intrinsic dimensions with mean and median."""
    if not ids:
        return None
    values = list(ids.values())
    fig = plt.figure(figsize=(6.4, 3.2))
    plt.hist(values, bins=min(15, len(values)), color=TRAINING, alpha=0.85, edgecolor="white")
    plt.axvline(np.mean(values), color=INK, linestyle="-", lw=1, label=f"mean {np.mean(values):.1f}")
    plt.axvline(np.median(values), color=MUTED, linestyle="--", lw=1, label=f"median {np.median(values):.1f}")
    plt.xlabel("Intrinsic dimension")
    plt.ylabel("Layers")
    plt.title(f"Distribution of intrinsic dimensions ({model_name})")
    plt.legend()
    return finish(fig, folder, f"{model_name}_id_distribution", show)


@styled
def plot_over_steps(history: Dict[int, Dict[LayerKey, float]], model_name: str = "", folder: Optional[str] = None,
                    show: bool = False) -> Optional[str]:
    """Mean intrinsic dimension over layers at every analysed training step."""
    if not history:
        return None
    steps = list(history)
    fig = plt.figure(figsize=(6.4, 3.2))
    plt.plot(steps, [average(history[s]) for s in steps], marker="o", color=TRAINING)
    plt.xlabel("Step")
    plt.ylabel("Mean intrinsic dimension")
    plt.title(f"Intrinsic dimension during training ({model_name})")
    return finish(fig, folder, f"{model_name}_final_id", show)


def save_csv(ids: Dict[LayerKey, float], model_name: str, folder: str) -> str:
    rows = []
    for key, value in ids.items():
        stack, index, label = layer_label(key)
        rows.append({"layer_key": str(key), "layer_index": index, "layer_type": stack, "layer_label": label,
                     "intrinsic_dimension": value})
    path = os.path.join(folder, f"{model_name}_intrinsic_dimensions.csv")
    pd.DataFrame(rows).sort_values(["layer_type", "layer_index"]).to_csv(path, index=False)
    return path
