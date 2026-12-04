"""Saving figures of the TRACE analyses."""

import os
from typing import Any, Optional, Tuple

import matplotlib

if os.environ.get("MPLBACKEND") is None and not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def output_dir(log_dir: Optional[str], module: str) -> Optional[str]:
    """<log_dir>/<module>, created; None when log_dir is None (nothing is saved)."""
    if log_dir is None:
        return None
    path = os.path.join(log_dir, module)
    os.makedirs(path, exist_ok=True)
    return path


def finish(fig, folder: Optional[str], name: str, show: bool = False) -> Optional[str]:
    """Save fig as <folder>/<name>.png (if folder), optionally show it, and close it."""
    path = None
    if folder:
        path = os.path.join(folder, f"{name}.png")
        fig.savefig(path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return path


def layer_label(key: Any) -> Tuple[str, int, str]:
    """(stack, index, label) for a (index, stack) layer key."""
    if isinstance(key, tuple) and len(key) == 2:
        return key[1], key[0], f"{key[1]}_{key[0]}"
    if isinstance(key, int):
        return "layer", key, f"layer_{key}"
    return "layer", 0, str(key)
