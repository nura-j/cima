from dataclasses import dataclass
from typing import List, Optional, Tuple

from data_generation.pool import model_short
from eap import EAPConfig

DTYPES = ("float32", "bfloat16", "float16")


def _size_class(model: str) -> str:
    m = model.split("/")[-1]
    if any(s in m for s in ("7B", "7b", "6.9b", "8B")):
        return "7b"
    if any(s in m for s in ("3B", "3b", "2.8b")):
        return "3b"
    if any(s in m for s in ("1.5B", "1b", "1B")):
        return "1b"
    return "small"


# Settings by model size: (batch size, dtype, edge budgets).
_BATCH = {"7b": 2, "3b": 4, "1b": 8, "small": 10}
_DTYPE = {"7b": "bfloat16"}
_SWEEP = {"7b": [200, 500, 1000, 2000, 4000], "3b": [200, 500, 1000, 2000]}
_DEFAULT_SWEEP = [100, 200, 500, 1000]
_TINY_SWEEP = [50, 100, 200]
# Models whose circuits were rediscovered with a wider sweep.
_MODEL_SWEEP = {"gpt2-large": [200, 500, 1000, 2000, 4000],
                "Qwen2.5-3B": [500, 1000, 2000, 4000]}


@dataclass
class DiscoveryConfig:
    """Circuit discovery for one model over the split files of every task.

    The exported circuit has top_k edges; faithfulness is also measured at
    each k_sweep budget so that k* can be chosen afterwards (see kstar.py).
    Use DiscoveryConfig.for_model(name) for the per-model settings.
    """

    model: str = "EleutherAI/pythia-14m"
    tasks: Optional[List[str]] = None             # None: all tasks
    variants: Tuple[str, ...] = ("v1", "v2", "v3")  # empty: unsuffixed split files
    n_splits: int = 3
    top_k: int = 200
    k_sweep: Optional[List[int]] = None
    batch_size: int = 10
    ig_steps: int = 3
    method: str = "EAP-IG-inputs"
    intervention: str = "patching"
    acdc_threshold: float = 0.01
    dtype: str = "float32"
    device: str = "auto"
    splits_dir: str = "./analysis/{model}/splits_variants"
    out_dir: str = "./analysis/{model}_multi/results"
    overwrite: bool = False

    def __post_init__(self):
        if self.dtype not in DTYPES:
            raise ValueError(f"dtype must be one of {DTYPES}")
        if self.n_splits <= 0:
            raise ValueError("n_splits must be positive")
        self.variants = tuple(self.variants)
        self.eap_config()  # validates method, budgets, batch size

    @classmethod
    def for_model(cls, model: str, **kwargs) -> "DiscoveryConfig":
        """Batch size, dtype and budgets by model size; top_k is the largest budget."""
        size = _size_class(model)
        if model.split("/")[-1] in _MODEL_SWEEP:
            sweep = _MODEL_SWEEP[model.split("/")[-1]]
        elif "14m" in model:
            sweep = _TINY_SWEEP
        elif size == "3b" and "2.8b" in model:
            sweep = _DEFAULT_SWEEP
        else:
            sweep = _SWEEP.get(size, _DEFAULT_SWEEP)
        settings = dict(model=model, batch_size=_BATCH[size],
                        dtype=_DTYPE.get(size, "float32"),
                        k_sweep=list(sweep), top_k=max(sweep))
        settings.update(kwargs)
        return cls(**settings)

    @property
    def model_short(self) -> str:
        return model_short(self.model)

    def resolved_splits_dir(self) -> str:
        return self.splits_dir.format(model=self.model_short)

    def resolved_out_dir(self) -> str:
        return self.out_dir.format(model=self.model_short)

    def settings(self) -> dict:
        """The settings that determine a circuit, as stored in its record."""
        return {k: getattr(self, k) for k in ("model", "method", "intervention", "ig_steps", "acdc_threshold",
                                              "top_k", "k_sweep", "batch_size", "dtype")}

    def eap_config(self) -> EAPConfig:
        return EAPConfig(method=self.method, intervention=self.intervention, ig_steps=self.ig_steps,
                         acdc_threshold=self.acdc_threshold, top_k=self.top_k,
                         batch_size=self.batch_size, k_sweep=self.k_sweep)
