"""Part-of-speech and semantic-role accuracy of the model's predictions.

For a batch, the argmax predictions and the labels at the labelled
positions are decoded to text (padding and ignored positions dropped),
both texts are tagged (taggers), and tags are compared position by
position. The result is, for each tag of
the reference text, the share of positions where the prediction's tag
matches.

    monitor = OutputMonitor(OutputMonitorConfig(track_semantic=True, log_dir="results"))
    monitor.analyze(batch, logits, tokenizer, step=500)
    monitor.plot_history(history, model_name="run1")
"""

import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from viz.style import styled

from .plotting import finish, output_dir, plt
from .taggers import LABEL_SOURCES, get_tagger


@dataclass
class OutputMonitorConfig:
    track_pos: bool = True
    pos_granularity: str = "basic"
    track_semantic: bool = False
    semantic_granularity: str = "basic"
    label_source: str = "absynth"     # 'absynth', 'spacy' or 'trace' (see taggers)
    log_dir: Optional[str] = None        # figures and CSV under <log_dir>/output_monitoring
    save_visualizations: bool = True
    show_plots: bool = False

    def __post_init__(self):
        for g in (self.pos_granularity, self.semantic_granularity):
            if g not in ("basic", "detailed"):
                raise ValueError(f"granularity must be 'basic' or 'detailed', got {g!r}")
        if self.label_source not in LABEL_SOURCES:
            raise ValueError(f"label_source must be one of {LABEL_SOURCES}, got {self.label_source!r}")


def decode_rows(rows: List[List[int]], tokenizer) -> List[str]:
    """Text of each row of token ids, without padding and ignored (negative) labels."""
    return [tokenizer.decode([t for t in row if t >= 0 and t != tokenizer.pad_token_id], skip_special_tokens=True)
            for row in rows]


def tag_accuracy(predicted: List[List[Tuple[str, str]]], reference: List[List[Tuple[str, str]]]) -> Dict[str, float]:
    """Per reference tag: the share of aligned positions whose predicted tag is the same."""
    hits = defaultdict(list)
    for pred, ref in zip(predicted, reference):
        for (_, p), (_, r) in zip(pred, ref):
            hits[r].append(p == r)
    return {tag: float(np.mean(v)) for tag, v in hits.items()}


class OutputMonitor:
    def __init__(self, config: Optional[OutputMonitorConfig] = None):
        self.config = config or OutputMonitorConfig()
        c = self.config
        self.pos_tagger = get_tagger("pos", c.label_source, c.pos_granularity) if c.track_pos else None
        self.semantic_tagger = (get_tagger("semantic", c.label_source, c.semantic_granularity)
                                if c.track_semantic else None)
        self.folder = output_dir(self.config.log_dir, "output_monitoring")

    def analyze(self, batch: Dict[str, torch.Tensor], outputs: torch.Tensor, tokenizer, step: int = 0) -> Dict:
        """{'step', 'pos_accuracy': {tag: accuracy}, 'semantic_accuracy': {...}} for one batch."""
        if not (self.pos_tagger or self.semantic_tagger):
            return {}
        reference = (batch["labels"] if "labels" in batch else batch["input_ids"]).cpu()
        predicted = torch.argmax(outputs, dim=-1).cpu()
        # Compare at the labelled positions only: the prediction for each label and the label.
        keep = reference >= 0
        predicted_text = decode_rows([p[k].tolist() for p, k in zip(predicted, keep)], tokenizer)
        reference_text = decode_rows([r[k].tolist() for r, k in zip(reference, keep)], tokenizer)
        result = {"step": step}
        for name, tagger in (("pos_accuracy", self.pos_tagger), ("semantic_accuracy", self.semantic_tagger)):
            if tagger is not None:
                result[name] = tag_accuracy([tagger.tag_text(t) for t in predicted_text],
                                            [tagger.tag_text(t) for t in reference_text])
        return result

    @styled
    def plot_history(self, history: Dict[int, Dict], model_name: str = ""):
        """Accuracy per tag over steps, and a CSV of all values."""
        if not (self.config.save_visualizations and self.folder and history):
            return
        for key, label, marker in (("pos_accuracy", "POS", "o"), ("semantic_accuracy", "Semantic role", "s")):
            data = {s: r[key] for s, r in history.items() if key in r}
            if not data:
                continue
            fig = plt.figure(figsize=(6.4, 3.0))
            for i, tag in enumerate(sorted({t for v in data.values() for t in v})):
                steps = [s for s in sorted(data) if tag in data[s]]
                plt.plot(steps, [data[s][tag] for s in steps], marker=marker, label=tag)
            plt.xlabel("Training step")
            plt.ylabel(f"{label} accuracy")
            plt.ylim(0, 1.1)
            plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
            finish(fig, self.folder, f"{model_name}_{key.split('_')[0]}_accuracy_evolution", self.config.show_plots)
        rows = [{"step": s, "analysis_type": key.split("_")[0], "category": tag, "accuracy": acc}
                for s, r in history.items() for key in ("pos_accuracy", "semantic_accuracy")
                for tag, acc in r.get(key, {}).items()]
        if rows:
            pd.DataFrame(rows).to_csv(os.path.join(self.folder, f"{model_name}_{'_'.join(sorted({r['analysis_type'] for r in rows}))}_output_monitoring.csv"), index=False)
