"""CFS for one circuit per task of a model."""

import json
import os
import re
from typing import Dict, Optional

from .config import CFSConfig
from .examples import load_examples
from .signature import compute_cfs


class CFSRunner:
    """Computes the signature of the <task>_<variant>_s<split> k* circuit of each
    task (of every circuit with all_circuits, written as <task>_<variant>_s<split>.json),
    on up to max_examples prompts of the same split, and writes
    <out_dir>/<task>.json (CFSResult.to_dict() plus 'meta').

    Example:
        model = discovery.load_model("EleutherAI/pythia-1b")
        CFSRunner(CFSConfig()).run(model, "pythia1b")
    """

    def __init__(self, config: Optional[CFSConfig] = None):
        self.config = config or CFSConfig()

    def run(self, model, model_name: str, tokenizer=None, verbose: bool = True) -> Dict[str, str]:
        from discovery import reconstruct_graph

        cfg = self.config
        tokenizer = tokenizer or model.tokenizer
        kstar = cfg.resolve_kstar(model_name)
        records_dir = cfg.records_dir.format(model=model_name, kstar=kstar)
        splits_dir = cfg.splits_dir.format(model=model_name)
        out_dir = cfg.out_dir.format(model=model_name)
        os.makedirs(out_dir, exist_ok=True)
        model.eval()

        written = {}
        for fname in sorted(os.listdir(records_dir)):
            m = re.fullmatch(r"(.+)_(v\d+)_s(\d+)_results\.json", fname)
            if not m or (cfg.tasks and m.group(1) not in cfg.tasks):
                continue
            task, variant, split = m.group(1), m.group(2), int(m.group(3))
            if not cfg.all_circuits and (variant, split) != (cfg.variant, cfg.split):
                continue
            stem = f"{task}_{variant}_s{split}"
            key = stem if cfg.all_circuits else task
            out = os.path.join(out_dir, f"{key}.json")
            if os.path.isfile(out) and not cfg.overwrite:
                written[key] = out
                continue
            pairs = os.path.join(splits_dir, f"{stem}.csv")
            if not os.path.isfile(pairs):
                if verbose:
                    print(f"  {task}: no split file {pairs}")
                continue
            with open(os.path.join(records_dir, fname)) as f:
                record = json.load(f)
            family = (record.get("meta") or {}).get("task_family", "")
            examples = load_examples(pairs, cfg.max_examples)
            cfs = compute_cfs(model, reconstruct_graph(model, record), examples, tokenizer,
                              epsilon=cfg.epsilon,
                              task_family=family if cfg.task_profiles else None,
                              answer=cfg.answer, contrast=cfg.contrast,
                              logit_lens=cfg.logit_lens,
                              linguistic_level=cfg.linguistic_level,
                              apply_ln=cfg.apply_ln)
            data = cfs.to_dict()
            data["meta"] = {"model": model_name, "task": task, "task_family": family,
                            "kstar": kstar, "split": f"{variant}_s{split}",
                            "n_examples": len(examples), "answer": cfg.answer,
                            "contrast": cfg.contrast, "apply_ln": cfg.apply_ln,
                            "n_layers": model.cfg.n_layers}
            with open(out, "w") as f:
                json.dump(data, f, indent=1)
            written[key] = out
            if verbose:
                print(f"  {key}: {len(cfs.components)} components, "
                      f"{len(cfs.causal_components())} with |delta| >= {cfg.epsilon}")
        return written
