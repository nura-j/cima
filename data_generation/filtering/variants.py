"""Per-model filtering of the prompt-variant pools.

For every <pool_dir>/<task>/<variant>/prompts_raw.csv:

1. Token check: clean and corrupted prompts must have the same number of
   tokens for the model's tokenizer, so that the pair can be patched position
   by position without padding one side; " " + target and " " + foil must
   each be one token (target and foil without the space when the pool's
   answer_space column is False, as after the JSON templates of factual recall;
   target_space and foil_space columns, as in the CausalGym pools, set it per answer).
2. Behaviour check (the both-correct rule):
     roles, IOI, SVA     clean:     P(target) > P(foil)
     and factual recall  corrupted: P(foil)   > P(target)
     greater-than        clean:     top two-digit continuation >= YY
                         corrupted: top two-digit continuation <  YY
   For the contrastive tasks the foil is the stronger of incorrect_word and
   foil_word2 under the clean prompt. For greater-than it is the top
   continuation of the corrupted prompt, among the two-digit tokens "DD"
   that continue the century without a space.
   With clean_only (every task, or a list of tasks) the corrupted condition
   is not required: a row is kept when the clean prompt prefers the target.
   This suits corruptions that leave no answer to prefer, such as IOI, whose
   corrupted prompt names the subject and the indirect object once each.
3. Kept rows are written with the model's token ids.

Outputs:
    <filtered_dir>/<model>/<task>_<variant>/prompts.csv
    <filtered_dir>/<model>/coverage.json    counts per pool and the pool id
"""

import glob
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import pandas as pd
import torch

from ..pool import RAW_FILE, model_short, pool_id


@dataclass
class VariantFilterConfig:
    model_name: str = "EleutherAI/pythia-1b"
    pool_dir: str = "./data/variants"
    filtered_dir: str = "./data/variants_filtered"
    device: str = "auto"
    batch_size: int = 16
    # Restrict to some tasks (folder names such as "goal" or "ioi"); None keeps all.
    tasks: Optional[List[str]] = None
    # Debug cap on raw rows per pool.
    max_rows: Optional[int] = None
    # Also require the target to be the top token over the whole vocabulary.
    require_argmax: bool = False
    # Require clean and corrupted prompts to have the same token count.
    equal_token_length: bool = True
    # Keep rows on the clean condition alone: True for every task, or a list of task
    # folders (e.g. ["ioi"]); False requires the corrupted condition everywhere.
    clean_only: Union[bool, List[str]] = False

    def __post_init__(self):
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.device not in ("auto", "cpu", "cuda", "mps") and not self.device.startswith("cuda:"):
            raise ValueError(f"device must be auto, cpu, cuda[:n] or mps, got {self.device!r}")

    def resolved_device(self) -> str:
        if self.device != "auto":
            return self.device
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def requires_corrupted(self, task: str) -> bool:
        """Whether rows of a task must also pass the corrupted condition."""
        if isinstance(self.clean_only, bool):
            return not self.clean_only
        return task.lower() not in [t.lower() for t in self.clean_only]

    @classmethod
    def unchecked(cls, **kwargs) -> 'VariantFilterConfig':
        """No token-count check: clean and corrupted prompts may differ in length."""
        defaults = {'equal_token_length': False}
        defaults.update(kwargs)
        return cls(**defaults)


# ── token helpers ───────────────────────────────────────────────────────

def token_count(tokenizer, text: str) -> int:
    """Number of tokens of `text` without special tokens.

    Circuit discovery prepends the same BOS token to both prompts of a pair, so
    equal counts here mean equal sequence lengths there.
    """
    return len(tokenizer.encode(str(text), add_special_tokens=False))


def same_length(tokenizer, clean: str, corrupted: str) -> bool:
    return token_count(tokenizer, clean) == token_count(tokenizer, corrupted)

def single_token_id(tokenizer, word: str, space: bool = True) -> Optional[int]:
    """Token id of ' word' (of 'word' with space=False) if it is a single token, else None."""
    ids = tokenizer.encode((" " if space else "") + str(word), add_special_tokens=False)
    return ids[0] if len(ids) == 1 else None


def answer_space(row) -> bool:
    """A row's answer_space value; True when the pool has no such column."""
    value = row.get("answer_space", True)
    if isinstance(value, str):
        return value.strip().lower() != "false"
    return True if pd.isna(value) else bool(value)


def answer_spaces(row) -> Tuple[bool, bool]:
    """Whether target and foil follow a space: target_space and foil_space when the pool
    has them, else answer_space for both."""
    space = answer_space(row)

    def flag(col):
        value = row.get(col, None)
        if value is None or (not isinstance(value, str) and pd.isna(value)):
            return space
        return value.strip().lower() != "false" if isinstance(value, str) else bool(value)

    return flag("target_space"), flag("foil_space")


def two_digit_token_ids(tokenizer) -> Dict[str, int]:
    """'00'..'99' -> token id; multi-token values are left out.

    The prompts end in the century ("... until the year 17"), so the answer
    continues the number without a space: 'DD' is tried first, and ' DD' only
    when 'DD' is not a single token."""
    mapping = {}
    for i in range(100):
        d = str(i).zfill(2)
        for prefix in ("", " "):
            ids = tokenizer.encode(prefix + d, add_special_tokens=False)
            if len(ids) == 1:
                mapping[d] = ids[0]
                break
    return mapping


@torch.no_grad()
def last_token_logprobs(model, tokenizer, prompts: List[str], device: str, batch_size: int = 16):
    """Log-softmax over the vocabulary at the last real position of each prompt."""
    out = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i:i + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True)
        tokens = enc["input_ids"].to(device)
        lengths = enc["attention_mask"].sum(dim=1).to(device)
        logits = model(tokens)
        idx = torch.arange(len(batch), device=device)
        out.append(torch.log_softmax(logits[idx, lengths - 1].float(), dim=-1).cpu())
    return torch.cat(out, dim=0)


# ── filters ─────────────────────────────────────────────────────────────
def filter_contrastive(df: pd.DataFrame, model, tokenizer, device: str, batch_size: int = 16,
                       require_argmax: bool = False,
                       equal_token_length: bool = False,
                       require_corrupted: bool = True) -> Tuple[pd.DataFrame, Dict]:
    """Roles, IOI, SVA and factual recall: target against the strongest foil on clean and corrupted prompts.

    Full-vocabulary argmax accuracy on the clean prompt is counted in the
    statistics; with require_argmax it is also required.
    """
    stats = {"n_raw": len(df), "n_single_token": 0, "n_both_correct": 0,
             "n_clean_only": 0, "n_argmax_correct": 0}
    if equal_token_length:
        stats["n_length_mismatch"] = 0
    tid, foil_ids, foil_words, spaces, keep_idx = [], [], [], [], []
    for i, r in df.iterrows():
        if equal_token_length and not same_length(tokenizer, r["clean"], r["corrupted"]):
            stats["n_length_mismatch"] += 1
            continue
        space, foil_space = answer_spaces(r)
        t = single_token_id(tokenizer, r["target_word"], space)
        if t is None:
            continue
        cands = {}
        for col in ("incorrect_word", "foil_word2"):
            w = str(r.get(col, "") or "").strip()
            if not w or w == str(r["target_word"]):
                continue
            f = single_token_id(tokenizer, w, foil_space)
            if f is not None and f != t:
                cands[f] = w
        if not cands:
            continue
        keep_idx.append(i)
        tid.append(t)
        spaces.append(space)
        foil_ids.append(list(cands.keys()))
        foil_words.append(cands)
    stats["n_single_token"] = len(keep_idx)
    if not keep_idx:
        stats["n_kept"], stats["corrupted_check"] = 0, require_corrupted
        return pd.DataFrame(), stats

    sub = df.loc[keep_idx].reset_index(drop=True)
    lp_clean = last_token_logprobs(model, tokenizer, list(sub["clean"]), device, batch_size)
    lp_corr = last_token_logprobs(model, tokenizer, list(sub["corrupted"]), device, batch_size)

    rows = []
    for j, r in sub.iterrows():
        t = tid[j]
        f = max(foil_ids[j], key=lambda fi: lp_clean[j, fi].item())   # strongest foil, clean prompt
        cpt, cpf = lp_clean[j, t].item(), lp_clean[j, f].item()
        opt, opf = lp_corr[j, t].item(), lp_corr[j, f].item()
        argmax_correct = int(lp_clean[j].argmax()) == t
        if argmax_correct:
            stats["n_argmax_correct"] += 1
        clean_win = cpt > cpf
        corr_win = opf > opt
        if require_argmax:
            clean_win = clean_win and argmax_correct
        if clean_win:
            stats["n_clean_only"] += 1
        if clean_win and corr_win:
            stats["n_both_correct"] += 1
        if clean_win and (corr_win or not require_corrupted):
            rows.append({
                "clean": r["clean"], "corrupted": r["corrupted"],
                "correct_idx": t, "incorrect_idx": f,
                "target_word": r["target_word"],
                "incorrect_word": foil_words[j][f],
                "target_role": r["target_role"],
                "base_id": r["base_id"], "variant": r["variant"],
                "transform": r["transform"],
                "clean_p_target": float(torch.tensor(cpt).exp()),
                "clean_p_foil": float(torch.tensor(cpf).exp()),
                "corr_p_target": float(torch.tensor(opt).exp()),
                "corr_p_foil": float(torch.tensor(opf).exp()),
                "clean_win": True, "corr_win": corr_win,
                "clean_argmax_correct": argmax_correct,
                **({"answer_space": spaces[j]} if "answer_space" in df.columns else {}),
                **{c: r[c] for c in ("target_space", "foil_space") if c in df.columns},
            })
    stats["n_kept"], stats["corrupted_check"] = len(rows), require_corrupted
    return pd.DataFrame(rows), stats


def filter_greater_than(df: pd.DataFrame, model, tokenizer, device: str, batch_size: int = 16,
                        equal_token_length: bool = False,
                        require_corrupted: bool = True) -> Tuple[pd.DataFrame, Dict]:
    """Greater-than: top two-digit continuation >= YY on clean and < YY on corrupted.

    The start years CCYY and CC01 can split into different numbers of tokens,
    so with equal_token_length such pairs are dropped first.
    """
    stats = {"n_raw": len(df), "n_single_token": 0, "n_both_correct": 0, "n_clean_only": 0}
    if equal_token_length:
        same = [same_length(tokenizer, r["clean"], r["corrupted"]) for _, r in df.iterrows()]
        stats["n_length_mismatch"] = len(same) - sum(same)
        df = df[same]
    digit_ids = two_digit_token_ids(tokenizer)
    if len(digit_ids) < 100:
        print(f"    warning: only {len(digit_ids)}/100 two-digit values are single tokens")
    id_list, d_list = list(digit_ids.values()), list(digit_ids.keys())

    keep = [i for i, r in df.iterrows() if str(r["target_word"]).zfill(2) in digit_ids]
    stats["n_single_token"] = len(keep)
    if not keep:
        stats["n_kept"], stats["corrupted_check"] = 0, require_corrupted
        return pd.DataFrame(), stats
    sub = df.loc[keep].reset_index(drop=True)
    lp_clean = last_token_logprobs(model, tokenizer, list(sub["clean"]), device, batch_size)
    lp_corr = last_token_logprobs(model, tokenizer, list(sub["corrupted"]), device, batch_size)

    rows = []
    for j, r in sub.iterrows():
        label = int(str(r["target_word"]))
        clean_pred = d_list[int(lp_clean[j, id_list].argmax())]
        corr_pred = d_list[int(lp_corr[j, id_list].argmax())]
        clean_ok, corr_ok = int(clean_pred) >= label, int(corr_pred) < label
        if clean_ok:
            stats["n_clean_only"] += 1
        if clean_ok and corr_ok:
            stats["n_both_correct"] += 1
        if clean_ok and (corr_ok or not require_corrupted):
            label_str = str(label).zfill(2)
            rows.append({
                "clean": r["clean"], "corrupted": r["corrupted"],
                "correct_idx": digit_ids[label_str],
                "incorrect_idx": digit_ids[corr_pred],
                "target_word": label_str, "incorrect_word": corr_pred,
                "target_role": "GreaterThan",
                "base_id": r["base_id"], "variant": r["variant"],
                "transform": r["transform"],
                "clean_p_target": float(lp_clean[j, digit_ids[label_str]].exp()),
                "clean_p_foil": float(lp_clean[j, digit_ids[corr_pred]].exp()),
                "corr_p_target": float(lp_corr[j, digit_ids[label_str]].exp()),
                "corr_p_foil": float(lp_corr[j, digit_ids[corr_pred]].exp()),
                "clean_win": True, "corr_win": corr_ok,
                "label": label, "clean_pred": clean_pred, "corr_pred": corr_pred,
            })
    stats["n_kept"], stats["corrupted_check"] = len(rows), require_corrupted
    return pd.DataFrame(rows), stats


# ── driver ──────────────────────────────────────────────────────────────
def load_hooked_model(model_name: str, device: str):
    """TransformerLens model and its tokenizer, right-padded with EOS as pad token.

    model_name is a Hugging Face name or the checkpoint of a custom model (custom_models)."""
    import transformer_lens as tl
    from transformers import AutoTokenizer

    if model_name.endswith(".pt") and os.path.isfile(model_name):
        from custom_models import load_checkpoint
        model, tokenizer = load_checkpoint(model_name, device)
        tokenizer.padding_side = "right"
        return model, tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = tl.HookedTransformer.from_pretrained(model_name, device=device)
    model.eval()
    return model, tokenizer


class VariantFilter:
    """Filters every pool for one model and writes the coverage report.

    Example:
        VariantFilter(VariantFilterConfig(model_name="gpt2", device="cuda")).run()
    """

    def __init__(self, config: Optional[VariantFilterConfig] = None, model=None, tokenizer=None):
        self.config = config or VariantFilterConfig()
        self.device = self.config.resolved_device()
        if model is None or tokenizer is None:
            print(f"Loading {self.config.model_name} on {self.device} ...")
            model, tokenizer = load_hooked_model(self.config.model_name, self.device)
        self.model, self.tokenizer = model, tokenizer

    def filter_pool(self, task: str, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        cfg = self.config
        corrupted = cfg.requires_corrupted(task)
        if task == "greaterthan":
            return filter_greater_than(df, self.model, self.tokenizer, self.device, cfg.batch_size,
                                       equal_token_length=cfg.equal_token_length,
                                       require_corrupted=corrupted)
        return filter_contrastive(df, self.model, self.tokenizer, self.device, cfg.batch_size,
                                  require_argmax=cfg.require_argmax,
                                  equal_token_length=cfg.equal_token_length,
                                  require_corrupted=corrupted)

    def run(self) -> Dict:
        cfg = self.config
        out_root = os.path.join(cfg.filtered_dir, model_short(cfg.model_name))
        os.makedirs(out_root, exist_ok=True)
        wanted = [t.lower() for t in cfg.tasks] if cfg.tasks else None

        coverage = {}
        report_path = os.path.join(out_root, "coverage.json")
        if wanted and os.path.exists(report_path):
            # Refiltering some tasks keeps the counts of the others.
            with open(report_path) as f:
                coverage = {k: v for k, v in json.load(f).get("coverage", {}).items()
                            if k.rsplit("_", 1)[0] not in wanted}
        for raw_path in sorted(glob.glob(os.path.join(cfg.pool_dir, "*", "v*", RAW_FILE))):
            task, vkey = raw_path.split(os.sep)[-3:-1]
            if wanted and task not in wanted:
                continue
            df = pd.read_csv(raw_path)
            if cfg.max_rows:
                df = df.head(cfg.max_rows)
            print(f"\n  {task} {vkey}: {len(df)} raw rows")
            kept, stats = self.filter_pool(task, df)
            coverage[f"{task}_{vkey}"] = stats
            rate = stats["n_kept"] / stats["n_raw"] if stats["n_raw"] else 0
            mismatch = f"length mismatch {stats['n_length_mismatch']}, " if "n_length_mismatch" in stats else ""
            rule = "" if stats["corrupted_check"] else " (clean condition only)"
            print(f"    {mismatch}single-token {stats['n_single_token']}, clean-only {stats['n_clean_only']}, "
                  f"both_correct {stats['n_both_correct']}, kept {stats['n_kept']} ({rate:.0%}){rule}")
            if len(kept):
                out_dir = os.path.join(out_root, f"{task}_{vkey}")
                os.makedirs(out_dir, exist_ok=True)
                kept.to_csv(os.path.join(out_dir, "prompts.csv"), index=False)

        report = {"model": cfg.model_name, "device": self.device,
                  "pool_id": pool_id(cfg.pool_dir), "coverage": dict(sorted(coverage.items()))}
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nCoverage report: {report_path}")
        return report
