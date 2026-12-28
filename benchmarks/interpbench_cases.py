"""InterpBench's Tracr models: their known circuits, their inputs, and edge AUROC against them.

Each Tracr case of InterpBench is a small transformer trained to implement a compiled RASP
program, with its circuit stored as edges between TransformerLens hooks. The inputs come
from benchmarks/scripts/interpbench_inputs.py, run once in an environment with the
circuits-benchmark package; each input file gives token ids and a vocabulary, which here
become words of a word-level tokenizer, and the pairs go through eap like any other.

    model, inputs = load_interpbench_case("11", "data/interpbench/inputs/11.json")
    reference = interpbench_case_reference("11", model)
    loader = TracrPairs(inputs).to_dataloader(25)
    graph = Graph.from_model(model)
    attribute(model, graph, loader, partial(tracr_metric, categorical=inputs["categorical"]), "EAP")
    edge_auroc(reference, graph, exclude_input=True)

The metric follows the EAP runs of circuits-benchmark: cross-entropy of the clean targets for
categorical cases and mean absolute error for numerical ones, over every position after BOS.
"""

import json
import os
import pickle
import re
import tempfile
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

INTERPBENCH_CASES_REPO = "cybershiptrooper/InterpBench"
# The revision the documented results were computed with; None follows the latest.
INTERPBENCH_CASES_REVISION = "a1242a84f8a4d07d1be9a8f5ec710415198016b2"
# Cases of the repository that are not Tracr programs.
NON_TRACR_CASES = ("ioi", "ioi_next_token")


def _download(filename: str, revision: Optional[str], cache_dir: Optional[str]) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(INTERPBENCH_CASES_REPO, filename=filename, revision=revision, cache_dir=cache_dir)


def interpbench_cases(revision: Optional[str] = INTERPBENCH_CASES_REVISION) -> List[str]:
    """Ids of the Tracr cases with a model in the repository, in numeric order."""
    from huggingface_hub import HfApi

    files = [s.rfilename for s in HfApi().model_info(INTERPBENCH_CASES_REPO, revision=revision).siblings]
    cases = {f.split("/")[0] for f in files if f.endswith("/ll_model.pth")} - set(NON_TRACR_CASES)
    return sorted(cases, key=lambda c: (not c.isdigit(), int(c) if c.isdigit() else 0, c))


def read_inputs(inputs: Union[str, Dict]) -> Dict:
    """An input record of interpbench_inputs.py, from its path or as given."""
    if isinstance(inputs, dict):
        return inputs
    with open(inputs) as f:
        return json.load(f)


def word_tokenizer(vocab: Dict[str, int], bos: str, pad: str = ""):
    """A word-level tokenizer over the case's symbols, with the case's token ids."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    unk = "[UNK]"
    vocab = dict(vocab)
    if unk not in vocab:
        vocab[unk] = max(vocab.values()) + 1
    core = Tokenizer(models.WordLevel(vocab=vocab, unk_token=unk))
    core.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(tokenizer_object=core, bos_token=bos, pad_token=pad or bos, unk_token=unk)


def load_interpbench_case(case: str, inputs: Union[str, Dict], device: str = "cpu",
                          revision: Optional[str] = INTERPBENCH_CASES_REVISION, cache_dir: Optional[str] = None
                          ) -> Tuple[object, Dict]:
    """The case's model as a HookedTransformer ready for EAP, with the word tokenizer of its inputs."""
    from transformer_lens import HookedTransformer, HookedTransformerConfig

    from discovery.models import prepare_for_eap

    record = read_inputs(inputs)
    if str(record["case"]) != str(case):
        raise ValueError(f"the inputs are for case {record['case']}, not {case}")
    with open(_download(f"{case}/ll_model_cfg.pkl", revision, cache_dir), "rb") as f:
        cfg = pickle.load(f)
    cfg = HookedTransformerConfig.from_dict(cfg) if isinstance(cfg, dict) else cfg
    cfg.device = device
    model = HookedTransformer(cfg)
    state = torch.load(_download(f"{case}/ll_model.pth", revision, cache_dir), map_location=device)
    model.load_state_dict(state)
    # TransformerLens reloads the tokenizer from its path, which needs a folder
    with tempfile.TemporaryDirectory() as tmp:
        word_tokenizer(record["vocab"], record["bos"], record.get("pad", "")).save_pretrained(tmp)
        from transformers import PreTrainedTokenizerFast
        model.set_tokenizer(PreTrainedTokenizerFast.from_pretrained(tmp), default_padding_side="right")
    return prepare_for_eap(model), record


_SRC = [(re.compile(r"^hook_(pos_)?embed$"), lambda m: "input"),
        (re.compile(r"^blocks\.(\d+)\.attn\.hook_result\[(\d+)\]$"), lambda m: f"a{m[1]}.h{m[2]}"),
        (re.compile(r"^blocks\.(\d+)\.hook_mlp_out$"), lambda m: f"m{m[1]}")]
_DST = [(re.compile(r"^blocks\.(\d+)\.hook_([qkv])_input\[(\d+)\]$"), lambda m: (f"a{m[1]}.h{m[3]}", m[2])),
        (re.compile(r"^blocks\.(\d+)\.hook_mlp_in$"), lambda m: (f"m{m[1]}", None)),
        (re.compile(r"^blocks\.(\d+)\.hook_resid_post$"), lambda m: ("logits", None))]


def hook_edge_name(src: str, dst: str) -> Optional[str]:
    """The eap edge name of an edge between TransformerLens hooks, or None for the edges inside
    a node (q input to q, MLP input to MLP output). The positional embedding counts as the input
    node, which in eap is the token embedding, and an edge into any layer's residual output is
    an edge into the logits, which read the residual stream."""
    s = next((f(m) for pat, f in _SRC for m in [pat.match(src)] if m), None)
    d = next((f(m) for pat, f in _DST for m in [pat.match(dst)] if m), None)
    if s is None or d is None:
        return None
    node, qkv = d
    return f"{s}->{node}" if qkv is None else f"{s}->{node}<{qkv}>"


def interpbench_case_reference(case: str, model, revision: Optional[str] = INTERPBENCH_CASES_REVISION,
                               cache_dir: Optional[str] = None):
    """The case's known circuit as an eap.Graph of the model: its edges switched on, scores 1."""
    from eap import Graph

    with open(_download(f"{case}/edges.pkl", revision, cache_dir), "rb") as f:
        edges = pickle.load(f)
    graph = Graph.from_model(model)
    graph.reset(empty=True)
    unknown = []
    for src, dst in edges:
        name = hook_edge_name(str(src), str(dst))
        if name is None:
            continue
        if name not in graph.edges:
            unknown.append(name)
            continue
        graph.edges[name].in_graph = True
        graph.edges[name].score = 1.0
    if unknown:
        raise ValueError(f"case {case}: edges not in the model's graph: {unknown}")
    graph.nodes_in_graph[:] = graph.in_graph.any(1)
    graph.nodes_in_graph[0] = True
    return graph


class TracrPairs(Dataset):
    """Clean and corrupted inputs of a case as words, with the clean targets per position."""

    def __init__(self, inputs: Union[str, Dict], n: Optional[int] = None):
        record = read_inputs(inputs)
        words = {v: k for k, v in record["vocab"].items()}
        bos = record["vocab"][record["bos"]]

        def text(ids):
            if ids[0] != bos:
                raise ValueError("every input must start with BOS")
            return " ".join(words[i] for i in ids[1:])

        self.clean = [text(x) for x in record["clean"]]
        self.corrupted = [text(x) for x in record["corrupted"][:len(self.clean)]]
        self.targets = record["targets"]
        self.categorical = bool(record["categorical"])
        if n is not None:
            self.clean, self.corrupted, self.targets = self.clean[:n], self.corrupted[:n], self.targets[:n]

    def __len__(self):
        return len(self.clean)

    def __getitem__(self, i):
        return self.clean[i], self.corrupted[i], self.targets[i]

    def to_dataloader(self, batch_size: int) -> DataLoader:
        dtype = torch.long if self.categorical else torch.float

        def collate(xs):
            clean, corrupted, targets = zip(*xs)
            return list(clean), list(corrupted), torch.tensor(targets, dtype=dtype)

        return DataLoader(self, batch_size=batch_size, collate_fn=collate)


def tracr_metric(logits, clean_logits, input_lengths, labels, categorical: bool = True,
                 mean: bool = True, loss: bool = True):
    """Error against the clean targets over the positions after BOS: cross-entropy for
    categorical cases, absolute error for numerical ones. With loss=False the sign is flipped
    (higher is better); with mean=False one value per input."""
    labels = labels.to(logits.device)
    if categorical:
        lp = torch.log_softmax(logits[:, 1:], dim=-1)
        err = -lp.gather(-1, labels[:, 1:].unsqueeze(-1)).squeeze(-1)
    else:
        err = (logits[:, 1:, 0] - labels[:, 1:]).abs()
    err = err.mean(-1)
    if not loss:
        err = -err
    return err.mean() if mean else err


def edge_auroc(reference, hypothesis, absolute: bool = True, exclude_input: bool = False) -> float:
    """Area under the ROC curve of the hypothesis's edge scores against the reference's edges,
    over every real edge of the graph (the Mann-Whitney statistic, ties counted half).
    exclude_input leaves out the edges from the input node (the embeddings)."""
    real = reference.real_edge_mask.clone()
    if exclude_input:
        real[reference.forward_index(reference.nodes["input"])] = False
    truth = reference.in_graph[real].numpy().astype(bool)
    scores = hypothesis.scores[real].double()
    scores = (scores.abs() if absolute else scores).nan_to_num(nan=0.0).numpy()
    pos, neg = scores[truth], scores[~truth]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    allv = np.concatenate([pos, neg])[order]
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def target_accuracy(model, record: Dict) -> float:
    """Share of positions after BOS where the model gives the clean target: the argmax for
    categorical cases, a value within 0.05 for numerical ones."""
    with torch.no_grad():
        out = model(torch.tensor(record["clean"], device=next(model.parameters()).device)).cpu()
    t = torch.tensor(record["targets"])
    if record["categorical"]:
        return (out[:, 1:].argmax(-1) == t[:, 1:]).float().mean().item()
    return ((out[:, 1:, 0] - t[:, 1:].float()).abs() < 0.05).float().mean().item()


def interpbench_case_auroc(case: str, inputs_dir: str, methods: Sequence[str], device: str = "cpu",
                           n_inputs: Optional[int] = None, batch_size: int = 25, ig_steps: int = 5,
                           intervention: str = "patching") -> Dict[str, float]:
    """Edge AUROC of each method on one case, without the edges from the embeddings (which the
    known circuits of several cases leave out), and the model's accuracy on the clean targets
    under the key 'accuracy'."""
    from functools import partial

    from eap import Graph, attribute

    model, record = load_interpbench_case(case, os.path.join(inputs_dir, f"{case}.json"), device)
    reference = interpbench_case_reference(case, model)
    data = TracrPairs(record, n_inputs)
    loader = data.to_dataloader(batch_size)
    metric = partial(tracr_metric, categorical=data.categorical)
    out = {"accuracy": target_accuracy(model, record)}
    for method in methods:
        graph = Graph.from_model(model)
        attribute(model, graph, loader, metric, method=method, intervention=intervention, ig_steps=ig_steps,
                  intervention_dataloader=loader if "mean" in intervention else None, quiet=True)
        out[method] = edge_auroc(reference, graph, exclude_input=True)
    return out
