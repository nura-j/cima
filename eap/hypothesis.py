"""Hypothesis tests of a circuit: equivalence, independence, minimality, sufficiency and partial necessity.

A circuit is scored per prompt by the log-probability gap of cnp_metric, with every edge
outside the circuit ablated by the chosen intervention. The model's score is the same gap
with no ablation; the complement keeps every edge except the circuit's.

- equivalence: the circuit scores above the model on about half of the prompts. The null
  hypothesis is equivalence, |P(circuit > model) - 1/2| < epsilon; a binomial test at its
  boundary rejects it when the observed share is too far from 1/2, and the test passes
  when it is not rejected.
- independence: knocking out the circuit leaves scores unrelated to the model's
  (an HSIC permutation test between the complement's and the model's scores).
- minimality: removing each circuit edge changes the scores more than removing a random
  edge of a circuit inflated by one random path (a binomial test per edge, Bonferroni).
- sufficiency: the circuit is closer to the model than random circuits of the same size
  in at least a share q of draws (binomial test).
- partial necessity: knocking out the circuit moves the scores further from the model
  than knocking out random circuits of the same size (binomial test).

Random circuits grow by random walks from the input to the logits, uniform over each
node's outgoing edges, until they hold at least the requested number of edges.
"""

import math
from typing import Dict, List, Optional

import numpy as np
import torch
from scipy.stats import binomtest
from tqdm import tqdm

from .cnp import cnp_metric
from .config import HypothesisTestConfig
from .evaluate import evaluate_baseline, evaluate_graph
from .graph import Graph


# ----------------------------------------------------------------------------- scores

def _score(logits, clean_logits, input_lengths, labels):
    return cnp_metric(logits, clean_logits, input_lengths, labels, mean=False, loss=False)


def model_scores(model, dataloader, score=None) -> torch.Tensor:
    """Per-prompt score of the full model (score: a per-prompt metric, default the cnp_metric gap)."""
    return evaluate_baseline(model, dataloader, score or _score, quiet=True).float()


def circuit_scores(model, graph: Graph, edges: torch.Tensor, dataloader, intervention: str = 'patching',
                   intervention_dataloader=None, score=None) -> torch.Tensor:
    """Per-prompt score of the circuit given by the boolean edge matrix `edges`.

    score is a per-prompt metric(logits, clean_logits, input_lengths, labels), by default the
    cnp_metric gap. graph.in_graph and graph.nodes_in_graph are overwritten.
    """
    graph.in_graph[:] = edges & graph.real_edge_mask
    graph.nodes_in_graph[:] = True
    return evaluate_graph(model, graph, dataloader, score or _score, quiet=True, intervention=intervention,
                          intervention_dataloader=intervention_dataloader).float()


def distance(reference: torch.Tensor, scores: torch.Tensor, kind: str = 'l2') -> float:
    """Mean squared (l2) or absolute (l1) per-prompt difference between two score vectors."""
    d = scores - reference
    return float((d ** 2 if kind == 'l2' else d.abs()).mean())


# ----------------------------------------------------------------------------- random circuits

def _children(graph: Graph):
    # Sorted: a seed then gives the same circuits in every process.
    return {name: sorted(node.child_edges, key=lambda e: e.name) for name, node in graph.nodes.items()}


def random_path(graph: Graph, rng: np.random.Generator, children=None) -> List:
    """Edges of one random walk from the input node to the logits."""
    children = children or _children(graph)
    node, path = graph.nodes['input'], []
    while node.name != 'logits':
        edge = children[node.name][rng.integers(len(children[node.name]))]
        path.append(edge)
        node = edge.child
    return path


def grow_circuit(graph: Graph, n_edges: int, rng: np.random.Generator, start: Optional[torch.Tensor] = None,
                 children=None) -> torch.Tensor:
    """Add random paths to `start` (default: empty) until it holds at least n_edges more edges."""
    children = children or _children(graph)
    edges = torch.zeros_like(graph.real_edge_mask) if start is None else start.clone()
    target = int(edges.sum()) + n_edges
    if target > int(graph.real_edge_mask.sum()):
        raise ValueError(f"cannot grow a circuit to {target} edges; the graph has {int(graph.real_edge_mask.sum())}")
    while int(edges.sum()) < target:
        for edge in random_path(graph, rng, children):
            edges[edge.matrix_index] = True
    return edges


# ----------------------------------------------------------------------------- statistics

def equivalence_pvalue(n: int, share: float, epsilon: float) -> float:
    """P-value of H0: |P(circuit > model) - 1/2| < epsilon, given the observed share of n prompts.

    The probability, under a binomial with success rate 1/2 + epsilon, of a share at least
    as far from 1/2 as the observed one.
    """
    t_obs = abs(share - 0.5)
    return float(sum(math.comb(n, k) * (0.5 + epsilon) ** k * (0.5 - epsilon) ** (n - k)
                     for k in range(n + 1) if abs(k / n - 0.5) >= t_obs - 1e-12))


def hsic(x: torch.Tensor, y: torch.Tensor, sigma: float) -> float:
    """Biased HSIC with Gaussian kernels of width sigma on 1-d samples."""
    x, y = x.double().view(-1, 1), y.double().view(-1, 1)
    n = x.shape[0]
    k = torch.exp(-((x - x.T) ** 2) / (2 * sigma ** 2))
    l = torch.exp(-((y - y.T) ** 2) / (2 * sigma ** 2))
    h = torch.eye(n, dtype=x.dtype) - 1.0 / n
    return float(torch.trace(h @ k @ h @ h @ l @ h) / (n - 1) ** 2)


def hsic_test(x: torch.Tensor, y: torch.Tensor, n_permutations: int = 1000, seed: Optional[int] = 0) -> Dict:
    """Permutation test of independence; sigma is the median distance between x and y values."""
    x, y = x.double().view(-1), y.double().view(-1)
    sigma = float(torch.cdist(x.view(-1, 1), y.view(-1, 1)).median())
    if sigma == 0:
        sigma = 1.0
    observed = hsic(x, y, sigma)
    gen = torch.Generator().manual_seed(seed) if seed is not None else None
    null = np.array([hsic(x, y[torch.randperm(len(y), generator=gen)], sigma) for _ in range(n_permutations)])
    return {'hsic': observed, 'p_value': float((null >= observed).mean()), 'sigma': sigma}


# ----------------------------------------------------------------------------- tests

def equivalence_test(full: torch.Tensor, circuit: torch.Tensor, epsilon: float = 0.1, alpha: float = 0.05) -> Dict:
    """The circuit outscores the model on about half of the prompts (passes when H0 is not rejected)."""
    share = float((circuit > full).float().mean())
    p = equivalence_pvalue(len(full), share, epsilon)
    return {'share_circuit_higher': share, 'epsilon': epsilon, 'p_value': p, 'passed': p >= alpha}


def independence_test(full: torch.Tensor, complement: torch.Tensor, n_permutations: int = 1000,
                      alpha: float = 0.05, seed: Optional[int] = 0) -> Dict:
    """The complement's scores are independent of the model's (passes when H0 is not rejected)."""
    r = hsic_test(complement, full, n_permutations, seed)
    return {**r, 'passed': r['p_value'] >= alpha}


def _tail(target: float, reference: np.ndarray, quantile: float, side: str) -> Dict:
    """Count and share of reference values on the tail side of target."""
    k = int((target > reference).sum() if side == 'greater_than' else (target <= reference).sum())
    return {'share': k / len(reference), 'k': k, 'n': len(reference), 'quantile': quantile}


def sufficiency_test(model, graph: Graph, circuit: torch.Tensor, dataloader, full: torch.Tensor,
                     config: HypothesisTestConfig, rng: np.random.Generator, intervention_dataloader=None) -> Dict:
    """The circuit is closer to the model than random circuits of its size, in more than a share q of draws."""
    children = _children(graph)
    size = int((circuit & graph.real_edge_mask).sum())
    target = distance(full, circuit_scores(model, graph, circuit, dataloader, config.intervention,
                                           intervention_dataloader), config.distance)
    ref = []
    for _ in tqdm(range(config.n_random_circuits), disable=not config.verbose, desc='sufficiency'):
        edges = grow_circuit(graph, size, rng, children=children)
        ref.append(distance(full, circuit_scores(model, graph, edges, dataloader, config.intervention,
                                                 intervention_dataloader), config.distance))
    ref = np.array(ref)
    t = _tail(target, ref, config.quantile, 'less_equal')
    p = float(binomtest(t['k'], t['n'], config.quantile, alternative='greater').pvalue)
    return {**t, 'distance': target, 'random_distances': ref.tolist(), 'p_value': float(p),
            'passed': p < config.alpha}


def partial_necessity_test(model, graph: Graph, circuit: torch.Tensor, dataloader, full: torch.Tensor,
                           config: HypothesisTestConfig, rng: np.random.Generator,
                           intervention_dataloader=None) -> Dict:
    """Knocking out the circuit hurts more than knocking out random circuits of its size."""
    children = _children(graph)
    real = graph.real_edge_mask
    size = int((circuit & real).sum())
    target = distance(full, circuit_scores(model, graph, ~circuit & real, dataloader, config.intervention,
                                           intervention_dataloader), config.distance)
    ref = []
    for _ in tqdm(range(config.n_random_circuits), disable=not config.verbose, desc='partial necessity'):
        edges = grow_circuit(graph, size, rng, children=children)
        ref.append(distance(full, circuit_scores(model, graph, ~edges & real, dataloader, config.intervention,
                                                 intervention_dataloader), config.distance))
    ref = np.array(ref)
    t = _tail(target, ref, config.quantile, 'greater_than')
    p = float(binomtest(t['k'], t['n'], config.quantile, alternative='greater').pvalue)
    return {**t, 'distance': target, 'random_distances': ref.tolist(), 'p_value': float(p),
            'passed': p < config.alpha}


def minimality_test(model, graph: Graph, circuit: torch.Tensor, dataloader, config: HypothesisTestConfig,
                    rng: np.random.Generator, intervention_dataloader=None) -> Dict:
    """Each circuit edge matters more than a random edge added to the circuit (Bonferroni over edges)."""
    children = _children(graph)
    real = graph.real_edge_mask
    circuit = circuit & real
    base = circuit_scores(model, graph, circuit, dataloader, config.intervention, intervention_dataloader)

    ref = []
    for _ in tqdm(range(config.n_random_circuits), disable=not config.verbose, desc='minimality reference'):
        inflated = grow_circuit(graph, 1, rng, start=circuit, children=children)
        new = (inflated & ~circuit).nonzero()
        knock = inflated.clone()
        knock[tuple(new[rng.integers(len(new))])] = False
        ref.append(distance(circuit_scores(model, graph, inflated, dataloader, config.intervention,
                                           intervention_dataloader),
                            circuit_scores(model, graph, knock, dataloader, config.intervention,
                                           intervention_dataloader), config.distance))
    ref = np.array(ref)

    edge_names = {e.matrix_index: e.name for e in graph.edges.values()}
    idx = [tuple(i) for i in circuit.nonzero().tolist()]
    if config.max_edges is not None:
        idx = idx[:config.max_edges]
    alpha = config.alpha / max(len(idx), 1)
    edges = []
    for i in tqdm(idx, disable=not config.verbose, desc='minimality edges'):
        knock = circuit.clone()
        knock[i] = False
        effect = distance(base, circuit_scores(model, graph, knock, dataloader, config.intervention,
                                               intervention_dataloader), config.distance)
        t = _tail(effect, ref, config.quantile, 'greater_than')
        p = float(binomtest(t['k'], t['n'], config.quantile, alternative='less').pvalue)
        edges.append({'edge': edge_names.get(i, str(i)), 'effect': effect, 'share': t['share'],
                      'p_value': float(p), 'unnecessary': p < alpha})
    n_bad = sum(e['unnecessary'] for e in edges)
    return {'edges': edges, 'random_effects': ref.tolist(), 'quantile': config.quantile,
            'alpha_per_edge': alpha, 'n_tested': len(edges), 'n_unnecessary': n_bad, 'passed': n_bad == 0}


def circuit_hypothesis_tests(model, graph: Graph, dataloader, config: Optional[HypothesisTestConfig] = None,
                             intervention_dataloader=None) -> Dict:
    """Run the tests named in config.tests on the circuit currently set in graph.in_graph.

    The graph's in_graph is restored afterwards. Returns one entry per test, each with
    its p-value and 'passed', plus the circuit size and the scores of model, circuit
    and complement.
    """
    config = config or HypothesisTestConfig()
    rng = np.random.default_rng(config.seed)
    saved_edges, saved_nodes = graph.in_graph.clone(), graph.nodes_in_graph.clone()
    circuit = graph.in_graph.clone() & graph.real_edge_mask
    real = graph.real_edge_mask
    try:
        full = model_scores(model, dataloader)
        own = circuit_scores(model, graph, circuit, dataloader, config.intervention, intervention_dataloader)
        comp = circuit_scores(model, graph, ~circuit & real, dataloader, config.intervention,
                              intervention_dataloader)
        out = {'n_edges': int(circuit.sum()), 'n_prompts': len(full), 'intervention': config.intervention,
               'model_score': float(full.mean()), 'circuit_score': float(own.mean()),
               'complement_score': float(comp.mean())}
        if 'equivalence' in config.tests:
            out['equivalence'] = equivalence_test(full, own, config.epsilon, config.alpha)
        if 'independence' in config.tests:
            out['independence'] = independence_test(full, comp, config.n_permutations, config.alpha, config.seed)
        if 'sufficiency' in config.tests:
            out['sufficiency'] = sufficiency_test(model, graph, circuit, dataloader, full, config, rng,
                                                  intervention_dataloader)
        if 'partial_necessity' in config.tests:
            out['partial_necessity'] = partial_necessity_test(model, graph, circuit, dataloader, full, config, rng,
                                                              intervention_dataloader)
        if 'minimality' in config.tests:
            out['minimality'] = minimality_test(model, graph, circuit, dataloader, config, rng,
                                                intervention_dataloader)
    finally:
        graph.in_graph[:] = saved_edges
        graph.nodes_in_graph[:] = saved_nodes
    return out
