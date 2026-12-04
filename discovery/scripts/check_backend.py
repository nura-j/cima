"""Check that in-process k-sweeps are exact on this device.

  T1: an attribution run after evaluations gives the same scores as before.
  T2: the k=200 circuit and its performance inside a k=500 run equal a
      dedicated k=200 run.

Exit code 0 means both hold. Otherwise discover one circuit per process.

    python -m discovery.scripts.check_backend --device cuda
"""

import argparse
import sys
from functools import partial

import torch

from discovery import load_model
from discovery.models import resolve_device
from eap import Graph, PairDataset, attribute, cnp_metric, evaluate_baseline, evaluate_graph


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="EleutherAI/pythia-14m")
    ap.add_argument("--pairs", default="./analysis/pythia14m/splits_variants/greaterthan_v1_s0.csv",
                    help="Pair file to attribute on")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--tol", type=float, default=1e-5)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--num_edge_min", help="Number of edges", default=200)
    ap.add_argument("--num_edge_max", help="Number of edges", default=500)
    ap.add_argument("--ig_steps", type=int, default=3)
    ap.add_argument("--sample_size", type=int, default=10)
    ap.add_argument("--circuit_method", default="EAP-IG-inputs")
    args = ap.parse_args()

    device = resolve_device(args.device)
    if device == "cuda" and torch.cuda.device_count() > 1:
        sys.exit("Several GPUs visible: pin one, e.g. CUDA_VISIBLE_DEVICES=0")
    print(f"device: {device}")

    model = load_model(args.model, device)
    loader = PairDataset(args.pairs).to_dataloader(args.sample_size)
    loss = partial(cnp_metric, loss=True, mean=True)
    score = partial(cnp_metric, loss=False, mean=False)

    def attributed():
        g = Graph.from_model(model)
        attribute(model, g, loader, loss, method=args.circuit_method, ig_steps=args.ig_steps, quiet=True)
        return g

    failed = []

    g1 = attributed()
    s1 = g1.scores.detach().cpu().clone()
    g1.apply_topn(args.num_edge_min, True)
    if args.verbose:
        print(f"T1: {args.num_edge_min} edges in g1")
    evaluate_graph(model, g1, loader, score)
    evaluate_baseline(model, loader, score)
    s2 = attributed().scores.detach().cpu().clone()
    d1 = (s1 - s2).abs().max().item()
    print(f"T1 attribution after evaluation: max score difference {d1:.3e}")
    if d1 > args.tol:
        failed.append("T1")

    ga = attributed()
    ga.apply_topn(args.num_edge_min, True)
    perf_a = evaluate_graph(model, ga, loader, score).mean().item()
    edges_a = {n for n, e in ga.edges.items() if e.in_graph}
    gb = attributed()
    gb.apply_topn(args.num_edge_max, True)
    evaluate_graph(model, gb, loader, score)
    gb.apply_topn(args.num_edge_min, True)
    perf_b = evaluate_graph(model, gb, loader, score).mean().item()
    edges_b = {n for n, e in gb.edges.items() if e.in_graph}
    d2 = abs(perf_a - perf_b)
    print(f"T2 k={args.num_edge_min} inside a k={args.num_edge_max} run: performance difference {d2:.3e}, "
          f"same edges {edges_a == edges_b}")
    if d2 > args.tol or edges_a != edges_b:
        failed.append("T2")

    if failed:
        print(f"Failed on {device}: {failed}")
        sys.exit(1)
    print(f"Passed on {device}")


if __name__ == "__main__":
    main()
