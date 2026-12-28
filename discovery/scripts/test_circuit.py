"""Test one circuit: hypothesis tests and faithfulness under each intervention.

Reads a circuit record of discovery (<task>_<variant>_s<i>_results.json) or a scored graph
(.json or .pt, as run_mib or EAPAnalyzer write it), optionally keeps its top edges, and
writes <out>.json with the hypothesis tests (equivalence, independence,
sufficiency, partial necessity, minimality) and the ablation report.

    python -m discovery.scripts.test_circuit --model EleutherAI/pythia-14m \\
        --graph analysis/pythia14m_multi/results/sva_v1_s0_results.json \\
        --pairs analysis/pythia14m/splits_variants/sva_v1_s1.csv --out results/circuit_tests/sva_v1_s0
    python -m discovery.scripts.test_circuit --model interpbench --graph reference \\
        --pairs pairs/interpbench/ioi_validation.csv --quick
"""

import argparse
import json
import os

from eap import (ABLATION_INTERVENTIONS, HYPOTHESIS_TESTS, INTERVENTIONS, Graph, HypothesisTestConfig, PairDataset,
                 ablation_report, ablation_table, circuit_hypothesis_tests)


def load(name: str, device: str, dtype: str):
    if name == "interpbench":
        from benchmarks import load_interpbench
        return load_interpbench(device)
    from discovery.models import load_model
    return load_model(name, device, dtype)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--model", required=True, help="Hugging Face model name, a custom checkpoint (.pt) or 'interpbench'")
    ap.add_argument("--graph", required=True,
                    help="Circuit record of discovery, scored graph (.json or .pt), or 'reference' for the "
                         "known InterpBench IOI circuit")
    ap.add_argument("--pairs", required=True, help="Prompt pairs (.csv or .json) to score the circuit on")
    ap.add_argument("--n_pairs", type=int, default=None, help="Use the first n pairs (default: all)")
    ap.add_argument("--top_k", type=int, default=None, help="Keep the top k edges by |score| (default: all the circuit's edges)")
    ap.add_argument("--tests", nargs="*", default=HYPOTHESIS_TESTS, choices=HYPOTHESIS_TESTS,
                    help="Hypothesis tests to run (default: all); pass none to skip them")
    ap.add_argument("--interventions", nargs="*", default=ABLATION_INTERVENTIONS, choices=INTERVENTIONS,
                    help="Interventions of the ablation report (default: all); pass none to skip it")
    ap.add_argument("--test_intervention", default="patching", choices=INTERVENTIONS,
                    help="Intervention of the hypothesis tests (default: patching)")
    ap.add_argument("--n_random", type=int, default=None, help="Random circuits per test (default: 100)")
    ap.add_argument("--n_permutations", type=int, default=None, help="HSIC permutations (default: 1000)")
    ap.add_argument("--max_edges", type=int, default=None, help="Minimality: test only the first n edges")
    ap.add_argument("--quick", action="store_true", help="50 random circuits and 200 permutations")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=20)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--out", default="./results/circuit_tests/circuit", help="Output path without extension")
    args = ap.parse_args()

    model = load(args.model, args.device, args.dtype)
    if args.graph == "reference":
        from benchmarks import interpbench_reference
        graph = interpbench_reference()
    elif args.graph.endswith(".json") and "layer1" in json.load(open(args.graph)):
        from discovery.records import reconstruct_graph
        graph = reconstruct_graph(model, args.graph)
    else:
        graph = Graph.from_json(args.graph) if args.graph.endswith(".json") else Graph.from_pt(args.graph)
    if args.top_k is not None:
        graph.apply_topn(args.top_k, absolute=True)
    data = PairDataset(args.pairs)
    if args.n_pairs is not None:
        data.df = data.df.head(args.n_pairs)
    loader = data.to_dataloader(args.batch_size)

    overrides = {k: v for k, v in dict(n_random_circuits=args.n_random, n_permutations=args.n_permutations).items()
                 if v is not None}
    make = HypothesisTestConfig.quick if args.quick else HypothesisTestConfig
    config = make(tests=list(args.tests), intervention=args.test_intervention, max_edges=args.max_edges,
                  seed=args.seed, verbose=True, **overrides)

    result = {"model": args.model, "graph": args.graph, "pairs": args.pairs, "n_pairs": len(data),
              "top_k": args.top_k, "config": vars(config)}
    if args.tests:
        result["tests"] = circuit_hypothesis_tests(model, graph, loader, config)
        for t in args.tests:
            print(f"{t:18s} passed={result['tests'][t]['passed']}  p={result['tests'][t].get('p_value', '-')}")
    if args.interventions:
        result["ablation"] = ablation_report(model, graph, loader, args.interventions)
        print(ablation_table(result["ablation"]))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(f"{args.out}.json", "w") as f:
        json.dump(result, f, indent=1)
    print(f"wrote {args.out}.json")


if __name__ == "__main__":
    main()
