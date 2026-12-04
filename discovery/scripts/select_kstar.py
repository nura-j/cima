"""Choose k* for one model from its k-sweep and write the trimmed circuit pool.

Reads analysis/<model>_multi/results and writes the circuits cut to k* edges
to analysis/<model>-k<k*>_multi/results.

    python -m discovery.scripts.select_kstar --model pythia1b
"""

import argparse

from data_generation.pool import model_short
from discovery.kstar import select_kstar


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="Model name or folder name, e.g. pythia1b")
    ap.add_argument("--tau", type=float, default=0.5, help="Median faithfulness to reach")
    ap.add_argument("--results_dir", default="./analysis/{model}_multi/results")
    ap.add_argument("--out", default="./analysis/{model}-k{kstar}_multi/results")
    ap.add_argument("--dry_run", action="store_true", help="Report k* without writing the pool")
    args = ap.parse_args()

    model = model_short(args.model)
    results_dir = args.results_dir.format(model=model)
    # Faithfulness has no meaning where the empty circuit scores at least as high as the
    # full model, so those circuits do not vote for k* (they are still trimmed and written).
    try:
        sel = select_kstar(results_dir, args.tau,
                           None if args.dry_run else args.out.replace("{model}", model))
    except ValueError as e:
        raise SystemExit(str(e))
    kstar = sel["kstar"]
    print(f"{model}: {sel['n_circuits']} circuits")
    if sel["excluded"]:
        print(f"  {len(sel['excluded'])} left out of the median, the full model not above the empty circuit: "
              + ", ".join(sel["excluded"]))
    for k, v in sel["curve"].items():
        print(f"  k={k:<5} median faithfulness {v:+.3f}{'  <- k*' if k == kstar else ''}")
    print(f"k* = {kstar}" + ("" if sel["reached"] else f" (tau={args.tau} not reached; largest budget)"))
    if sel["out_dir"]:
        print(f"{sel['n_circuits']} circuits at k={kstar} in {sel['out_dir']}")


if __name__ == "__main__":
    main()
