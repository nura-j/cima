"""Export a model's circuits as OWL knowledge graphs (Turtle).

Writes one <task>_v<i>_s<j>.ttl per circuit record of the model's k*
folder (the lowest split of each variant by default) and the vocabulary to
schema.ttl. A CFS record adds the functional layer, and a signatures file
(ilp.scripts.learn_signatures output) adds the task's learned signatures and
whether each circuit satisfies them. --merge writes one file for the model.

    python -m export.scripts.export_owl --model pythia14m
    python -m export.scripts.export_owl --model pythia14m --splits all --merge \
        --cfs_dir analysis/cfs_scaled --signatures analysis/pythia14m-k100_multi/signatures.json
    python -m export.scripts.export_owl --model gpt2 --results_dir path/to/circuits --merge
"""

import argparse
import json
import os
import re

from rdflib import Graph

from export.owl import export_circuit, schema
from ilp.records import find_kstar

_NAME = re.compile(r"(.+)_v(\d+)_s(\d+)_results\.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="Model folder name, e.g. pythia14m")
    ap.add_argument("--kstar", type=int, default=None, help="Edge budget (default: the single k* folder)")
    ap.add_argument("--results_template", default="./analysis/{model}-k{kstar}_multi/results")
    ap.add_argument("--results_dir", default=None,
                    help="Circuit folder, instead of --results_template (k* is recorded only with --kstar)")
    ap.add_argument("--splits", default="first", choices=["first", "all"],
                    help="first: the lowest split of each task and variant; all: every record")
    ap.add_argument("--cfs_dir", default=None,
                    help="CFS records <cfs_dir>/<model>/<task>.json (added to the circuit they were computed on)")
    ap.add_argument("--signatures", default=None, help="signatures.json from ilp.scripts.learn_signatures")
    ap.add_argument("--path_root", default=".", help="Stored source paths are relative to this folder")
    ap.add_argument("--merge", action="store_true", help="One Turtle file for the whole model")
    ap.add_argument("--out_dir", default="./analysis/export")
    args = ap.parse_args()

    if args.results_dir:
        kstar, folder = args.kstar, args.results_dir
    else:
        kstar = args.kstar if args.kstar is not None else find_kstar(args.results_template, args.model)
        folder = args.results_template.format(model=args.model, kstar=kstar)
    records = {}
    for name in sorted(os.listdir(folder)):
        m = _NAME.fullmatch(name)
        if m:
            records.setdefault((m[1], int(m[2])), []).append((int(m[3]), name))
    signatures = {}
    if args.signatures:
        with open(args.signatures) as f:
            for s in json.load(f)["signatures"]:
                signatures[s["task"]] = [s[p] for p in ("A", "B", "A+B") if p in s]

    out_dir = os.path.join(args.out_dir, args.model)
    os.makedirs(args.out_dir if args.merge else out_dir, exist_ok=True)
    schema().serialize(os.path.join(args.out_dir, "schema.ttl"), format="turtle")
    merged = Graph() if args.merge else None
    count = 0
    for (task, variant), splits in sorted(records.items()):
        for split, name in sorted(splits)[: 1 if args.splits == "first" else None]:
            path = os.path.join(folder, name)
            with open(path) as f:
                record = json.load(f)
            cfs = None
            if args.cfs_dir:
                cfs_path = os.path.join(args.cfs_dir, args.model, f"{task}.json")
                if os.path.exists(cfs_path):
                    with open(cfs_path) as f:
                        candidate = json.load(f)
                    if candidate.get("meta", {}).get("split") == f"v{variant}_s{split}":
                        cfs = candidate
            g = export_circuit(record, args.model, task, variant, split, os.path.relpath(path, args.path_root),
                               kstar, cfs, signatures.get(task))
            if merged is not None:
                merged += g
            else:
                g.serialize(os.path.join(out_dir, f"{task}_v{variant}_s{split}.ttl"), format="turtle")
            count += 1
    if merged is not None:
        merged.bind("mechint", "http://purl.org/mechint#")
        merged.serialize(os.path.join(args.out_dir, f"{args.model}.ttl"), format="turtle")
    print(f"{count} circuits -> {args.out_dir}/{args.model}{'.ttl' if args.merge else '/'}; schema.ttl")


if __name__ == "__main__":
    main()
