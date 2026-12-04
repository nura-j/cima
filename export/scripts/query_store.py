"""Load exported circuit graphs into a persistent store and query it.

    python -m export.scripts.query_store load analysis/export
    python -m export.scripts.query_store query summary
    python -m export.scripts.query_store query components --model pythia14m --kind AttentionHead --min_abs_dla 0.5
    python -m export.scripts.query_store query --sparql my_query.rq --format csv
"""

import argparse
import csv
import json
import sys

from export.store import QUERIES, CircuitStore, as_table


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--store", default="./analysis/export/store", help="Store folder")
    sub = ap.add_subparsers(dest="command", required=True)

    load = sub.add_parser("load", help="Load Turtle files or folders (a file loaded again is replaced)")
    load.add_argument("paths", nargs="+")

    query = sub.add_parser("query", help="Run a ready-made query or a SPARQL file")
    query.add_argument("name", nargs="?", choices=QUERIES, default=None)
    query.add_argument("--sparql", default=None, help="File with a SPARQL SELECT query (instead of a name)")
    query.add_argument("--model")
    query.add_argument("--task")
    query.add_argument("--pool", help="satisfying: A, B or A+B")
    query.add_argument("--circuit", help="witnesses: circuit local name, e.g. circuit_pythia14m_goal_v1_s0")
    query.add_argument("--signature", help="witnesses: signature local name")
    query.add_argument("--kind", choices=["AttentionHead", "MLPBlock", "Input"], help="components")
    query.add_argument("--min_abs_dla", type=float, help="components")
    query.add_argument("--role", help="components: dominant role")
    query.add_argument("--motif", help="motifs")
    query.add_argument("--format", choices=["table", "csv", "json"], default="table")
    query.add_argument("--limit", type=int, default=None)
    sub.add_parser("graphs", help="List the loaded files")
    args = ap.parse_args()

    if args.command == "load":
        store = CircuitStore(args.store)
        counts = store.load(args.paths)
        for path, n in counts.items():
            print(f"{n:8d}  {path}")
        print(f"{len(counts)} files, {sum(counts.values())} triples -> {args.store}")
        return
    store = CircuitStore(args.store, read_only=True)
    if args.command == "graphs":
        print("\n".join(store.graphs()))
        return

    if args.sparql:
        rows = store.query(open(args.sparql).read())
    elif args.name == "summary":
        rows = [store.summary()]
    elif args.name == "circuits":
        rows = store.circuits(args.model, args.task)
    elif args.name == "satisfying":
        rows = store.satisfying(args.model, args.task, args.pool)
    elif args.name == "witnesses":
        rows = store.witnesses(args.circuit, args.signature)
    elif args.name == "components":
        rows = store.components(args.model, args.task, args.kind, args.min_abs_dla, args.role)
    elif args.name == "motifs":
        rows = store.motifs(args.model, args.motif)
    else:
        ap.error("give a query name or --sparql")
    rows = rows[:args.limit] if args.limit else rows

    if args.format == "json":
        print(json.dumps(rows, indent=1))
    elif args.format == "csv" and rows:
        w = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    else:
        print(as_table(rows))


if __name__ == "__main__":
    main()
