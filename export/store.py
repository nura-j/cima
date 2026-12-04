"""A persistent, file-backed store of exported circuit graphs, with SPARQL queries.

Turtle files from export.scripts.export_owl are loaded once into an Oxigraph
store on disk. Each file goes into its own named graph (named after the file's
absolute path), so loading a file again replaces it instead of duplicating it.
Queries run on the merge of all files, in which a triple that several files
hold (a task or motif shared by two models) appears once.

    store = CircuitStore("analysis/export/store")
    store.load(["analysis/export/pythia14m.ttl", "analysis/export/schema.ttl"])
    store.circuits(model="pythia14m", task="goal")
    store.components(min_abs_dla=0.5, kind="AttentionHead")
    store.query("SELECT ?c WHERE { ?c a mechint:Circuit }")
"""

import glob
import os
from typing import Dict, Iterable, List, Optional, Sequence

import pyoxigraph as ox

from .owl import MECHINT

PREFIXES = {"mechint": str(MECHINT), "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
            "rdfs": "http://www.w3.org/2000/01/rdf-schema#", "xsd": "http://www.w3.org/2001/XMLSchema#"}
_NUMERIC = {"integer": int, "int": int, "long": int, "decimal": float, "double": float, "float": float}


def turtle_files(paths: Iterable[str]) -> List[str]:
    """Turtle files among paths; a folder contributes every *.ttl below it."""
    out = []
    for p in paths:
        if os.path.isdir(p):
            out += sorted(glob.glob(os.path.join(p, "**", "*.ttl"), recursive=True))
        elif p.endswith(".ttl"):
            out.append(p)
    return out


def _value(term):
    """A query result term as a Python value: local names for IRIs, typed literals as numbers."""
    if term is None:
        return None
    if isinstance(term, ox.NamedNode):
        iri = term.value
        return iri.split("#", 1)[1] if iri.startswith(str(MECHINT)) else iri
    if isinstance(term, ox.Literal):
        kind = term.datatype.value.rsplit("#", 1)[-1]
        if kind in _NUMERIC:
            return _NUMERIC[kind](term.value)
        if kind == "boolean":
            return term.value == "true"
        return term.value
    return str(term)


def _filters(**values) -> str:
    """FILTER clauses for the given variable values (None is no filter)."""
    out = []
    for var, value in values.items():
        if value is None:
            continue
        if isinstance(value, (int, float)):
            out.append(f"FILTER(?{var} = {value})")
        else:
            text = str(value).replace("\\", "\\\\").replace('"', '\\"')
            out.append(f'FILTER(STR(?{var}) = "{text}")')
    return "\n    ".join(out)


class CircuitStore:
    """An Oxigraph store on disk (path=None keeps it in memory)."""

    def __init__(self, path: Optional[str] = None, read_only: bool = False):
        if path is None:
            self.store = ox.Store()
        elif read_only:
            self.store = ox.Store.read_only(path)
        else:
            os.makedirs(path, exist_ok=True)
            self.store = ox.Store(path)

    # -- loading -------------------------------------------------------------

    def load(self, paths: Iterable[str]) -> Dict[str, int]:
        """Load Turtle files (or folders of them); returns the number of triples per file."""
        counts = {}
        for path in turtle_files(paths):
            graph = ox.NamedNode("file://" + os.path.abspath(path))
            if self.store.contains_named_graph(graph):
                self.store.remove_graph(graph)
            self.store.bulk_load(path=path, format=ox.RdfFormat.TURTLE, to_graph=graph)
            counts[path] = sum(1 for _ in self.store.quads_for_pattern(None, None, None, graph))
        self._merge()
        return counts

    def _merge(self):
        """Rebuild the default graph as the merge (set union) of the loaded files."""
        self.store.update("CLEAR DEFAULT; INSERT { ?s ?p ?o } WHERE { GRAPH ?g { ?s ?p ?o } }")
        self.store.flush()

    def _union(self) -> bool:
        """Query the named graphs directly (with duplicates) when a store has no merged default graph."""
        return next(iter(self.store.quads_for_pattern(None, None, None, ox.DefaultGraph())), None) is None

    def graphs(self) -> List[str]:
        """The loaded files."""
        return sorted(g.value.removeprefix("file://") for g in self.store.named_graphs())

    def remove(self, path: str):
        """Remove a loaded file's triples."""
        self.store.remove_graph(ox.NamedNode("file://" + os.path.abspath(path)))
        self._merge()

    # -- querying ------------------------------------------------------------

    def query(self, sparql: str) -> List[Dict]:
        """Run a SPARQL SELECT (mechint:, rdf:, rdfs: and xsd: prefixes predefined) over all loaded files."""
        result = self.store.query(sparql, prefixes=PREFIXES, use_default_graph_as_union=self._union())
        names = [v.value for v in result.variables]
        return [{n: _value(row[n]) for n in names} for row in result]

    def ask(self, sparql: str) -> bool:
        return bool(self.store.query(sparql, prefixes=PREFIXES, use_default_graph_as_union=self._union()))

    def summary(self) -> Dict[str, int]:
        """Counts of graphs, triples, models, tasks, circuits, components, edges and signatures."""
        row = self.query("""
SELECT (COUNT(DISTINCT ?m) AS ?models) (COUNT(DISTINCT ?t) AS ?tasks) (COUNT(DISTINCT ?c) AS ?circuits)
WHERE { ?c a mechint:Circuit ; mechint:fromModel ?m ; mechint:forTask ?t }""")[0]
        row["components"] = self.query("SELECT (COUNT(?x) AS ?n) WHERE { ?x a mechint:Component }")[0]["n"]
        row["edges"] = self.query("SELECT (COUNT(?x) AS ?n) WHERE { ?x a mechint:Edge }")[0]["n"]
        row["signatures"] = self.query(
            "SELECT (COUNT(DISTINCT ?x) AS ?n) WHERE { ?x a mechint:ArchitecturalSignature }")[0]["n"]
        row["graphs"] = len(self.graphs())
        row["triples"] = sum(1 for _ in self.store.quads_for_pattern(None, None, None, ox.DefaultGraph()))
        return row

    def circuits(self, model: Optional[str] = None, task: Optional[str] = None) -> List[Dict]:
        """Circuits with their model, task, variant, split, size and faithfulness."""
        return self.query(f"""
SELECT ?circuit ?model ?task ?variant ?split ?nodes ?edges ?faithfulness WHERE {{
    ?circuit a mechint:Circuit ; mechint:fromModel/mechint:modelName ?model ;
             mechint:forTask/mechint:taskName ?task ;
             mechint:promptVariant ?variant ; mechint:promptSplit ?split ;
             mechint:numNodes ?nodes ; mechint:numEdges ?edges .
    OPTIONAL {{ ?circuit mechint:faithfulness ?faithfulness }}
    {_filters(model=model, task=task)}
}} ORDER BY ?model ?task ?variant ?split""")

    def satisfying(self, model: Optional[str] = None, task: Optional[str] = None,
                   pool: Optional[str] = None) -> List[Dict]:
        """Which circuits satisfy which learned signatures of their task."""
        return self.query(f"""
SELECT ?circuit ?model ?task ?signature ?pool ?clause WHERE {{
    ?circuit mechint:satisfies ?signature ; mechint:fromModel/mechint:modelName ?model ;
             mechint:forTask/mechint:taskName ?task .
    ?signature mechint:signatureText ?clause .
    OPTIONAL {{ ?signature mechint:pool ?pool }}
    {_filters(model=model, task=task, pool=pool)}
}} ORDER BY ?model ?task ?circuit ?pool""")

    def witnesses(self, circuit: Optional[str] = None, signature: Optional[str] = None) -> List[Dict]:
        """Variable bindings under which a circuit satisfies a Pool B signature."""
        return self.query(f"""
SELECT ?circuit ?signature ?variable ?component ?layer ?depth WHERE {{
    ?circuit mechint:hasWitness ?a .
    ?a mechint:ofSignature ?signature ; mechint:variable ?variable .
    OPTIONAL {{ ?a mechint:boundTo ?c . ?c mechint:address ?component .
               OPTIONAL {{ ?c mechint:inLayer ?layer }} OPTIONAL {{ ?c mechint:relativeDepth ?depth }} }}
    {_filters(circuit=None if circuit is None else str(MECHINT) + circuit,
              signature=None if signature is None else str(MECHINT) + signature)}
}} ORDER BY ?circuit ?signature ?variable""")

    def components(self, model: Optional[str] = None, task: Optional[str] = None,
                   kind: Optional[str] = None, min_abs_dla: Optional[float] = None,
                   role: Optional[str] = None) -> List[Dict]:
        """Components with their DLA score and dominant role (circuits exported with a CFS record).

        kind: AttentionHead, MLPBlock or Input."""
        kind_clause = f"?component a mechint:{kind} ." if kind else ""
        dla_clause = f"FILTER(ABS(?dla) >= {float(min_abs_dla)})" if min_abs_dla is not None else ""
        return self.query(f"""
SELECT ?circuit ?model ?task ?address ?layer ?depth ?dla ?role WHERE {{
    ?circuit mechint:hasComponent ?component ; mechint:fromModel/mechint:modelName ?model ;
             mechint:forTask/mechint:taskName ?task .
    ?component mechint:address ?address ; mechint:dlaScore ?dla .
    {kind_clause}
    OPTIONAL {{ ?component mechint:inLayer ?layer }}
    OPTIONAL {{ ?component mechint:relativeDepth ?depth }}
    OPTIONAL {{ ?component mechint:dominantRole ?role }}
    {dla_clause}
    {_filters(model=model, task=task, role=role)}
}} ORDER BY ?model ?task ?circuit DESC(ABS(?dla))""")

    def motifs(self, model: Optional[str] = None, motif: Optional[str] = None) -> List[Dict]:
        """For each motif and task: how many circuits have it, out of the task's circuits."""
        return self.query(f"""
SELECT ?motif ?model ?task (COUNT(DISTINCT ?circuit) AS ?circuits) (SAMPLE(?total) AS ?of) WHERE {{
    ?circuit mechint:hasMotif ?m ; mechint:fromModel/mechint:modelName ?model ;
             mechint:forTask ?t . ?t mechint:taskName ?task . ?m rdfs:label ?motif .
    {{ SELECT ?model ?t (COUNT(DISTINCT ?c) AS ?total) WHERE {{
        ?c a mechint:Circuit ; mechint:fromModel/mechint:modelName ?model ; mechint:forTask ?t }}
       GROUP BY ?model ?t }}
    {_filters(model=model, motif=motif)}
}} GROUP BY ?motif ?model ?task ORDER BY ?motif ?model ?task""")


QUERIES = ("summary", "circuits", "satisfying", "witnesses", "components", "motifs")


def as_table(rows: Sequence[Dict], max_width: int = 60) -> str:
    """Rows as an aligned text table."""
    if not rows:
        return "(no rows)"
    cols = list(rows[0])
    cell = lambda v: ("" if v is None else f"{v:.4g}" if isinstance(v, float) else str(v))[:max_width]
    widths = {c: max(len(c), *(len(cell(r[c])) for r in rows)) for c in cols}
    lines = ["  ".join(c.ljust(widths[c]) for c in cols)]
    lines += ["  ".join(cell(r[c]).ljust(widths[c]) for c in cols) for r in rows]
    return "\n".join(lines)
