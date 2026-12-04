"""The aggregate clause language of Pool A, and summaries of any clause.

Pool A clauses are Horn clauses over circuit-level facts:

    size(C, N)                  number of stored nodes
    rel_size(C, S)              nodes / (n_layers * n_heads)
    component_ratio(C, attention, R)
    layer_span(C, Lmin, Lmax)   first and last layer (rounded from relative depth)
    has_motif(C, m)             one of features.MOTIFS
    has_skip_connections(C), has_hub_node(C)
    skip_connections(C, K), hub_count(C, K)
    edge(C, U, V), type(U, t), layer(U, L), node(C, U)   graph atoms
    X op Y                      comparisons: < > =< <= >= => = == != \\=

Every graph atom takes part in one existential assignment of nodes. This is
not a Prolog interpreter: anything else raises ValueError.
"""

import operator
import re
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple

OPS = {"<": operator.lt, ">": operator.gt, "<=": operator.le, "=<": operator.le,
       ">=": operator.ge, "=>": operator.ge, "=": operator.eq, "==": operator.eq,
       "!=": operator.ne, "\\=": operator.ne}
NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_ARITY = {"size": 2, "rel_size": 2, "component_ratio": 3, "layer_span": 3, "has_motif": 2,
          "has_skip_connections": 1, "has_hub_node": 1, "skip_connections": 2, "hub_count": 2,
          "edge": 3, "type": 2, "layer": 2, "node": 2}


def split_body(body: str) -> List[str]:
    """Split a clause body at top-level commas; raises on unbalanced parentheses."""
    tokens, start, depth = [], 0, 0
    for i, ch in enumerate(body):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "," and depth == 0:
            tokens.append(body[start:i].strip())
            start = i + 1
        if depth < 0:
            raise ValueError("Unbalanced clause")
    if depth:
        raise ValueError("Unbalanced clause")
    tokens.append(body[start:].strip())
    return tokens


def body_atoms(clause: str) -> List[str]:
    """Non-empty top-level atoms of the clause body ([] for a fact)."""
    if ":-" not in clause:
        return []
    body = clause.split(":-", 1)[1].strip()
    if body.endswith("."):
        body = body[:-1]
    out, depth, cur = [], 0, ""
    for ch in body:
        depth += (ch == "(") - (ch == ")")
        if ch == "," and depth == 0:
            if cur.strip():
                out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def rule_length(clause: str) -> int:
    """Number of atoms in the body."""
    return len(body_atoms(clause))


@lru_cache(maxsize=32768)
def parse(clause: str) -> Tuple:
    """Atoms of a Pool A clause as (name, args) and ('compare', (left, op, right))."""
    if ":-" not in clause:
        if re.fullmatch(r"\s*\w+\(\w+\)\.\s*", clause):
            return ()
        raise ValueError("Expected a Horn clause")
    body = clause.split(":-", 1)[1].strip()
    if body.endswith("."):
        body = body[:-1]
    atoms = []
    for token in split_body(body):
        m = re.fullmatch(r"(\w+)\(([^()]*)\)", token)
        if m:
            name, args = m[1], tuple(x.strip() for x in m[2].split(","))
            if name not in _ARITY or len(args) != _ARITY[name]:
                raise ValueError("Unsupported atom: " + token)
            if not all(re.fullmatch(r"\w+", a) for a in args):
                raise ValueError("Unsupported term: " + token)
            atoms.append((name, args))
            continue
        m = re.fullmatch(r"(\w+|" + NUMBER + r")\s*(=<|=>|<=|>=|==|!=|\\=|<|>|=)\s*(\w+|" + NUMBER + r")",
                         token)
        if not m:
            raise ValueError("Unsupported condition: " + token)
        atoms.append(("compare", (m[1], m[2], m[3])))
    return tuple(atoms)


def evaluate_pool_a(clause: str, features: Dict[str, Any],
                    raw: Optional[Tuple[List, List]] = None) -> bool:
    """Whether a circuit (its features, and its (nodes, edges) for graph atoms)
    satisfies a Pool A clause."""
    atoms = parse(clause)
    if not atoms:
        return True
    scalars, comparisons, edges, types, layers, graph_vars = {}, [], [], {}, [], set()
    n = features.get("n_layers", 0)

    def bind(var, value):
        if var in scalars:
            return scalars[var] == value
        scalars[var] = value
        return True

    for kind, args in atoms:
        if kind == "compare":
            comparisons.append(args)
        elif kind == "size":
            if not bind(args[1], features.get("num_nodes", 0)):
                return False
        elif kind == "rel_size":
            if not bind(args[1], features.get("rel_size", 0)):
                return False
        elif kind == "component_ratio":
            if args[1] not in ("attention", "attn"):
                raise ValueError("Unsupported component ratio")
            if not bind(args[2], features.get("component_ratio_float", 0)):
                return False
        elif kind == "layer_span":
            if not bind(args[1], round(features.get("depth_min", 0) * n)):
                return False
            if not bind(args[2], round(features.get("depth_max", 0) * n)):
                return False
        elif kind == "has_motif":
            if args[1] not in features.get("motifs", []):
                return False
        elif kind in ("has_skip_connections", "has_hub_node"):
            key = "skip_connections" if kind == "has_skip_connections" else "hub_count"
            if features.get(key, 0) <= 0:
                return False
        elif kind in ("skip_connections", "hub_count"):
            if not bind(args[1], features.get(kind, 0)):
                return False
        elif kind == "edge":
            edges.append(args[1:])
            graph_vars.update(args[1:])
        elif kind == "type":
            var, typ = args
            if var in types and types[var] != typ:
                return False
            types[var] = typ
            graph_vars.add(var)
        elif kind == "node":
            graph_vars.add(args[1])
        elif kind == "layer":
            layers.append(args)
            graph_vars.add(args[0])

    numeric_vars = set(scalars) | {v for _, v in layers}
    for left, _, right in comparisons:
        for term in (left, right):
            if not re.fullmatch(NUMBER, term) and term not in numeric_vars | graph_vars:
                raise ValueError("Unbound comparison variable: " + term)

    def holds(values, partial=False):
        def val(x):
            return float(x) if re.fullmatch(NUMBER, x) else values[x]
        for l, op, r in comparisons:
            if partial and any(not re.fullmatch(NUMBER, x) and x not in values for x in (l, r)):
                continue
            if not OPS[op](val(l), val(r)):
                return False
        return True

    if not holds(scalars, partial=True):
        return False
    if not graph_vars:
        return holds(scalars)
    if raw is None:
        return False
    nodes = {x["name"]: x for x in raw[0] if "name" in x}
    edge_set = {(e.get("source"), e.get("target")) for e in raw[1]
                if e.get("source") in nodes and e.get("target") in nodes}
    domains = {v: sorted(name for name, node in nodes.items()
                         if v not in types or node.get("type") == types[v]) for v in graph_vars}
    if any(not d for d in domains.values()):
        return False
    adjacency = {name: set() for name in nodes}
    reverse = {name: set() for name in nodes}
    for a, b in edge_set:
        adjacency[a].add(b)
        reverse[b].add(a)

    def valid(binding):
        for a, b in edges:
            if a in binding and b in binding and (binding[a], binding[b]) not in edge_set:
                return False
        values = dict(scalars)
        values.update(binding)
        for v, layer_var in layers:
            if v in binding:
                if "layer" not in nodes[binding[v]]:
                    return False
                value = nodes[binding[v]]["layer"]
                if layer_var in values and values[layer_var] != value:
                    return False
                values[layer_var] = value
        return holds(values, partial=True)

    def search(binding):
        if len(binding) == len(graph_vars):
            return valid(binding)
        candidates = []
        for v in graph_vars - binding.keys():
            domain = set(domains[v])
            for a, b in edges:
                if b == v and a in binding:
                    domain &= adjacency[binding[a]]
                if a == v and b in binding:
                    domain &= reverse[binding[b]]
            candidates.append((len(domain), v, sorted(domain)))
        _, v, domain = min(candidates)
        for value in domain:
            binding[v] = value
            if valid(binding) and search(binding):
                return True
            del binding[v]
        return False

    return search({})


def remove_motifs(clause: str) -> str:
    """The clause without its has_motif atoms."""
    if ":-" not in clause:
        return clause
    head = clause.split(":-", 1)[0]
    atoms = [a for a in body_atoms(clause) if not a.startswith("has_motif(")]
    return head.strip() + (" :- " + ", ".join(atoms) + "." if atoms else ".")


# ---------------------------------------------------------------------------
# Syntactic summary and distance
# ---------------------------------------------------------------------------

DSYN_WEIGHTS = {"clauses": 0.10, "depth": 0.10, "predicates": 0.20,
                "length": 0.10, "complexity": 0.10, "motifs": 0.40}


def clause_summary(clause: str, motifs: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """(n, d, P, l, M, c): one clause, nesting depth of the body, predicate set,
    body length, the given motif identifiers, and complexity l * d / 10."""
    predicates = sorted(set(re.findall(r"([a-z_]\w*)\(", clause.split(":-", 1)[1]))) \
        if ":-" in clause else []
    body = clause.split(":-")[1].rstrip(".") if ":-" in clause else ""
    n_literals, depth_now = 0, 0
    for ch in body:
        if ch == "(":
            depth_now += 1
        elif ch == ")":
            depth_now -= 1
        elif ch == "," and depth_now == 0:
            n_literals += 1
    n_literals += 1 if body.strip() else 0
    depth, cur = 0, 0
    for ch in body:
        if ch == "(":
            cur += 1
            depth = max(depth, cur)
        elif ch == ")":
            cur -= 1
    depth = max(1, depth)
    return {"n_clauses": 1, "predicates": predicates, "motifs": sorted(set(motifs or [])),
            "avg_length": n_literals, "avg_depth": depth, "complexity": n_literals * depth / 10.0}


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def _rel_diff(a: float, b: float) -> float:
    return abs(a - b) / max(max(a, b), 1.0)


def syntactic_distance_terms(s1: Dict, s2: Dict) -> Dict[str, float]:
    """The six unweighted terms of d_syn."""
    m1, m2 = set(s1.get("motifs", [])), set(s2.get("motifs", []))
    return {
        "clauses": abs(s1.get("n_clauses", 1) - s2.get("n_clauses", 1)),
        "depth": _rel_diff(float(s1.get("avg_depth", 1.0)), float(s2.get("avg_depth", 1.0))),
        "predicates": 1.0 - _jaccard(set(s1.get("predicates", [])), set(s2.get("predicates", []))),
        "length": _rel_diff(float(s1.get("avg_length", 1.0)), float(s2.get("avg_length", 1.0))),
        "complexity": abs(float(s1.get("complexity", 0.0)) - float(s2.get("complexity", 0.0)))
                      / max(float(s1.get("complexity", 0.0)), float(s2.get("complexity", 0.0)), 1.0),
        "motifs": 1.0 - _jaccard(m1, m2) if (m1 or m2) else 0.0,
    }


def syntactic_distance(s1: Dict, s2: Dict, weights: Optional[Dict[str, float]] = None) -> float:
    """d_syn between two clause summaries: a weighted sum of the count difference,
    relative differences of depth, length and complexity, and one minus the
    Jaccard similarity of the predicate and motif sets (J of two empty sets is 1)."""
    w = {**DSYN_WEIGHTS, **(weights or {})}
    terms = syntactic_distance_terms(s1, s2)
    return round(sum(w[k] * terms[k] for k in DSYN_WEIGHTS), 6)


def nearest_summary(query: Dict, summaries: Dict[str, Dict],
                    weights: Optional[Dict[str, float]] = None) -> Tuple[str, float]:
    """(label, distance) of the summary closest to the query; ties by label."""
    return min(((label, syntactic_distance(query, s, weights)) for label, s in summaries.items()),
               key=lambda x: (x[1], x[0]))
