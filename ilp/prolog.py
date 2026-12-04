"""Circuits as Prolog facts, so that learned clauses run in a Prolog system.

The facts use the vocabulary of both pools. Node atoms are qualified by the
circuit ('c1/a3.h2'), so several circuits can share one database:

    circuit(C).
    size(C, N).  rel_size(C, S).  component_ratio(C, attention, R).
    layer_span(C, Lmin, Lmax).  has_motif(C, m).  skip_connections(C, K).
    hub_count(C, K).  has_skip_connections(C).  has_hub_node(C).
    node(C, U).  type(U, t).  layer(U, L).  edge(C, U, V).
    pb_edge(C, U, V).  pb_type(U, t).  pb_port(U, V, p).  pb_dla(U, s).  pb_role(U, r).
    depth(U, D).

and rules for the Pool B bounds:

    pb_depth_ge(U, X) :- depth(U, D), D >= X.          (also _le)
    pb_gap_ge(U, V, X) :- depth(U, A), depth(V, B), B - A >= X.   (also _le)
    pb_distinct(U, V) :- U \\== V.

Numbers are written with full precision, so comparisons give the same
results as the Python evaluators.
"""

from typing import Dict, Iterable, List, Sequence, Tuple

from .records import CircuitExample

RULES = """\
pb_depth_ge(U, X) :- depth(U, D), D >= X.
pb_depth_le(U, X) :- depth(U, D), D =< X.
pb_gap_ge(U, V, X) :- depth(U, A), depth(V, B), B - A >= X.
pb_gap_le(U, V, X) :- depth(U, A), depth(V, B), B - A =< X.
pb_distinct(U, V) :- U \\== V.
"""

DYNAMIC = ("circuit/1 size/2 rel_size/2 component_ratio/3 layer_span/3 has_motif/2 "
           "skip_connections/2 hub_count/2 has_skip_connections/1 has_hub_node/1 node/2 "
           "type/2 layer/2 edge/3 pb_edge/3 pb_type/2 pb_port/3 pb_dla/2 pb_role/2 depth/2").split()


def atom(text: str) -> str:
    """A quoted Prolog atom."""
    return "'" + str(text).replace("\\", "\\\\").replace("'", "\\'") + "'"


def _num(x) -> str:
    return repr(float(x)) if isinstance(x, float) else str(int(x))


def circuit_facts(example: CircuitExample, cid: str) -> List[str]:
    """Facts of one circuit under the identifier cid."""
    f, g = example.features, example.graph
    c = atom(cid)
    node = {n: atom(f"{cid}/{n}") for n in g["nodes"]}
    n_layers = f.get("n_layers", 0)
    out = [f"circuit({c}).",
           f"size({c}, {f['num_nodes']}).",
           f"rel_size({c}, {_num(f['rel_size'])}).",
           f"component_ratio({c}, attention, {_num(f['component_ratio_float'])}).",
           f"layer_span({c}, {round(f['depth_min'] * n_layers)}, {round(f['depth_max'] * n_layers)}).",
           f"skip_connections({c}, {f['skip_connections']}).",
           f"hub_count({c}, {f['hub_count']}).",
           *(f"has_motif({c}, {m})." for m in f.get("motifs", []))]
    if f.get("skip_connections", 0) > 0:
        out.append(f"has_skip_connections({c}).")
    if f.get("hub_count", 0) > 0:
        out.append(f"has_hub_node({c}).")
    layers = {n["name"]: n.get("layer") for n in example.raw[0] if "name" in n}
    for n in g["nodes"]:
        out.append(f"node({c}, {node[n]}).")
        if isinstance(g["types"][n], str):
            out.append(f"type({node[n]}, {atom(g['types'][n])}).")
            out.append(f"pb_type({node[n]}, {atom(g['types'][n])}).")
        if isinstance(layers.get(n), int):
            out.append(f"layer({node[n]}, {layers[n]}).")
        if n in g["depths"]:
            out.append(f"depth({node[n]}, {_num(g['depths'][n])}).")
        if n in g.get("dla", {}):
            out.append(f"pb_dla({node[n]}, {g['dla'][n]}).")
        if n in g.get("roles", {}):
            out.append(f"pb_role({node[n]}, {atom(g['roles'][n])}).")
    for s, t in sorted(g["edges"]):
        out.append(f"edge({c}, {node[s]}, {node[t]}).")
        out.append(f"pb_edge({c}, {node[s]}, {node[t]}).")
    for s, t, p in sorted(g.get("ports", ())):
        out.append(f"pb_port({node[s]}, {node[t]}, {p}).")
    return out


def for_prolog(clause: str) -> str:
    """The clause with its pb_edge atoms first, so that Prolog binds nodes
    through edges of the circuit (same meaning: the body is a conjunction)."""
    from .clauses import body_atoms
    if ":-" not in clause or "pb_" not in clause:
        return clause
    head = clause.split(":-", 1)[0].strip()
    atoms = body_atoms(clause)
    ordered = [a for a in atoms if a.startswith("pb_edge(")] + \
              [a for a in atoms if not a.startswith("pb_edge(")]
    return f"{head} :- {', '.join(ordered)}."


def program(examples: Dict[str, CircuitExample], clauses: Sequence[str] = ()) -> str:
    """A Prolog program with the facts of the given circuits ({id: example}),
    the Pool B rules and the clauses."""
    lines = [f":- dynamic {', '.join(DYNAMIC)}.", ":- discontiguous " + ", ".join(DYNAMIC) + ".",
             RULES]
    for cid, ex in examples.items():
        lines += circuit_facts(ex, cid)
    lines += [for_prolog(c) for c in clauses]
    return "\n".join(lines) + "\n"


def write_program(path: str, examples: Dict[str, CircuitExample], clauses: Sequence[str] = ()) -> str:
    with open(path, "w") as f:
        f.write(program(examples, clauses))
    return path
