"""Circuits as an OWL knowledge graph (Turtle).

One graph per circuit, in the mechint namespace (http://purl.org/mechint#):

    provenance     the circuit, its model, task, prompt variant and split,
                   operation type and logical category, edge budget k*
    structure      every stored component (AttentionHead, MLPBlock, Input, and
                   Output for the logits; one individual per circuit, named by
                   its address) with its
                   layer, head and relative depth, every edge with its
                   source, target, port (q, k or v for an edge into a head)
                   and EAP score, and the circuit's metrics
    architecture   counts and ratios of components, relative-depth range,
                   skip connections, hubs and the named motifs (ilp.features)
    function       the Causal Functional Signature when given: each
                   component's DLA score, dominant role, attention profile
                   over linguistic roles and over the task's own roles, and
                   the 16 entries of the comparison vector f(G)
    signatures     learned architectural signatures (Horn clauses) of the
                   task, with their pool and training F1, and whether the
                   circuit satisfies each (with the witness of a Pool B clause)

schema() returns the vocabulary (classes and properties with labels,
domains and ranges) as its own graph.
"""

import re
from typing import Dict, Iterable, Optional

from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.namespace import OWL, RDF, RDFS, XSD

from components_analysis.signature import FUNCTIONAL_FEATURES, functional_vector
from ilp.config import ILPConfig
from ilp.learner import covers, witness
from ilp.records import CircuitExample

MECHINT = Namespace("http://purl.org/mechint#")
TASK_CLASSES = {"ioi": "IOICircuit", "greaterthan": "NumericalCircuit", "sva": "AgreementCircuit"}
OPERATION = {"ioi": "selection", "greaterthan": "comparison", "sva": "agreement"}
CIRCUIT_CLASSES = ("RoleCircuit", "IOICircuit", "NumericalCircuit", "AgreementCircuit")
_PORT = re.compile(r".+<([qkv])>")

CLASSES = {
    "Circuit": "A discovered circuit: a subgraph of a model's computational graph",
    "RoleCircuit": "Circuit for a semantic-role binding task",
    "IOICircuit": "Circuit for indirect object identification",
    "NumericalCircuit": "Circuit for greater-than comparison",
    "AgreementCircuit": "Circuit for subject-verb agreement",
    "Model": "A language model",
    "Task": "A task a circuit was discovered for",
    "Component": "A node of a circuit",
    "AttentionHead": "An attention head",
    "MLPBlock": "An MLP block",
    "Input": "The embedding input node",
    "Output": "The logits node",
    "Edge": "A directed edge of a circuit",
    "Motif": "A predefined structural motif",
    "FunctionalSignature": "Causal Functional Signature of a circuit",
    "RoleWeight": "Attention mass of a head on one token role (linguistic or task role)",
    "ArchitecturalSignature": "A learned Horn clause describing a task's circuits",
    "Assignment": "One variable of a clause bound to a component (a witness)",
}
OBJECT_PROPERTIES = {
    "fromModel": ("Circuit", "Model"), "forTask": ("Circuit", "Task"),
    "hasComponent": ("Circuit", "Component"), "hasMemberEdge": ("Circuit", "Edge"),
    "hasSource": ("Edge", "Component"), "hasTarget": ("Edge", "Component"),
    "connectsTo": ("Component", "Component"), "hasMotif": ("Circuit", "Motif"),
    "hasFunctionalSignature": ("Circuit", "FunctionalSignature"),
    "hasRoleWeight": ("Component", "RoleWeight"), "hasTaskRoleWeight": ("Component", "RoleWeight"),
    "hasArchitecturalSignature": ("Task", "ArchitecturalSignature"),
    "satisfies": ("Circuit", "ArchitecturalSignature"),
    "hasWitness": ("Circuit", "Assignment"), "ofSignature": ("Assignment", "ArchitecturalSignature"),
    "boundTo": ("Assignment", "Component"),
}
DATA_PROPERTIES = {
    "modelName": ("Model", XSD.string), "numLayers": ("Model", XSD.integer), "numHeads": ("Model", XSD.integer),
    "taskName": ("Task", XSD.string), "operationType": ("Task", XSD.string),
    "logicalCategory": ("Circuit", XSD.string), "promptVariant": ("Circuit", XSD.integer),
    "promptSplit": ("Circuit", XSD.integer), "edgeBudget": ("Circuit", XSD.integer),
    "sourceFile": ("Circuit", XSD.string),
    "address": ("Component", XSD.string), "inLayer": ("Component", XSD.integer),
    "head": ("AttentionHead", XSD.integer), "relativeDepth": ("Component", XSD.decimal),
    "score": ("Edge", XSD.double), "port": ("Edge", XSD.string),
    "faithfulness": ("Circuit", XSD.double), "baselinePerformance": ("Circuit", XSD.double),
    "circuitPerformance": ("Circuit", XSD.double), "ablatedPerformance": ("Circuit", XSD.double),
    "numNodes": ("Circuit", XSD.integer), "numEdges": ("Circuit", XSD.integer),
    "numAttentionHeads": ("Circuit", XSD.integer), "numMLPBlocks": ("Circuit", XSD.integer),
    "componentRatio": ("Circuit", XSD.double), "depthMin": ("Circuit", XSD.double),
    "depthMax": ("Circuit", XSD.double), "depthMean": ("Circuit", XSD.double),
    "density": ("Circuit", XSD.double), "skipConnections": ("Circuit", XSD.integer),
    "hubCount": ("Circuit", XSD.integer),
    "dlaScore": ("Component", XSD.double), "dominantRole": ("Component", XSD.string),
    "role": ("RoleWeight", XSD.string), "weight": ("RoleWeight", XSD.double),
    "signatureText": ("ArchitecturalSignature", XSD.string), "pool": ("ArchitecturalSignature", XSD.string),
    "trainF1": ("ArchitecturalSignature", XSD.double), "variable": ("Assignment", XSD.string),
}
for _name in FUNCTIONAL_FEATURES:
    DATA_PROPERTIES[re.sub(r"_(\w)", lambda m: m[1].upper(), _name)] = ("FunctionalSignature", XSD.double)

METRICS = {"faithfulness": "faithfulness", "baseline_performance": "baselinePerformance",
           "circuit_performance": "circuitPerformance", "ablated_performance": "ablatedPerformance"}
FEATURES = {"num_attn": "numAttentionHeads", "num_mlp": "numMLPBlocks", "component_ratio_float": "componentRatio",
            "depth_min": "depthMin", "depth_max": "depthMax", "depth_mean": "depthMean", "density": "density",
            "skip_connections": "skipConnections", "hub_count": "hubCount"}


def _local(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-]", "_", text)


def _feature_property(name: str) -> URIRef:
    return MECHINT[re.sub(r"_(\w)", lambda m: m[1].upper(), name)]


def schema() -> Graph:
    """The vocabulary as an OWL graph."""
    g = Graph()
    g.bind("mechint", MECHINT)
    g.bind("owl", OWL)
    ontology = URIRef(str(MECHINT).rstrip("#"))
    g.add((ontology, RDF.type, OWL.Ontology))
    for name, comment in CLASSES.items():
        g.add((MECHINT[name], RDF.type, OWL.Class))
        g.add((MECHINT[name], RDFS.comment, Literal(comment)))
    for sub in CIRCUIT_CLASSES:
        g.add((MECHINT[sub], RDFS.subClassOf, MECHINT.Circuit))
    for sub in ("AttentionHead", "MLPBlock", "Input", "Output"):
        g.add((MECHINT[sub], RDFS.subClassOf, MECHINT.Component))
    for name, (domain, rng) in OBJECT_PROPERTIES.items():
        g.add((MECHINT[name], RDF.type, OWL.ObjectProperty))
        g.add((MECHINT[name], RDFS.domain, MECHINT[domain]))
        g.add((MECHINT[name], RDFS.range, MECHINT[rng]))
    for name, (domain, rng) in DATA_PROPERTIES.items():
        g.add((MECHINT[name], RDF.type, OWL.DatatypeProperty))
        g.add((MECHINT[name], RDFS.domain, MECHINT[domain]))
        g.add((MECHINT[name], RDFS.range, rng))
    return g


def export_circuit(record: Dict, model: str, task: str, variant: int, split: int, path: str = "",
                   kstar: Optional[int] = None, cfs: Optional[Dict] = None,
                   signatures: Optional[Iterable[Dict]] = None, config: Optional[ILPConfig] = None) -> Graph:
    """The knowledge graph of one circuit record.

    cfs: a CFS record ({'components': ...}); signatures: learned signatures of
    the task, each {'clause', 'pool', 'train_f1'} (e.g. the A, B and A+B
    entries of ilp signatures.json).
    """
    g = Graph()
    g.bind("mechint", MECHINT)
    key = f"{model}_{task}_v{variant}_s{split}"
    circuit = MECHINT[_local(f"circuit_{key}")]
    graph = record["layer1"]["circuit"]
    n_layers, n_heads = graph["n_layers"], graph["n_heads"]
    meta = record.get("meta", {})

    # Provenance
    g.add((circuit, RDF.type, MECHINT.Circuit))
    g.add((circuit, RDF.type, MECHINT[TASK_CLASSES.get(task, "RoleCircuit")]))
    model_uri, task_uri = MECHINT[_local(f"model_{model}")], MECHINT[_local(f"task_{task}")]
    g.add((model_uri, RDF.type, MECHINT.Model))
    g.add((model_uri, MECHINT.modelName, Literal(model)))
    g.add((model_uri, MECHINT.numLayers, Literal(n_layers, datatype=XSD.integer)))
    g.add((model_uri, MECHINT.numHeads, Literal(n_heads, datatype=XSD.integer)))
    g.add((task_uri, RDF.type, MECHINT.Task))
    g.add((task_uri, MECHINT.taskName, Literal(task)))
    g.add((task_uri, MECHINT.operationType, Literal(meta.get("operation_type", OPERATION.get(task, "binding")))))
    g.add((circuit, MECHINT.fromModel, model_uri))
    g.add((circuit, MECHINT.forTask, task_uri))
    if meta.get("logical_category"):
        g.add((circuit, MECHINT.logicalCategory, Literal(meta["logical_category"])))
    g.add((circuit, MECHINT.promptVariant, Literal(variant, datatype=XSD.integer)))
    g.add((circuit, MECHINT.promptSplit, Literal(split, datatype=XSD.integer)))
    if kstar is not None:
        g.add((circuit, MECHINT.edgeBudget, Literal(kstar, datatype=XSD.integer)))
    if path:
        g.add((circuit, MECHINT.sourceFile, Literal(path)))

    # Structure
    nodes = {}
    for node in graph["nodes"]:
        name = node["name"]
        uri = MECHINT[_local(f"{key}_{name}")]
        nodes[name] = uri
        kind = "Input" if name == "input" else "AttentionHead" if node.get("type") == "attn" and name != "input" else "MLPBlock"
        g.add((uri, RDF.type, MECHINT.Component))
        g.add((uri, RDF.type, MECHINT[kind]))
        g.add((uri, MECHINT.address, Literal(name)))
        g.add((circuit, MECHINT.hasComponent, uri))
        layer = node.get("layer")
        if isinstance(layer, int) and name != "input":
            g.add((uri, MECHINT.inLayer, Literal(layer, datatype=XSD.integer)))
            g.add((uri, MECHINT.relativeDepth, Literal(round(layer / n_layers, 6), datatype=XSD.decimal)))
        m = re.fullmatch(r"a\d+\.h(\d+)", name)
        if m:
            g.add((uri, MECHINT.head, Literal(int(m[1]), datatype=XSD.integer)))
    if "logits" not in nodes and any(e["target"] == "logits" for e in graph["edges"]):
        uri = MECHINT[_local(f"{key}_logits")]   # not among the stored nodes
        nodes["logits"] = uri
        g.add((uri, RDF.type, MECHINT.Component))
        g.add((uri, RDF.type, MECHINT.Output))
        g.add((uri, MECHINT.address, Literal("logits")))
        g.add((circuit, MECHINT.hasComponent, uri))
    for edge in graph["edges"]:
        u, v = edge["source"], edge["target"]
        if u not in nodes or v not in nodes:
            continue
        uri = MECHINT[_local(f"{key}_edge_{edge['name']}")]
        g.add((uri, RDF.type, MECHINT.Edge))
        g.add((circuit, MECHINT.hasMemberEdge, uri))
        g.add((uri, MECHINT.hasSource, nodes[u]))
        g.add((uri, MECHINT.hasTarget, nodes[v]))
        g.add((nodes[u], MECHINT.connectsTo, nodes[v]))
        port = _PORT.fullmatch(edge["name"])
        if port:
            g.add((uri, MECHINT.port, Literal(port[1])))
        if edge.get("score") is not None:
            g.add((uri, MECHINT.score, Literal(float(edge["score"]), datatype=XSD.double)))
    metrics = record["layer1"].get("metrics", {})
    for name, prop in METRICS.items():
        if metrics.get(name) is not None:
            g.add((circuit, MECHINT[prop], Literal(float(metrics[name]), datatype=XSD.double)))
    g.add((circuit, MECHINT.numNodes, Literal(graph.get("num_nodes", len(graph["nodes"])), datatype=XSD.integer)))
    g.add((circuit, MECHINT.numEdges, Literal(graph.get("num_edges", len(graph["edges"])), datatype=XSD.integer)))

    # Architecture
    example = CircuitExample.from_record(record, task, variant, split, path, config)
    for name, prop in FEATURES.items():
        value = example.features.get(name)
        if value is not None:
            dtype = XSD.integer if isinstance(value, int) and not isinstance(value, bool) else XSD.double
            g.add((circuit, MECHINT[prop], Literal(value, datatype=dtype)))
    for motif in sorted(example.features.get("motifs", [])):
        uri = MECHINT[_local(f"motif_{motif}")]
        g.add((uri, RDF.type, MECHINT.Motif))
        g.add((uri, RDFS.label, Literal(motif)))
        g.add((circuit, MECHINT.hasMotif, uri))

    # Function
    if cfs is not None:
        sig = MECHINT[_local(f"cfs_{key}")]
        g.add((sig, RDF.type, MECHINT.FunctionalSignature))
        g.add((circuit, MECHINT.hasFunctionalSignature, sig))
        for name, value in zip(FUNCTIONAL_FEATURES, functional_vector(cfs["components"], n_layers)):
            g.add((sig, _feature_property(name), Literal(float(value), datatype=XSD.double)))
        for name, comp in cfs["components"].items():
            uri = nodes.get(name, MECHINT[_local(f"{key}_{name}")])
            g.add((uri, MECHINT.dlaScore, Literal(float(comp["dla_score"]), datatype=XSD.double)))
            if comp.get("dominant_role"):
                g.add((uri, MECHINT.dominantRole, Literal(comp["dominant_role"])))
            for prop, profile in ((MECHINT.hasRoleWeight, comp.get("attention_profile")),
                                  (MECHINT.hasTaskRoleWeight, comp.get("task_profile"))):
                for role, weight in (profile or {}).items():
                    if weight:
                        rw = BNode()
                        g.add((uri, prop, rw))
                        g.add((rw, RDF.type, MECHINT.RoleWeight))
                        g.add((rw, MECHINT.role, Literal(role)))
                        g.add((rw, MECHINT.weight, Literal(float(weight), datatype=XSD.double)))

    # Signatures (a clause listed under two pools is one signature)
    seen = set()
    for i, s in enumerate(signatures or []):
        uri = MECHINT[_local(f"signature_{model}_{task}_{s.get('pool', i)}")]
        if uri in seen:
            continue
        seen.add(uri)
        g.add((uri, RDF.type, MECHINT.ArchitecturalSignature))
        g.add((uri, MECHINT.signatureText, Literal(s["clause"])))
        g.add((task_uri, MECHINT.hasArchitecturalSignature, uri))
        if s.get("pool"):
            g.add((uri, MECHINT.pool, Literal(s["pool"])))
        if s.get("train_f1") is not None:
            g.add((uri, MECHINT.trainF1, Literal(float(s["train_f1"]), datatype=XSD.double)))
        if covers(s["clause"], example):
            g.add((circuit, MECHINT.satisfies, uri))
            for var, comp in sorted((witness(s["clause"], example) or {}).items()):
                a = BNode()
                g.add((circuit, MECHINT.hasWitness, a))
                g.add((a, RDF.type, MECHINT.Assignment))
                g.add((a, MECHINT.ofSignature, uri))
                g.add((a, MECHINT.variable, Literal(var)))
                if comp in nodes:
                    g.add((a, MECHINT.boundTo, nodes[comp]))
    return g
