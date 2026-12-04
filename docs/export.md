# Export

`export` writes circuits as OWL knowledge graphs in Turtle. The graphs use the `mechint` namespace (`http://purl.org/mechint#`), and each circuit's graph can be queried with SPARQL on its own or merged with other circuits.

## Contents of a circuit graph

| Layer | Triples |
| --- | --- |
| Provenance | The circuit with its class (`IOICircuit`, `NumericalCircuit`, `AgreementCircuit` or `RoleCircuit`), model (name, layers, heads), task (name, operation type), logical category, prompt variant and split, edge budget k* and source file |
| Structure | Every stored component as an `AttentionHead`, `MLPBlock` or `Input` with its address, layer, head and relative depth, and the logits as an `Output`; every edge with its source, target, port (`q`, `k` or `v` for an edge into a head) and EAP score (`connectsTo` links the two components directly); node and edge counts as stored in the record, and the circuit's metrics |
| Architecture | Component counts and ratios, relative-depth range, skip connections, hubs and the named motifs of `ilp.features` |
| Function | With a CFS record: each component's DLA score, dominant role, attention over linguistic roles (`hasRoleWeight`) and over the task's own roles such as `head_noun` (`hasTaskRoleWeight`), and the 16 entries of f(G) |
| Signatures | With a signatures file: the task's learned clauses (pool, training F1, text) and whether the circuit satisfies each; a satisfied Pool B clause adds its witness (`Assignment`s of variables to components) |

Components, edges and functional signatures are individuals of their circuit (`<model>_<task>_v<i>_s<j>_<address>`), so graphs of different circuits and models can be merged without conflicts. Models, tasks and motifs are shared: a query by task reaches the circuits of every model. Signatures are named by model, task and pool, and a merged graph holds each once. Doubles are written with seven significant digits.

`schema()` returns the vocabulary as its own graph: classes and properties with labels, domains and ranges.

## Usage

```bash
python -m export.scripts.export_owl --model pythia14m
python -m export.scripts.export_owl --model pythia14m --splits all --merge \
    --cfs_dir analysis/cfs_scaled --signatures analysis/pythia14m-k100_multi/signatures.json
python -m export.scripts.export_owl --model gpt2 --results_dir path/to/circuits --merge
```

| Argument | Purpose |
| --- | --- |
| `--model` | Model folder name, e.g. `pythia14m`. |
| `--kstar` / `--results_template` | Edge budget (default: the single k* folder) and the circuit folder pattern. |
| `--results_dir` | A circuit folder, instead of the pattern; k* is recorded only with `--kstar`. |
| `--splits` | `first` (the lowest split of each task and variant, default) or `all`. |
| `--cfs_dir` | CFS records `<cfs_dir>/<model>/<task>.json`; each is added to the circuit it was computed on. |
| `--signatures` | `signatures.json` of `ilp.scripts.learn_signatures` (Pool A, Pool B and A+B clauses). |
| `--path_root` | Stored source paths are relative to this folder (default `.`). |
| `--merge` | Write one `<model>.ttl` for all circuits instead of one file per circuit. |
| `--out_dir` | Default `./analysis/export` (with `schema.ttl`). |

## Example query

```python
from rdflib import Graph

g = Graph().parse("analysis/export/pythia14m.ttl")
rows = g.query("""
    PREFIX m: <http://purl.org/mechint#>
    SELECT ?circuit ?head ?dla WHERE {
        ?circuit m:hasComponent ?head .
        ?head a m:AttentionHead ; m:dlaScore ?dla .
        FILTER(?dla > 0.5)
    }""")
```

## Persistent store

`export.store.CircuitStore` keeps exported graphs in an Oxigraph store on disk, so many models can be queried together without parsing the Turtle files each time. Each file goes into its own named graph, so loading a file again replaces it instead of duplicating it. Queries run on the merge of all files, in which a triple held by several files (a task or motif shared by two models) appears once, with the `mechint`, `rdf`, `rdfs` and `xsd` prefixes predefined.

```bash
python -m export.scripts.query_store load analysis/export
python -m export.scripts.query_store query summary
python -m export.scripts.query_store query satisfying --model pythia14m --pool B
python -m export.scripts.query_store query witnesses --circuit circuit_pythia14m_goal_v1_s0
python -m export.scripts.query_store query components --model pythia14m --kind AttentionHead --min_abs_dla 0.5
python -m export.scripts.query_store query --sparql my_query.rq --format csv
```

| Query | Rows |
| --- | --- |
| `summary` | Number of graphs, triples, models, tasks, circuits, components, edges and signatures |
| `circuits` | Circuits with their model, task, variant, split, size and faithfulness |
| `satisfying` | Which circuits satisfy which learned signatures of their task (`--pool A`, `B` or `A+B`) |
| `witnesses` | Variable bindings under which a circuit satisfies a Pool B signature |
| `components` | Components with their DLA score and dominant role (`--kind`, `--min_abs_dla`, `--role`) |
| `motifs` | For each motif and task, how many circuits have it |

`--model` and `--task` filter every query, `--format` is `table` (default), `csv` or `json`, and `--store` is the store folder (default `./analysis/export/store`). `graphs` lists the loaded files.

```python
from export.store import CircuitStore

store = CircuitStore("analysis/export/store")
store.load(["analysis/export/pythia14m.ttl", "analysis/export/schema.ttl"])
rows = store.satisfying(model="pythia14m", task="goal", pool="B")
heads = store.components(model="pythia14m", kind="AttentionHead", min_abs_dla=0.5)
rows = store.query("SELECT ?c WHERE { ?c a mechint:Circuit }")
```

## Queries across models

`export/queries/` holds example SPARQL queries over the circuits of every loaded model:

| File | Rows |
| --- | --- |
| `head_noun_heads.rq` | Heads of agreement circuits that put at least half of their attention on the subject's head noun, with their DLA |
| `input_key_heads.rq` | For each model and task, the circuits with a head that reads the input through its key, and those heads |
| `shared_edges.rq` | The edges present in every circuit of a task, for each model and task |

```bash
python -m export.scripts.query_store query --sparql export/queries/head_noun_heads.rq
```

The queries are plain SPARQL 1.1 and give the same rows with rdflib on the Turtle files. `notebooks/export_check.ipynb` checks the export, the store and these queries against the circuit and CFS files.

## In code

```python
from export import export_circuit, schema

g = export_circuit(record, "pythia14m", "goal", 1, 0, kstar=100, cfs=cfs_record)
g.serialize("goal_v1_s0.ttl", format="turtle")
```
