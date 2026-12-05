# Figures

`viz` holds the style that every figure of the toolkit shares, and the plots of the steps before component analysis. The plots of component analysis are in `components_analysis.utils.plotting` ([components_analysis](components_analysis.md#storage-and-figures)), and the training-dynamics figures are written by the trainer ([dynamics](dynamics.md)).

Every plot function saves to `path`, as PNG, PDF or SVG from the extension, and returns the path; with `path=None` it returns the figure, which a notebook shows.

Every plot also takes `figsize=(width, height)` in inches and `fontsize=` in points (9 by default; the other text sizes and the line widths scale with it), to draw it at the size it is printed, and `title=None` leaves out the title. For a small panel of a paper figure:

```python
plot_kept(coverage, "kept.pdf", title=None, counts=False, figsize=(1.0, 0.5), fontsize=6)
```

## Plots of the study

| Function | Shows | Input |
| --- | --- | --- |
| `plot_coverage` | Share of each pool's pairs left after each check of the filter | The `coverage` entry of `<filtered_dir>/<model>/coverage.json` |
| `plot_pairs` | One clean and corrupted pair per group, e.g. framing, with the target and the alternative | `{label: row}`, rows of a pool or split CSV |
| `plot_kept` | Share of each pool's generated pairs that the filter keeps, one bar per pool, with the counts unless `counts=False`; `breakdown=True` splits each bar into the pairs kept and those each check removes | The `coverage` entry of `<filtered_dir>/<model>/coverage.json` |
| `plot_faithfulness` | Median faithfulness against the edge budget, with the interquartile range (`bands=False` to leave it out, or a list of groups to keep it for those only), `tau` and `k*`; `groups` and `labels` choose, order and name the groups | `discovery.faithfulness_curves(records, by=...)` |
| `plot_overlap` | Mean Jaccard overlap between framings, of edges or with `unit="nodes"` of components; the diagonal compares circuits of one framing on different pairs | `discovery.overlap_by_framing(records, task, k, unit=...)` |
| `plot_edge_frequency` | How many edges are in 1, 2, ..., n of the circuits; the last bar is the shared core. With `by_edge=True`, one named bar per edge found in at least `min_count` circuits, the edges in every circuit in maroon | `discovery.edge_frequency(records, k)` |
| `plot_transfer` | Mean faithfulness of the circuits of one framing on held-out pairs of each framing | `discovery.transfer_by_framing(transfer_faithfulness(...))` |
| `plot_edge_presence` | Which circuits contain which edges: a row per edge found in at least `min_count` circuits, a column per circuit grouped by framing; the edges in every circuit in maroon | `discovery.edge_presence(records, k)` |
| `plot_circuit` | A circuit in the model's layer-by-head layout: unused heads and MLPs faint; `highlight_edges` (e.g. the shared core) and `highlight_nodes` in colour | `discovery.top_edges(record, k)`, `discovery.shared_edges(records, k)` |
| `plot_overlap_by_relation` | Pairwise overlaps of circuits of the same task and framing, of one task in two framings, and of two tasks; `points` adds the overlaps of a subset of the circuits, e.g. one task's | `discovery.overlap_by_relation(records, k)` |
| `plot_by_group` | One column of points per group, one point per circuit, with the median; `order` and `labels` choose and name the groups, `ref` adds a dashed line (e.g. `tau`), `ylim` sets the range | `discovery.group_values({key: value}, by=...)`, e.g. of `faithfulness_area` or `circuit_composition` |
| `plot_accuracy_faithfulness` | One point per circuit: the share of its pairs the model gets right against its faithfulness, with the Spearman correlation; `highlight` marks one task's circuits | `discovery.accuracy_vs_faithfulness(records, coverage, k)` |
| `plot_training` | A model over training: (a) the share of pairs it gets right per task, the first series of each task solid (e.g. trained framings) and the others dashed (e.g. a held-out framing); (b) measures of one circuit per checkpoint, e.g. faithfulness and edge overlap with the final circuit | Values per checkpoint, e.g. `EAPAnalyzer` and `discovery.edge_overlap` on each checkpoint |
| `plot_checkpoints` | One value of a circuit, such as its faithfulness, at each saved checkpoint | Steps and values, e.g. from `EAPAnalyzer` on each checkpoint |

```python
import json
from discovery import faithfulness_curves, load_records, overlap_by_framing, select_kstar
from viz import plot_coverage, plot_faithfulness, plot_overlap

coverage = json.load(open("./data/variants_filtered/pythia14m/coverage.json"))["coverage"]
plot_coverage({k: v for k, v in coverage.items() if k.startswith("sva")}, "coverage.pdf")

records = load_records("./analysis/pythia14m_multi/results")
sel = select_kstar("./analysis/pythia14m_multi/results", out_dir="./analysis/pythia14m-k{kstar}_multi/results")
plot_faithfulness(faithfulness_curves(records, by="framing"), "faithfulness.png", kstar=sel["kstar"])
plot_overlap(overlap_by_framing(load_records(sel["out_dir"]), "sva"), "overlap.svg")
```

## Style

| Name | Use |
| --- | --- |
| `DATA`, `DISCOVERY`, `COMPONENTS`, `TRAINING` | The module colours of the architecture figure (navy, maroon, gold, green) |
| `POSITIVE`, `NEGATIVE`, `NEUTRAL` | Blue for scores that favour the target or restore the clean behaviour, maroon for the other way, grey for marginal |
| `style(fontsize=None)`, `@styled` | Make figures in the toolkit's style inside a block, or inside a function; `fontsize` scales the text and lines |
| `component_label` | `a5.h2` → `H5.2`, `m3` → `MLP3` |
| `finish(fig, path)` | Save and return the path, or return the figure |

```python
import matplotlib.pyplot as plt
from viz import DATA, style

with style():
    fig, ax = plt.subplots()
    ax.plot([1, 2, 3], color=DATA)
```
