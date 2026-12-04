# Figures

`viz` holds the style that every figure of the toolkit shares, and the plots of the steps before component analysis. The plots of component analysis are in `components_analysis.utils.plotting` ([components_analysis](components_analysis.md#storage-and-figures)), and the training-dynamics figures are written by the trainer ([dynamics](dynamics.md)).

Every plot function saves to `path`, as PNG, PDF or SVG from the extension, and returns the path; with `path=None` it returns the figure, which a notebook shows.

## Plots of the study

| Function | Shows | Input |
| --- | --- | --- |
| `plot_coverage` | Share of each pool's pairs left after each check of the filter | The `coverage` entry of `<filtered_dir>/<model>/coverage.json` |
| `plot_faithfulness` | Median faithfulness against the edge budget, with the interquartile range, `tau` and `k*` | `discovery.faithfulness_curves(records, by=...)` |
| `plot_overlap` | Mean Jaccard overlap between framings, of edges or with `unit="nodes"` of components; the diagonal compares circuits of one framing on different pairs | `discovery.overlap_by_framing(records, task, k, unit=...)` |
| `plot_edge_frequency` | How many edges are in 1, 2, ..., n of the circuits; the last bar is the shared core | `discovery.edge_frequency(records, k)` |
| `plot_transfer` | Mean faithfulness of the circuits of one framing on held-out pairs of each framing | `discovery.transfer_by_framing(transfer_faithfulness(...))` |
| `plot_overlap_by_relation` | Pairwise overlaps of circuits of the same task and framing, of one task in two framings, and of two tasks | `discovery.overlap_by_relation(records, k)` |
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
| `style()`, `@styled` | Make figures in the toolkit's style inside a block, or inside a function |
| `component_label` | `a5.h2` → `H5.2`, `m3` → `MLP3` |
| `finish(fig, path)` | Save and return the path, or return the figure |

```python
import matplotlib.pyplot as plt
from viz import DATA, style

with style():
    fig, ax = plt.subplots()
    ax.plot([1, 2, 3], color=DATA)
```
