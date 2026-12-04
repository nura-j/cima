"""One style for every figure of the toolkit: colours, fonts and saving."""

import functools
import os
import re
from contextlib import contextmanager
from typing import Optional

import matplotlib

if os.environ.get("MPLBACKEND") is None and not os.environ.get("DISPLAY"):
    try:                                    # a notebook keeps its own inline backend
        get_ipython()                       # noqa: F821
    except NameError:
        matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from cycler import cycler  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# Module colours, as in the architecture figure.
DATA, DISCOVERY, COMPONENTS, TRAINING = "#08005E", "#750040", "#B8870A", "#176646"
INK, MUTED, GRID = "#202027", "#8A8F99", "#E6E8EC"
# Signed scores: blue favours the target (or restores the clean behaviour), maroon the alternative.
POSITIVE, NEGATIVE, NEUTRAL = "#2F5D8C", "#750040", "#C9CDD6"
# Two categories shown side by side (attention and MLP).
ATTENTION, MLP = "#08005E", "#4E9A78"
# Lines of several series, in this order.
SERIES = ["#08005E", "#4E9A78", "#B8870A", "#750040", "#5B8BC9", "#8A8F99", "#3FA7A3", "#A0527A"]
DIVERGING = LinearSegmentedColormap.from_list("cima_diverging", [NEGATIVE, "#F7F7F7", POSITIVE])
SEQUENTIAL = LinearSegmentedColormap.from_list("cima_sequential", ["#F7F8FB", "#9DB0CF", DATA])

RC = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "Liberation Serif", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "center",
    "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "xtick.major.size": 0, "ytick.major.size": 3,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.prop_cycle": cycler(color=SERIES),
    "lines.linewidth": 1.8, "lines.markersize": 4,
    "legend.frameon": False, "image.cmap": "cima_sequential",
    "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
}
try:
    matplotlib.colormaps.register(SEQUENTIAL)
    matplotlib.colormaps.register(DIVERGING)
except ValueError:                          # already registered
    pass


_SCALED = ("font.size", "axes.titlesize", "axes.labelsize", "xtick.labelsize", "ytick.labelsize",
           "legend.fontsize", "lines.linewidth", "lines.markersize", "grid.linewidth", "ytick.major.size")
_FIGSIZE = []          # the figsize of the plot being made, when one was given


@contextmanager
def style(fontsize: Optional[float] = None):
    """Use the toolkit's style for the figures made inside the block.
    fontsize: base font size in points (9 by default); other sizes and line widths scale with it."""
    rc = dict(RC)
    if fontsize:
        scale = fontsize / RC["font.size"]
        rc.update({k: RC[k] * scale for k in _SCALED})
    with plt.rc_context(rc):
        yield


def styled(fn):
    """Decorator: make and save the function's figures in the toolkit's style.
    Every decorated plot also takes figsize=(width, height) in inches and fontsize= in points,
    to draw it at the size it will be printed, e.g. a small panel of a paper figure."""
    @functools.wraps(fn)
    def wrapper(*args, figsize=None, fontsize=None, **kwargs):
        _FIGSIZE.append(figsize)
        try:
            with style(fontsize):
                return fn(*args, **kwargs)
        finally:
            _FIGSIZE.pop()
    return wrapper


def figure_size(default):
    """The figsize given to the plot being made, or default: for plots that place labels by size."""
    return _FIGSIZE[-1] if _FIGSIZE and _FIGSIZE[-1] else default


def component_label(name: str) -> str:
    """'a5.h2' -> 'H5.2', 'm3' -> 'MLP3'; other names unchanged."""
    m = re.fullmatch(r"a(\d+)\.h(\d+)", name)
    if m:
        return f"H{m.group(1)}.{m.group(2)}"
    m = re.fullmatch(r"m(\d+)", name)
    return f"MLP{m.group(1)}" if m else name


def titled(ax, title: Optional[str]):
    """A bold title, centred above the axes; title=None draws none."""
    if title is not None:
        ax.set_title(title, pad=6)


def finish(fig, path: Optional[str] = None):
    """Save the figure to path (PNG, PDF or SVG, from the extension) and return the path,
    or, without a path, return the figure for a notebook to show."""
    if _FIGSIZE and _FIGSIZE[-1]:
        fig.set_size_inches(*_FIGSIZE[-1])
    if path:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        fig.savefig(path)
    plt.close(fig)          # a closed figure still shows when a notebook displays it, once
    return path if path else fig
