"""Colours for circuit drawings (Graph.to_image)."""

from typing import Literal, Optional

# Node colors by type (using ColorBrewer-inspired palette)
NODE_COLORS = {
    "input": "#FED976",  # Warm yellow
    "attn": "#A1D99B",  # Soft green (attention heads)
    "mlp": "#9ECAE1",  # Soft blue (MLP layers)
    "logits": "#C994C7",  # Soft purple (output)
    "residual": "#FDBB84",  # Orange (residual stream)
    "other": "#E0E0E0",  # Neutral gray
}

# Edge colors by importance/type
EDGE_COLORS = {
    'positive': '#2C7BB6',  # Deep blue for positive edges
    'negative': '#D7191C',  # Deep red for negative edges
    'q': '#7B3294',  # Purple for query
    'k': '#008837',  # Green for key
    'v': '#C51B7D',  # Magenta for value
}



def get_node_fill_color(name: str) -> str:
    """Get fill color for a node - compatible with graph.py"""
    node_type = classify_node_type(name)
    return NODE_COLORS.get(node_type, NODE_COLORS["other"])


def get_color(qkv: Optional[Literal['q', 'k', 'v']], score: float) -> str:
    """Get edge color - compatible with graph.py"""
    if qkv is not None:
        return EDGE_COLORS.get(qkv, EDGE_COLORS['positive'])
    elif score < 0:
        return EDGE_COLORS['negative']
    else:
        return EDGE_COLORS['positive']



def classify_node_type(name: str) -> str:
    """Classify node by its name pattern"""
    n = name.strip().lower()

    if n == "input":
        return "input"
    if n == "logits":
        return "logits"

    # MLP layers: m0, m1, m2, etc.
    if n.startswith("m") and n[1:].isdigit():
        return "mlp"

    # Attention heads: a0.h1, a1.h2, etc.
    if n.startswith("a") and ".h" in n:
        return "attn"

    # Residual stream: h0, h1, etc.
    if n.startswith("h") and n[1:].isdigit():
        return "residual"

    return "other"
