"""Default appearance, numeric layout settings and display labels."""

DEFAULT_TITLE = "Causal graph"
DEFAULT_STYLES = {
    "nodes": {"size": 36, "color": "#dbeafe", "line": {"color": "#94a3b8", "width": 1}},
    "edges": {"color": "#475569", "width": 1.6},
    "labels": {"size": 12, "color": "#0f172a"},
    "layout": {
        "template": "plotly_white",
        "margin": {"l": 40, "r": 40, "t": 70, "b": 30},
    },
}

GRAPHVIZ_NODE_SEP = 0.55
GRAPHVIZ_RANK_SEP = 0.85
GRAPHVIZ_NODE_WIDTH = 0.55
POINTS_PER_LAYOUT_UNIT = 72
HEIGHT_REFERENCE_WIDTH = 600
HEIGHT_PADDING = 100
HEIGHT_LIMITS = (420, 800)
SPAN_PADDING = 1
AXIS_PADDING = 0.6

ARROW_PADDING = 3
ARROW_MIN_LENGTH = 12
ARROW_WIDTH_FACTOR = 6
ARROW_HEAD = 2
ARROW_SIZE = 1.2

HOVER_MIN_POINTS = 9
PIXELS_PER_LAYOUT_UNIT = 90
HOVER_POINT_SPACING = 14
HOVER_FRACTIONS = (0.08, 0.92)
HOVER_MARKER_SIZE = 20

WEIGHT_TEMPLATE = "<br>Weight: {:+.4g}"
LABEL_TEMPLATE = "X{}"
