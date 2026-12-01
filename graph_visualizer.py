"""Interactive endpoint graphs; requires numpy, networkx, plotly, pydot, Graphviz.

Usage: GraphVisualizer().show(endpoints, weights=weights)
"""

import networkx as nx
import numpy as np
import plotly.graph_objects as go

import graph_visualizer_config as config


class GraphVisualizer:
    """Display tail/arrow endpoint graphs, with optional weights only on hover."""

    def show(
        self,
        endpoints,
        *,
        weights=None,
        labels=None,
        title=config.DEFAULT_TITLE,
        styles=None,
    ) -> go.Figure:
        """Show and return a figure; endpoints[i, j] is the mark at node j.

        Marks are 0 (absent), -1 (tail), or 1 (arrow). Directed i -> j uses
        weights[i, j]; undirected/bidirected pairs use the upper-triangle weight.
        Labels default to X1, X2, ...; weights never influence appearance/layout.
        styles accepts Plotly dictionaries: nodes (marker), edges (line),
        labels (textfont), and layout. Unspecified properties keep their defaults.
        """
        endpoints, weights, labels = self._validate(endpoints, weights, labels)

        styles = styles or {}
        node_style = go.scatter.Marker(config.DEFAULT_STYLES["nodes"]).update(
            styles.get("nodes", {})
        )
        edge_style = go.scatter.Line(config.DEFAULT_STYLES["edges"]).update(
            styles.get("edges", {})
        )
        label_style = go.scatter.Textfont(config.DEFAULT_STYLES["labels"]).update(
            styles.get("labels", {})
        )
        node_sizes = np.broadcast_to(node_style.size, len(labels))

        graph = nx.DiGraph()
        graph.add_nodes_from(range(len(labels)))
        graph.graph["graph"] = {
            "rankdir": "LR",
            "nodesep": str(config.GRAPHVIZ_NODE_SEP),
            "ranksep": str(config.GRAPHVIZ_RANK_SEP),
        }
        graph.graph["node"] = {
            "shape": "circle",
            "width": str(config.GRAPHVIZ_NODE_WIDTH),
            "fixedsize": "true",
        }

        edges = []
        for i, j in zip(*np.triu_indices_from(endpoints, k=1), strict=True):
            marks = (endpoints[i, j], endpoints[j, i])
            if marks == (0, 0):
                continue

            source, target = (j, i) if marks == (-1, 1) else (i, j)
            direction = "forward" if marks in ((1, -1), (-1, 1)) else "none"
            graph.add_edge(source, target, dir=direction)

            symbol = {
                (1, -1): "→",
                (-1, 1): "←",
                (1, 1): "↔",
                (-1, -1): "—",
            }[marks]
            hover = f"{labels[i]} {symbol} {labels[j]}"

            if weights is not None:
                hover += config.WEIGHT_TEMPLATE.format(weights[source, target])

            edges.append((i, j, marks, hover))

        positions = nx.nx_pydot.graphviz_layout(graph, prog="dot")

        xy = (
            np.array([positions[i] for i in graph], dtype=float)
            / config.POINTS_PER_LAYOUT_UNIT
        )
        xy -= xy.min(axis=0)
        span = np.ptp(xy, axis=0)
        height = round(
            np.clip(
                config.HEIGHT_REFERENCE_WIDTH
                * (span[1] + config.SPAN_PADDING)
                / (span[0] + config.SPAN_PADDING)
                + config.HEIGHT_PADDING,
                *config.HEIGHT_LIMITS,
            )
        )

        figure = go.Figure()
        line_x, line_y, hover_x, hover_y, hover_text = [], [], [], [], []
        annotations = []

        for i, j, marks, hover in edges:
            start, end = xy[i], xy[j]
            line_x.extend([start[0], end[0], None])
            line_y.extend([start[1], end[1], None])

            for target, source, mark in ((j, i, marks[0]), (i, j, marks[1])):
                if mark == 1:
                    unit = xy[target] - xy[source]
                    unit /= np.linalg.norm(unit)
                    clearance = float(node_sizes[target] / 2 + config.ARROW_PADDING)
                    offset = unit * (
                        clearance
                        + max(
                            config.ARROW_MIN_LENGTH,
                            config.ARROW_WIDTH_FACTOR * edge_style.width,
                        )
                    )

                    annotations.append(
                        {
                            "x": xy[target, 0],
                            "y": xy[target, 1],
                            "ax": -offset[0],
                            "ay": offset[1],
                            "xref": "x",
                            "yref": "y",
                            "axref": "pixel",
                            "ayref": "pixel",
                            "text": "",
                            "showarrow": True,
                            "arrowhead": config.ARROW_HEAD,
                            "arrowsize": config.ARROW_SIZE,
                            "arrowwidth": edge_style.width,
                            "arrowcolor": edge_style.color,
                            "standoff": clearance,
                        }
                    )

            count = max(
                config.HOVER_MIN_POINTS,
                int(
                    np.linalg.norm(end - start)
                    * config.PIXELS_PER_LAYOUT_UNIT
                    / config.HOVER_POINT_SPACING
                ),
            )
            points = start + np.linspace(*config.HOVER_FRACTIONS, count)[:, None] * (
                end - start
            )
            hover_x.extend(points[:, 0])
            hover_y.extend(points[:, 1])
            hover_text.extend([hover] * count)

        figure.add_trace(
            go.Scatter(
                x=line_x,
                y=line_y,
                line=edge_style,
                mode="lines",
                hoverinfo="skip",
            )
        )
        figure.add_trace(
            go.Scatter(
                x=hover_x,
                y=hover_y,
                text=hover_text,
                mode="markers",
                marker={"size": config.HOVER_MARKER_SIZE, "color": "rgba(0,0,0,0)"},
                hovertemplate="%{text}<extra></extra>",
            )
        )
        figure.add_trace(
            go.Scatter(
                x=xy[:, 0],
                y=xy[:, 1],
                text=labels,
                textfont=label_style,
                marker=node_style,
                mode="markers+text",
                textposition="middle center",
                hoverinfo="skip",
            )
        )
        figure.update_layout(config.DEFAULT_STYLES["layout"])
        figure.update_layout(
            title=title,
            height=height,
            annotations=annotations,
            autosize=True,
            showlegend=False,
            hovermode="closest",
            xaxis={
                "visible": False,
                "range": [-config.AXIS_PADDING, span[0] + config.AXIS_PADDING],
            },
            yaxis={
                "visible": False,
                "range": [-config.AXIS_PADDING, span[1] + config.AXIS_PADDING],
                "scaleanchor": "x",
                "scaleratio": 1,
            },
        )
        figure.update_layout(styles.get("layout", {}))

        figure.show()
        return figure

    @staticmethod
    def _validate(endpoints, weights, labels):
        endpoints = np.asarray(endpoints)
        if (
            endpoints.ndim != 2
            or endpoints.shape[0] != endpoints.shape[1]
            or not len(endpoints)
        ):
            raise ValueError("endpoints must be a nonempty square matrix")
        if not np.isin(endpoints, (-1, 0, 1)).all() or np.any(np.diag(endpoints)):
            raise ValueError(
                "endpoints must contain only -1, 0, 1, with a zero diagonal"
            )
        if not np.array_equal(endpoints != 0, endpoints.T != 0):
            raise ValueError("Every edge must have a nonzero mark at both endpoints")
        if weights is not None:
            weights = np.asarray(weights, dtype=float)
            if weights.shape != endpoints.shape:
                raise ValueError("weights must have the same shape as endpoints")
        labels = (
            [config.LABEL_TEMPLATE.format(i + 1) for i in range(len(endpoints))]
            if labels is None
            else list(labels)
        )
        if len(labels) != len(endpoints):
            raise ValueError("labels must have one entry per node")
        return endpoints, weights, [str(label) for label in labels]
