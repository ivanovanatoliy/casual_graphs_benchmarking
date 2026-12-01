"""Tests exercise figure data without opening a browser."""

import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np
import plotly.graph_objects as go

import graph_visualizer_config as config
from graph_visualizer import GraphVisualizer


class GraphVisualizerTests(unittest.TestCase):
    def setUp(self):
        display = patch.object(go.Figure, "show")
        self.display = display.start()
        self.addCleanup(display.stop)
        self.viewer = GraphVisualizer()
        self.endpoints = np.zeros((5, 5), dtype=int)
        for i, j, marks in (
            (0, 1, (1, -1)),
            (1, 2, (-1, 1)),
            (0, 2, (-1, -1)),
            (1, 3, (1, 1)),
        ):
            self.endpoints[i, j], self.endpoints[j, i] = marks
        self.weights = np.zeros((5, 5))
        self.weights[0, 1] = 0.725
        self.weights[2, 1] = -1.375
        self.weights[0, 2] = 0.25
        self.weights[1, 3] = 0.125

    def test_only_one_public_method(self):
        public = [name for name in GraphVisualizer.__dict__ if not name.startswith("_")]
        self.assertEqual(public, ["show"])

    def test_show_returns_figure_and_keeps_isolated_nodes(self):
        figure = self.viewer.show(self.endpoints)
        self.assertIsInstance(figure, go.Figure)
        self.display.assert_called_once()
        self.assertEqual(list(figure.data[-1].text), ["X1", "X2", "X3", "X4", "X5"])
        self.assertEqual(len(figure.layout.annotations), 4)

    def test_arrowheads_point_to_correct_nodes(self):
        figure = self.viewer.show(self.endpoints)
        positions = np.column_stack((figure.data[-1].x, figure.data[-1].y))
        targets = [
            int(np.argmin(np.linalg.norm(positions - [arrow.x, arrow.y], axis=1)))
            for arrow in figure.layout.annotations
        ]
        self.assertEqual(sorted(targets), [1, 1, 1, 3])

    def test_weights_appear_only_in_hover(self):
        figure = self.viewer.show(self.endpoints, weights=self.weights)
        hover = set(figure.data[1].text)
        self.assertIn("X1 → X2<br>Weight: +0.725", hover)
        self.assertIn("X2 ← X3<br>Weight: -1.375", hover)
        self.assertIn("X1 — X3<br>Weight: +0.25", hover)
        self.assertIn("X2 ↔ X4<br>Weight: +0.125", hover)
        self.assertEqual(figure.data[1].mode, "markers")
        self.assertTrue(all(arrow.text == "" for arrow in figure.layout.annotations))

    def test_weights_do_not_change_layout_or_edge_style(self):
        weighted = self.viewer.show(self.endpoints, weights=self.weights)
        unweighted = self.viewer.show(self.endpoints)
        np.testing.assert_array_equal(weighted.data[-1].x, unweighted.data[-1].x)
        np.testing.assert_array_equal(weighted.data[-1].y, unweighted.data[-1].y)
        self.assertEqual(weighted.data[0].line, unweighted.data[0].line)
        self.assertTrue(all("Weight:" not in text for text in unweighted.data[1].text))

    def test_labels_and_edgeless_graph(self):
        figure = self.viewer.show(np.zeros((2, 2)), labels=["A", "B"])
        self.assertEqual(list(figure.data[-1].text), ["A", "B"])
        self.assertFalse(figure.layout.annotations)

    def test_styles_apply_to_nodes_edges_labels_and_layout(self):
        styles = {
            "nodes": {"size": 48, "color": "#fde68a", "line": {"width": 2}},
            "edges": {"color": "#be123c", "width": 3, "dash": "dot"},
            "labels": {"size": 15, "family": "monospace"},
            "layout": {"height": 600, "paper_bgcolor": "#f8fafc"},
        }
        figure = self.viewer.show(self.endpoints, styles=styles)
        self.assertEqual(figure.data[-1].marker.size, 48)
        self.assertEqual(figure.data[-1].marker.color, "#fde68a")
        self.assertEqual(figure.data[-1].marker.line.color, "#94a3b8")
        self.assertEqual(figure.data[-1].textfont.family, "monospace")
        self.assertEqual(figure.data[0].line.dash, "dot")
        self.assertEqual(figure.layout.height, 600)
        self.assertEqual(figure.layout.paper_bgcolor, "#f8fafc")
        for arrow in figure.layout.annotations:
            self.assertEqual(arrow.arrowwidth, 3)
            self.assertEqual(arrow.arrowcolor, "#be123c")
            self.assertEqual(arrow.standoff, 27)

    def test_styles_do_not_leak_to_next_call(self):
        self.viewer.show(self.endpoints, styles={"nodes": {"size": 60}})
        figure = self.viewer.show(self.endpoints)
        self.assertEqual(figure.data[-1].marker.size, 36)
        self.assertTrue(
            all(arrow.standoff == 21 for arrow in figure.layout.annotations)
        )

    def test_styles_do_not_mutate_defaults(self):
        defaults = deepcopy(config.DEFAULT_STYLES)
        self.viewer.show(
            self.endpoints,
            styles={"nodes": {"line": {"width": 4}}, "layout": {"margin": {"t": 90}}},
        )
        self.assertEqual(config.DEFAULT_STYLES, defaults)

    def test_invalid_dimensions_and_encoding(self):
        for endpoints, options in (
            (np.zeros((2, 3)), {}),
            (np.array([[0, 1], [0, 0]]), {}),
            (self.endpoints, {"weights": np.zeros((2, 2))}),
            (self.endpoints, {"labels": ["A"]}),
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.viewer.show(endpoints, **options)


if __name__ == "__main__":
    unittest.main()
