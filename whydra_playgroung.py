"""Compare PC-stable and RAI-stable on two gCastle linear Gaussian SCMs.

Both methods receive exactly the same sample for each graph. Metrics use the
true CPDAG, not the arbitrary generating DAG. cpdag_pair_errors is Whydra's
SHD: one error per unordered node pair with any endpoint disagreement.
This is a single-sample demonstration, not a robustness benchmark.
"""

from time import perf_counter

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from whydra import StandalonePCStable, StandaloneRAIStable
from whydra.evaluation.graph_utils import default_node_names
from whydra.evaluation.metrics import (
    compute_metrics_from_dag_and_result,
    dag_adj_to_cpdag_endpoint_matrix,
    result_to_endpoint_matrix,
)

from gcastle_playground import generate_examples


def compare_methods(n_samples=1000, alpha=0.05, seed=6839):
    """Return a metric table and endpoint matrices for two graphs/two methods."""
    examples = generate_examples(n_samples=n_samples, seed=seed)
    graph_names = ("Erdos-Renyi: sparse", "Scale-free")
    methods = {"PC-stable": StandalonePCStable, "RAI-stable": StandaloneRAIStable}
    rows = []
    comparisons = {}

    for name in graph_names:
        case = examples[name]
        adjacency = case["adjacency"]
        node_names = default_node_names(adjacency.shape[0])
        true_cpdag = dag_adj_to_cpdag_endpoint_matrix(adjacency)
        comparisons[name] = {
            "True DAG": adjacency - adjacency.T,
            "True CPDAG": true_cpdag,
        }
        true_skeleton = (adjacency != 0) | (adjacency.T != 0)
        upper = np.triu_indices_from(adjacency, k=1)

        for method_name, algorithm_class in methods.items():
            algorithm = algorithm_class(
                alpha=alpha,
                indep_test="fisherz",
                n_jobs=1,
                verbose=False,
                show_progress=False,
            )
            start = perf_counter()
            estimate = algorithm.run(case["samples"])
            seconds = perf_counter() - start

            if [node.get_name() for node in estimate.get_nodes()] != node_names:
                raise ValueError("Graph node order does not match sample columns")
            endpoints = result_to_endpoint_matrix(estimate, node_names)
            comparisons[name][method_name] = endpoints
            metrics = compute_metrics_from_dag_and_result(
                adjacency, endpoints, is_pag=False
            )
            estimated_skeleton = (endpoints != 0) | (endpoints.T != 0)
            rows.append(
                {
                    "graph": name,
                    "method": method_name,
                    "true_edges": int(adjacency.sum()),
                    "estimated_edges": metrics["n_edges"],
                    "missing_edges": int(np.count_nonzero(
                        (true_skeleton & ~estimated_skeleton)[upper]
                    )),
                    "extra_edges": int(np.count_nonzero(
                        (~true_skeleton & estimated_skeleton)[upper]
                    )),
                    "skeleton_precision": metrics["adj_precision"],
                    "skeleton_recall": metrics["adj_recall"],
                    "skeleton_f1": metrics["adj_f1"],
                    "arrow_f1": (
                        metrics["arrow_f1"] if np.any(true_cpdag == 1) else np.nan
                    ),
                    "cpdag_pair_errors": metrics["SHD"],
                    "seconds": seconds,
                }
            )

    return pd.DataFrame(rows), comparisons


def draw_endpoint_graph(endpoints, positions, axis):
    """Draw Whydra endpoints: M[i,j] is the mark at node j on edge i--j."""
    graph = nx.DiGraph()
    graph.add_nodes_from(range(endpoints.shape[0]))
    directed, undirected, bidirected = [], [], []
    for i, j in zip(*np.triu_indices_from(endpoints, k=1), strict=True):
        marks = (int(endpoints[i, j]), int(endpoints[j, i]))
        if marks == (1, -1):
            directed.append((i, j))
        elif marks == (-1, 1):
            directed.append((j, i))
        elif marks == (-1, -1):
            undirected.append((i, j))
        elif marks == (1, 1):
            bidirected.append((i, j))
        elif marks != (0, 0):
            raise ValueError(f"Unsupported endpoints: {marks}")

    nx.draw_networkx_nodes(
        graph, positions, ax=axis, node_color="#dbeafe", node_size=360
    )
    nx.draw_networkx_labels(
        graph,
        positions,
        ax=axis,
        labels={node: f"X{node + 1}" for node in graph},
        font_size=8,
    )
    for edges, arrows, style, arrowstyle in (
        (directed, True, "solid", "-|>"),
        (undirected, False, "dashed", "-"),
        (bidirected, True, "solid", "<->"),
    ):
        if edges:
            arrow_options = (
                {"arrowstyle": arrowstyle, "arrowsize": 13} if arrows else {}
            )
            nx.draw_networkx_edges(
                graph,
                positions,
                ax=axis,
                edgelist=edges,
                arrows=arrows,
                style=style,
                node_size=360,
                edge_color="#475569",
                **arrow_options,
            )
    axis.margins(0.15)
    axis.set_axis_off()


def plot_comparison(comparisons, results):
    """Use the same circular node positions in all panels of each case."""
    figure, axes = plt.subplots(
        len(comparisons), 4, figsize=(17, 8), squeeze=False, layout="constrained"
    )
    for row, (name, graphs) in enumerate(comparisons.items()):
        positions = nx.circular_layout(range(graphs["True DAG"].shape[0]))
        for axis, (label, endpoints) in zip(axes[row], graphs.items(), strict=True):
            draw_endpoint_graph(endpoints, positions, axis)
            title = label
            if label not in ("True DAG", "True CPDAG"):
                metrics = results.loc[
                    (results["graph"] == name) & (results["method"] == label)
                ].iloc[0]
                title += (
                    f"\nSkeleton F1={metrics['skeleton_f1']:.2f}; "
                    f"pair errors={metrics['cpdag_pair_errors']:.0f}"
                )
            axis.set_title(f"{name}\n{title}", fontsize=10)

    figure.suptitle(
        "True structures and Whydra estimates\n"
        "Dashed lines: undirected edges; arrows: directed edges",
        fontsize=13,
    )
    return figure


if __name__ == "__main__":
    results, comparisons = compare_methods()
    figure = plot_comparison(comparisons, results)
    plt.show()