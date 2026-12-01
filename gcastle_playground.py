"""Generate DAGs and repeated linear Gaussian samples with unmodified gCastle.

Requires gcastle, numpy, networkx and matplotlib. Run as a Python script.
For every case, weights[i, j] is the direct coefficient of Xi -> Xj:
X = X @ weights + noise. The noise_scale parameter is a standard deviation.
Edge-count parameters control generation; actual edge counts can differ.
"""

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from castle.datasets import DAG, IIDSimulation
from castle.datasets.simulator import set_random_seed


def generate_examples(
    n_samples: int = 1000,
    seed: int = 6839,
) -> dict[str, dict[str, np.ndarray]]:
    """Generate four 12-node SCMs, each with two independent sample draws."""
    graph_specs = (
        ("Erdos-Renyi: sparse", DAG.erdos_renyi, {"n_edges": 12}),
        ("Erdos-Renyi: denser", DAG.erdos_renyi, {"n_edges": 30}),
        ("Scale-free", DAG.scale_free, {"n_edges": 24}),
        (
            "Bipartite",
            DAG.bipartite,
            {"n_edges": 20, "split_ratio": 0.4},
        ),
    )
    examples = {}

    for index, (name, generator, graph_params) in enumerate(graph_specs):
        graph_seed = seed + 10 * index
        weights = np.asarray(
            generator(
                n_nodes=12,
                weight_range=(0.5, 1.5),
                seed=graph_seed,
                **graph_params,
            ),
            dtype=float,
        )
        adjacency = (weights != 0).astype(int)
        graph = nx.from_numpy_array(adjacency, create_using=nx.DiGraph)
        if not nx.is_directed_acyclic_graph(graph):
            raise ValueError(f"Generated graph is not acyclic: {name}")

        samples = []
        for sample_seed in (graph_seed + 1, graph_seed + 2):
            set_random_seed(sample_seed)
            sample = np.asarray(
                IIDSimulation(
                    W=weights,
                    n=n_samples,
                    method="linear",
                    sem_type="gauss",
                    noise_scale=1.0,
                ).X,
                dtype=float,
            )
            if sample.shape != (n_samples, 12) or not np.isfinite(sample).all():
                raise ValueError(f"Invalid generated sample: {name}")
            samples.append(sample)

        examples[name] = {
            "weights": weights,
            "adjacency": adjacency,
            "samples": samples[0],
            "replicate": samples[1],
        }

    return examples


def plot_graphs(examples: dict[str, dict[str, np.ndarray]]):
    """Draw the true DAGs; node labels match sample-column indices."""
    figure, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
    for axis, (name, case) in zip(axes.flat, examples.items(), strict=True):
        graph = nx.from_numpy_array(case["adjacency"], create_using=nx.DiGraph)
        positions = nx.spring_layout(graph, seed=9157, k=1.2, iterations=250)
        nx.draw_networkx(
            graph,
            pos=positions,
            ax=axis,
            labels={node: f"X{node}" for node in graph},
            node_color="#dbeafe",
            node_size=650,
            edge_color="#475569",
            arrowsize=16,
            font_size=9,
            connectionstyle="arc3,rad=0.06",
        )
        axis.set_title(
            f"{name}\n{graph.number_of_nodes()} nodes, "
            f"{graph.number_of_edges()} edges"
        )
        axis.set_axis_off()

    figure.suptitle("gCastle: true DAGs for linear Gaussian SEMs", fontsize=15)
    return figure


if __name__ == "__main__":
    examples = generate_examples()
    figure = plot_graphs(examples)
    plt.show()
