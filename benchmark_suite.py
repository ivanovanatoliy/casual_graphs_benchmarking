"""Generation descriptions, Whydra adapters, and tabular benchmark results."""

import hashlib
import json
from dataclasses import dataclass, field
from importlib.metadata import version
from itertools import product
from pathlib import Path

import pandas as pd
import whydra
from whydra import create_standalone_algorithm


def _key(description):
    encoded = json.dumps(
        description, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(encoded.encode()).hexdigest()


def _seed(description):
    return int(_key(description), 16) % 10000 + 1


@dataclass(frozen=True)
class Suite:
    """A grid of linear Gaussian SCMs, shared across the requested sample sizes.

    Scalar dimensions are accepted as well as tuples. Names and grid order do
    not affect identities or seeds. Replicates are independent draws, not slices
    of one larger sample. Edge counts remain gCastle targets, not guarantees.
    """

    name: str = "pilot"
    n_nodes: tuple[int, ...] = (20,)
    mean_parents: tuple[float, ...] = (2.0,)
    sample_sizes: tuple[int, ...] = (200, 1000)
    n_systems: int = 2
    n_replicates: int = 3
    weight_range: tuple[float, float] = (0.5, 1.5)
    noise_scale: float = 1.0
    seed: int = 7481

    def __post_init__(self):
        for name in ("n_nodes", "mean_parents", "sample_sizes"):
            values = getattr(self, name)
            if isinstance(values, (int, float)):
                values = (values,)
            cast = float if name == "mean_parents" else int
            object.__setattr__(self, name, tuple(cast(value) for value in values))
        object.__setattr__(
            self, "weight_range", tuple(float(value) for value in self.weight_range)
        )
        object.__setattr__(self, "noise_scale", float(self.noise_scale))
        self._validate()

    def _validate(self):
        dimensions = (self.n_nodes, self.mean_parents, self.sample_sizes)
        if any(not values or len(set(values)) != len(values) for values in dimensions):
            raise ValueError(
                "Suite dimensions must be nonempty and contain no duplicates"
            )
        if min(self.n_nodes) < 2 or min(self.sample_sizes) < 2:
            raise ValueError("At least two nodes and observations are required")
        if self.n_systems < 1 or self.n_replicates < 1 or self.noise_scale <= 0:
            raise ValueError("System/replicate counts and noise scale must be positive")
        if any(
            not 0 <= parents <= (nodes - 1) / 2
            for nodes, parents in product(self.n_nodes, self.mean_parents)
        ):
            raise ValueError("Target mean parent count exceeds the DAG edge bound")
        if (
            len(self.weight_range) != 2
            or not 0 < self.weight_range[0] <= self.weight_range[1]
        ):
            raise ValueError("Expected a positive ordered coefficient-magnitude range")

    def cases(self, generator):
        """Expand the grid into stable atomic generation descriptions."""
        cases = []
        for nodes, parents, system in product(
            self.n_nodes, self.mean_parents, range(1, self.n_systems + 1)
        ):
            graph_seed = (
                _seed(
                    {
                        "seed": self.seed,
                        "nodes": nodes,
                        "parents": parents,
                        "weights": self.weight_range,
                    }
                )
                + system
                - 2
            ) % 10000 + 1
            system_spec = {
                "generator": generator,
                "n_nodes": nodes,
                "mean_parents": parents,
                "weight_range": self.weight_range,
                "graph_seed": graph_seed,
            }
            system_key = _key(system_spec)
            for n_samples, replicate in product(
                self.sample_sizes, range(1, self.n_replicates + 1)
            ):
                sample_seed = (
                    _seed(
                        {
                            "seed": self.seed,
                            "system": system_key,
                            "n": n_samples,
                            "noise": self.noise_scale,
                        }
                    )
                    + replicate
                    - 2
                ) % 10000 + 1
                sample_spec = {
                    "system_key": system_key,
                    "n_samples": n_samples,
                    "noise_scale": self.noise_scale,
                    "sample_seed": sample_seed,
                }
                sample_key = _key(sample_spec)
                cases.append(
                    {
                        "system_id": f"s{system:02d}",
                        "system_key": system_key,
                        "sample_id": f"p{nodes}_k{parents:g}_n{n_samples}_s{system:02d}_r{replicate:02d}",
                        "sample_key": sample_key,
                        "n_nodes": nodes,
                        "mean_parents": parents,
                        "n_samples": n_samples,
                        "replicate": replicate,
                        "weight_min": self.weight_range[0],
                        "weight_max": self.weight_range[1],
                        "noise_scale": self.noise_scale,
                        "graph_seed": graph_seed,
                        "sample_seed": sample_seed,
                        "algorithm_seed": _seed({"algorithm": sample_key}),
                        "system_spec": system_spec,
                        "sample_spec": sample_spec,
                    }
                )
        return cases


@dataclass(frozen=True)
class WhydraMethod:
    """A fresh Whydra instance per task, with an explicit, serializable identity.

    Other adapters may implement the same ``run(data)`` / ``cache_spec()`` pair.
    Include every behavior-changing option and revision in their cache spec.
    Adapters must be picklable when running in multiple processes.
    """

    algorithm: str
    parameters: dict = field(default_factory=dict)

    def options(self):
        return {
            "alpha": 0.05,
            "indep_test": "fisherz",
            "n_jobs": 1,
            "verbose": False,
            "show_progress": True,
            **self.parameters,
        }

    def cache_spec(self):
        source = hashlib.sha256()
        root = Path(whydra.__file__).parent
        for path in sorted(root.rglob("*.py")):
            source.update(path.relative_to(root).as_posix().encode())
            source.update(path.read_bytes())
        return {
            "adapter": "WhydraMethod-v1",
            "algorithm": self.algorithm,
            "parameters": self.options(),
            "version": version("whydra"),
            "source_hash": source.hexdigest(),
        }

    def run(self, data):
        return create_standalone_algorithm(self.algorithm, **self.options()).run(data)


CONDITION_COLUMNS = (
    "n_nodes",
    "mean_parents",
    "n_samples",
    "weight_min",
    "weight_max",
    "noise_scale",
)
DEFAULT_METRICS = (
    "missing_edges",
    "extra_edges",
    "skeleton_precision",
    "skeleton_recall",
    "skeleton_f1",
)


@dataclass(repr=False)
class BenchmarkResults:
    """Raw rows plus explicit, condition-preserving 2-D summaries.

    Means/stds describe successful attempts only; counts retain failures.
    Standard deviations are descriptive, not confidence intervals. Repeated
    samples from one SCM are not treated as independent SCMs for inference.
    """

    data: pd.DataFrame
    csv_path: Path | None = None

    def __post_init__(self):
        for metric in DEFAULT_METRICS:
            if metric not in self.data:
                self.data[metric] = float("nan")
        if "cached" not in self.data:
            self.data["cached"] = False

    def __repr__(self):
        return repr(self.data)

    def _repr_html_(self):
        return self.data._repr_html_()

    @classmethod
    def from_csv(cls, path):
        data = pd.read_csv(path).fillna({"error": "", "graph_path": ""})
        if "cached" not in data:
            data["cached"] = False
        return cls(data, Path(path))

    def filter(self, **conditions):
        data = self.data
        for column, value in conditions.items():
            values = value if isinstance(value, (list, tuple, set)) else [value]
            data = data.loc[data[column].isin(values)]
        return BenchmarkResults(data.copy(), self.csv_path)

    def summary(self, by=None, *, metrics=DEFAULT_METRICS, statistics=("mean", "std")):
        varying = [
            name
            for name in ("method", *CONDITION_COLUMNS)
            if name in self.data and self.data[name].nunique(dropna=False) > 1
        ]
        if by is None:
            by = ["method", *[name for name in varying if name != "method"]]
        else:
            by = [by] if isinstance(by, str) else list(by)
        if not by:
            raise ValueError("Choose at least one grouping column")
        omitted = set(varying) - set(by)
        if omitted:
            raise ValueError(
                f"Filter or group by varying conditions: {', '.join(sorted(omitted))}"
            )
        metrics = [metrics] if isinstance(metrics, str) else list(metrics)
        statistics = [statistics] if isinstance(statistics, str) else list(statistics)
        counts = (
            self.data.assign(
                successful=self.data["status"].eq("ok"),
                failed=self.data["status"].ne("ok"),
            )
            .groupby(by, dropna=False)
            .agg(
                runs=("status", "size"),
                successful=("successful", "sum"),
                failed=("failed", "sum"),
                cached=("cached", "sum"),
            )
        )
        good = self.data.loc[self.data["status"].eq("ok")]
        values = good.groupby(by, dropna=False)[metrics].agg(statistics)
        values.columns = [
            f"{metric}_{statistic}" for metric, statistic in values.columns
        ]
        return counts.join(values).reset_index()

    def pivot(
        self,
        *,
        index="method",
        columns="n_samples",
        metric="skeleton_f1",
        statistic="mean",
    ):
        index = [index] if isinstance(index, str) else list(index)
        columns = [columns] if isinstance(columns, str) else list(columns)
        summary = self.summary(
            by=list(dict.fromkeys(index + columns)),
            metrics=[metric],
            statistics=[statistic],
        )
        return summary.pivot(
            index=index, columns=columns, values=f"{metric}_{statistic}"
        )
