"""Paired, fully synthetic Whydra pilot; report skeleton metrics, not orientations.

Each SCM (graph and coefficients) is reused across sample sizes. All methods
receive copies of the same independent sample. Results are checkpointed after
every attempt; failures remain in the table. Other algorithm options retain
their installed defaults, so this is not a tuning or parallel-speed benchmark.
"""

import argparse
import inspect
import json
import logging
import multiprocessing
import os
import platform
import re
import traceback
import warnings
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import networkx as nx
import numpy as np
import pandas as pd
from castle.datasets import DAG, IIDSimulation
from castle.datasets.simulator import set_random_seed
from threadpoolctl import threadpool_limits
from tqdm import tqdm
from whydra import available_standalone_algorithms, create_standalone_algorithm
from whydra.evaluation.graph_utils import default_node_names
from whydra.evaluation.metrics import result_to_endpoint_matrix

from benchmark_suite import BenchmarkResults, Suite, WhydraMethod, _key

logger = logging.getLogger(__name__)


def _write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def _save_results(root, rows):
    temporary = root / "results.csv.tmp"
    pd.DataFrame(rows).sort_values("run_index").to_csv(temporary, index=False)
    temporary.replace(root / "results.csv")


@dataclass(frozen=True)
class BenchmarkConfig:
    """The experimental conditions shared by every implementation."""

    n_nodes: int = 20
    mean_parents: float = 2.0
    sample_sizes: tuple[int, ...] = (200, 1000)
    n_systems: int = 2
    n_replicates: int = 3
    weight_range: tuple[float, float] = (0.5, 1.5)
    noise_scale: float = 1.0
    alpha: float = 0.05
    n_jobs: int = 1
    seed: int = 7481


def prepare_data(output_dir, config=None):
    """Save fixed SCMs, independent samples and their reproducibility manifest.

    The output directory must not exist: an earlier experiment is never replaced.
    gCastle's edge-count argument is a target, not an exact edge count.
    """
    config = config or BenchmarkConfig()
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=False)
    for name in ("systems", "samples", "graphs", "logs", "progress", "attempts"):
        (root / name).mkdir()

    rng = np.random.default_rng(config.seed)
    seeds = iter(int(seed) for seed in rng.permutation(10000) + 1)
    graph_seeds = [next(seeds) for _ in range(config.n_systems)]
    manifest = {
        "config": asdict(config),
        "started_at": datetime.now(UTC).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "versions": {
            name: version(name)
            for name in (
                "whydra",
                "gcastle",
                "numpy",
                "scipy",
                "networkx",
                "pandas",
                "joblib",
            )
        },
        "algorithms": available_standalone_algorithms(),
        "algorithm_parameters": {
            "alpha": config.alpha,
            "indep_test": "fisherz",
            "n_jobs": config.n_jobs,
            "verbose": False,
            "show_progress": False,
        },
        "generator": "gcastle.DAG.erdos_renyi; linear Gaussian IIDSimulation",
        "endpoint_convention": "M[i,j] marks node j: absent=0, tail=-1, arrow=1, circle=2",
        "systems": [],
        "datasets": [],
    }
    for system_index, graph_seed in enumerate(graph_seeds):
        system_id = f"s{system_index + 1:02d}"
        weights = np.asarray(
            DAG.erdos_renyi(
                n_nodes=config.n_nodes,
                n_edges=round(config.n_nodes * config.mean_parents),
                weight_range=config.weight_range,
                seed=graph_seed,
            ),
            dtype=float,
        )
        adjacency = (weights != 0).astype(int)
        if not nx.is_directed_acyclic_graph(
            nx.from_numpy_array(adjacency, create_using=nx.DiGraph)
        ):
            raise ValueError("Generated system is not a DAG")
        system_path = f"systems/{system_id}.npz"
        np.savez(root / system_path, weights=weights, adjacency=adjacency)
        true_edges = int(adjacency.sum())
        manifest["systems"].append(
            {
                "system_id": system_id,
                "graph_seed": graph_seed,
                "system_path": system_path,
                "true_edges": true_edges,
                "actual_mean_parents": true_edges / config.n_nodes,
                "density": true_edges / (config.n_nodes * (config.n_nodes - 1) / 2),
            }
        )
        for n_samples in config.sample_sizes:
            for replicate in range(1, config.n_replicates + 1):
                sample_seed, algorithm_seed = next(seeds), next(seeds)
                sample_id = f"n{n_samples}_{system_id}_r{replicate:02d}"
                set_random_seed(sample_seed)
                sample = np.asarray(
                    IIDSimulation(
                        W=weights,
                        n=n_samples,
                        method="linear",
                        sem_type="gauss",
                        noise_scale=config.noise_scale,
                    ).X,
                    dtype=float,
                )
                if (
                    sample.shape != (n_samples, config.n_nodes)
                    or not np.isfinite(sample).all()
                ):
                    raise ValueError(f"Invalid generated sample: {sample_id}")
                sample_path = f"samples/{sample_id}.npy"
                np.save(root / sample_path, sample)
                manifest["datasets"].append(
                    {
                        "sample_id": sample_id,
                        "system_id": system_id,
                        "n_samples": n_samples,
                        "replicate": replicate,
                        "sample_seed": sample_seed,
                        "algorithm_seed": algorithm_seed,
                        "sample_path": sample_path,
                    }
                )
    manifest["planned_runs"] = len(manifest["datasets"]) * len(manifest["algorithms"])
    (root / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def skeleton_metrics(adjacency, endpoints):
    """Count unordered pairs, ignoring directions and PAG circle marks.

    Precision/recall are NaN when their denominator is zero. F1 is zero for
    disjoint nonempty skeletons, and NaN if both skeletons are empty.
    """
    adjacency, endpoints = np.asarray(adjacency), np.asarray(endpoints)
    if (
        adjacency.ndim != 2
        or adjacency.shape[0] != adjacency.shape[1]
        or endpoints.shape != adjacency.shape
        or np.any(np.diag(endpoints))
        or not np.isin(endpoints, (-1, 0, 1, 2)).all()
        or not np.array_equal(endpoints != 0, endpoints.T != 0)
    ):
        raise ValueError(
            "Expected matching square adjacency and valid endpoint matrices"
        )
    upper = np.triu_indices_from(adjacency, k=1)
    truth = ((adjacency != 0) | (adjacency.T != 0))[upper]
    estimate = (endpoints != 0)[upper]
    true_edges, estimated_edges = int(truth.sum()), int(estimate.sum())
    correct = int(np.count_nonzero(truth & estimate))
    return {
        "true_edges": true_edges,
        "estimated_edges": estimated_edges,
        "correct_edges": correct,
        "missing_edges": true_edges - correct,
        "extra_edges": estimated_edges - correct,
        "skeleton_precision": correct / estimated_edges if estimated_edges else np.nan,
        "skeleton_recall": correct / true_edges if true_edges else np.nan,
        "skeleton_f1": 2 * correct / (true_edges + estimated_edges)
        if true_edges + estimated_edges
        else np.nan,
    }


def _tasks(manifest):
    """Build a reproducible task order, independent of worker completion order."""
    systems = {system["system_id"]: system for system in manifest["systems"]}
    tasks = []
    for dataset in manifest["datasets"]:
        system = systems[dataset["system_id"]]
        order = np.random.default_rng(dataset["algorithm_seed"]).permutation(
            manifest["algorithms"]
        )
        for method in order.tolist():
            run_id = f"{dataset['sample_id']}_{method}"
            tasks.append(
                {
                    **system,
                    **dataset,
                    "method": method,
                    "run_index": len(tasks) + 1,
                    "n_nodes": manifest["config"]["n_nodes"],
                    **manifest["algorithm_parameters"],
                    "status": "error",
                    "seconds": np.nan,
                    "error": "",
                    "graph_path": "",
                    "log_path": f"logs/{run_id}.log",
                }
            )
    return tasks


def _run_id(task):
    return task.get("cache_key", f"{task['sample_id']}_{task['method']}")


def _run_one(root, task, method=None):
    """Run in an isolated process; only the coordinator writes the results table."""
    root, row = Path(root), dict(task)
    row["worker_pid"] = os.getpid()
    run_id = _run_id(row)

    def state(stage):
        _write_json(
            root / "progress" / f"{run_id}.json",
            {"stage": stage, "worker_pid": os.getpid()},
        )

    state("loading")
    with (
        (root / row["log_path"]).open("w", encoding="utf-8", buffering=1) as log,
        redirect_stdout(log),
        redirect_stderr(log),
        warnings.catch_warnings(),
        threadpool_limits(limits=1),
    ):
        warnings.simplefilter("always")
        try:
            with np.load(root / row["system_path"]) as saved:
                adjacency = saved["adjacency"]
            sample = np.load(root / row["sample_path"])
            set_random_seed(row["algorithm_seed"])
            if method is None:
                parameters = {
                    key: row[key]
                    for key in (
                        "alpha",
                        "indep_test",
                        "n_jobs",
                        "verbose",
                        "show_progress",
                    )
                }
                parameters["show_progress"] = True
                algorithm = create_standalone_algorithm(row["method"], **parameters)
            else:
                algorithm = method
            state("running")
            start = perf_counter()
            try:
                estimate = algorithm.run(sample)
            finally:
                row["seconds"] = perf_counter() - start
            state("scoring")
            node_names = default_node_names(row["n_nodes"])
            if (
                not isinstance(estimate, np.ndarray)
                and [node.get_name() for node in estimate.get_nodes()] != node_names
            ):
                raise ValueError("Graph node order does not match sample columns")
            endpoints = result_to_endpoint_matrix(estimate, node_names)
            graph_path = row.get("graph_output_path", f"graphs/{run_id}.npy")
            np.save(root / graph_path, endpoints)
            row["graph_path"] = graph_path
            row.update(skeleton_metrics(adjacency, endpoints))
            row["status"] = "ok"
        except Exception as error:
            row["error"] = f"{type(error).__name__}: {error}"
            traceback.print_exc(file=log)
            logger.exception("Run failed: %s", run_id)
    state(row["status"])
    _write_json(root / "attempts" / f"{run_id}.json", row)
    if row.get("cache_result_path"):
        _write_json(Path(row["cache_result_path"]), row)
    return row


def _checkpoint(root, rows, total, active):
    """Expose heartbeat and active tasks even while no algorithm has finished."""
    running = []
    for task, started in active:
        run_id = _run_id(task)
        state_path = root / "progress" / f"{run_id}.json"
        state = (
            json.loads(state_path.read_text())
            if state_path.exists()
            else {"stage": "starting"}
        )
        native = ""
        log_path = root / task["log_path"]
        if log_path.exists():
            with log_path.open("rb") as log:
                log.seek(0, 2)
                log.seek(max(0, log.tell() - 4096))
                lines = re.sub(
                    r"\x1b\[[0-9;]*[A-Za-z]",
                    "",
                    log.read().decode("utf-8", errors="replace"),
                ).splitlines()
            native = next(
                (line.strip() for line in reversed(lines) if line.strip()), ""
            )
        running.append(
            {
                "worker_slot": task.get("worker_slot", 1),
                "sample_id": task["sample_id"],
                "method": task["method"],
                "elapsed_seconds": round(perf_counter() - started, 1),
                "native_progress": native[-120:],
                **state,
            }
        )
    status = {
        "updated_at": datetime.now(UTC).isoformat(),
        "completed": len(rows),
        "total": total,
        "remaining": total - len(rows),
        "active": running,
    }
    _write_json(root / "progress.json", status)
    return status


def run_benchmark(output_dir, config=None, *, workers=4, progress=True, resume=False):
    """Run the pilot with live progress and up to ``workers`` isolated processes.

    ``seconds`` times only ``algorithm.run``; simultaneous tasks share resources,
    so these are not isolated runtime measurements. Each task limits BLAS to one
    thread. Resume uses saved data/settings and skips all recorded attempts,
    including errors. Ctrl+C stops owned workers; saved results remain usable.
    """
    if workers < 1:
        raise ValueError("workers must be positive")
    root = Path(output_dir)
    if resume:
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if (
            config is not None
            and json.loads(json.dumps(asdict(config))) != manifest["config"]
        ):
            raise ValueError("Resume must use the saved experimental configuration")
    else:
        manifest = prepare_data(root, config)
    if workers > 1 and manifest["algorithm_parameters"]["n_jobs"] != 1:
        raise ValueError("Use n_jobs=1 when parallelizing independent benchmark tasks")
    for name in ("progress", "attempts"):
        (root / name).mkdir(exist_ok=True)

    rows = []
    if resume and (root / "results.csv").exists():
        rows = (
            pd.read_csv(root / "results.csv")
            .fillna({"error": "", "graph_path": ""})
            .to_dict("records")
        )
        for row in rows:
            row.setdefault("workers", 1)
    if resume:
        recovered = {(row["sample_id"], row["method"]): row for row in rows}
        for path in (root / "attempts").glob("*.json"):
            row = json.loads(path.read_text(encoding="utf-8"))
            recovered[(row["sample_id"], row["method"])] = row
        rows = list(recovered.values())
    return _execute_tasks(
        root, manifest, _tasks(manifest), rows, workers=workers, progress=progress
    )


def _execute_tasks(root, manifest, tasks, rows, *, workers, progress, methods=None):
    """Shared coordinator for the legacy pilot and the class-based cache."""
    completed = {(row["sample_id"], row["method"]) for row in rows}
    todo = iter(
        {**task, "workers": workers}
        for task in tasks
        if (task["sample_id"], task["method"]) not in completed
    )
    execution = {
        "started_at": datetime.now(UTC).isoformat(),
        "workers": workers,
        "blas_threads": 1,
        "completed_before": len(rows),
    }
    manifest.setdefault("executions", []).append(execution)
    manifest.pop("finished_at", None)
    _write_json(root / "manifest.json", manifest)
    total = manifest["planned_runs"]

    def save(row, bar):
        rows.append(row)
        _save_results(root, rows)
        bar.update(1)

    with ExitStack() as display:
        bar = display.enter_context(
            tqdm(
                total=total,
                initial=len(rows),
                desc="Whydra",
                unit="run",
                disable=not progress,
                position=0,
                dynamic_ncols=True,
            )
        )
        worker_bars = [
            display.enter_context(
                tqdm(
                    desc=f"Worker {slot + 1}",
                    position=slot + 1,
                    total=None,
                    bar_format="{desc}: {postfix}",
                    disable=not progress,
                    leave=False,
                    dynamic_ncols=True,
                )
            )
            for slot in range(workers)
        ]

        def refresh(active):
            status = _checkpoint(root, rows, total, active)
            bar.set_postfix_str(f"remaining={status['remaining']}")
            by_slot = {item["worker_slot"]: item for item in status["active"]}
            for slot, worker_bar in enumerate(worker_bars, 1):
                item = by_slot.get(slot)
                if item is None:
                    worker_bar.set_postfix_str("idle")
                else:
                    worker_bar.set_postfix_str(
                        f"PID={item.get('worker_pid', '?')} {item['sample_id']} {item['method']} | "
                        f"{item['stage']} {item['elapsed_seconds']:.0f}s | "
                        f"phase: {item['native_progress'] or 'no internal progress reported'}"
                    )

        if workers == 1 and not progress:
            for task in todo:
                task["worker_slot"] = 1
                refresh([(task, perf_counter())])
                method = methods[task["method"]] if methods is not None else None
                save(_run_one(root, task, method), bar)
        else:
            executor = ProcessPoolExecutor(
                max_workers=workers, mp_context=multiprocessing.get_context("spawn")
            )
            pending = {}
            try:
                while True:
                    while len(pending) < workers:
                        task = next(todo, None)
                        if task is None:
                            break
                        occupied = {item[0]["worker_slot"] for item in pending.values()}
                        task["worker_slot"] = next(
                            slot
                            for slot in range(1, workers + 1)
                            if slot not in occupied
                        )
                        run_id = _run_id(task)
                        _write_json(
                            root / "progress" / f"{run_id}.json", {"stage": "starting"}
                        )
                        method = (
                            methods[task["method"]] if methods is not None else None
                        )
                        future = executor.submit(_run_one, root, task, method)
                        pending[future] = (task, perf_counter())
                    refresh(pending.values())
                    if not pending:
                        break
                    done, _ = wait(pending, timeout=1, return_when=FIRST_COMPLETED)
                    for future in done:
                        pending.pop(future)
                        save(future.result(), bar)
            except BaseException:
                executor.terminate_workers()
                _checkpoint(root, rows, total, [])
                execution["interrupted_at"] = datetime.now(UTC).isoformat()
                _write_json(root / "manifest.json", manifest)
                raise
            else:
                executor.shutdown(wait=True)
    _checkpoint(root, rows, total, [])
    _save_results(root, rows)
    execution["finished_at"] = datetime.now(UTC).isoformat()
    manifest["finished_at"] = datetime.now(UTC).isoformat()
    manifest["successful_runs"] = sum(row["status"] == "ok" for row in rows)
    _write_json(root / "manifest.json", manifest)
    return pd.DataFrame(rows).sort_values("run_index").reset_index(drop=True)


class Benchmark:
    """Generate Suite data and reuse atomic method results across suite runs.

    Methods map caller-chosen IDs to picklable adapters implementing ``run(data)``
    and ``cache_spec()``; WhydraMethod supplies the usual adapter. Completed
    successes are reusable; failed attempts are recorded but retried next time.
    The old functional pilot and its files are not migrated or modified.
    """

    def __init__(
        self, storage_dir="benchmark_results/shared", *, workers=4, progress=True
    ):
        if workers < 1:
            raise ValueError("workers must be positive")
        self.storage_dir = Path(storage_dir).resolve()
        self.workers = workers
        self.progress = progress
        for name in ("cache/systems", "cache/samples", "cache/results", "runs"):
            (self.storage_dir / name).mkdir(parents=True, exist_ok=True)

    def _generator_spec(self):
        return {
            "model": "erdos_renyi-linear-gauss-v1",
            "versions": {
                name: version(name)
                for name in ("gcastle", "numpy", "networkx", "scipy")
            },
            "source_hash": _key(
                [inspect.getsource(DAG), inspect.getsource(IIDSimulation)]
            ),
        }

    def _prepare_case(self, case):
        system_path = self.storage_dir / "cache/systems" / f"{case['system_key']}.npz"
        sample_path = self.storage_dir / "cache/samples" / f"{case['sample_key']}.npy"
        if not system_path.exists():
            spec = case["system_spec"]
            weights = np.asarray(
                DAG.erdos_renyi(
                    n_nodes=spec["n_nodes"],
                    n_edges=round(spec["n_nodes"] * spec["mean_parents"]),
                    weight_range=tuple(spec["weight_range"]),
                    seed=spec["graph_seed"],
                ),
                dtype=float,
            )
            adjacency = (weights != 0).astype(int)
            if not nx.is_directed_acyclic_graph(
                nx.from_numpy_array(adjacency, create_using=nx.DiGraph)
            ):
                raise ValueError("Generated system is not a DAG")
            temporary = system_path.with_suffix(".tmp")
            with temporary.open("wb") as output:
                np.savez(output, weights=weights, adjacency=adjacency)
            temporary.replace(system_path)
        with np.load(system_path) as system:
            weights, adjacency = system["weights"], system["adjacency"]
        if not sample_path.exists():
            set_random_seed(case["sample_seed"])
            sample = np.asarray(
                IIDSimulation(
                    W=weights,
                    n=case["n_samples"],
                    method="linear",
                    sem_type="gauss",
                    noise_scale=case["noise_scale"],
                ).X,
                dtype=float,
            )
            if (
                sample.shape != (case["n_samples"], case["n_nodes"])
                or not np.isfinite(sample).all()
            ):
                raise ValueError("Invalid generated sample")
            temporary = sample_path.with_suffix(".tmp")
            with temporary.open("wb") as output:
                np.save(output, sample)
            temporary.replace(sample_path)
        true_edges = int(adjacency.sum())
        return {
            **{
                key: value
                for key, value in case.items()
                if key not in ("system_spec", "sample_spec")
            },
            "system_path": str(system_path),
            "sample_path": str(sample_path),
            "true_edges": true_edges,
            "actual_mean_parents": true_edges / case["n_nodes"],
            "density": true_edges / (case["n_nodes"] * (case["n_nodes"] - 1) / 2),
        }

    def run(self, suite: Suite, methods: dict[str, WhydraMethod]):
        """Materialize one suite CSV, reusing successful atomic cache entries."""
        if not methods:
            raise ValueError("Provide at least one method")
        methods = deepcopy(methods)
        specs = {name: method.cache_spec() for name, method in methods.items()}
        for spec in specs.values():
            if self.workers > 1 and spec.get("parameters", {}).get("n_jobs", 1) != 1:
                raise ValueError("Use method n_jobs=1 with multiple benchmark workers")
        cases = suite.cases(self._generator_spec())
        run_id = datetime.now(UTC).strftime("suite_%Y%m%dT%H%M%S%fZ")
        root = self.storage_dir / "runs" / run_id
        root.mkdir()
        for name in ("progress", "attempts"):
            (root / name).mkdir()
        tasks, cached = [], []
        for case in cases:
            data = self._prepare_case(case)
            for name, spec in specs.items():
                cache_key = _key(
                    {
                        "sample": case["sample_key"],
                        "method": name,
                        "spec": spec,
                        "metrics": 1,
                    }
                )
                entry = self.storage_dir / "cache/results" / cache_key
                entry.mkdir(exist_ok=True)
                result_path = entry / "result.json"
                index = len(tasks) + 1
                task = {
                    **data,
                    "method": name,
                    "method_spec": json.dumps(spec, sort_keys=True),
                    "cache_key": cache_key,
                    "cache_result_path": str(result_path),
                    "graph_output_path": str(entry / "endpoints.npy"),
                    "log_path": str(entry / "output.log"),
                    "graph_path": "",
                    "run_index": index,
                    "suite_name": suite.name,
                    "suite_run_id": run_id,
                    "source_run_id": run_id,
                    "cached": False,
                    "status": "error",
                    "seconds": np.nan,
                    "error": "",
                }
                tasks.append(task)
                if result_path.exists():
                    previous = json.loads(result_path.read_text(encoding="utf-8"))
                    if (
                        previous["status"] == "ok"
                        and Path(previous["graph_path"]).is_file()
                    ):
                        cached.append(
                            {
                                **previous,
                                "run_index": index,
                                "suite_name": suite.name,
                                "suite_run_id": run_id,
                                "cached": True,
                            }
                        )
        manifest = {
            "suite": asdict(suite),
            "cases": cases,
            "methods": specs,
            "planned_runs": len(tasks),
            "cached_runs": len(cached),
            "started_at": datetime.now(UTC).isoformat(),
        }
        _write_json(root / "manifest.json", manifest)
        if cached:
            _save_results(root, cached)
        frame = _execute_tasks(
            root,
            manifest,
            tasks,
            cached,
            workers=self.workers,
            progress=self.progress,
            methods=methods,
        )
        return BenchmarkResults(frame, root / "results.csv")

    @staticmethod
    def load_csv(path):
        """Load either a new suite CSV or the original pilot's results CSV."""
        return BenchmarkResults.from_csv(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path, help="Continue this saved run directory")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()
    run_directory = args.resume or (
        Path("benchmark_results") / datetime.now(UTC).strftime("pilot_%Y%m%dT%H%M%S%fZ")
    )
    results = run_benchmark(
        run_directory,
        workers=args.workers,
        progress=not args.no_progress,
        resume=args.resume is not None,
    )
