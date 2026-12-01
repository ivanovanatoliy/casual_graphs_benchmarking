"""Tests for synthetic benchmark preparation, scoring, and checkpointing."""

import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import benchmark

SMALL_CONFIG = replace(
    benchmark.BenchmarkConfig(),
    n_nodes=5,
    mean_parents=1,
    sample_sizes=(25, 40),
    n_systems=2,
    n_replicates=2,
    seed=317,
)


class SkeletonMetricsTests(unittest.TestCase):
    def test_counts_unordered_edges_ignoring_orientation_and_circles(self):
        adjacency = np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]])
        endpoints = np.array([[0, 1, 2], [-1, 0, 1], [2, -1, 0]])

        metrics = benchmark.skeleton_metrics(adjacency, endpoints)

        self.assertEqual(
            metrics,
            {
                "true_edges": 2,
                "estimated_edges": 3,
                "correct_edges": 2,
                "missing_edges": 0,
                "extra_edges": 1,
                "skeleton_precision": 2 / 3,
                "skeleton_recall": 1.0,
                "skeleton_f1": 0.8,
            },
        )

    def test_precision_recall_and_f1_empty_cases(self):
        one_edge = np.array([[0, 1], [0, 0]])
        empty = np.zeros((2, 2), dtype=int)

        missing = benchmark.skeleton_metrics(one_edge, empty)
        both_empty = benchmark.skeleton_metrics(empty, empty)

        self.assertTrue(np.isnan(missing["skeleton_precision"]))
        self.assertEqual(missing["skeleton_recall"], 0.0)
        self.assertEqual(missing["skeleton_f1"], 0.0)
        self.assertTrue(np.isnan(both_empty["skeleton_precision"]))
        self.assertTrue(np.isnan(both_empty["skeleton_recall"]))
        self.assertTrue(np.isnan(both_empty["skeleton_f1"]))

    def test_rejects_malformed_endpoint_matrices(self):
        adjacency = np.zeros((2, 2), dtype=int)
        for endpoints in (
            np.zeros((2, 3), dtype=int),
            np.array([[1, 0], [0, 0]]),
            np.array([[0, 3], [3, 0]]),
            np.array([[0, 1], [0, 0]]),
        ):
            with self.subTest(endpoints=endpoints), self.assertRaises(ValueError):
                benchmark.skeleton_metrics(adjacency, endpoints)


class PrepareDataTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory(
            dir=os.environ.get("PA_SCRATCH_DIR")
        )
        self.addCleanup(self.temporary_directory.cleanup)
        self.root = Path(self.temporary_directory.name)

    def test_preparation_is_reproducible_and_preserves_generated_systems(self):
        first_dir, second_dir = self.root / "first", self.root / "second"
        first = benchmark.prepare_data(first_dir, SMALL_CONFIG)
        second = benchmark.prepare_data(second_dir, SMALL_CONFIG)

        self.assertEqual(first["config"], second["config"])
        self.assertEqual(first["systems"], second["systems"])
        self.assertEqual(len(first["datasets"]), 8)
        self.assertEqual(len({row["sample_seed"] for row in first["datasets"]}), 8)
        self.assertEqual(len({row["algorithm_seed"] for row in first["datasets"]}), 8)
        self.assertTrue((first_dir / "manifest.json").is_file())
        self.assertEqual(
            json.loads((first_dir / "manifest.json").read_text())["config"],
            json.loads(json.dumps(first["config"])),
        )

        for left, right in zip(first["systems"], second["systems"]):
            with (
                np.load(first_dir / left["system_path"]) as saved_left,
                np.load(second_dir / right["system_path"]) as saved_right,
            ):
                np.testing.assert_array_equal(
                    saved_left["weights"], saved_right["weights"]
                )
                np.testing.assert_array_equal(
                    saved_left["adjacency"], saved_right["adjacency"]
                )
                self.assertEqual(left["true_edges"], int(saved_left["adjacency"].sum()))

        by_system = {}
        samples = []
        for dataset in first["datasets"]:
            sample = np.load(first_dir / dataset["sample_path"])
            np.testing.assert_array_equal(
                sample, np.load(second_dir / dataset["sample_path"])
            )
            samples.append(sample)
            self.assertEqual(sample.shape, (dataset["n_samples"], SMALL_CONFIG.n_nodes))
            by_system.setdefault(dataset["system_id"], set()).add(dataset["n_samples"])
        self.assertTrue(all(sizes == {25, 40} for sizes in by_system.values()))
        self.assertFalse(np.array_equal(samples[0], samples[1]))

        fewer_samples = benchmark.prepare_data(
            self.root / "fewer",
            replace(SMALL_CONFIG, sample_sizes=(25,), n_replicates=1),
        )
        self.assertEqual(first["systems"], fewer_samples["systems"])
        for system in first["systems"]:
            with (
                np.load(first_dir / system["system_path"]) as original,
                np.load(self.root / "fewer" / system["system_path"]) as reduced,
            ):
                np.testing.assert_array_equal(original["weights"], reduced["weights"])

        with self.assertRaises(FileExistsError):
            benchmark.prepare_data(first_dir, SMALL_CONFIG)


class RunBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory(
            dir=os.environ.get("PA_SCRATCH_DIR")
        )
        self.addCleanup(self.temporary_directory.cleanup)
        self.root = Path(self.temporary_directory.name) / "run"
        self.inputs = []

    def test_runs_every_method_and_checkpoints_errors_without_input_mutation(self):
        test = self

        class Node:
            def __init__(self, name):
                self.name = name

            def get_name(self):
                return self.name

        class Estimate:
            def get_nodes(self):
                return [Node(name) for name in benchmark.default_node_names(5)]

        class MutatingAlgorithm:
            def run(self, sample):
                test.inputs.append(sample.copy())
                sample[:] = np.nan
                return Estimate()

        class FailingAlgorithm:
            def run(self, sample):
                test.inputs.append(sample.copy())
                sample[:] = np.nan
                raise RuntimeError("deliberate run failure")

        def factory(method, **_parameters):
            if method == "mutator":
                return MutatingAlgorithm()
            if method == "run_failure":
                return FailingAlgorithm()
            if method == "constructor_failure":
                raise ValueError("deliberate constructor failure")
            raise AssertionError(method)

        endpoints = np.zeros((5, 5), dtype=int)
        endpoints[0, 1] = endpoints[1, 0] = -1
        with (
            patch.object(
                benchmark,
                "available_standalone_algorithms",
                return_value=["mutator", "run_failure", "constructor_failure"],
            ),
            patch.object(benchmark, "create_standalone_algorithm", side_effect=factory),
            patch.object(
                benchmark, "result_to_endpoint_matrix", return_value=endpoints
            ),
            self.assertLogs(benchmark.logger, level="ERROR"),
        ):
            results = benchmark.run_benchmark(
                self.root, SMALL_CONFIG, workers=1, progress=False
            )

        self.assertEqual(len(results), 24)
        self.assertEqual(
            set(results["method"]), {"mutator", "run_failure", "constructor_failure"}
        )
        self.assertEqual((results["status"] == "ok").sum(), 8)
        self.assertEqual((results["status"] == "error").sum(), 16)
        self.assertTrue(
            results.loc[results["method"] == "mutator", "graph_path"].ne("").all()
        )
        self.assertTrue(
            results.loc[results["method"] != "mutator", "graph_path"].eq("").all()
        )
        self.assertTrue(
            results.loc[results["method"] == "run_failure", "error"]
            .str.contains("RuntimeError")
            .all()
        )
        self.assertTrue(
            results.loc[results["method"] == "constructor_failure", "error"]
            .str.contains("ValueError")
            .all()
        )

        expected = [
            np.load(self.root / row["sample_path"])
            for row in json.loads((self.root / "manifest.json").read_text())["datasets"]
        ]
        self.assertEqual(len(self.inputs), 16)
        for sample in self.inputs:
            self.assertTrue(any(np.array_equal(sample, data) for data in expected))
        for data in expected:
            self.assertEqual(
                sum(np.array_equal(sample, data) for sample in self.inputs), 2
            )

        saved = pd.read_csv(self.root / "results.csv")
        self.assertEqual(len(saved), 24)
        self.assertTrue((results["workers"] == 1).all())
        self.assertTrue((saved["workers"] == 1).all())
        progress = json.loads((self.root / "progress.json").read_text())
        self.assertEqual(progress["total"], 24)
        self.assertEqual(progress["completed"], 24)
        self.assertEqual(progress["active"], [])
        self.assertTrue(
            all((self.root / path).is_file() for path in results["log_path"])
        )
        self.assertTrue(
            all(
                (self.root / path).is_file()
                for path in results.loc[results["status"] == "ok", "graph_path"]
            )
        )
        for row in results.loc[results["status"] == "error"].to_dict("records"):
            self.assertIn(row["error"], (self.root / row["log_path"]).read_text())

    def test_resume_runs_only_missing_attempts_without_regenerating_data(self):
        config = replace(SMALL_CONFIG, sample_sizes=(4,), n_systems=1, n_replicates=3)
        run_calls = []

        class Node:
            def __init__(self, name):
                self.name = name

            def get_name(self):
                return self.name

        class Estimate:
            def get_nodes(self):
                return [Node(name) for name in benchmark.default_node_names(5)]

        class Algorithm:
            def run(self, sample):
                replicate = int(sample[0, 0])
                run_calls.append(replicate)
                if replicate == 2:
                    raise RuntimeError("deliberate saved failure")
                return Estimate()

        def write_fake_data(output_dir, prepared_config):
            root = Path(output_dir)
            root.mkdir()
            for name in ("systems", "samples", "graphs", "logs"):
                (root / name).mkdir()
            np.savez(
                root / "systems/s01.npz",
                weights=np.zeros((5, 5)),
                adjacency=np.zeros((5, 5), dtype=int),
            )
            datasets = []
            for replicate in range(1, 4):
                sample_path = f"samples/d{replicate:02d}.npy"
                np.save(root / sample_path, np.full((4, 5), replicate, dtype=float))
                datasets.append(
                    {
                        "sample_id": f"d{replicate:02d}",
                        "system_id": "s01",
                        "n_samples": 4,
                        "replicate": replicate,
                        "sample_seed": replicate,
                        "algorithm_seed": replicate + 10,
                        "sample_path": sample_path,
                    }
                )
            manifest = {
                "config": {
                    key: list(value) if isinstance(value, tuple) else value
                    for key, value in prepared_config.__dict__.items()
                },
                "algorithms": ["fake"],
                "algorithm_parameters": {
                    "alpha": prepared_config.alpha,
                    "indep_test": "fisherz",
                    "n_jobs": 1,
                    "verbose": False,
                    "show_progress": False,
                },
                "systems": [
                    {
                        "system_id": "s01",
                        "system_path": "systems/s01.npz",
                        "true_edges": 0,
                    }
                ],
                "datasets": datasets,
                "planned_runs": 3,
            }
            (root / "manifest.json").write_text(json.dumps(manifest))
            return manifest

        endpoints = np.zeros((5, 5), dtype=int)
        with (
            patch.object(
                benchmark, "create_standalone_algorithm", return_value=Algorithm()
            ),
            patch.object(
                benchmark, "result_to_endpoint_matrix", return_value=endpoints
            ),
            self.assertLogs(benchmark.logger, level="ERROR"),
            patch.object(benchmark, "prepare_data", side_effect=write_fake_data),
        ):
            initial = benchmark.run_benchmark(
                self.root, config, workers=1, progress=False
            )

        self.assertEqual(run_calls, [1, 2, 3])
        self.assertEqual(initial["status"].tolist(), ["ok", "error", "ok"])
        samples_before = {
            path.name: np.load(path).copy()
            for path in (self.root / "samples").glob("*.npy")
        }
        system_before = np.load(self.root / "systems/s01.npz")["adjacency"].copy()
        graph_before = np.load(self.root / "graphs/d01_fake.npy").copy()

        checkpoint = pd.read_csv(self.root / "results.csv")
        checkpoint = checkpoint.loc[checkpoint["sample_id"] != "d03"]
        checkpoint.to_csv(self.root / "results.csv", index=False)
        (self.root / "attempts/d03_fake.json").unlink()
        run_calls.clear()

        with (
            patch.object(
                benchmark, "create_standalone_algorithm", return_value=Algorithm()
            ),
            patch.object(
                benchmark, "result_to_endpoint_matrix", return_value=endpoints
            ),
            patch.object(benchmark, "prepare_data") as regenerate,
        ):
            resumed = benchmark.run_benchmark(
                self.root, config, workers=1, progress=False, resume=True
            )
            regenerate.assert_not_called()

        self.assertEqual(run_calls, [3])
        self.assertEqual(len(resumed), 3)
        self.assertEqual(len(resumed.drop_duplicates(["sample_id", "method"])), 3)
        self.assertEqual(
            resumed.loc[resumed["sample_id"] == "d02", "status"].item(), "error"
        )
        for name, sample in samples_before.items():
            np.testing.assert_array_equal(np.load(self.root / "samples" / name), sample)
        np.testing.assert_array_equal(
            np.load(self.root / "systems/s01.npz")["adjacency"], system_before
        )
        np.testing.assert_array_equal(
            np.load(self.root / "graphs/d01_fake.npy"), graph_before
        )

        with self.assertRaisesRegex(ValueError, "saved experimental configuration"):
            benchmark.run_benchmark(
                self.root,
                replace(config, seed=config.seed + 1),
                workers=1,
                progress=False,
                resume=True,
            )

    def test_rejects_invalid_worker_and_nested_parallelism(self):
        with self.assertRaisesRegex(ValueError, "workers must be positive"):
            benchmark.run_benchmark(self.root, workers=0, progress=False)

        manifest = {"algorithm_parameters": {"n_jobs": 2}}
        with (
            patch.object(benchmark, "prepare_data", return_value=manifest),
            self.assertRaisesRegex(ValueError, "n_jobs=1"),
        ):
            benchmark.run_benchmark(
                self.root,
                replace(SMALL_CONFIG, n_jobs=2),
                workers=2,
                progress=False,
            )

    def test_checkpoint_exposes_each_worker_and_native_phase_progress(self):
        self.root.mkdir()
        (self.root / "progress").mkdir()
        (self.root / "logs").mkdir()
        tasks = []
        for slot, method in ((1, "PC"), (2, "FCI")):
            run_id = f"sample_{method}"
            task = {
                "sample_id": "sample",
                "method": method,
                "worker_slot": slot,
                "log_path": f"logs/{run_id}.log",
            }
            benchmark._write_json(
                self.root / "progress" / f"{run_id}.json",
                {"stage": "running", "worker_pid": 8000 + slot},
            )
            (self.root / task["log_path"]).write_text("\rDepth=2: 40%|####      | 8/20")
            tasks.append((task, benchmark.perf_counter()))
        status = benchmark._checkpoint(self.root, [{}, {}], 10, tasks)
        self.assertEqual(status["remaining"], 8)
        self.assertEqual([item["worker_slot"] for item in status["active"]], [1, 2])
        self.assertTrue(
            all("40%" in item["native_progress"] for item in status["active"])
        )


if __name__ == "__main__":
    unittest.main()
