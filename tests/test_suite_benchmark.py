"""Small tests of suite-independent caching and result views; no full pilot."""

import os
import tempfile
import unittest
from dataclasses import dataclass, replace
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd

from benchmark import Benchmark, Suite


@dataclass
class ExampleMethod:
    revision: int = 1
    fail: bool = False
    calls: ClassVar[int] = 0

    def cache_spec(self):
        return {
            "implementation": "test-method",
            "revision": self.revision,
            "fail": self.fail,
        }

    def run(self, data):
        type(self).calls += 1
        if self.fail:
            raise RuntimeError("deliberate failure")
        endpoints = np.zeros((data.shape[1], data.shape[1]), dtype=int)
        endpoints[0, 1] = endpoints[1, 0] = -1
        data[:] = np.nan
        return endpoints


class SuiteBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(
            dir=os.environ.get("PA_SCRATCH_DIR")
        )
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.benchmark = Benchmark(self.root, workers=1, progress=False)
        self.suite = Suite(
            n_nodes=5,
            mean_parents=1,
            sample_sizes=(30, 50),
            n_systems=1,
            n_replicates=2,
        )
        ExampleMethod.calls = 0

    def test_overlapping_suites_share_data_and_results(self):
        methods = {"Whydra_example": ExampleMethod()}
        first = self.benchmark.run(self.suite, methods)
        self.assertEqual(ExampleMethod.calls, 4)
        self.assertFalse(first.data["cached"].any())
        second = self.benchmark.run(
            replace(self.suite, name="overlap", sample_sizes=(70, 50)), methods
        )
        self.assertEqual(ExampleMethod.calls, 6)
        self.assertEqual(second.data["cached"].sum(), 2)
        self.assertNotEqual(first.csv_path, second.csv_path)
        self.assertTrue(first.csv_path.is_file())
        self.assertTrue(second.csv_path.is_file())
        self.assertEqual(len(list((self.root / "cache/systems").glob("*.npz"))), 1)
        self.assertEqual(len(list((self.root / "cache/samples").glob("*.npy"))), 6)
        left = first.data.loc[first.data["n_samples"].eq(50), "graph_path"].tolist()
        right = second.data.loc[second.data["n_samples"].eq(50), "graph_path"].tolist()
        self.assertEqual(left, right)
        self.assertTrue(
            all(np.isfinite(np.load(path)).all() for path in first.data["sample_path"])
        )
        again = Benchmark(self.root, workers=1, progress=False).run(self.suite, methods)
        self.assertEqual(ExampleMethod.calls, 6)
        self.assertTrue(again.data["cached"].all())

    def test_method_revision_and_generation_changes_invalidate_cache(self):
        suite = replace(self.suite, sample_sizes=(30,), n_replicates=1)
        first = self.benchmark.run(suite, {"method": ExampleMethod()})
        changed = self.benchmark.run(suite, {"method": ExampleMethod(revision=2)})
        noisier = self.benchmark.run(
            replace(suite, noise_scale=2.0), {"method": ExampleMethod()}
        )
        self.assertEqual(ExampleMethod.calls, 3)
        self.assertEqual(
            first.data["sample_key"].item(), changed.data["sample_key"].item()
        )
        self.assertNotEqual(
            first.data["cache_key"].item(), changed.data["cache_key"].item()
        )
        self.assertNotEqual(
            first.data["sample_key"].item(), noisier.data["sample_key"].item()
        )
        self.assertEqual(
            first.data["system_key"].item(), noisier.data["system_key"].item()
        )

    def test_case_identity_ignores_suite_name_order_and_grid_membership(self):
        original = self.suite.cases({"generator": "test"})
        larger = replace(
            self.suite,
            name="larger",
            sample_sizes=(70, 50, 30),
            n_systems=2,
            n_replicates=3,
        ).cases({"generator": "test"})
        indexed = {case["sample_key"]: case for case in larger}
        for case in original:
            self.assertEqual(case, indexed[case["sample_key"]])
        with self.assertRaises(ValueError):
            replace(self.suite, sample_sizes=())

    def test_csv_filter_summary_and_pivot(self):
        result = self.benchmark.run(self.suite, {"method": ExampleMethod()})
        loaded = self.benchmark.load_csv(result.csv_path)
        pd.testing.assert_frame_equal(result.data, loaded.data, check_dtype=False)
        summary = loaded.summary(metrics=["skeleton_f1"])
        self.assertEqual(len(summary), 2)
        self.assertTrue(summary["runs"].eq(2).all())
        self.assertTrue(summary["failed"].eq(0).all())
        self.assertEqual(loaded.pivot().shape, (1, 2))
        self.assertEqual(len(loaded.filter(n_samples=30).summary(by="method")), 1)
        with self.assertRaisesRegex(ValueError, "n_samples"):
            loaded.summary(by="method")

    def test_failures_are_saved_but_not_reused_as_successes(self):
        suite = replace(self.suite, sample_sizes=(30,), n_replicates=1)
        with self.assertLogs("benchmark", level="ERROR"):
            first = self.benchmark.run(suite, {"method": ExampleMethod(fail=True)})
            second = self.benchmark.run(suite, {"method": ExampleMethod(fail=True)})
        self.assertEqual(ExampleMethod.calls, 2)
        self.assertEqual(first.data["status"].item(), "error")
        self.assertFalse(second.data["cached"].item())
        self.assertEqual(first.summary()["failed"].item(), 1)

    def test_method_objects_run_in_spawned_processes(self):
        parallel = Benchmark(self.root, workers=2, progress=False)
        result = parallel.run(self.suite, {"method": ExampleMethod()})
        self.assertTrue(result.data["status"].eq("ok").all())
        self.assertTrue(result.data["workers"].eq(2).all())
        self.assertTrue(result.data["worker_pid"].ne(os.getpid()).all())


if __name__ == "__main__":
    unittest.main()
