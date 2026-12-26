"""Integration tests requiring the Zenodo core bundle (data/, models/, paper/inputs/)."""

from __future__ import annotations

import json
import unittest

import numpy as np

from doscope.data import DATA, ROOT
from experiments.aggregate import completion, matrices, tables
from experiments.benchmark import BenchmarkSuite
from experiments.verify import verify

HAS_CORE_BUNDLE = (DATA / "observations.parquet").is_file() and (
    ROOT / "paper/inputs/classification.csv"
).is_file()


@unittest.skipUnless(
    HAS_CORE_BUNDLE,
    "Zenodo core bundle not unpacked (see DATA_ACCESS.md, DOI: 10.5281/zenodo.25655955).",
)
class ReleaseIntegration(unittest.TestCase):
    def test_contract_and_manifest(self):
        verify()
        manifest = json.loads((DATA / "manifest.json").read_text())
        self.assertEqual(manifest["revision"], "DoScope-Bench-1.0.0")

    def test_outputs(self):
        data = tables()
        self.assertEqual(list(data), ["IV", "V", "VI", "VII", "VIII"])
        self.assertEqual([len(x) - 1 for x in data.values()], [11, 5, 11, 8, 5])
        self.assertEqual(data["IV"][-1][1:], ["99.69", "98.52", "1.23", "95.73", "96.52", "92.14"])
        self.assertEqual(data["VI"][-1][-1], "1.93")
        self.assertEqual(data["VIII"][1][1:], ["199.96", "99.40", "100.00", "6.55"])
        self.assertEqual(len(completion()), 4)
        w, f = matrices()
        self.assertEqual([f"{z:.2f}" for z in w[0]], ["98.54", "99.86", "99.79"])
        self.assertAlmostEqual(f[6, 6], f[:6, :6].mean())
        np.testing.assert_allclose(f[:6, 6], f[:6, :6].mean(1))

    def test_benchmark_harness_api(self):
        suite = BenchmarkSuite()

        def uniform_baseline(train_idx, eval_idx):
            probs = np.full((len(eval_idx), 3), [0.5, 0.25, 0.25], dtype=np.float64)
            return probs

        res = suite.run_main(uniform_baseline)
        self.assertIn("macro_f1", res["metrics"])
        self.assertEqual(res["operating_point"]["benign_calibration_support"], 876)
        heavy = suite.run_heavy_benign(uniform_baseline)
        self.assertEqual(set(heavy), {"H_RATE", "H_BURST", "H_CONTEXT", "H_MIXED", "Overall"})


if __name__ == "__main__":
    unittest.main()
