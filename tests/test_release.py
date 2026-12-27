"""Integration tests requiring the Zenodo core bundle (data/, models/, paper/inputs/)."""

from __future__ import annotations

import json
import os
import unittest

import numpy as np

from doscope.data import DATA, ROOT, split
from experiments.aggregate import completion, matrices, tables
from experiments.benchmark import BenchmarkSuite, evaluate_heavy_benign, evaluate_main
from experiments.verify import verify

HAS_CORE_BUNDLE = (DATA / "observations.parquet").is_file() and (
    ROOT / "paper/inputs/classification.csv"
).is_file()
STRICT_TESTS = os.environ.get("DOSCOPE_STRICT_TESTS") == "1"


class ReleaseIntegration(unittest.TestCase):
    def setUp(self):
        if not HAS_CORE_BUNDLE:
            msg = (
                "Zenodo core bundle not unpacked (see DATA.md, "
                "DOI: 10.5281/zenodo.25655955)."
            )
            if STRICT_TESTS:
                self.fail(f"DOSCOPE_STRICT_TESTS=1 forbids skipping: {msg}")
            self.skipTest(msg)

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
        c77 = completion(all78=False)
        self.assertEqual(tuple(round(v, 2) for v in c77.values()), (24.31, 31.97, 35.62, 46.42))
        if (ROOT / "paper/inputs/completion-all78.csv").is_file():
            c78 = completion(all78=True)
            self.assertEqual(tuple(round(v, 2) for v in c78.values()), (24.34, 31.95, 35.63, 46.40))
            self.assertEqual(completion(), c78)
        else:
            self.assertEqual(completion(), c77)
        w, f = matrices()
        self.assertEqual([f"{z:.2f}" for z in w[0]], ["98.54", "99.86", "99.79"])
        self.assertAlmostEqual(f[6, 6], f[:6, :6].mean())
        np.testing.assert_allclose(f[:6, 6], f[:6, :6].mean(1))

    def test_benchmark_harness_api(self):
        suite = BenchmarkSuite()

        def uniform_baseline(train_idx, eval_idx):
            return np.full((len(eval_idx), 3), [0.5, 0.25, 0.25], dtype=np.float64)

        res = suite.run_main(uniform_baseline)
        self.assertIn("macro_f1", res["metrics"])
        self.assertEqual(res["operating_point"]["benign_calibration_support"], 876)
        heavy = suite.run_heavy_benign(uniform_baseline)
        self.assertEqual(set(heavy), {"H_RATE", "H_BURST", "H_CONTEXT", "H_MIXED", "Overall"})
        wf = suite.run_workflow_transfer(uniform_baseline)
        self.assertEqual(wf.shape, (3, 3))
        np.testing.assert_allclose(wf, 50.0, rtol=0, atol=1e-12)
        fam = suite.run_family_transfer(uniform_baseline)
        self.assertEqual(fam.shape, (7, 7))
        np.testing.assert_allclose(fam, 50.0, rtol=0, atol=1e-12)

    def test_benchmark_harness_rejects_invalid_inputs(self):
        suite = BenchmarkSuite()

        def make_bad_last_row(bad_row):
            def fn(train_idx, eval_idx):
                p = np.full((len(eval_idx), 3), [0.5, 0.25, 0.25], dtype=np.float64)
                p[-1] = bad_row
                return p

            return fn

        bad_rows = [
            [0.0, 5.0, 3.0],
            [-0.1, 0.6, 0.5],
            [np.nan, 0.5, 0.5],
            [np.inf, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ]
        for bad_row in bad_rows:
            fn = make_bad_last_row(bad_row)
            with self.subTest(bad_row=bad_row):
                with self.assertRaises(ValueError):
                    suite.run_main(fn)
                with self.assertRaises(ValueError):
                    suite.run_heavy_benign(fn)
                with self.assertRaises(ValueError):
                    suite.run_workflow_transfer(fn)
                with self.assertRaises(ValueError):
                    suite.run_family_transfer(fn)

        def extra_row(train_idx, eval_idx):
            return np.full((len(eval_idx) + 1, 3), [0.5, 0.25, 0.25], dtype=np.float64)

        def fewer_rows(train_idx, eval_idx):
            return np.full((len(eval_idx) - 1, 3), [0.5, 0.25, 0.25], dtype=np.float64)

        def two_cols(train_idx, eval_idx):
            return np.full((len(eval_idx), 2), [0.5, 0.5], dtype=np.float64)

        for fn in (extra_row, fewer_rows, two_cols):
            with self.assertRaises(ValueError):
                suite.run_main(fn)
            with self.assertRaises(ValueError):
                suite.run_heavy_benign(fn)
            with self.assertRaises(ValueError):
                suite.run_workflow_transfer(fn)
            with self.assertRaises(ValueError):
                suite.run_family_transfer(fn)

        # Direct standalone evaluator checks
        cal_ok = np.full((len(split("calibration")), 3), [0.5, 0.25, 0.25], dtype=np.float64)
        test_bad = np.full((len(split("test")), 3), [0.5, 0.25, 0.25], dtype=np.float64)
        test_bad[-1] = [0.0, 5.0, 3.0]
        with self.assertRaises(ValueError):
            evaluate_main(cal_ok, test_bad)
        with self.assertRaises(ValueError):
            evaluate_main(cal_ok, np.full((len(split("test")), 3), [0.5, 0.25, 0.25]), alpha=0.0)
        with self.assertRaises(ValueError):
            evaluate_heavy_benign(
                np.full((2394, 3), [0.5, 0.25, 0.25]),
                np.vstack([np.full((227, 3), [0.5, 0.25, 0.25]), [[0.0, 5.0, 3.0]]]),
            )

    def test_negative_corruption_checks(self):
        import shutil
        import subprocess
        import sys
        import tempfile
        from pathlib import Path

        # Build a lightweight disposable copy of core files and prove verify() rejects corruptions.
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            shutil.copy2(ROOT / "SHA256SUMS", troot / "SHA256SUMS")
            for sub in ("data", "models", "paper/inputs"):
                shutil.copytree(ROOT / sub, troot / sub)

            env = dict(os.environ, DOSCOPE_ROOT=str(troot))
            ok = subprocess.run(
                [sys.executable, "-m", "doscope", "verify"],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(ok.returncode, 0, msg=ok.stderr)

            # 1. Corrupting one input file (deleting a seed row from classification.csv) must fail.
            cls_path = troot / "paper/inputs/classification.csv"
            orig_cls = cls_path.read_bytes()
            lines = orig_cls.decode("utf-8").splitlines()
            cls_path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
            bad_seed = subprocess.run(
                [sys.executable, "-m", "doscope", "verify"],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad_seed.returncode, 0)
            cls_path.write_bytes(orig_cls)

            # 2. Removing a required core file must fail cleanly.
            win_path = troot / "data/windows.parquet"
            orig_win = win_path.read_bytes()
            win_path.unlink()
            bad_missing = subprocess.run(
                [sys.executable, "-m", "doscope", "verify"],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad_missing.returncode, 0)
            win_path.write_bytes(orig_win)


if __name__ == "__main__":
    unittest.main()
