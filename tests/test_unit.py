"""Data-free unit and contract tests (runnable without PyTorch or the Zenodo bundle)."""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import unittest

import numpy as np

import doscope
from doscope.data import ROOT
from doscope.gateway import IngressEvents
from doscope.history import replay
from doscope.metrics import (
    apply_calibration,
    calibrate,
    cascade,
    measures,
    validate_alpha,
    validate_probability,
)
from doscope.preprocess import chunks, fitting_weights
from experiments.latency import Cascade
from experiments.wire import reconstruct_http_requests

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_LINUX_GPP = platform.system() == "Linux" and shutil.which("g++") is not None
STRICT_UNIT = os.environ.get("DOSCOPE_STRICT_UNIT_TESTS") == "1" or (
    os.environ.get("DOSCOPE_STRICT_TESTS") == "1"
)


class UnitContracts(unittest.TestCase):
    def test_public_exports(self):
        self.assertEqual(doscope.__version__, "1.0.1")
        self.assertIs(doscope.chunks, chunks)
        self.assertIs(doscope.apply_calibration, apply_calibration)

    def test_no_export_options(self):
        for opt in (
            ["export"],
            ["reproduce", "--predictions"],
            ["evaluate", "--metric", "auprc"],
            ["reproduce", "--output", "new"],
            ["reproduce", "--all"],
            ["verify", "--export"],
            ["evaluate", "--split", "train"],
        ):
            result = subprocess.run(
                [sys.executable, "-m", "doscope", *opt], cwd=ROOT, capture_output=True
            )
            self.assertEqual(result.returncode, 2, f"Expected exit 2 for {opt}")

    def test_history_causality(self):
        base = dict(episode_id="e", service_id="s", principal_id="p")
        rows = [
            dict(base, request_id="a", arrival_ns=10, parse_complete_ns=30),
            dict(base, request_id="b", arrival_ns=30, parse_complete_ns=40),
        ]
        x, _ = replay(rows)
        self.assertEqual(x[0, 0], 0)
        self.assertGreater(x[1, 0], 0)
        self.assertEqual(x[1, 2], 0)
        rows.append(dict(base, request_id="c", arrival_ns=35, parse_complete_ns=90))
        y, _ = replay(rows)
        np.testing.assert_array_equal(x, y[:2])
        self.assertGreater(y[2, 2], 0)

    def test_thresholds_and_cascade(self):
        # Exact boundary equality s == threshold must be classified as Benign (0), strict '>'.
        p = np.array([[0.5, 0.25, 0.25], [0.499999, 0.250001, 0.25], [0.1, 0.2, 0.7]])
        _, d = apply_calibration(p, dict(temperature=1.0, attack_threshold=0.5))
        np.testing.assert_array_equal(d, [0, 1, 2])
        # Exact zero probabilities and normal float rounding are valid.
        p_edge = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0 / 3, 1.0 / 3, 1.0 / 3]])
        q_edge, d_edge = apply_calibration(p_edge, dict(temperature=1.0, attack_threshold=0.5))
        np.testing.assert_array_equal(d_edge, [0, 1, 1])
        self.assertTrue(np.isfinite(q_edge).all())

        cal_rows = [dict(request_class_id=i % 3) for i in range(60)]
        rng = np.random.default_rng(7)
        raw_p = rng.dirichlet([1.0, 1.0, 1.0], size=60)
        point = calibrate(cal_rows, raw_p, alpha=0.05)
        self.assertEqual(point["comparator"], ">")
        self.assertEqual(point["benign_calibration_support"], 20)

        cal = np.full(200, 0.5)
        score = (cal, np.array([0.5, 0.51]))
        np.testing.assert_array_equal(cascade(score, score, np.ones(200, bool)), [0, 2])
        pair = Cascade(bool, bool)
        try:
            for a, b, y in ((0, 0, 0), (1, 0, 1), (0, 1, 2), (1, 1, 2)):
                for mode in ("full", "short", "parallel"):
                    self.assertEqual(pair.predict(b, a, mode), y)
        finally:
            pair.close()

    def test_probability_and_alpha_validation(self):
        good = np.array([[0.8, 0.1, 0.1], [0.2, 0.5, 0.3]], dtype=np.float64)
        cal_point = dict(temperature=1.0, attack_threshold=0.5)
        rows = [dict(request_class_id=0), dict(request_class_id=1)]

        # Reject invalid rows even if placed ONLY in the very last row.
        bad_cases = [
            ("unnormalized_last_row", np.array([[0.8, 0.1, 0.1], [0.0, 5.0, 3.0]])),
            ("negative", np.array([[0.8, 0.1, 0.1], [-0.2, 0.7, 0.5]])),
            ("nan", np.array([[0.8, 0.1, 0.1], [np.nan, 0.5, 0.5]])),
            ("pos_inf", np.array([[0.8, 0.1, 0.1], [np.inf, 0.0, 0.0]])),
            ("neg_inf", np.array([[0.8, 0.1, 0.1], [-np.inf, 0.5, 0.5]])),
            ("all_zeros", np.array([[0.8, 0.1, 0.1], [0.0, 0.0, 0.0]])),
            ("two_columns", np.array([[0.5, 0.5], [0.2, 0.8]])),
            ("four_columns", np.array([[0.25, 0.25, 0.25, 0.25]])),
            ("one_dim", np.array([0.5, 0.25, 0.25])),
            ("empty", np.zeros((0, 3))),
            ("bool_array", np.array([[True, False, False], [False, True, False]])),
        ]
        for name, bad in bad_cases:
            with self.subTest(case=name):
                with self.assertRaises(ValueError):
                    validate_probability(bad)
                with self.assertRaises(ValueError):
                    apply_calibration(bad, cal_point)

        with self.assertRaises(ValueError):
            validate_probability(good, expected_rows=3)
        with self.assertRaises(ValueError):
            validate_probability(good, expected_rows=1)
        with self.assertRaises(ValueError):
            calibrate(rows, np.vstack([good, [[0.5, 0.25, 0.25]]]))
        with self.assertRaises(ValueError):
            measures(np.array([0, 1]), np.array([0, 1]), np.array([[0.8, 0.1, 0.1], [0.0, 5.0, 3.0]]))

        for bad_alpha in (0.0, 1.0, -0.01, 1.5, float("nan"), float("inf"), True, False):
            with self.subTest(alpha=bad_alpha):
                with self.assertRaises(ValueError):
                    validate_alpha(bad_alpha)
                with self.assertRaises(ValueError):
                    calibrate(rows, good, alpha=bad_alpha)

        for bad_cal in (
            dict(temperature=0.0, attack_threshold=0.5),
            dict(temperature=-1.0, attack_threshold=0.5),
            dict(temperature=float("nan"), attack_threshold=0.5),
            dict(temperature=1.0, attack_threshold=-0.1),
            dict(temperature=1.0, attack_threshold=1.1),
            dict(temperature=1.0, attack_threshold=0.5, comparator=">="),
        ):
            with self.subTest(cal=bad_cal):
                with self.assertRaises(ValueError):
                    apply_calibration(good, bad_cal)

    def test_span_and_loss(self):
        for x in ["", "a\n" + "b" * 1300, "x" * 1536, "x" * 20000]:
            self.assertLessEqual(sum(map(len, chunks(x))), 1536)
        weights = fitting_weights(
            [
                dict(prompt_id=p, request_class_id=y)
                for p, y in [("a", 0), ("a", 0), ("b", 0), ("c", 1), ("d", 2)]
            ]
        )
        self.assertAlmostEqual(weights[0] + weights[1], weights[2])
        self.assertAlmostEqual(sum(weights[:3]), weights[3])
        self.assertAlmostEqual(weights[3], weights[4])

    def test_ingress_events_watermark_and_auth(self):
        events = IngressEvents({"tok-a": "u0", "tok-b": "u1"})
        r1 = events.reserve(100, "r1")
        r2 = events.reserve(200, "r2")
        # Authenticate r2 first: watermark stays at 100 because r1 is unresolved.
        events.authenticate(r2, {"authorization": "Bearer tok-b"})
        events.parsed(r2, 250)
        self.assertEqual(events.flush(300), [])
        # Bad credential is rejected and removed from unresolved.
        r3 = events.reserve(150, "r3")
        with self.assertRaises(PermissionError):
            events.authenticate(r3, {"authorization": "Bearer wrong"})
        # Authenticating and parsing r1 lets both r1 and r2 flush in strict causal order.
        events.authenticate(r1, {"authorization": "Bearer tok-a"})
        events.parsed(r1, 180)
        flushed = events.flush(300)
        self.assertEqual([rid for rid, _ in flushed], ["r1", "r2"])

    def test_wire_http_reassembly(self):
        body = json.dumps({"messages": [{"role": "user", "content": "hello"}]}).encode()
        http = (
            b"POST /v1/chat/completions HTTP/1.1\r\n"
            b"Host: 127.0.0.1:18081\r\n"
            b"Content-Length: " + str(len(body)).encode() + b"\r\n"
            b"X-MAPDOS-Request-ID: req-unit-1\r\n\r\n" + body
        )
        mid = len(http) // 2
        pkts = [
            dict(connection_id="c1", seq=1000, unix_s=1.0, packet_id=1, data=http[:mid]),
            dict(connection_id="c1", seq=1000 + mid, unix_s=1.05, packet_id=2, data=http[mid:]),
        ]
        reqs, issues = reconstruct_http_requests(pkts)
        self.assertEqual(issues, [])
        self.assertEqual(len(reqs), 1)
        self.assertEqual(reqs[0]["request_id"], "req-unit-1")
        self.assertEqual(reqs[0]["packet_ids"], [1, 2])
        self.assertEqual(reqs[0]["body"]["messages"][0]["content"], "hello")

    def test_synthetic_walkthrough_script(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "examples/synthetic_walkthrough.py")],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertIn("NOT manuscript performance", result.stdout)
        self.assertIn("2-class subset", result.stdout)

    def test_bounded_training_graphs(self):
        if not HAS_TORCH:
            if STRICT_UNIT:
                self.fail("PyTorch is required when DOSCOPE_STRICT_UNIT_TESTS=1")
            self.skipTest("PyTorch not installed (install with pip install -e '.[model]')")
        import torch

        from doscope.model import DoScope
        from experiments.backbones import Lucid

        for key in ("doscope", "nfstream", "wordbag", "text", "history"):
            net = DoScope(17, key)
            words = torch.tensor([[[1, 4, 0], [0, 0, 0]], [[1, 2, 3], [2, 4, 1]]])
            result = net(words, torch.zeros(2, 19 if key == "nfstream" else 20))
            self.assertEqual(tuple(result.shape), (2, 3))
            self.assertTrue(torch.isfinite(result).all())
            result.sum().backward()
        self.assertEqual(tuple(Lucid()(torch.zeros(2, 10, 11)).shape), (2, 3))

    def test_native_dense_vs_ewp_synthetic(self):
        if not (HAS_TORCH and HAS_LINUX_GPP):
            if STRICT_UNIT:
                self.fail("PyTorch and Linux g++ are required when DOSCOPE_STRICT_UNIT_TESTS=1")
            self.skipTest("Requires PyTorch and Linux g++")
        import torch

        from doscope.model import DoScope
        from doscope.native import Native

        torch.manual_seed(42)
        net = DoScope(32, "doscope").eval()
        cal = dict(temperature=1.2, attack_threshold=0.5)
        dense = Native(net, "dense")
        ewp = Native(net, "ewp")
        words = np.array([[2, 5, 11, 0], [3, 7, 1, 9]], dtype=np.int64)
        hist = np.linspace(-1.0, 1.0, 20, dtype=np.float32)
        with torch.inference_mode():
            ref = (
                net(
                    torch.as_tensor(words[None], dtype=torch.long),
                    torch.as_tensor(hist[None], dtype=torch.float32),
                )
                .softmax(1)[0]
                .numpy()
            )
        p_dense = dense.probability(words, hist, cal)
        p_ewp = ewp.probability(words, hist, cal)
        np.testing.assert_allclose(p_dense, ref, rtol=0, atol=1e-5)
        np.testing.assert_allclose(p_ewp, ref, rtol=0, atol=1e-5)
        self.assertEqual(int(p_dense.argmax()), int(ref.argmax()))
        self.assertEqual(int(p_ewp.argmax()), int(ref.argmax()))
        self.assertEqual(dense.table_bytes, 0)
        self.assertGreater(ewp.table_bytes, 0)

        # Synthetic near-threshold boundary (|q_attack - threshold| <= 1e-4) must trigger PyTorch recheck.
        raw_p = dense.probability(words, hist, dict(temperature=1.0, attack_threshold=0.0))
        exact_attack = float(raw_p[1:].sum())
        before = dense.rechecks
        dense.probability(words, hist, dict(temperature=1.0, attack_threshold=exact_attack))
        self.assertEqual(dense.rechecks, before + 1)

        # Synthetic near-tie between top-2 probabilities must also trigger recheck.
        with torch.no_grad():
            for p in net.parameters():
                p.zero_()
        tied = Native(net, "ewp")
        tied.probability(words, hist, dict(temperature=1.0, attack_threshold=0.99))
        self.assertEqual(tied.rechecks, 1)

    def test_specialist_cascade_topologies_and_strong_refusal(self):
        from concurrent.futures import ThreadPoolExecutor
        from doscope.cascades import SpecialistCascade, StrongCostSpecialist

        class _Stub:
            def __init__(self, val):
                self.val = val
                self.calls = 0

            def score(self, _):
                self.calls += 1
                return self.val

        # Test all 4 alarm combinations + exact equality boundary (score == threshold -> no alarm).
        for p_val, c_val, expected in (
            (0.4, 0.4, 0),
            (0.5, 0.5, 0),  # exact threshold equality -> no alarm (strict '>')
            (0.6, 0.5, 1),  # Pressure alarms, Cost at equality
            (0.4, 0.6, 2),  # Cost alarms only
            (0.6, 0.6, 2),  # Both alarm -> Cost precedence
        ):
            for topo in ("full", "short", "parallel"):
                sc = SpecialistCascade.__new__(SpecialistCascade)
                sc.kind = "light"
                sc.pressure = _Stub(p_val)
                sc.cost = _Stub(c_val)
                sc.pressure_threshold = 0.5
                sc.cost_threshold = 0.5
                sc.pool = ThreadPoolExecutor(max_workers=2)
                sc.last_detail = {}
                try:
                    dec = sc.predict({"messages": [{"role": "user", "content": "x"}]}, np.zeros(20), topo)
                    self.assertEqual(dec, expected)
                    if topo == "short" and c_val > 0.5:
                        self.assertTrue(sc.last_detail["pressure_skipped"])
                        self.assertEqual(sc.pressure.calls, 0)
                        self.assertEqual(sc.cost.calls, 1)
                    else:
                        self.assertFalse(sc.last_detail["pressure_skipped"])
                        self.assertEqual(sc.pressure.calls, 1)
                        self.assertEqual(sc.cost.calls, 1)
                        self.assertEqual(sc.last_detail["branches_executed"], ["cost", "pressure"])
                finally:
                    sc.close()

        # StrongCostSpecialist must refuse missing assets (never silently fall back).
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            if HAS_TORCH and importlib.util.find_spec("transformers") is not None:
                with self.assertRaises(FileNotFoundError):
                    StrongCostSpecialist(assets_dir=Path(tmp), strong_weights=Path(tmp) / "missing.npz")
                # Also reject a 3-class classifier.weight masquerading as binary Strong Cost.
                pg = Path(tmp) / "prompt_guard2_22m"
                pg.mkdir()
                (pg / "config.json").write_text("{}", encoding="utf-8")
                (pg / "tokenizer.json").write_text("{}", encoding="utf-8")
                bad_w = Path(tmp) / "bad_3class.npz"
                np.savez(bad_w, **{"classifier.weight": np.zeros((3, 384), dtype=np.float32)})
                with self.assertRaises(ValueError):
                    StrongCostSpecialist(assets_dir=Path(tmp), strong_weights=bad_w)

    def test_strong_weights_env_var_calibration_resolution(self):
        import tempfile
        from pathlib import Path
        from unittest import mock
        from doscope.cascades import load_specialist_calibration

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec_dir = root / "specialists"
            spec_dir.mkdir()
            (spec_dir / "specialist-calibration.json").write_text(
                json.dumps(
                    {
                        "light": {"cost_threshold": 0.5, "pressure_threshold": 0.5},
                        "strong": {"cost_threshold": 0.0816, "pressure_threshold": 0.45},
                    }
                ),
                encoding="utf-8",
            )
            sw_dir = root / "my_strong"
            sw_dir.mkdir()
            sw_file = sw_dir / "weights.npz"
            np.savez(sw_file, **{"classifier.weight": np.zeros((2, 384), dtype=np.float32)})
            (sw_dir / "calibration.json").write_text(
                json.dumps({"cost_threshold": 0.9937}), encoding="utf-8"
            )

            # 1. With DOSCOPE_STRONG_WEIGHTS set and pre-existing specialist-calibration.json,
            #    sibling calibration.json must override the frozen 0.0816 threshold.
            with mock.patch.dict(os.environ, {"DOSCOPE_STRONG_WEIGHTS": str(sw_file)}):
                cal = load_specialist_calibration(specialists_dir=spec_dir)
                self.assertIsNotNone(cal)
                self.assertAlmostEqual(cal["strong"]["cost_threshold"], 0.9937, places=6)
                self.assertAlmostEqual(cal["strong"]["pressure_threshold"], 0.45, places=6)

            # 2. Without any specialist-calibration.json (no supplement unpacked),
            #    DOSCOPE_STRONG_WEIGHTS alone must still load sibling calibration.json.
            with mock.patch.dict(
                os.environ,
                {"DOSCOPE_STRONG_WEIGHTS": str(sw_file), "DOSCOPE_SPECIALISTS": str(root / "none")},
            ):
                cal_only = load_specialist_calibration(specialists_dir=root / "none")
                self.assertIsNotNone(cal_only)
                self.assertAlmostEqual(cal_only["strong"]["cost_threshold"], 0.9937, places=6)

    def test_fig5_uses_gamma_notation(self):
        src = (ROOT / "plots/workloads.py").read_text(encoding="utf-8")
        self.assertIn(r"$s-\gamma$", src)
        self.assertNotIn(r"$s-\tau$", src)


if __name__ == "__main__":
    unittest.main()
