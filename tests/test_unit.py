"""Data-free unit and contract tests (runnable in CI without the Zenodo bundle)."""

from __future__ import annotations

import importlib.util
import json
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
from doscope.metrics import apply_calibration, calibrate, cascade
from doscope.preprocess import chunks, fitting_weights
from experiments.latency import Cascade
from experiments.wire import reconstruct_http_requests

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_LINUX_GPP = platform.system() == "Linux" and shutil.which("g++") is not None


class UnitContracts(unittest.TestCase):
    def test_public_exports(self):
        self.assertEqual(doscope.__version__, "1.0.0")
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
        p = np.array([[0.5, 0.25, 0.25], [0.1, 0.2, 0.7]])
        _, d = apply_calibration(p, dict(temperature=1.0, attack_threshold=0.5))
        np.testing.assert_array_equal(d, [0, 2])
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

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed (install requirements-model.txt)")
    def test_bounded_training_graphs(self):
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

    @unittest.skipUnless(HAS_TORCH and HAS_LINUX_GPP, "Requires PyTorch and Linux g++")
    def test_native_dense_vs_ewp_synthetic(self):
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


if __name__ == "__main__":
    unittest.main()
