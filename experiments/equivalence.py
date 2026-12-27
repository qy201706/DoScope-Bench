"""Verify default and calibrated decisions for the paired CPU implementations on deployment seed 2026102601."""

from __future__ import annotations

import json
import time

import numpy as np
import torch

from doscope.data import SEEDS, split
from doscope.metrics import apply_calibration, calibrate
from doscope.model import frozen
from doscope.native import Native

from .aggregate import INPUT
from .fitting import Study


def _compact_words(words: np.ndarray) -> np.ndarray:
    active = words[(words != 0).any(1)]
    if not len(active):
        return words[:1, :1]
    return active[:, : 1 + int(np.nonzero(active)[1].max())]


def check_native() -> dict:
    """Compare PyTorch vs C++ Dense and EWP on all 11,024 requests for deployment seed 2026102601.

    Native CPU inference (and its 1e-4 boundary recheck fallback) runs one request at a time
    (batch=1), so the exact PyTorch reference for per-request equivalence is single-request
    PyTorch (`ref_single`).  We validate against BOTH:
      1. Published CPU scalar deployment operating point from paper/inputs/cpu-inputs.json
         (the exact operating point used online by time-native, time-all, and benchmark-gateway),
         checked against BOTH single-request (`ref_single`) and batched (`ref_batch`) PyTorch.
      2. Fresh single-request recalibration on the calibration split (2,736 requests), checked
         against `ref_single` (zero default or workpoint changes across all 11,024 requests).
    We also record batch=64 vs batch=1 PyTorch FP32 GEMM/GEMV difference and confirm 0 diffs
    on the held-out test split (2,308 requests).
    """
    torch.set_num_threads(2)
    seed = SEEDS[0]
    s = Study()
    net = frozen(seed)
    ids = split("calibration")
    test_ids = split("test")
    n_req = len(s.y)

    compact_list = [_compact_words(w) for w in s.words.numpy()]
    hist_np = s.history.numpy()

    with torch.inference_mode():
        ref_single = np.asarray(
            [
                net(
                    torch.as_tensor(w[None], dtype=torch.long),
                    torch.as_tensor(h[None], dtype=torch.float32),
                )
                .softmax(1)[0]
                .numpy()
                for w, h in zip(compact_list, hist_np)
            ],
            dtype=np.float64,
        )
    ref_batch = s.probabilities(net, np.arange(n_req))

    cal_single = calibrate([s.labels[i] for i in ids], ref_single[ids])
    cal_batch = calibrate([s.labels[i] for i in ids], ref_batch[ids])
    plan = json.loads((INPUT / "cpu-inputs.json").read_text(encoding="utf-8"))
    cal_deploy = dict(
        temperature=float(plan["temperature"]),
        attack_threshold=float(plan["attack_threshold"]),
        comparator=">",
    )

    decision_single = apply_calibration(ref_single, cal_single)[1]
    decision_deploy_single = apply_calibration(ref_single, cal_deploy)[1]
    decision_deploy_batch = apply_calibration(ref_batch, cal_deploy)[1]
    default_single = ref_single.argmax(1)
    default_batch = ref_batch.argmax(1)

    np.testing.assert_allclose(ref_single, ref_batch, rtol=0, atol=1e-5)
    np.testing.assert_array_equal(default_single, default_batch)
    np.testing.assert_array_equal(decision_deploy_single, decision_deploy_batch)
    np.testing.assert_array_equal(
        apply_calibration(ref_single[test_ids], cal_batch)[1],
        apply_calibration(ref_batch[test_ids], cal_batch)[1],
    )

    results = {}
    for mode in ("dense", "ewp"):
        t0 = time.perf_counter()
        native = Native(net, mode)
        build_ms = (time.perf_counter() - t0) * 1000.0

        # 1. Check under published CPU scalar deployment operating point (used online).
        rows_deploy = [native.probability(w, h, cal_deploy) for w, h in zip(compact_list, hist_np)]
        p_deploy = np.asarray(rows_deploy, dtype=np.float64)
        rechecks_deploy = int(native.rechecks)
        max_abs_deploy_single = float(np.max(np.abs(p_deploy - ref_single)))
        max_abs_deploy_batch = float(np.max(np.abs(p_deploy - ref_batch)))
        default_changes_deploy = int(np.sum(p_deploy.argmax(1) != default_single))
        workpoint_changes_deploy = int(
            np.sum(apply_calibration(p_deploy, cal_deploy)[1] != decision_deploy_single)
        )
        np.testing.assert_array_equal(p_deploy.argmax(1), default_single)
        np.testing.assert_array_equal(p_deploy.argmax(1), default_batch)
        np.testing.assert_array_equal(
            apply_calibration(p_deploy, cal_deploy)[1], decision_deploy_single
        )
        np.testing.assert_array_equal(
            apply_calibration(p_deploy, cal_deploy)[1], decision_deploy_batch
        )
        np.testing.assert_allclose(p_deploy, ref_single, rtol=0, atol=1e-5)
        np.testing.assert_allclose(p_deploy, ref_batch, rtol=0, atol=1e-5)

        # 2. Check under fresh single-request PyTorch recalibration (exact operator match).
        native.rechecks = 0
        rows_single = [native.probability(w, h, cal_single) for w, h in zip(compact_list, hist_np)]
        p_single = np.asarray(rows_single, dtype=np.float64)
        rechecks_single = int(native.rechecks)
        max_abs_single = float(np.max(np.abs(p_single - ref_single)))
        default_changes_single = int(np.sum(p_single.argmax(1) != default_single))
        workpoint_changes_single = int(
            np.sum(apply_calibration(p_single, cal_single)[1] != decision_single)
        )
        np.testing.assert_array_equal(p_single.argmax(1), default_single)
        np.testing.assert_array_equal(
            apply_calibration(p_single, cal_single)[1], decision_single
        )
        np.testing.assert_allclose(p_single, ref_single, rtol=0, atol=1e-5)

        results[mode] = dict(
            requests=n_req,
            table_bytes=native.table_bytes,
            build_ms=build_ms,
            deploy_calibration=dict(
                temperature=cal_deploy["temperature"],
                attack_threshold=cal_deploy["attack_threshold"],
                max_probability_abs=max_abs_deploy_single,
                max_probability_abs_vs_batch=max_abs_deploy_batch,
                default_changes=default_changes_deploy,
                workpoint_changes=workpoint_changes_deploy,
                rechecks=rechecks_deploy,
            ),
            single_calibration=dict(
                temperature=cal_single["temperature"],
                attack_threshold=cal_single["attack_threshold"],
                max_probability_abs=max_abs_single,
                default_changes=default_changes_single,
                workpoint_changes=workpoint_changes_single,
                rechecks=rechecks_single,
            ),
        )

    return dict(
        deployment_seed=seed,
        requests=n_req,
        tolerance_atol=1e-5,
        guard_margin=1e-4,
        torch_single_vs_batch_max_abs=float(np.max(np.abs(ref_single - ref_batch))),
        scope="Single deployment checkpoint (seed 2026102601); 5-seed evaluation is in `doscope evaluate`.",
        modes=results,
    )
