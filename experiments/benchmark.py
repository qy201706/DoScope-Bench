"""Unified benchmark harness for evaluating new detectors on DoScope-Bench.

Applies the exact DoScope-Bench splits, calibration-split temperature scaling and strict '>'
1% target-FPR threshold, active-phase heavy-benign holdout (Table VI), cross-workflow grid
(Figure 6), and cross-family grid (Figure 8) so follow-up methods compare apples-to-apples.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from doscope.data import DATA, dataset, split
from doscope.metrics import (
    apply_calibration,
    calibrate,
    measures,
    validate_alpha,
    validate_probability,
)

from .aggregate import COLUMNS, FAMILIES, WORKFLOWS, overview
from .cohorts import HEAVY, family, holdout, workflow


def evaluate_main(
    cal_probs: np.ndarray,
    test_probs: np.ndarray,
    *,
    alpha: float = 0.01,
) -> dict[str, Any]:
    """Score a 3-class detector on the main Table IV split using calibration-only threshold fitting."""
    alpha_val = validate_alpha(alpha)
    _, labels = dataset()
    cal_idx, test_idx = split("calibration"), split("test")
    cal_arr = validate_probability(cal_probs, expected_rows=len(cal_idx))
    test_arr = validate_probability(test_probs, expected_rows=len(test_idx))
    cal_rows = [labels[i] for i in cal_idx]
    operating_point = calibrate(cal_rows, cal_arr, alpha=alpha_val)
    q_test, pred_test = apply_calibration(test_arr, operating_point)
    y_test = np.array([labels[i]["request_class_id"] for i in test_idx])
    return dict(
        metrics=measures(y_test, pred_test, q_test),
        operating_point=operating_point,
    )


def evaluate_heavy_benign(
    cal_probs: np.ndarray,
    active_probs: np.ndarray,
    *,
    alpha: float = 0.01,
) -> dict[str, float]:
    """Score false positive rates on the 4 held-out heavy-benign conditions (Table VI, 228 active requests)."""
    alpha_val = validate_alpha(alpha)
    _, labels = dataset()
    _, cal_idx, _, active_idx, _ = holdout(labels)
    cal_arr = validate_probability(cal_probs, expected_rows=len(cal_idx))
    active_arr = validate_probability(active_probs, expected_rows=len(active_idx))
    point = calibrate([labels[i] for i in cal_idx], cal_arr, alpha=alpha_val)
    _, pred = apply_calibration(active_arr, point)
    result = {}
    for cond in HEAVY:
        mask = np.array([labels[i]["collection_condition"] == cond for i in active_idx])
        result[cond] = float((pred[mask] != 0).mean())
    result["Overall"] = float((pred != 0).mean())
    return result


class BenchmarkSuite:
    """Protocol runner for any custom detector implementing fit_predict(train_idx, eval_idx) -> (N, 3)."""

    def __init__(self):
        self.obs, self.labels = dataset()
        self.y = np.array([r["request_class_id"] for r in self.labels])
        with np.load(DATA / "features/inputs.npz", allow_pickle=False) as arrays:
            self.history = arrays["history"].copy()

    @staticmethod
    def _invoke(
        fit_predict: Callable[[np.ndarray, np.ndarray], np.ndarray],
        train_idx: np.ndarray,
        eval_idx: np.ndarray,
    ) -> np.ndarray:
        """Invoke callback with isolated index copies and validate full output before slicing."""
        probs = fit_predict(np.array(train_idx, copy=True), np.array(eval_idx, copy=True))
        return validate_probability(probs, expected_rows=len(eval_idx))

    def run_main(
        self,
        fit_predict: Callable[[np.ndarray, np.ndarray], np.ndarray],
        *,
        alpha: float = 0.01,
    ) -> dict[str, Any]:
        """Run Table IV evaluation (single callback fit; manuscript reports 5-seed mean)."""
        alpha_val = validate_alpha(alpha)
        train_idx, cal_idx, test_idx = split("train"), split("calibration"), split("test")
        eval_idx = np.concatenate([cal_idx, test_idx])
        probs = self._invoke(fit_predict, train_idx, eval_idx)
        return evaluate_main(probs[: len(cal_idx)], probs[len(cal_idx) :], alpha=alpha_val)

    def run_heavy_benign(
        self,
        fit_predict: Callable[[np.ndarray, np.ndarray], np.ndarray],
        *,
        alpha: float = 0.01,
    ) -> dict[str, float]:
        """Run Table VI held-out heavy-benign robustness evaluation (single callback fit)."""
        alpha_val = validate_alpha(alpha)
        train_idx, cal_idx, _, active_idx, _ = holdout(self.labels)
        eval_idx = np.concatenate([cal_idx, active_idx])
        probs = self._invoke(fit_predict, train_idx, eval_idx)
        return evaluate_heavy_benign(probs[: len(cal_idx)], probs[len(cal_idx) :], alpha=alpha_val)

    def run_workflow_transfer(
        self,
        fit_predict: Callable[[np.ndarray, np.ndarray], np.ndarray],
        *,
        alpha: float = 0.01,
    ) -> np.ndarray:
        """Run Figure 6 (3x3 Single/D1/D2 binary AUROC % matrix)."""
        alpha_val = validate_alpha(alpha)
        grid = np.empty((len(WORKFLOWS), len(WORKFLOWS)), dtype=np.float64)
        for i, src in enumerate(WORKFLOWS):
            train_idx = workflow(self.labels, src, "train")
            cal_idx = workflow(self.labels, src, "calibration")
            test_sets = [workflow(self.labels, dst, "test") for dst in WORKFLOWS]
            eval_idx = np.concatenate([cal_idx, *test_sets])
            probs = self._invoke(fit_predict, train_idx, eval_idx)
            point = calibrate([self.labels[k] for k in cal_idx], probs[: len(cal_idx)], alpha=alpha_val)
            cursor = len(cal_idx)
            for j, test_idx in enumerate(test_sets):
                q, _ = apply_calibration(probs[cursor : cursor + len(test_idx)], point)
                grid[i, j] = 100.0 * roc_auc_score(self.y[test_idx] != 0, q[:, 1:].sum(1))
                cursor += len(test_idx)
        return grid

    def run_family_transfer(
        self,
        fit_predict: Callable[[np.ndarray, np.ndarray], np.ndarray],
        *,
        alpha: float = 0.01,
    ) -> np.ndarray:
        """Run Figure 8 (7x7 cross-family binary AUROC % matrix with Overview row/column)."""
        alpha_val = validate_alpha(alpha)
        grid = np.empty((len(FAMILIES), len(FAMILIES)), dtype=np.float64)
        for i, src in enumerate(FAMILIES):
            train_idx = family(self.labels, src, "train")
            cal_idx = family(self.labels, src, "calibration")
            test_sets = [family(self.labels, dst, "test") for dst in FAMILIES]
            eval_idx = np.concatenate([cal_idx, *test_sets])
            probs = self._invoke(fit_predict, train_idx, eval_idx)
            point = calibrate([self.labels[k] for k in cal_idx], probs[: len(cal_idx)], alpha=alpha_val)
            cursor = len(cal_idx)
            for j, test_idx in enumerate(test_sets):
                q, _ = apply_calibration(probs[cursor : cursor + len(test_idx)], point)
                grid[i, j] = 100.0 * roc_auc_score(self.y[test_idx] != 0, q[:, 1:].sum(1))
                cursor += len(test_idx)
        return overview(grid)

    @staticmethod
    def format_main_row(name: str, metrics: dict[str, float]) -> str:
        header = "  ".join(
            [
                "Method",
                "AUROC (%)",
                "F1 (%)",
                "Benign FPR (%)",
                "Macro-F1 (%)",
                "P-DoS Recall (%)",
                "C-DoS Recall (%)",
            ]
        )
        vals = "  ".join(f"{100.0 * metrics[k]:.2f}" for k in COLUMNS)
        return f"{header}\n{name}  {vals}"
