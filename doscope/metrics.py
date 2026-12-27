"""Shared three-class operating point and metrics from Tables IV and V."""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import f1_score, recall_score, roc_auc_score


def softmax(logits):
    logits = np.asarray(logits, dtype=np.float64)
    v = np.exp(logits - logits.max(axis=1, keepdims=True))
    return v / v.sum(axis=1, keepdims=True)


def validate_alpha(alpha: float) -> float:
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.floating, np.integer)):
        raise ValueError(f"alpha must be a finite float in (0, 1); got {alpha!r}")
    val = float(alpha)
    if not math.isfinite(val) or not (0.0 < val < 1.0):
        raise ValueError(f"alpha must be strictly in (0, 1); got {alpha!r}")
    return val


def validate_probability(p, *, expected_rows: int | None = None, atol: float = 1e-5) -> np.ndarray:
    """Validate finite, non-negative, row-normalized (N, 3) [Benign, P-DoS, C-DoS] probabilities."""
    raw = np.asarray(p)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number):
        raise ValueError(
            f"Probabilities must be a numeric (non-boolean) array; got dtype={raw.dtype}"
        )
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(
            f"Expected 2D probability array of shape (N, 3) for [Benign, P-DoS, C-DoS]; got {arr.shape}"
        )
    if arr.shape[0] == 0:
        raise ValueError("Probability array must contain at least one row")
    if expected_rows is not None and arr.shape[0] != expected_rows:
        raise ValueError(
            f"Expected exactly {expected_rows} probability rows; got {arr.shape[0]}"
        )
    if not np.isfinite(arr).all():
        raise ValueError("Probabilities must be finite (no NaN or Inf values)")
    if np.any(arr < 0.0):
        raise ValueError("Probabilities must be non-negative")
    row_sums = arr.sum(axis=1)
    if not np.allclose(row_sums, 1.0, rtol=0.0, atol=atol):
        max_err = float(np.max(np.abs(row_sums - 1.0)))
        raise ValueError(
            f"Probability rows must sum to 1 within atol={atol:g} (max deviation {max_err:.6g})"
        )
    return arr


def validate_calibration(calibration: dict) -> tuple[float, float]:
    if not isinstance(calibration, dict):
        raise ValueError("Calibration operating point must be a dict")
    if "temperature" not in calibration or "attack_threshold" not in calibration:
        raise ValueError("Calibration must define 'temperature' and 'attack_threshold'")
    temp = calibration["temperature"]
    thr = calibration["attack_threshold"]
    if isinstance(temp, bool) or isinstance(thr, bool):
        raise ValueError("Calibration temperature and threshold must be numeric")
    temperature = float(temp)
    threshold = float(thr)
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"Calibration temperature must be finite and > 0; got {temp!r}")
    if not math.isfinite(threshold) or not (0.0 <= threshold <= 1.0):
        raise ValueError(f"Calibration attack_threshold must be finite in [0, 1]; got {thr!r}")
    comp = calibration.get("comparator", ">")
    if comp != ">":
        raise ValueError(f"Only strict '>' comparator is supported; got {comp!r}")
    return temperature, threshold


def calibrate(rows, p, alpha: float = 0.01):
    """Independent calibration only; strict > threshold handles tied scores."""
    alpha_val = validate_alpha(alpha)
    p = validate_probability(p, expected_rows=len(rows))
    y = np.array([r["request_class_id"] for r in rows], dtype=np.int64)
    w = np.ones(len(rows), dtype=np.float64) / len(rows)
    logits = np.log(np.clip(p, 1e-12, 1.0))

    def loss(log_t):
        q = softmax(logits / np.exp(log_t))
        return float(np.sum(-np.log(np.clip(q[np.arange(len(y)), y], 1e-12, 1.0)) * w))

    result = minimize_scalar(loss, bounds=(-3.0, 3.0), method="bounded")
    temperature = float(np.exp(result.x))
    q = softmax(logits / temperature)
    normal = q[y == 0, 1:].sum(1)
    if not len(normal):
        raise ValueError("No benign calibration support")
    rank = min(len(normal) - 1, max(0, math.ceil((1.0 - alpha_val) * len(normal)) - 1))
    threshold = float(np.sort(normal)[rank])
    return dict(
        temperature=temperature,
        attack_threshold=threshold,
        comparator=">",
        target_fpr=alpha_val,
        benign_calibration_support=len(normal),
        observed_calibration_fpr=float(np.mean(normal > threshold)),
        calibration_requests=len(rows),
        selection_scope="Independent calibration split only; no test threshold search",
    )


def apply_calibration(p, calibration):
    p = validate_probability(p)
    temperature, threshold = validate_calibration(calibration)
    q = softmax(np.log(np.clip(p, 1e-12, 1.0)) / temperature)
    pred = np.where(q[:, 1:].sum(1) > threshold, q[:, 1:].argmax(1) + 1, 0)
    return q, pred


def measures(y, pred, q=None):
    y_arr = np.asarray(y)
    pred_arr = np.asarray(pred)
    if y_arr.ndim != 1 or pred_arr.ndim != 1 or len(y_arr) != len(pred_arr) or len(y_arr) == 0:
        raise ValueError("y and pred must be non-empty 1D arrays of equal length")
    if not np.isin(y_arr, [0, 1, 2]).all() or not np.isin(pred_arr, [0, 1, 2]).all():
        raise ValueError("Class labels and predictions must belong to {0, 1, 2}")
    if q is not None:
        q = validate_probability(q, expected_rows=len(y_arr))
    rec = recall_score(y_arr, pred_arr, labels=[0, 1, 2], average=None, zero_division=0.0)
    return dict(
        auroc=float(roc_auc_score(y_arr > 0, q[:, 1:].sum(1))) if q is not None else None,
        f1=float(f1_score(y_arr > 0, pred_arr > 0, zero_division=0.0)),
        benign_fpr=float(1.0 - rec[0]),
        macro_f1=float(f1_score(y_arr, pred_arr, average="macro", zero_division=0.0)),
        pressure_recall=float(rec[1]),
        cost_recall=float(rec[2]),
    )


def cascade(pressure, cost, benign_calibration, *, branch_alpha: float = 0.005):
    """Each tuple contains a calibration vector followed by a test vector."""
    alpha_val = validate_alpha(branch_alpha)
    benign = np.asarray(benign_calibration, dtype=bool)
    if benign.ndim != 1 or not benign.any():
        raise ValueError("benign_calibration must be a 1D boolean mask with at least one True entry")

    def alarm(scores):
        calibration, test = (np.asarray(v, dtype=np.float64) for v in scores)
        if calibration.ndim != 1 or test.ndim != 1 or len(calibration) != len(benign):
            raise ValueError("Cascade calibration/test scores must be 1D and aligned with benign mask")
        if not np.isfinite(calibration).all() or not np.isfinite(test).all():
            raise ValueError("Cascade scores must be finite")
        normal = np.sort(calibration[benign])
        rank = min(len(normal) - 1, max(0, math.ceil((1.0 - alpha_val) * len(normal)) - 1))
        return test > normal[rank]

    return np.where(alarm(cost), 2, np.where(alarm(pressure), 1, 0))
