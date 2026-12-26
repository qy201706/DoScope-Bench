"""Shared three-class operating point and metrics from Tables IV and V."""

import math

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import f1_score, recall_score, roc_auc_score


def softmax(logits):
    logits = np.asarray(logits, dtype=np.float64)
    v = np.exp(logits - logits.max(axis=1, keepdims=True))
    return v / v.sum(axis=1, keepdims=True)


def validate_probability(p):
    p = np.asarray(p, dtype=float)
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or not np.isfinite(p).all()
        or np.any(p < 0)
        or not np.allclose(p.sum(1), 1)
    ):
        raise ValueError("Normalized finite B/P/C probabilities required")
    return p


def calibrate(rows, p, alpha=0.01):
    """Independent calibration only; strict > threshold handles tied scores."""
    p = validate_probability(p)
    y = np.array([r["request_class_id"] for r in rows])
    w = np.ones(len(rows)) / len(rows)
    logits = np.log(np.clip(p, 1e-12, 1))

    def loss(log_t):
        q = softmax(logits / np.exp(log_t))
        return float(np.sum(-np.log(np.clip(q[np.arange(len(y)), y], 1e-12, 1)) * w))

    result = minimize_scalar(loss, bounds=(-3.0, 3.0), method="bounded")
    temperature = float(np.exp(result.x))
    q = softmax(logits / temperature)
    normal = q[y == 0, 1:].sum(1)
    if not len(normal):
        raise ValueError("No benign calibration support")
    rank = min(len(normal) - 1, max(0, math.ceil((1 - alpha) * len(normal)) - 1))
    threshold = float(np.sort(normal)[rank])
    return dict(
        temperature=temperature,
        attack_threshold=threshold,
        comparator=">",
        target_fpr=alpha,
        benign_calibration_support=len(normal),
        observed_calibration_fpr=float(np.mean(normal > threshold)),
        calibration_requests=len(rows),
        selection_scope="Independent calibration split only; no test threshold search",
    )


def apply_calibration(p, calibration):
    q = softmax(np.log(np.clip(p, 1e-12, 1)) / calibration["temperature"])
    pred = np.where(q[:, 1:].sum(1) > calibration["attack_threshold"], q[:, 1:].argmax(1) + 1, 0)
    return q, pred


def measures(y, pred, q=None):
    rec = recall_score(y, pred, labels=[0, 1, 2], average=None)
    return dict(
        auroc=roc_auc_score(y > 0, q[:, 1:].sum(1)) if q is not None else None,
        f1=f1_score(y > 0, pred > 0),
        benign_fpr=1 - rec[0],
        macro_f1=f1_score(y, pred, average="macro"),
        pressure_recall=rec[1],
        cost_recall=rec[2],
    )


def cascade(pressure, cost, benign_calibration):
    """Each tuple contains a calibration vector followed by a test vector."""

    def alarm(scores):
        calibration, test = scores
        normal = np.sort(calibration[benign_calibration])
        return test > normal[math.ceil(0.995 * len(normal)) - 1]

    return np.where(alarm(cost), 2, np.where(alarm(pressure), 1, 0))
