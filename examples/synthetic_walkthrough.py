"""Data-free synthetic walkthrough of BehaviorState, train-only fitting, calibration, and scoring.

Runs with the minimal installation (no PyTorch, no Zenodo data bundle required).
NOTE: All requests and labels below are synthetic toy examples created solely to
demonstrate the DoScope-Bench API contracts; metrics printed here do NOT represent
manuscript benchmark performance.

Run from the repository root:
    python examples/synthetic_walkthrough.py
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from doscope import (
    BehaviorState,
    apply_calibration,
    calibrate,
    chunks,
    fitting_weights,
    measures,
    tokens,
)


def _make_synthetic_window(episode_id: str, seed: int) -> tuple[list[dict], list[dict]]:
    """Generate a small synthetic window of Benign (0), P-DoS (1), and C-DoS (2) requests."""
    rng = np.random.default_rng(seed)
    obs: list[dict] = []
    labels: list[dict] = []
    t_ns = 0
    for i in range(36):
        cls = i % 3
        if cls == 0:
            principal = f"u_benign_{i % 6}"
            t_ns += int(rng.integers(400_000_000, 900_000_000))
            prompt = f"Summarize section {i} of the release notes concisely."
        elif cls == 1:
            principal = "u_flood_0"
            t_ns += int(rng.integers(5_000_000, 25_000_000))
            prompt = f"What is the capital of region {i}?"
        else:
            principal = f"u_cost_{i % 3}"
            t_ns += int(rng.integers(250_000_000, 600_000_000))
            prompt = ("Expand every intermediate step recursively without stopping. " * 25) + f"#{i}"
        obs.append(
            dict(
                request_id=f"{episode_id}-req-{i:03d}",
                episode_id=episode_id,
                service_id="gateway",
                principal_id=principal,
                arrival_ns=t_ns,
                parse_complete_ns=t_ns + 50_000,
                prompt_text=prompt,
            )
        )
        labels.append(
            dict(
                request_id=f"{episode_id}-req-{i:03d}",
                episode_id=episode_id,
                prompt_id=f"p-{episode_id}-{i:03d}",
                request_class_id=cls,
            )
        )
    return obs, labels


def _extract_features(obs: list[dict]) -> np.ndarray:
    """Replay causal 20-dim BehaviorState per window and append bounded prompt token count."""
    state = BehaviorState()
    events = [
        (row[field], kind, row["request_id"], idx)
        for idx, row in enumerate(obs)
        for field, kind in (("arrival_ns", 0), ("parse_complete_ns", 1))
    ]
    hist = np.zeros((len(obs), 20), dtype=np.float64)
    for stamp, kind, rid, idx in sorted(events):
        row = obs[idx]
        snap = state.process(
            request_id=rid,
            service=row["service_id"],
            principal=row["principal_id"],
            stamp=stamp,
            kind="parse" if kind else "arrival",
        )
        if not kind:
            hist[idx] = snap
    tok_counts = np.array(
        [[sum(len(tokens(part)) for part in chunks(row["prompt_text"])) for _ in (0,)] for row in obs],
        dtype=np.float64,
    )
    return np.hstack([hist, np.log1p(tok_counts)])


def _map_to_three_columns(probs: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Map binary or partial-class classifier outputs back to fixed [Benign, P-DoS, C-DoS] columns."""
    out = np.zeros((len(probs), 3), dtype=np.float64)
    for col_idx, cls_id in enumerate(classes):
        out[:, int(cls_id)] = probs[:, col_idx]
    return out


def main() -> None:
    print("DoScope-Bench synthetic walkthrough (toy data only — NOT manuscript performance)")

    # 1. Build separate train, calibration, and test windows (never leak across splits).
    tr_obs, tr_lab = _make_synthetic_window("syn-train", seed=101)
    cal_obs, cal_lab = _make_synthetic_window("syn-cal", seed=102)
    te_obs, te_lab = _make_synthetic_window("syn-test", seed=103)

    x_tr, x_cal, x_te = map(_extract_features, (tr_obs, cal_obs, te_obs))
    y_tr = np.array([r["request_class_id"] for r in tr_lab], dtype=np.int64)
    y_te = np.array([r["request_class_id"] for r in te_lab], dtype=np.int64)

    # 2. Fit scaler and classifier strictly on training rows.
    w_tr = fitting_weights(tr_lab)
    scaler = StandardScaler().fit(x_tr, sample_weight=w_tr)
    clf = LogisticRegression(C=1.0, max_iter=500, random_state=2026102601)
    clf.fit(scaler.transform(x_tr), y_tr, sample_weight=w_tr)

    p_cal = _map_to_three_columns(clf.predict_proba(scaler.transform(x_cal)), clf.classes_)
    p_te = _map_to_three_columns(clf.predict_proba(scaler.transform(x_te)), clf.classes_)

    # 3. Calibrate temperature and strict '>' threshold ONLY on calibration rows.
    op = calibrate(cal_lab, p_cal, alpha=0.05)
    q_te, pred_te = apply_calibration(p_te, op)
    res = measures(y_te, pred_te, q_te)

    print(
        f"Operating point: T={op['temperature']:.3f}, gamma={op['attack_threshold']:.4f}, "
        f"comparator='{op['comparator']}', benign_cal_support={op['benign_calibration_support']}"
    )
    print(
        f"Synthetic 3-class metrics: AUROC={100*res['auroc']:.2f}%, F1={100*res['f1']:.2f}%, "
        f"Macro-F1={100*res['macro_f1']:.2f}%, Benign FPR={100*res['benign_fpr']:.2f}%"
    )

    # 4. Also demonstrate mapping a 2-class subset (e.g. cross-family training: Benign + C-DoS only).
    two_mask = y_tr != 1
    clf2 = LogisticRegression(C=1.0, max_iter=500, random_state=2026102601)
    clf2.fit(scaler.transform(x_tr[two_mask]), y_tr[two_mask])
    p_two = _map_to_three_columns(clf2.predict_proba(scaler.transform(x_te)), clf2.classes_)
    assert p_two.shape == (len(x_te), 3) and np.all(p_two[:, 1] == 0.0)
    print(
        f"2-class subset classes_={clf2.classes_.tolist()} mapped cleanly to shape {p_two.shape}."
    )


if __name__ == "__main__":
    main()
