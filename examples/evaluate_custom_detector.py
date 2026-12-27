"""Example: evaluate a custom detector on DoScope-Bench with exact manuscript protocols.

Demonstrates how follow-up research can plug any 3-class probabilistic detector into
BenchmarkSuite to obtain apples-to-apples Table IV, Table VI, Figure 6, and Figure 8 numbers.

Note: BenchmarkSuite executes a single callback invocation per protocol cell; manuscript
Tables IV-VI and Figures 6 and 8 average five fitting seeds (2026102601-2026102605).

Run from the repository root (after unpacking the Zenodo core bundle):
    python examples/evaluate_custom_detector.py
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from doscope import fitting_weights
from experiments.benchmark import BenchmarkSuite


def _to_three_columns(probs: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Map sklearn predict_proba columns back to fixed [Benign(0), P-DoS(1), C-DoS(2)] order.

    Required for cross-family transfer (Figure 8), where each training split contains only
    Benign (0) plus a single attack class (1 or 2).
    """
    full = np.zeros((len(probs), 3), dtype=np.float64)
    for col, cls_id in enumerate(classes):
        full[:, int(cls_id)] = probs[:, col]
    return full


def main():
    suite = BenchmarkSuite()

    # Replace this function with your own detector.
    # Contract: fit ONLY on train_idx (never peek at eval_idx/labels) and return
    # finite normalized probabilities of shape (len(eval_idx), 3) for [Benign, P-DoS, C-DoS].
    def history_logistic_detector(train_idx: np.ndarray, eval_idx: np.ndarray) -> np.ndarray:
        w = fitting_weights([suite.labels[i] for i in train_idx])
        scaler = StandardScaler().fit(suite.history[train_idx], sample_weight=w)
        x_train = np.clip(scaler.transform(suite.history[train_idx]), -8.0, 8.0)
        x_eval = np.clip(scaler.transform(suite.history[eval_idx]), -8.0, 8.0)
        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=2026102601)
        clf.fit(x_train, suite.y[train_idx], sample_weight=w)
        return _to_three_columns(clf.predict_proba(x_eval), clf.classes_)

    print("=== Main Detection (Table IV Protocol, single fit) ===")
    main_res = suite.run_main(history_logistic_detector)
    print(suite.format_main_row("History-LR (Example)", main_res["metrics"]))

    print("\n=== Heavy-Benign Robustness (Table VI Protocol, % FPR) ===")
    heavy_res = suite.run_heavy_benign(history_logistic_detector)
    print("  ".join(f"{k}: {100.0 * v:.2f}%" for k, v in heavy_res.items()))

    print("\n=== Cross-Workflow Transfer (Figure 6 Protocol, 3x3 Binary AUROC %) ===")
    wf_grid = suite.run_workflow_transfer(history_logistic_detector)
    print(np.round(wf_grid, 2))

    print("\n=== Cross-Family Transfer (Figure 8 Protocol, 7x7 Binary AUROC % with Overview) ===")
    fam_grid = suite.run_family_transfer(history_logistic_detector)
    print(np.round(fam_grid, 2))


if __name__ == "__main__":
    main()
