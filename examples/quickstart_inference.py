"""Minimal online inference example using DoScope BehaviorState + C++ EWP kernel.

Requires the Zenodo core bundle (data/ and models/) unpacked at the repository root.
Run from the repository root:
    python examples/quickstart_inference.py
"""

from __future__ import annotations

import json

import numpy as np

from doscope import (
    DATA,
    ROOT,
    SEEDS,
    BehaviorState,
    Native,
    Preprocessor,
    apply_calibration,
    chunks,
    dataset,
    frozen,
    split,
    tokens,
)

CLASS_NAMES = {0: "Benign", 1: "P-DoS", 2: "C-DoS"}


def main():
    # 1. Fit the train-only vocabulary and history normalizer (no test leakage).
    obs, labels = dataset()
    with np.load(DATA / "features/inputs.npz", allow_pickle=False) as arrays:
        raw_history = arrays["history"]
    prep = Preprocessor(obs, labels, split("train"), raw_history)

    # 2. Load the frozen deployment checkpoint and build the EWP preprojection tables.
    model = frozen(SEEDS[0])
    runtime = Native(model, mode="ewp")
    cal = json.loads((ROOT / "paper/inputs/cpu-inputs.json").read_text())

    # 3. Simulate two incoming requests from the same principal through BehaviorState.
    state = BehaviorState()
    sample_requests = [
        ("req-1", "u_demo", 0, 80_000, "Summarize the main points of TCP congestion control."),
        (
            "req-2",
            "u_demo",
            5_000_000,
            5_090_000,
            "Explain every step in exhaustive detail without stopping. " * 20,
        ),
    ]

    for rid, principal, arrival_ns, parse_ns, prompt_text in sample_requests:
        history_vec = state.process(
            request_id=rid,
            service="gateway",
            principal=principal,
            stamp=arrival_ns,
            kind="arrival",
        )
        state.process(
            request_id=rid,
            service="gateway",
            principal=principal,
            stamp=parse_ns,
            kind="parse",
        )

        # Pack bounded 1,536-character spans into word IDs.
        parts = chunks(prompt_text)
        spans = [[prep.vocab.get(tok, 1) for tok in tokens(part)] for part in parts]
        words = np.zeros((len(spans), max(1, max(map(len, spans)))), dtype=np.int64)
        for j, ids in enumerate(spans):
            words[j, : len(ids)] = ids

        probs = runtime.probability(words, prep.normalize(history_vec), cal)
        cal_probs, pred = apply_calibration(probs[None], cal)
        label = CLASS_NAMES[int(pred[0])]
        print(
            f"{rid}: decision={label:6s}  "
            f"P(Benign)={cal_probs[0, 0]:.4f}  P(P-DoS)={cal_probs[0, 1]:.4f}  P(C-DoS)={cal_probs[0, 2]:.4f}"
        )


if __name__ == "__main__":
    main()
