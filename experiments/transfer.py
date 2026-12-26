"""Refits for Figures 5, 6 and 8. No per-request output is written."""

import numpy as np
from sklearn.metrics import roc_auc_score

from doscope.data import SEEDS, dataset
from doscope.metrics import apply_calibration, calibrate

from .aggregate import FAMILIES, WORKFLOWS, overview
from .cohorts import family, holdout, workflow
from .fitting import Study


def transfer_matrices(device="cpu"):
    _, labels = dataset()
    result = []
    for names, view in ((WORKFLOWS, workflow), (FAMILIES, family)):
        rows = []
        for name in names:
            s = Study(view(labels, name, "train"), device=device)
            cal = view(labels, name, "calibration")
            grid = []
            for seed in SEEDS:
                model = s.train(seed)
                point = calibrate([labels[i] for i in cal], s.probabilities(model, cal))
                scores = []
                for other in names:
                    test = view(labels, other, "test")
                    q, _ = apply_calibration(s.probabilities(model, test), point)
                    scores.append(roc_auc_score(s.y[test] != 0, q[:, 1:].sum(1)))
                grid.append(scores)
            rows.append(np.mean(grid, axis=0))
        result.append(np.asarray(rows) * 100)
    return result[0], overview(result[1])


def heavy_workloads(device="cpu"):
    _, labels = dataset()
    fit, cal, benign, _, attack = holdout(labels)
    s = Study(fit, device=device)
    edges = np.arange(-50, 17) / 50
    hists = {k: np.zeros(len(edges) - 1, dtype=int) for k in ("Heavy Benign", "Attack")}
    for seed in SEEDS:
        model = s.train(seed)
        point = calibrate([labels[i] for i in cal], s.probabilities(model, cal))
        for key, ids in (("Heavy Benign", benign), ("Attack", attack)):
            q, _ = apply_calibration(s.probabilities(model, ids), point)
            values = q[:, 1:].sum(1) - point["attack_threshold"]
            counts = np.histogram(values, edges)[0]
            if counts.sum() != len(ids):
                raise ValueError("New scores exceed Figure 5 bounds")
            hists[key] += counts
    return hists
