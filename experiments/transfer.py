"""Refits for Table VI (DoScope heavy-benign holdout) and Figures 5, 6, and 8."""

from __future__ import annotations

from statistics import mean

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

from doscope.data import SEEDS, dataset
from doscope.metrics import apply_calibration, calibrate

from .aggregate import FAMILIES, WORKFLOWS, overview
from .cohorts import HEAVY, family, holdout, workflow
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


def heavy_doscope(device: str = "cpu") -> dict:
    """Train 5 fresh DoScope models under the heavy-benign holdout protocol (Table VI + Figure 5).

    Removes all H_RATE, H_BURST, H_CONTEXT, and H_MIXED windows from train (5,184) and
    calibration (2,394; 534 benign). Refits preprocessing and operating points from scratch
    for each seed, then evaluates:
      - Table VI: 228 active-phase heavy-benign requests (60/80/60/28) across 5 seeds (1,140 total).
      - Figure 5: 282 full-window heavy-benign requests vs. 1,594 test attacks (exact unbinned
        metrics + score margin histogram s - gamma).
    """
    _, labels = dataset()
    fit, cal, benign, active, attack = holdout(labels)
    s = Study(fit, device=device)

    edges = np.arange(-50, 17) / 50
    hists = {k: np.zeros(len(edges) - 1, dtype=int) for k in ("Heavy Benign", "Attack")}
    active_conds = {
        cond: np.array([labels[i]["collection_condition"] == cond for i in active])
        for cond in HEAVY
    }
    expected_support = {"H_RATE": 60, "H_BURST": 80, "H_CONTEXT": 60, "H_MIXED": 28}
    for cond, n_exp in expected_support.items():
        if int(active_conds[cond].sum()) != n_exp:
            raise ValueError(f"Unexpected active support for {cond}")

    standalone_attack_mask = np.array(
        [labels[i]["collection_condition"] not in ("D1", "D2") for i in attack]
    )

    per_seed = []
    pooled_active_fp = {cond: 0 for cond in HEAVY}
    pooled_benign_fp = 0
    pooled_attack_fn = 0

    for seed in SEEDS:
        model = s.train(seed)
        cal_probs = s.probabilities(model, cal)
        point = calibrate([labels[i] for i in cal], cal_probs)

        q_active, d_active = apply_calibration(s.probabilities(model, active), point)
        active_by_cond = {}
        for cond in HEAVY:
            mask = active_conds[cond]
            fp = int((d_active[mask] != 0).sum())
            denom = int(mask.sum())
            pooled_active_fp[cond] += fp
            active_by_cond[cond] = dict(fp=fp, requests=denom, fpr=fp / denom)
        active_fp_total = int((d_active != 0).sum())

        q_benign, d_benign = apply_calibration(s.probabilities(model, benign), point)
        q_attack, d_attack = apply_calibration(s.probabilities(model, attack), point)

        # Unbinned strict '>' decision metrics for Figure 5 (282 full-window benign vs 1,594 attacks).
        fp_full = int((d_benign != 0).sum())
        fn_full = int((d_attack == 0).sum())
        pooled_benign_fp += fp_full
        pooled_attack_fn += fn_full

        y_bin = np.concatenate([np.zeros(len(benign), dtype=int), np.ones(len(attack), dtype=int)])
        s_bin = np.concatenate([q_benign[:, 1:].sum(1), q_attack[:, 1:].sum(1)])
        pred_bin = np.concatenate([(d_benign != 0).astype(int), (d_attack != 0).astype(int)])
        auroc_seed = float(roc_auc_score(y_bin, s_bin))
        f1_seed = float(f1_score(y_bin, pred_bin))
        standalone_rec = float((d_attack[standalone_attack_mask] != 0).mean())

        for key, q_arr in (("Heavy Benign", q_benign), ("Attack", q_attack)):
            margins = q_arr[:, 1:].sum(1) - point["attack_threshold"]
            counts = np.histogram(margins, edges)[0]
            if int(counts.sum()) != len(q_arr):
                raise ValueError("New scores exceed Figure 5 bounds")
            hists[key] += counts

        per_seed.append(
            dict(
                seed=seed,
                calibration=point,
                table_vi_active=dict(
                    by_condition=active_by_cond,
                    overall_fp=active_fp_total,
                    overall_requests=len(active),
                    overall_fpr=active_fp_total / len(active),
                ),
                fig5_full_window=dict(
                    benign_requests=len(benign),
                    attack_requests=len(attack),
                    fp=fp_full,
                    fn=fn_full,
                    fpr=fp_full / len(benign),
                    fnr=fn_full / len(attack),
                    f1=f1_seed,
                    auroc=auroc_seed,
                    standalone_attack_recall=standalone_rec,
                ),
            )
        )

    n_seeds = len(SEEDS)
    table_vi_pooled = {}
    for cond in HEAVY:
        num = pooled_active_fp[cond]
        den = expected_support[cond] * n_seeds
        table_vi_pooled[cond] = dict(fp=num, denominator=den, fpr=num / den)
    overall_num = sum(pooled_active_fp.values())
    overall_den = len(active) * n_seeds
    table_vi_pooled["Overall"] = dict(fp=overall_num, denominator=overall_den, fpr=overall_num / overall_den)

    fig5_pooled = dict(
        benign_pooled=len(benign) * n_seeds,
        attack_pooled=len(attack) * n_seeds,
        fp_pooled=pooled_benign_fp,
        fn_pooled=pooled_attack_fn,
        fpr=pooled_benign_fp / (len(benign) * n_seeds),
        fnr=pooled_attack_fn / (len(attack) * n_seeds),
        f1=mean(r["fig5_full_window"]["f1"] for r in per_seed),
        auroc=mean(r["fig5_full_window"]["auroc"] for r in per_seed),
        standalone_attack_recall=mean(
            r["fig5_full_window"]["standalone_attack_recall"] for r in per_seed
        ),
    )

    return dict(
        device=s.device,
        protocol=dict(
            train_requests=len(fit),
            calibration_requests=len(cal),
            calibration_benign_support=534,
            active_requests_per_seed=len(active),
            full_window_benign_per_seed=len(benign),
            test_attacks_per_seed=len(attack),
            seeds=list(SEEDS),
        ),
        table_vi=table_vi_pooled,
        fig5_metrics=fig5_pooled,
        per_seed=per_seed,
        histogram={k: v.tolist() for k, v in hists.items()},
    )


def heavy_workloads(device="cpu"):
    return heavy_doscope(device=device)["histogram"]
