"""Fixed manuscript endpoints. Per-fit and per-request records stay internal."""

import csv
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from doscope.data import ROOT

INPUT = ROOT / "paper/inputs"
METHODS = (
    "LUCID",
    "Exosphere",
    "TrafficFormer (FT)",
    "GPT-2 + linear",
    "PG-22M + linear",
    "PG-86M + linear",
    "PG-22M (FT)",
    "WildGuard + linear",
    "Light cascade",
    "Strong cascade",
    "DoScope",
)
VARIANTS = ("History only", "Text only", "Word bag", "NFStreamer + WordCNN", "DoScope")
COLUMNS = ("auroc", "f1", "benign_fpr", "macro_f1", "pressure_recall", "cost_recall")
FAMILIES = ("Pressure", "Prefill", "AutoDoS", "OverThink", "ReasoningBomb", "ThinkTrap")
WORKFLOWS = ("Single", "D1", "D2")
SEEDS = set(range(2026102601, 2026102606))


def read(name):
    with (INPUT / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def five(rows):
    if len(rows) != 5 or {int(r["seed"]) for r in rows} != SEEDS:
        raise ValueError("Missing or duplicate fit")


def _classification():
    records = read("classification.csv")
    if len(records) != 75:
        raise ValueError("Wrong number of fits")
    by_method = {}
    for method in dict.fromkeys(METHODS + VARIANTS):
        selected = [r for r in records if r["method"] == method]
        five(selected)
        by_method[method] = {}
        for col in COLUMNS:
            if col == "auroc" and method in ("Light cascade", "Strong cascade"):
                continue
            if method not in METHODS and col in ("auroc", "f1"):
                continue
            by_method[method][col] = mean(float(r[col]) for r in selected)
    return by_method


def _robustness():
    values = []
    records = read("active-workloads.csv")
    if len(records) != 220:
        raise ValueError("Wrong holdout cohort")
    for method in METHODS:
        cells = []
        for condition, count in zip(
            ("H_RATE", "H_BURST", "H_CONTEXT", "H_MIXED"), (60, 80, 60, 28)
        ):
            rows = [r for r in records if r["method"] == method and r["condition"] == condition]
            five(rows)
            if any(int(r["requests"]) != count for r in rows):
                raise ValueError("Wrong active support")
            cells.append((sum(int(r["false_positives"]) for r in rows), 5 * count))
        cells.append((sum(x for x, _ in cells), 5 * 228))
        values.append([method, *[f"{100 * x / n:.2f}" for x, n in cells]])
    return values


def _cpu():
    names = {
        "ewp": "DoScope-Opt",
        "dense": "DoScope (Native)",
        "light_full": "Light serial",
        "light_short": "Light short-circuit",
        "light_parallel": "Light parallel",
        "strong_full": "Strong serial",
        "strong_short": "Strong short-circuit",
        "strong_parallel": "Strong parallel",
    }
    rows = read("cpu.csv")
    result = []
    for mode, name in names.items():
        group = [r for r in rows if r["mode"] == mode]
        if len(group) != 7 or {int(r["repeat"]) for r in group} != set(range(7)):
            raise ValueError("CPU repetitions")
        ms = [float(r["mean_ms"]) for r in group]
        if mode == "ewp":
            ref = mean(ms)
        result.append(
            [
                name,
                f"{mean(ms):.3f}",
                f"{stdev(ms):.3f}",
                f"{mean(float(r['p95_ms']) for r in group):.3f}",
                f"{mean(ms) / ref:.2f}",
            ]
        )
    return result


def _gateway():
    names = {
        "ewp": "DoScope-Opt",
        "dense": "DoScope (Native)",
        "legacy_dense": "DoScope (PyTorch)",
        "light_short": "Light cascade",
        "strong_short": "Strong cascade",
    }
    rows = read("gateway.csv")
    result = []
    for key, name in names.items():
        group = [r for r in rows if r["method"] == key]
        if len(group) != 3 or {int(r["repeat"]) for r in group} != {0, 1, 2}:
            raise ValueError("Gateway repetitions")
        result.append(
            [
                name,
                *[
                    f"{x:.2f}"
                    for x in [
                        sum(int(r["inspections_completed_in_issue_window"]) for r in group) / 90,
                        sum(int(r["timely"]) for r in group) / 180,
                        sum(int(r["inspections"]) for r in group) / 180,
                        mean(float(r["p95_ms"]) for r in group),
                    ]
                ],
            ]
        )
    return result


def tables():
    by_method = _classification()

    def row(method, columns):
        z = by_method[method]
        return [method, *[f"{100 * z[k]:.2f}" if k in z else "---" for k in columns]]

    return {
        "IV": [
            [
                "Method",
                "AUROC (%)",
                "F1 (%)",
                "Benign FPR (%)",
                "Macro-F1 (%)",
                "P-DoS Recall (%)",
                "C-DoS Recall (%)",
            ],
            *[row(m, COLUMNS) for m in METHODS],
        ],
        "V": [
            ["Variant", "Macro-F1 (%)", "P-DoS Recall (%)", "C-DoS Recall (%)", "FPR (%)"],
            *[
                row(m, ("macro_f1", "pressure_recall", "cost_recall", "benign_fpr"))
                for m in VARIANTS
            ],
        ],
        "VI": [
            ["Detector", "Rate (%)", "Burst (%)", "Context (%)", "Mixed (%)", "Overall (%)"],
            *_robustness(),
        ],
        "VII": [["Implementation", "Mean (ms)", "SD (ms)", "P95 (ms)", "Speedup (x)"], *_cpu()],
        "VIII": [
            ["Implementation", "Decisions/s", "Within 50 ms (%)", "Coverage (%)", "P95 (ms)"],
            *_gateway(),
        ],
    }


def matrices():
    result = []
    for file, field, names in [
        ("workflows.csv", "train", WORKFLOWS),
        ("families.csv", "training", FAMILIES),
    ]:
        rows = read(file)
        if len(rows) != len(names) ** 2 * 5:
            raise ValueError("Invalid transfer grid")
        matrix = np.empty((len(names), len(names)))
        for i, a in enumerate(names):
            for j, b in enumerate(names):
                group = [r for r in rows if r[field] == a and r["test"] == b]
                five(group)
                matrix[i, j] = mean(float(r["auroc"]) for r in group) * 100
        result.append(matrix)
    return result[0], overview(result[1])


def overview(matrix):
    # Equal weight per cell across the six measured families.
    m = np.vstack([matrix, matrix.mean(axis=0)])
    return np.column_stack([m, m.mean(axis=1)])


def write_tables(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for k, data in tables().items():
        with (folder / f"table-{k}.csv").open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(data)


def completion():
    """Section III-C uses 77 paired requests per condition from 78 issued."""
    data = read("completion.csv")
    values = {}
    for key in ("B", "F", "LP", "MIX"):
        rows = [r for r in data if r["condition"] == key]
        n = sum(int(r["paired"]) for r in rows)
        if n != 77 or len(rows) != 3:
            raise ValueError("Unmatched completion times")
        values[key] = sum(float(r["seconds"]) for r in rows) / n
    return values
