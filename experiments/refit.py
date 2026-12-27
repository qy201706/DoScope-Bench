"""Optional refits only. Reproduction from archived measurements never trains."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

from doscope.data import ROOT, SEEDS, dataset, split

from .aggregate import COLUMNS, METHODS, VARIANTS, tables
from .cohorts import HEAVY


def doscope_only(device="cpu"):
    from .fitting import main_scores

    value = main_scores(True, "doscope", device=device)
    return [
        tables()["IV"][0],
        ["DoScope", *[f"{100 * value[k]:.2f}" for k in COLUMNS]],
    ]


def heavy_doscope_refit(device="cpu", out_dir: Path | None = None) -> dict:
    """Refit 5 DoScope models for Table VI and Figure 5 and optionally persist summaries."""
    from .fitting import resolve_device
    from .transfer import heavy_doscope

    resolved = resolve_device(device)
    result = heavy_doscope(device=resolved)
    tvi = result["table_vi"]
    table_rows = [
        tables()["VI"][0],
        [
            "DoScope",
            *[f"{100.0 * tvi[k]['fpr']:.2f}" for k in (*HEAVY, "Overall")],
        ],
    ]
    result["table_vi_rows"] = table_rows
    if out_dir is not None:
        dest = Path(out_dir)
        dest.mkdir(parents=True, exist_ok=True)
        with (dest / "table-VI-doscope.csv").open("w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerows(table_rows)
        (dest / "heavy-doscope-refit.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
    return result


def ablations(device="cpu"):
    from .fitting import main_scores

    out = [tables()["V"][0]]
    for method, key in zip(VARIANTS, ("history", "text", "wordbag", "nfstream", "doscope")):
        value = main_scores(True, key, device=device)
        out.append(
            [
                method,
                *[
                    f"{100 * value[k]:.2f}"
                    for k in ("macro_f1", "pressure_recall", "cost_recall", "benign_fpr")
                ],
            ]
        )
    return out


def baselines(device="cpu"):
    from .backbones import ASSETS
    from .baselines import _paper_rows, encoder_path
    from .fitting import resolve_device

    resolved = resolve_device(device)
    files = [
        encoder_path(name)
        for name in ("gpt2_ppl", "prompt_guard2_22m", "prompt_guard2_86m", "wildguard")
    ]
    files.extend(
        ASSETS / n
        for n in (
            "repos/trafficformer/uer",
            "repos/trafficformer/models/bert/base_config.json",
            "repos/exosphere/model.py",
            "trafficformer-pretrained/nomoe_bertflow_pre-trained_model.bin-120000",
            "prompt_guard2_22m/tokenizer.json",
            "prompt_guard2_22m/config.json",
            "prompt_guard2_22m/model.safetensors",
        )
    )
    missing = [str(p) for p in files if not p.exists()]
    if missing:
        raise SystemExit(
            "Full baseline refits need optional encoder caches (Zenodo DoScope-Bench-encoders-v1.0.0.tar.gz "
            "or `python -m doscope extract-encoders`) and pinned third-party assets listed in README.md.\n"
            f"Missing: {', '.join(missing[:5])}" + (f" (+{len(missing) - 5} more)" if len(missing) > 5 else "")
        )
    out = []
    for heavy, table, keys in [(False, "IV", COLUMNS), (True, "VI", (*HEAVY, "Overall"))]:
        results = _paper_rows(heavy, device=resolved)
        out.append(tables()[table][0])
        for method in METHODS[:-1]:
            row = results[method]
            out.append(
                [method, *["---" if row[k] is None else f"{row[k] * 100:.2f}" for k in keys]]
            )
    return out


def strong_cost_refit(
    *,
    device: str = "cpu",
    out_dir: Path | None = None,
    seed: int = SEEDS[0],
    assets_dir: Path | None = None,
) -> dict:
    """Train the binary (num_labels=2) Prompt Guard 2 22M Strong Cost specialist and CPU-FP32 calibrate it.

    Allows external researchers who obtain meta-llama/Llama-Prompt-Guard-2-22M under Meta's
    license to produce their own local Strong Cascade Cost checkpoint for `time-all` and
    `benchmark-gateway --modes strong_short`.
    """
    import torch
    from torch.nn.functional import cross_entropy
    from transformers import AutoModelForSequenceClassification

    from .backbones import ASSETS
    from .baselines import _weights
    from .fitting import resolve_device
    from .guard import GuardTokenizer, guard_windows, pad_guard

    resolved = resolve_device(device)
    base_assets = Path(assets_dir).expanduser().resolve() if assets_dir is not None else ASSETS
    source = base_assets / "prompt_guard2_22m"
    required = [source / f for f in ("config.json", "tokenizer.json", "model.safetensors")]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Base meta-llama/Llama-Prompt-Guard-2-22M checkpoint is required to refit Strong Cost.\n"
            f"Missing: {', '.join(missing)}\n"
            "Obtain revision 11614a155199674a0a95e6602d6ab0417b790ed0 under Meta's Llama Community "
            "License and place it under external/prompt_guard2_22m/ (or set DOSCOPE_ASSETS)."
        )

    dest = Path(out_dir) if out_dir is not None else base_assets / f"strong_cost_{seed}"
    dest.mkdir(parents=True, exist_ok=True)

    obs, labels = dataset()
    fit, cal = split("train"), split("calibration")
    y = np.array([r["request_class_id"] for r in labels], dtype=np.int64)
    target = (y == 2).astype(np.int64)
    w = np.zeros(len(y), dtype=np.float32)
    w[fit] = _weights(labels, fit, y, 2)

    tok = GuardTokenizer(source)
    inputs = [guard_windows(o["prompt_text"], tok) for o in obs]
    torch.manual_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        source, local_files_only=True, num_labels=2, ignore_mismatched_sizes=True
    ).to(resolved)

    def forward(ids, dev):
        seq = [p for i in ids for p in inputs[i]]
        index = torch.tensor([k for k, i in enumerate(ids) for _ in inputs[i]], device=dev)
        z = model(**pad_guard(seq, dev)).logits.float()
        return (
            z.new_zeros(len(ids), z.shape[1]).index_add(0, index, z)
            / torch.bincount(index)[:, None]
        )

    opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
    amp = resolved == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    rng = np.random.default_rng(seed)
    for _ in range(3):
        model.train()
        order = rng.permutation(fit)
        for j in range(0, len(order), 8):
            ids = order[j : j + 8]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(resolved, dtype=torch.float16, enabled=amp):
                logits = forward(ids, resolved)
            each = cross_entropy(
                logits.float(), torch.as_tensor(target[ids], device=resolved), reduction="none"
            )
            loss = (each * torch.as_tensor(w[ids], device=resolved)).mean()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

    # Calibrate on CPU FP32 (matching deployment execution precision) over calibration split.
    model = model.cpu().eval()
    cal_scores = []
    with torch.inference_mode():
        for j in range(0, len(cal), 16):
            z = forward(cal[j : j + 16], "cpu")
            cal_scores.append(z.softmax(1)[:, 1].numpy())
    scores = np.concatenate(cal_scores)
    benign_mask = y[cal] == 0
    normal = np.sort(scores[benign_mask])
    thr = float(normal[math.ceil(0.995 * len(normal)) - 1])

    state_np = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    weights_path = dest / "weights.npz"
    np.savez_compressed(weights_path, **state_np)
    cal_info = dict(
        seed=seed,
        num_labels=2,
        cost_threshold=thr,
        per_branch_fpr_budget=0.005,
        calibration_requests=len(cal),
        benign_support=int(benign_mask.sum()),
        device="CPU FP32",
    )
    (dest / "calibration.json").write_text(json.dumps(cal_info, indent=2) + "\n", encoding="utf-8")
    return dict(weights_path=str(weights_path), calibration=cal_info)


def transfer_figures(device="cpu", out_dir=None):
    from plots import transfer, workloads

    from .fitting import resolve_device
    from .transfer import heavy_doscope, transfer_matrices

    resolved = resolve_device(device)
    dest = Path(out_dir) if out_dir is not None else ROOT / "outputs/refits"
    if out_dir is None and dest.exists():
        raise FileExistsError(
            "outputs/refits already exists; pass --out <dir> or remove outputs/refits first."
        )
    dest.mkdir(parents=True, exist_ok=True)
    transfer.FIG_DIR = dest / "figures"
    transfer.PREVIEW_DIR = dest / "previews"
    transfer.apply_style()

    heavy_res = heavy_doscope(device=resolved)
    workloads.scores(heavy_res["histogram"], unbinned_rates=heavy_res["fig5_metrics"])
    tvi = heavy_res["table_vi"]
    with (dest / "table-VI-doscope.csv").open("w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(
            [
                tables()["VI"][0],
                ["DoScope", *[f"{100.0 * tvi[k]['fpr']:.2f}" for k in (*HEAVY, "Overall")]],
            ]
        )
    (dest / "fig5-metrics.json").write_text(
        json.dumps(
            dict(
                protocol=heavy_res["protocol"],
                table_vi=heavy_res["table_vi"],
                fig5_metrics=heavy_res["fig5_metrics"],
                per_seed=heavy_res["per_seed"],
            ),
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    workflows, attacks = transfer_matrices(device=resolved)
    workloads.transfer(workflows)
    transfer.render_fig8(attacks)
