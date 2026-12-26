"""Optional refits only. Reproduction from archived measurements never trains."""

from pathlib import Path

from doscope.data import ROOT

from .aggregate import COLUMNS, METHODS, VARIANTS, tables


def doscope_only(device="cpu"):
    from .fitting import main_scores

    value = main_scores(True, "doscope", device=device)
    return [
        tables()["IV"][0],
        ["DoScope", *[f"{100 * value[k]:.2f}" for k in COLUMNS]],
    ]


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
    from .cohorts import HEAVY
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
            "or `python -m doscope extract-encoders`) and pinned third-party assets listed in REPRODUCING.md.\n"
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


def transfer_figures(device="cpu", out_dir=None):
    from plots import transfer, workloads

    from .fitting import resolve_device
    from .transfer import heavy_workloads, transfer_matrices

    resolved = resolve_device(device)
    dest = Path(out_dir) if out_dir is not None else ROOT / "outputs/refits"
    if out_dir is None and dest.exists():
        raise FileExistsError(
            "outputs/refits already exists; pass --out <dir> or remove outputs/refits first."
        )
    transfer.FIG_DIR = dest / "figures"
    transfer.PREVIEW_DIR = dest / "previews"
    transfer.apply_style()
    workloads.scores(heavy_workloads(device=resolved))
    workflows, attacks = transfer_matrices(device=resolved)
    workloads.transfer(workflows)
    transfer.render_fig8(attacks)
