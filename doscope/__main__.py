"""Command-line entry points for DoScope-Bench."""

from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path


def _parse_pin_cores(spec: str | None) -> tuple[int, int] | None:
    if not spec:
        return None
    parts = [int(x.strip()) for x in spec.split(",")]
    if len(parts) != 2:
        raise SystemExit("--pin-cores requires two comma-separated CPU core IDs, e.g. 0,1")
    return (parts[0], parts[1])


def _require_torch():
    # Must be exported before CUDA/cuBLAS initializes so deterministic GPU refits succeed.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        import torch
    except ImportError:
        raise SystemExit(
            "PyTorch is required for this command. Install CPU PyTorch first:\n"
            "  python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.0\n"
            "  python -m pip install -r requirements.txt -e '.[gateway,wire]'"
        )
    return torch


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m doscope",
        allow_abbrev=False,
        description="DoScope-Bench v1.0.1 | Request-level dual-vector LLM DoS benchmark",
    )
    sub = parser.add_subparsers(dest="action", required=True)

    # Fixed manuscript reproduction and verification commands (strictly no arbitrary export/metric/split flags).
    p_ver = sub.add_parser(
        "verify",
        help="Verify SHA256SUMS, dataset/pairing contracts, and expected paper tables.",
    )
    p_ver.add_argument(
        "--check-encoders",
        action="store_true",
        help="Also verify optional frozen encoder caches under encoders/.",
    )
    p_ver.add_argument(
        "--check-pcaps",
        action="store_true",
        help="Also verify optional raw/prefix PCAP manifests and checksums under pcaps/.",
    )
    sub.add_parser("reproduce", help="Verify data and rebuild Tables IV-VIII and Figures 1, 2, 5-9.")
    sub.add_parser("evaluate", help="Run the 5 frozen DoScope models on CPU and print Table IV row.")
    sub.add_parser("verify-native", help="Verify PyTorch vs C++ Dense vs EWP equivalence on all 11,024 requests.")
    sub.add_parser("verify-projection", help="Recompute Figure 7 t-SNE coordinates and verify agreement.")
    sub.add_parser("time-native", help="Benchmark local CPU C++ Dense and EWP latencies (Table VII native rows).")

    # Full Table VII 8-implementation timing.
    p_ta = sub.add_parser(
        "time-all",
        help="Benchmark all 8 Table VII implementations (Dense, EWP, Light/Strong x serial/short/parallel).",
    )
    p_ta.add_argument(
        "--modes",
        nargs="+",
        default=[
            "dense",
            "ewp",
            "light_full",
            "light_short",
            "light_parallel",
            "strong_full",
            "strong_short",
            "strong_parallel",
        ],
        choices=(
            "dense",
            "ewp",
            "light_full",
            "light_short",
            "light_parallel",
            "strong_full",
            "strong_short",
            "strong_parallel",
        ),
    )
    p_ta.add_argument("--repeats", type=int, default=7, help="Paired randomized repetitions (default: 7).")
    p_ta.add_argument(
        "--pin-cores",
        type=str,
        default=None,
        help="Optional two comma-separated physical CPU core IDs (e.g., 0,1).",
    )
    p_ta.add_argument("--specialists-dir", type=Path, default=None, help="Directory with Light specialist weights.")
    p_ta.add_argument("--assets-dir", type=Path, default=None, help="Directory with prompt_guard2_22m config/tokenizer.")
    p_ta.add_argument("--strong-weights", type=Path, default=None, help="Path to fine-tuned binary Strong Cost weights.npz.")
    p_ta.add_argument("--out", type=Path, default=None, help="Optional JSON output path for detailed timings.")

    # Refit commands (support optional --device cpu|cuda|auto).
    for name, desc in (
        ("refit-doscope", "Run 5 fresh DoScope fits and print the Table IV row."),
        ("refit-ablations", "Run 25 fresh Table V ablation fits."),
        ("refit-baselines", "Run fresh fits for the 10 Table IV/VI baselines (needs optional assets)."),
    ):
        p = sub.add_parser(name, help=desc)
        p.add_argument("--device", default="cpu", choices=("cpu", "cuda", "auto"))

    p_hd = sub.add_parser(
        "refit-heavy-doscope",
        help="Run 5 fresh DoScope heavy-benign holdout fits and report Table VI row + Figure 5 metrics.",
    )
    p_hd.add_argument("--device", default="cpu", choices=("cpu", "cuda", "auto"))
    p_hd.add_argument("--out", type=Path, default=None, help="Optional output directory for CSV/JSON summary.")

    p_sc = sub.add_parser(
        "refit-strong-cost",
        help="Train the binary (num_labels=2) Prompt Guard 2 22M Strong Cost specialist and CPU-FP32 calibrate it.",
    )
    p_sc.add_argument("--device", default="cpu", choices=("cpu", "cuda", "auto"))
    p_sc.add_argument("--assets-dir", type=Path, default=None, help="Directory containing prompt_guard2_22m/.")
    p_sc.add_argument("--out", type=Path, default=None, help="Output directory for weights.npz and calibration.json.")

    p_tr = sub.add_parser("refit-transfer", help="Run fresh fits for Table VI DoScope and Figures 5, 6, and 8.")
    p_tr.add_argument("--device", default="cpu", choices=("cpu", "cuda", "auto"))
    p_tr.add_argument("--out", type=Path, default=None, help="Output directory (default: outputs/refits).")

    # Live localhost gateway + null-backend load benchmark (Table VIII / Fig. 9).
    p_gw = sub.add_parser(
        "benchmark-gateway",
        help="Run sustained open-loop gateway -> observer/router -> null-backend benchmark (Table VIII).",
    )
    p_gw.add_argument(
        "--modes",
        nargs="+",
        default=["ewp", "dense"],
        choices=("no_detector", "ewp", "dense", "legacy_dense", "light_short", "strong_short"),
    )
    p_gw.add_argument("--rate", type=int, default=200, help="Offered requests/s (default: 200).")
    p_gw.add_argument("--seconds", type=int, default=30, help="Issue window duration in seconds (default: 30).")
    p_gw.add_argument("--repeats", type=int, default=3, help="Physical repetitions per mode (default: 3).")
    p_gw.add_argument("--defense", action="store_true", help="Actively reject predicted attacks (HTTP 429).")
    p_gw.add_argument(
        "--pin-cores",
        type=str,
        default=None,
        help="Optional comma-separated two CPU core IDs for gateway,worker pinning (e.g., 0,1).",
    )
    p_gw.add_argument("--drain-timeout", type=float, default=None, help="Seconds to wait for post-window queue drain.")
    p_gw.add_argument("--specialists-dir", type=Path, default=None, help="Directory with Light specialist weights.")
    p_gw.add_argument("--assets-dir", type=Path, default=None, help="Directory with prompt_guard2_22m config/tokenizer.")
    p_gw.add_argument("--strong-weights", type=Path, default=None, help="Path to fine-tuned binary Strong Cost weights.npz.")
    p_gw.add_argument("--out", type=Path, default=None, help="Optional JSON output path for detailed per-run telemetry.")

    # Extract frozen prompt representations for linear-probe baselines.
    p_enc = sub.add_parser(
        "extract-encoders",
        help="Extract frozen prompt embeddings (encoders/*.npz) from pinned pretrained Hugging Face models.",
    )
    p_enc.add_argument(
        "--models",
        nargs="+",
        default=["gpt2_ppl", "prompt_guard2_22m", "prompt_guard2_86m", "wildguard"],
        choices=("gpt2_ppl", "prompt_guard2_22m", "prompt_guard2_86m", "wildguard"),
    )
    p_enc.add_argument("--device", default="auto", choices=("cpu", "cuda", "auto"))
    p_enc.add_argument("--assets-dir", type=Path, default=None, help="Directory holding local model folders.")
    p_enc.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: encoders/).")
    p_enc.add_argument("--allow-download", action="store_true", help="Allow fetching pinned revisions from HF Hub.")
    p_enc.add_argument("--no-quantize-wildguard", action="store_true", help="Disable 4-bit NF4 for WildGuard.")
    p_enc.add_argument("--batch-size", type=int, default=None)
    p_enc.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing encoder cache.")

    # Causal PCAP -> inputs.npz feature extraction and audit.
    p_wire = sub.add_parser(
        "extract-wire",
        help="Reconstruct ingress HTTP/1.1 requests from PCAPs and extract/verify network features.",
    )
    p_wire.add_argument("--pcap-dir", type=Path, default=None, help="Directory of raw .pcap[.zst] captures.")
    p_wire.add_argument("--prefix-dir", type=Path, default=None, help="Directory of prefix .pcap[.zst] captures.")
    p_wire.add_argument("--episode", type=str, default=None, help="Single episode_id to extract/verify.")
    p_wire.add_argument("--out", type=Path, default=None, help="Optional .npz output path.")
    p_wire.add_argument("--verify", action="store_true", help="Assert agreement with data/features/inputs.npz.")
    p_wire.add_argument("--with-nfstream", action="store_true", help="Also extract/verify 19 NFStreamer features.")
    p_wire.add_argument("--with-trafficformer", action="store_true", help="Also build/verify TrafficFormer tokens.")
    p_wire.add_argument("--workers", type=int, default=1, help="Parallel worker processes across windows (default: 1).")

    return parser


def main():
    args = _build_parser().parse_args()
    action = args.action
    from experiments.verify import integrity, verify

    if action in ("verify", "reproduce"):
        try:
            report = verify(
                check_encoders=getattr(args, "check_encoders", False),
                check_pcaps=getattr(args, "check_pcaps", False),
            )
        except FileNotFoundError as exc:
            raise SystemExit(f"ERROR: {exc}")
        if action == "reproduce":
            from experiments.aggregate import ROOT, completion, write_tables
            from plots import render

            render()
            write_tables(ROOT / "outputs/tables")
            times = completion()
            n_label = "all-78" if report["logical_checks"]["completion_all78_checked"] else "77-paired"
            print(f"III-C ({n_label}, s)  " + "  ".join(f"{k} {v:.2f}" for k, v in times.items()))
            print("Tables IV–VIII and Figures 1, 2, 5–9 are in outputs/.")
        else:
            fi = report["file_integrity"]
            lc = report["logical_checks"]
            print(
                f"File integrity: PASS ({fi['core_files']} core files"
                + (f", {fi['supplement_files']} supplement files" if fi["supplement_files"] else "")
                + ")"
            )
            print(
                f"Logical checks: PASS ({lc['windows']} windows, {lc['prompts']} prompts, "
                f"{lc['requests']} requests, {lc['matched_blocks']} paired blocks, "
                f"gateway_54={lc['gateway_full_54_checked']}, "
                f"completion_78={lc['completion_all78_checked']})"
            )
            if "encoders" in report:
                print(f"Encoder caches: PASS ({len(report['encoders']['encoders'])} caches verified)")
            if "pcaps" in report:
                pc = report["pcaps"]
                print(
                    f"PCAP archives: PASS (raw={pc['raw_checked']}, prefix={pc['prefix_checked']}, "
                    f"decompressed={pc['decompressed_checked']})"
                )
        return

    try:
        integrity()
    except FileNotFoundError as exc:
        raise SystemExit(f"ERROR: {exc}")

    if action == "extract-wire":
        from experiments.wire import extract_wire

        summary = extract_wire(
            pcap_dir=args.pcap_dir,
            prefix_dir=args.prefix_dir,
            episode=args.episode,
            out_path=args.out,
            verify=args.verify,
            with_nfstream=args.with_nfstream,
            with_trafficformer=args.with_trafficformer,
            workers=args.workers,
        )
        print(
            f"Wire extraction passed: {summary['episodes']} episode(s), "
            f"{summary['requests']} requests, keys={summary['keys']}, verified={summary['verified']}."
        )
        return

    torch = _require_torch()
    torch.set_num_threads(1)

    if action == "verify-native":
        from experiments.equivalence import check_native

        rep = check_native()
        print(
            f"Native and EWP numerical equivalence on deployment seed {rep['deployment_seed']} "
            f"({rep['requests']:,} requests; scope: 1 deployment checkpoint, 5-seed eval in `evaluate`):"
        )
        for mode in ("dense", "ewp"):
            m = rep["modes"][mode]
            dc = m["deploy_calibration"]
            sc = m["single_calibration"]
            print(
                f"  {mode:5s} | deploy-cal max_abs={dc['max_probability_abs']:.3e} "
                f"(vs-batch={dc['max_probability_abs_vs_batch']:.3e}) "
                f"default_chg={dc['default_changes']} cal_chg={dc['workpoint_changes']} "
                f"rechecks={dc['rechecks']} | single-cal max_abs={sc['max_probability_abs']:.3e} "
                f"cal_chg={sc['workpoint_changes']} rechecks={sc['rechecks']} "
                f"| table_bytes={m['table_bytes']:,} build_ms={m['build_ms']:.1f}"
            )
        print(
            f"  PyTorch batch=1 vs batch=64 max_abs={rep['torch_single_vs_batch_max_abs']:.3e} "
            f"(0 deploy-cal diffs on all {rep['requests']:,} requests; 0 batch-cal diffs on test split)."
        )
    elif action == "verify-projection":
        from experiments.verify import verify_projection

        verify_projection()
        print("Figure 7 projection check passed (1,320 points, atol=5e-6).")
    elif action == "time-native":
        from experiments.latency import native_timing

        print("Local CPU timing, Table VII native rows only (160 requests x 7 paired runs)")
        print("Implementation   Mean (ms)   SD (ms)   P95 (ms)   Speedup")
        for mode, (avg, sd, p95, speed) in native_timing().items():
            print(f"{mode:15s}  {avg:9.3f}  {sd:8.3f}  {p95:8.3f}  {speed:7.2f}x")
    elif action == "time-all":
        from experiments.latency import all_timing

        pin = _parse_pin_cores(args.pin_cores)
        res = all_timing(
            modes=tuple(args.modes),
            repeats=args.repeats,
            pin_cores=pin,
            specialists_dir=args.specialists_dir,
            assets_dir=args.assets_dir,
            strong_weights=args.strong_weights,
            out_path=args.out,
        )
        print(
            f"Local CPU timing ({res['requests']} requests x {res['repeats']} paired runs = "
            f"{res['total_timed_calls']:,} calls; affinity={res['affinity']})"
        )
        print(
            f"{'Implementation':22s}  {'Mean (ms)':>9s}  {'SD (ms)':>8s}  {'P95 (ms)':>9s}  "
            f"{'Speedup':>8s}  {'Load (s)':>8s}  {'Skips/rd':>8s}"
        )
        for m in res["modes"]:
            v = res["summary"][m]
            print(
                f"{v['display_name']:22s}  {v['mean_ms']:9.3f}  {v['sd_ms']:8.3f}  "
                f"{v['p95_ms']:9.3f}  {v['speedup_vs_ewp']:7.2f}x  {v['load_s']:8.3f}  "
                f"{v['short_circuit_skips_per_round']:8d}"
            )
    elif action == "evaluate":
        from experiments.aggregate import COLUMNS, tables
        from experiments.fitting import main_scores

        values = main_scores()
        print("Table IV (five fitted DoScope models, CPU inference)")
        print("  ".join(tables()["IV"][0]))
        print("DoScope  " + "  ".join(f"{100 * values[k]:.2f}" for k in COLUMNS))
    elif action == "refit-doscope":
        from experiments.refit import doscope_only

        print(f"New DoScope refit (device={args.device})")
        for row in doscope_only(device=args.device):
            print("  ".join(row))
    elif action == "refit-heavy-doscope":
        from experiments.cohorts import HEAVY
        from experiments.refit import heavy_doscope_refit

        res = heavy_doscope_refit(device=args.device, out_dir=args.out)
        print(f"New heavy-benign DoScope refit (device={res['device']}, 5 seeds)")
        print("Table VI (active-phase heavy-benign FPR %, request-weighted over 5 x 228 = 1,140):")
        for row in res["table_vi_rows"]:
            print("  ".join(row))
        tvi = res["table_vi"]
        print(
            "Pooled FP counts: "
            + ", ".join(f"{k}={tvi[k]['fp']}/{tvi[k]['denominator']}" for k in (*HEAVY, "Overall"))
        )
        f5 = res["fig5_metrics"]
        print(
            f"Figure 5 full-window (benign={f5['benign_pooled']}, attack={f5['attack_pooled']}): "
            f"AUROC={100*f5['auroc']:.2f}%, F1={100*f5['f1']:.2f}%, "
            f"FPR={100*f5['fpr']:.2f}% ({f5['fp_pooled']}/{f5['benign_pooled']}), "
            f"FNR={100*f5['fnr']:.2f}% ({f5['fn_pooled']}/{f5['attack_pooled']})"
        )
        for s in res["per_seed"]:
            ac = s["table_vi_active"]
            counts = "/".join(str(ac["by_condition"][c]["fp"]) for c in HEAVY)
            f5s = s["fig5_full_window"]
            print(
                f"  seed={s['seed']}: active_fp=[{counts}] total={ac['overall_fp']}/228 "
                f"({100*ac['overall_fpr']:.2f}%) | full_fpr={100*f5s['fpr']:.2f}% "
                f"fnr={100*f5s['fnr']:.2f}% auroc={100*f5s['auroc']:.2f}% f1={100*f5s['f1']:.2f}%"
            )
    elif action == "refit-strong-cost":
        from experiments.refit import strong_cost_refit

        res = strong_cost_refit(
            device=args.device,
            out_dir=args.out,
            assets_dir=args.assets_dir,
        )
        cal = res["calibration"]
        print(
            f"Saved binary Strong Cost checkpoint to {res['weights_path']} "
            f"(CPU FP32 cost_threshold={cal['cost_threshold']:.6f}, benign_support={cal['benign_support']})."
        )
    elif action == "refit-transfer":
        from experiments.refit import transfer_figures

        transfer_figures(device=args.device, out_dir=args.out)
        target = args.out if args.out is not None else "outputs/refits"
        print(f"Refitted Table VI DoScope and Figures 5, 6, and 8 are in {target}/.")
    elif action in ("refit-ablations", "refit-baselines"):
        from experiments.refit import ablations, baselines

        print(f"New refits (device={args.device})")
        rows = ablations(device=args.device) if action == "refit-ablations" else baselines(device=args.device)
        for row in rows:
            print("  ".join(row))
    elif action == "benchmark-gateway":
        from doscope.gateway import run_gateway_benchmark

        pin = _parse_pin_cores(args.pin_cores)
        rows = asyncio.run(
            run_gateway_benchmark(
                tuple(args.modes),
                rate=args.rate,
                seconds=args.seconds,
                repeats=args.repeats,
                defense=args.defense,
                pin_cores=pin,
                drain_timeout=args.drain_timeout,
                specialists_dir=args.specialists_dir,
                assets_dir=args.assets_dir,
                strong_weights=args.strong_weights,
                out_path=args.out,
            )
        )
        print(
            f"Live localhost gateway benchmark ({args.rate} rps x {args.seconds} s x {args.repeats} repeats; "
            f"defense={args.defense}, pin_cores={pin})"
        )
        print(
            "Mode            Decisions/s  Within50ms(%)  Coverage(%)   P95(ms)  FwdP95(ms)  "
            "Bypass  Timeouts  TransErr  BackendAck"
        )
        for r in rows:
            fwd = f"{r['forwarding_p95_ms']:10.2f}" if r["forwarding_p95_ms"] is not None else f"{'---':>10s}"
            if r["mode"] == "no_detector":
                print(
                    f"{r['mode']:14s}  {'N/A':>11s}  {'N/A':>13s}  {'N/A':>11s}  {'N/A':>8s}  "
                    f"{fwd}  {r['no_decisions']:6d}  {r['client_timeouts']:8d}  "
                    f"{r['client_transport_errors']:8d}  {r['backend_accepted']:10d}"
                )
            else:
                print(
                    f"{r['mode']:14s}  {r['decisions_per_s']:11.2f}  {r['within_50ms_pct']:13.2f}  "
                    f"{r['coverage_pct']:11.2f}  {r['p95_ms']:8.2f}  {fwd}  {r['no_decisions']:6d}  "
                    f"{r['client_timeouts']:8d}  {r['client_transport_errors']:8d}  {r['backend_accepted']:10d}"
                )
    elif action == "extract-encoders":
        from experiments.encoders import extract_encoder

        for model_name in args.models:
            saved = extract_encoder(
                model_name,
                out_dir=args.out_dir,
                assets_dir=args.assets_dir,
                device=args.device,
                local_only=not args.allow_download,
                quantize_wildguard=not args.no_quantize_wildguard,
                batch_size=args.batch_size,
                overwrite=args.overwrite,
            )
            print(f"Saved frozen encoder representations to {saved}")


if __name__ == "__main__":
    main()
