"""Command-line entry points for DoScope-Bench."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m doscope",
        allow_abbrev=False,
        description="DoScope-Bench v1.0.0 | Request-level dual-vector LLM DoS benchmark",
    )
    sub = parser.add_subparsers(dest="action", required=True)

    # Fixed manuscript reproduction and verification commands (strictly no extra export flags).
    sub.add_parser("verify", help="Verify SHA256SUMS, dataset contract, and expected paper tables.")
    sub.add_parser("reproduce", help="Verify data and rebuild Tables IV-VIII and Figures 1, 2, 5-9.")
    sub.add_parser("evaluate", help="Run the 5 frozen DoScope models on CPU and print Table IV row.")
    sub.add_parser("verify-native", help="Verify PyTorch vs C++ Dense vs EWP equivalence on all 11,024 requests.")
    sub.add_parser("verify-projection", help="Recompute Figure 7 t-SNE coordinates and verify agreement.")
    sub.add_parser("time-native", help="Benchmark local CPU C++ Dense and EWP latencies (Table VII sample).")

    # Refit commands (support optional --device cpu|cuda|auto).
    for name, desc in (
        ("refit-doscope", "Run 5 fresh DoScope fits and print the Table IV row."),
        ("refit-ablations", "Run 25 fresh Table V ablation fits."),
        ("refit-baselines", "Run fresh fits for the 10 Table IV/VI baselines (needs optional assets)."),
    ):
        p = sub.add_parser(name, help=desc)
        p.add_argument("--device", default="cpu", choices=("cpu", "cuda", "auto"))

    p_tr = sub.add_parser("refit-transfer", help="Run fresh fits for Figures 5, 6, and 8.")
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
        choices=("no_detector", "ewp", "dense", "legacy_dense", "light_short"),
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

    # Option A: extract frozen prompt representations for linear-probe baselines.
    p_enc = sub.add_parser(
        "extract-encoders",
        help="Extract frozen prompt embeddings (encoders/*.npz) from pretrained Hugging Face models.",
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
    p_enc.add_argument("--allow-download", action="store_true", help="Allow fetching models from Hugging Face Hub.")
    p_enc.add_argument("--no-quantize-wildguard", action="store_true", help="Disable 4-bit NF4 for WildGuard.")
    p_enc.add_argument("--batch-size", type=int, default=None)

    # Option C: causal PCAP -> inputs.npz feature extraction and audit.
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

    return parser


def main():
    args = _build_parser().parse_args()
    action = args.action
    from experiments.verify import integrity, verify

    if action in ("verify", "reproduce"):
        verify()
        if action == "reproduce":
            from experiments.aggregate import ROOT, completion, write_tables
            from plots import render

            render()
            write_tables(ROOT / "outputs/tables")
            times = completion()
            print("III-C (s)  " + "  ".join(f"{k} {v:.2f}" for k, v in times.items()))
            print("Tables IV–VIII and Figures 1, 2, 5–9 are in outputs/.")
        else:
            print("Benchmark and paper checks passed.")
        return

    integrity()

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
        )
        print(
            f"Wire extraction passed: {summary['episodes']} episode(s), "
            f"{summary['requests']} requests, keys={summary['keys']}, verified={summary['verified']}."
        )
        return

    import torch

    torch.set_num_threads(1)

    if action == "verify-native":
        from experiments.equivalence import check_native

        check_native()
        print("Native and EWP decision checks passed.")
    elif action == "verify-projection":
        from experiments.verify import verify_projection

        verify_projection()
        print("Figure 7 projection check passed.")
    elif action == "time-native":
        from experiments.latency import native_timing

        print("Local CPU timing, Table VII native rows only")
        print("Implementation   Mean (ms)   SD (ms)   P95 (ms)   Speedup")
        for mode, (avg, sd, p95, speed) in native_timing().items():
            print(f"{mode}   {avg:.3f}   {sd:.3f}   {p95:.3f}   {speed:.2f}")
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
    elif action == "refit-transfer":
        from experiments.refit import transfer_figures

        transfer_figures(device=args.device, out_dir=args.out)
        target = args.out if args.out is not None else "outputs/refits"
        print(f"Refitted Figures 5, 6 and 8 are in {target}/.")
    elif action in ("refit-ablations", "refit-baselines"):
        from experiments.refit import ablations, baselines

        print(f"New refits (device={args.device})")
        rows = ablations(device=args.device) if action == "refit-ablations" else baselines(device=args.device)
        for row in rows:
            print("  ".join(row))
    elif action == "benchmark-gateway":
        from doscope.gateway import run_gateway_benchmark

        pin = None
        if args.pin_cores:
            parts = [int(x.strip()) for x in args.pin_cores.split(",")]
            if len(parts) != 2:
                raise SystemExit("--pin-cores requires two comma-separated CPU core IDs, e.g. 0,1")
            pin = (parts[0], parts[1])
        rows = asyncio.run(
            run_gateway_benchmark(
                tuple(args.modes),
                rate=args.rate,
                seconds=args.seconds,
                repeats=args.repeats,
                defense=args.defense,
                pin_cores=pin,
            )
        )
        print(f"Live localhost gateway benchmark ({args.rate} rps x {args.seconds} s x {args.repeats} repeats)")
        print("Mode            Decisions/s   Within 50 ms (%)   Coverage (%)   P95 (ms)   Errors")
        for r in rows:
            if r["mode"] == "no_detector":
                print(
                    f"{r['mode']:14s}  {'---':>11s}   {'---':>16s}   "
                    f"{'---':>12s}   {'---':>8s}   {r['client_errors']:6d}"
                )
            else:
                print(
                    f"{r['mode']:14s}  {r['decisions_per_s']:11.2f}   {r['within_50ms_pct']:16.2f}   "
                    f"{r['coverage_pct']:12.2f}   {r['p95_ms']:8.2f}   {r['client_errors']:6d}"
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
            )
            print(f"Saved frozen encoder representations to {saved}")


if __name__ == "__main__":
    main()
