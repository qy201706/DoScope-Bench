"""Offline CPU timing on the fixed 160-request cohort (Table VII). No sockets or gateway traffic."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from statistics import mean, stdev
import time
from time import perf_counter_ns

import numpy as np

from doscope.data import DATA, SEEDS, dataset, split
from doscope.metrics import apply_calibration
from doscope.preprocess import Preprocessor, chunks, tokens

from .aggregate import INPUT

ALL_TIMING_MODES = (
    "dense",
    "ewp",
    "light_full",
    "light_short",
    "light_parallel",
    "strong_full",
    "strong_short",
    "strong_parallel",
)

TIMING_DISPLAY_NAMES = {
    "ewp": "DoScope-Opt",
    "dense": "DoScope (Native)",
    "light_full": "Light serial",
    "light_short": "Light short-circuit",
    "light_parallel": "Light parallel",
    "strong_full": "Strong serial",
    "strong_short": "Strong short-circuit",
    "strong_parallel": "Strong parallel",
}


class Cascade:
    """Cost has precedence. Both specialists return a calibrated Boolean."""

    def __init__(self, pressure, cost):
        self.pressure = pressure
        self.cost = cost
        self.pool = ThreadPoolExecutor(max_workers=2)

    def predict(self, body, h, mode):
        if mode == "parallel":
            pressure = self.pool.submit(self.pressure, h)
            cost = self.pool.submit(self.cost, body)
            c, p = cost.result(), pressure.result()
        elif mode in ("full", "short"):
            c = self.cost(body)
            if mode == "short" and c:
                return 2
            p = self.pressure(h)
        else:
            raise ValueError("Invalid cascade topology")
        return 2 if c else int(p)

    def close(self):
        self.pool.shutdown()


def _load_timing_samples() -> tuple[dict, list[tuple[bytes, np.ndarray, str]]]:
    plan = json.loads((INPUT / "cpu-inputs.json").read_text(encoding="utf-8"))
    obs, labels = dataset()
    with np.load(DATA / "features/inputs.npz", allow_pickle=False) as data:
        raw = data["history"]
    samples = []
    for i, seed in zip(plan["indices"], plan["seeds"], strict=True):
        body = dict(
            plan["template"],
            seed=seed,
            messages=[dict(role="user", content=obs[i]["prompt_text"])],
        )
        samples.append((json.dumps(body, ensure_ascii=False).encode(), raw[i], labels[i]["pool"]))
    if len(samples) != 160:
        raise ValueError(f"Expected 160 timing cohort requests; got {len(samples)}")
    return plan, samples


def _measure_detailed(samples, engines, *, repeats: int = 7) -> dict:
    """Run 7 paired randomized rounds on identical serialized JSON + saved causal history."""
    predictions = {}
    short_skips = {}
    parallel_both_ran = {}
    for m, fn in engines.items():
        preds = []
        skips = 0
        both = 0
        for raw_body, h, _ in samples:
            d = fn(json.loads(raw_body), h)
            preds.append(int(d))
            detail = getattr(fn, "last_detail", None)
            if callable(detail):
                detail = detail()
            if isinstance(detail, dict):
                if detail.get("pressure_skipped"):
                    skips += 1
                if detail.get("branches_executed") == ["cost", "pressure"]:
                    both += 1
        predictions[m] = preds
        short_skips[m] = skips
        parallel_both_ran[m] = both

    if "dense" in predictions and "ewp" in predictions:
        if predictions["dense"] != predictions["ewp"]:
            raise ValueError("Native Dense and EWP decisions differ on timing cohort")
    for branch in ("light", "strong"):
        present = [branch + "_" + t for t in ("full", "short", "parallel") if (branch + "_" + t) in predictions]
        if len(present) > 1:
            ref_pred = predictions[present[0]]
            for other in present[1:]:
                if predictions[other] != ref_pred:
                    raise ValueError(f"Cascade topology decisions differ: {present[0]} vs {other}")

    stats: dict[str, list[tuple[float, float]]] = {m: [] for m in engines}
    run_records: list[dict] = []
    for repeat in range(repeats):
        rng = np.random.default_rng(2026110101 + repeat)
        for m in rng.permutation(list(engines)):
            m_str = str(m)
            elapsed = []
            for i in rng.permutation(len(samples)):
                encoded, h, _ = samples[int(i)]
                start = perf_counter_ns()
                decision = engines[m_str](json.loads(encoded), h)
                elapsed.append((perf_counter_ns() - start) * 1e-6)
                if int(decision) != predictions[m_str][int(i)]:
                    raise ValueError(f"Non-deterministic decision for {m_str} at sample {i}")
            run_mean = float(np.mean(elapsed))
            run_p95 = float(np.quantile(elapsed, 0.95))
            stats[m_str].append((run_mean, run_p95))
            run_records.append(dict(mode=m_str, repeat=repeat, mean_ms=run_mean, p95_ms=run_p95))

    ref_mode = "ewp" if "ewp" in stats else next(iter(stats))
    ref = mean(x for x, _ in stats[ref_mode])
    summary = {}
    for m, runs in stats.items():
        means, p95s = zip(*runs)
        avg = float(mean(means))
        sd = float(stdev(means)) if len(means) > 1 else 0.0
        p95 = float(mean(p95s))
        summary[m] = dict(
            display_name=TIMING_DISPLAY_NAMES.get(m, m),
            mean_ms=avg,
            sd_ms=sd,
            p95_ms=p95,
            speedup_vs_ewp=avg / ref,
            timed_calls=repeats * len(samples),
            short_circuit_skips_per_round=short_skips[m],
            parallel_both_branches_per_round=parallel_both_ran[m],
        )
    return dict(
        requests=len(samples),
        repeats=repeats,
        total_timed_calls=repeats * len(samples) * len(engines),
        reference_mode=ref_mode,
        summary=summary,
        per_repeat=run_records,
    )


def _measure(samples, engines):
    """Backward-compatible wrapper returning {mode: (mean, sd, p95, speedup)}."""
    raw_samples = [(b, h, "") if len(t) == 2 else t for t in samples for b, h in [t[:2]]]
    res = _measure_detailed(raw_samples, engines, repeats=7)
    return {
        m: (v["mean_ms"], v["sd_ms"], v["p95_ms"], v["speedup_vs_ewp"])
        for m, v in res["summary"].items()
    }


def _make_native_predictor(mode: str, prep: Preprocessor, plan: dict):
    from doscope.model import frozen
    from doscope.native import Native

    t0 = time.perf_counter()
    runtime = Native(frozen(SEEDS[0]), mode)
    load_s = time.perf_counter() - t0

    def predict(body, history):
        parts = chunks(body["messages"][0]["content"])
        spans = [[prep.vocab.get(x, 1) for x in tokens(part)] for part in parts]
        words = np.zeros((len(spans), max(1, max(map(len, spans)))), np.int64)
        for i, ids in enumerate(spans):
            words[i, : len(ids)] = ids
        p = runtime.probability(words, prep.normalize(history), plan)
        return int(apply_calibration(p[None], plan)[1][0])

    predict.runtime = runtime
    predict.load_s = load_s
    return predict


def native_timing():
    import torch

    torch.set_num_threads(1)
    plan, samples = _load_timing_samples()
    obs, labels = dataset()
    with np.load(DATA / "features/inputs.npz", allow_pickle=False) as data:
        raw = data["history"]
    prep = Preprocessor(obs, labels, split("train"), raw)
    engines = {m: _make_native_predictor(m, prep, plan) for m in ("dense", "ewp")}
    res = _measure_detailed(samples, engines, repeats=7)
    return {
        m: (v["mean_ms"], v["sd_ms"], v["p95_ms"], v["speedup_vs_ewp"])
        for m, v in res["summary"].items()
    }


def all_timing(
    *,
    modes: tuple[str, ...] = ALL_TIMING_MODES,
    repeats: int = 7,
    pin_cores: tuple[int, int] | None = None,
    specialists_dir: Path | None = None,
    assets_dir: Path | None = None,
    strong_weights: Path | None = None,
    out_path: Path | None = None,
) -> dict:
    """Measure all 8 Table VII implementations (or a chosen subset) over paired randomized runs.

    Covers Dense, EWP, Light (serial/short/parallel), and Strong (serial/short/parallel) on
    the fixed 160-request calibration cohort (5 pools x 32 requests) with single-threaded
    numerical libraries and optional 2-physical-core CPU affinity pinning.
    """
    import torch

    for m in modes:
        if m not in ALL_TIMING_MODES:
            raise ValueError(f"Unknown timing mode {m!r}; expected subset of {ALL_TIMING_MODES}")

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    if pin_cores is not None and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, set(pin_cores))

    plan, samples = _load_timing_samples()
    obs, labels = dataset()
    with np.load(DATA / "features/inputs.npz", allow_pickle=False) as data:
        raw = data["history"]
    prep = Preprocessor(obs, labels, split("train"), raw)

    engines: dict = {}
    load_times_s: dict[str, float] = {}
    cascades_to_close = []
    sources: dict[str, dict] = {}

    try:
        for mode in modes:
            if mode in ("dense", "ewp"):
                pred_fn = _make_native_predictor(mode, prep, plan)
                engines[mode] = pred_fn
                load_times_s[mode] = pred_fn.load_s
                sources[mode] = dict(table_bytes=pred_fn.runtime.table_bytes)
            else:
                from doscope.cascades import SpecialistCascade

                kind, topology = mode.split("_", 1)
                t0 = time.perf_counter()
                pair = SpecialistCascade(
                    kind,
                    specialists_dir=specialists_dir,
                    assets_dir=assets_dir,
                    strong_weights=strong_weights,
                )
                load_s = time.perf_counter() - t0
                cascades_to_close.append(pair)

                def _make_cascade_fn(p_obj, topo):
                    def _fn(body, history):
                        return p_obj.predict(body, history, topo)

                    _fn.last_detail = lambda: p_obj.last_detail
                    return _fn

                engines[mode] = _make_cascade_fn(pair, topology)
                load_times_s[mode] = load_s
                sources[mode] = dict(
                    pressure_source=pair.pressure_source,
                    cost_source=pair.cost_source,
                    pressure_threshold=pair.pressure_threshold,
                    cost_threshold=pair.cost_threshold,
                )

        result = _measure_detailed(samples, engines, repeats=repeats)
        for m in modes:
            result["summary"][m]["load_s"] = load_times_s[m]
            result["summary"][m]["assets"] = sources[m]
        result["pin_cores"] = list(pin_cores) if pin_cores is not None else None
        result["affinity"] = (
            sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
        )
        result["modes"] = list(modes)

        if out_path is not None:
            dest = Path(out_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        return result
    finally:
        for pair in cascades_to_close:
            pair.close()
