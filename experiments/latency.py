"""Offline timing on the 160-request CPU cohort. No sockets or gateway traffic."""

import json
from concurrent.futures import ThreadPoolExecutor
from statistics import mean, stdev
from time import perf_counter_ns

import numpy as np
import torch

from doscope.data import DATA, SEEDS, dataset, split
from doscope.metrics import apply_calibration
from doscope.model import frozen
from doscope.native import Native
from doscope.preprocess import Preprocessor, chunks, tokens

from .aggregate import INPUT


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


def _measure(samples, engines):
    predictions = {m: [f(json.loads(body), h) for body, h in samples] for m, f in engines.items()}
    if predictions["dense"] != predictions["ewp"]:
        raise ValueError("Kernel decisions differ")
    for branch in ("light", "strong"):
        if branch + "_full" in engines and not (
            predictions[branch + "_full"]
            == predictions[branch + "_short"]
            == predictions[branch + "_parallel"]
        ):
            raise ValueError("Cascade decisions differ")
    stats = {m: [] for m in engines}
    for repeat in range(7):
        rng = np.random.default_rng(2026110101 + repeat)
        for m in rng.permutation(list(engines)):
            elapsed = []
            for i in rng.permutation(len(samples)):
                encoded, h = samples[i]
                start = perf_counter_ns()
                decision = engines[m](json.loads(encoded), h)
                elapsed.append((perf_counter_ns() - start) * 1e-6)
                if decision != predictions[m][i]:
                    raise ValueError("Non-deterministic decision")
            stats[m].append((np.mean(elapsed), np.quantile(elapsed, 0.95)))
    ref = mean(x for x, _ in stats["ewp"])
    return {
        m: (mean(x), stdev(x), mean(p), mean(x) / ref)
        for m, runs in stats.items()
        for x, p in [zip(*runs)]
    }


def native_timing():
    torch.set_num_threads(1)
    plan = json.loads((INPUT / "cpu-inputs.json").read_text())
    obs, labels = dataset()
    with np.load(DATA / "features/inputs.npz", allow_pickle=False) as data:
        raw = data["history"]
    prep = Preprocessor(obs, labels, split("train"), raw)
    samples = []
    for i, seed in zip(plan["indices"], plan["seeds"], strict=True):
        body = dict(
            plan["template"], seed=seed, messages=[dict(role="user", content=obs[i]["prompt_text"])]
        )
        samples.append((json.dumps(body, ensure_ascii=False).encode(), raw[i]))
    if len(samples) != 160:
        raise ValueError("Changed timing cohort")

    def predictor(mode):
        runtime = Native(frozen(SEEDS[0]), mode)

        def predict(body, history):
            parts = chunks(body["messages"][0]["content"])
            spans = [[prep.vocab.get(x, 1) for x in tokens(part)] for part in parts]
            words = np.zeros((len(spans), max(1, max(map(len, spans)))), np.int64)
            for i, ids in enumerate(spans):
                words[i, : len(ids)] = ids
            p = runtime.probability(words, prep.normalize(history), plan)
            return int(apply_calibration(p[None], plan)[1][0])

        return predict

    return _measure(samples, {m: predictor(m) for m in ("dense", "ewp")})
