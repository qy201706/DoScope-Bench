"""Compute only the Figure 1 panel matrices and same-bin strips."""

from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq

from doscope.data import DATA

TIMING = (
    "FLOW_DURATION_MILLISECONDS",
    "SRC_TO_DST_IAT_MIN",
    "SRC_TO_DST_IAT_MAX",
    "SRC_TO_DST_IAT_AVG",
    "SRC_TO_DST_IAT_STDDEV",
)
MIN_BLOCKS = 2


def unit_pearson(values):
    centered = values - np.mean(values, axis=-1, keepdims=True)
    norms = np.linalg.norm(centered, axis=-1, keepdims=True)
    return np.divide(centered, norms, out=np.full_like(centered, np.nan), where=norms > 0)


def aggregate(scores):
    scores = np.asarray(scores)
    support = np.isfinite(scores).sum(axis=0)
    usable = support >= MIN_BLOCKS
    med = np.full(support.shape, np.nan)
    med[usable] = np.nanmedian(scores[:, usable], axis=0)
    return np.clip(med, -1, 1), support


def matrix(pairs, n_bins, mean, scale):
    blocks = defaultdict(list)
    for p in pairs:
        blocks[p["block"]].append(p)
    profiles, exact = [], []
    same_time_n = np.zeros(n_bins, dtype=int)
    for block_pairs in blocks.values():
        bins = [np.array([p[f"{side}_bin"] for p in block_pairs]) for side in ("isolated", "mixed")]
        vectors = [
            (np.log1p([[p[f"{side}_{f}"] for f in TIMING] for p in block_pairs]) - mean) / scale
            for side in ("isolated", "mixed")
        ]
        unit_profiles = []
        for offsets, values in zip(bins, vectors, strict=True):
            profile = np.full((n_bins, len(TIMING)), np.nan)
            for j in np.unique(offsets):
                profile[j] = np.median(values[offsets == j], axis=0)
            unit_profiles.append(unit_pearson(profile))
        profiles.append(unit_profiles[1] @ unit_profiles[0].T)

        pair_r = np.sum(unit_pearson(vectors[0]) * unit_pearson(vectors[1]), axis=1)
        valid = (bins[0] == bins[1]) & np.isfinite(pair_r)
        same_time_n += np.bincount(bins[0][valid], minlength=n_bins)
        diag = np.full(n_bins, np.nan)
        for j in np.unique(bins[0][valid]):
            diag[j] = np.median(pair_r[valid & (bins[0] == j)])
        exact.append(diag)
    heat, heat_n = aggregate(profiles)
    strip, strip_n = aggregate(exact)
    return heat, heat_n, strip, strip_n, same_time_n


def reference_scale(pairs):
    reference = np.log1p([[p[f"isolated_{f}"] for f in TIMING] for p in pairs])
    mean, scale = reference.mean(axis=0), reference.std(axis=0)
    if np.any(scale <= 0):
        raise ValueError("A timing column is constant in the isolated reference")
    return mean, scale


def profiles():
    pairs = pq.read_table(DATA / "timing-pairs.parquet").to_pylist()
    mean, scale = reference_scale(pairs)
    heat, strip = {}, {}
    for label in ("pressure", "cost"):
        for scenario in ("D1", "D2"):
            case = label, scenario
            selected = [p for p in pairs if (p["label"], p["scenario"]) == case]
            heat[case], _, strip[case], _, _ = matrix(selected, 21, mean, scale)
    return heat, strip
