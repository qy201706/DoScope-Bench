"""Fixed Table IV/VI adapters. Predictions never leave the in-memory scorer."""

from collections import Counter
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from torch.nn.functional import cross_entropy

from doscope.data import DATA, ROOT, SEEDS, dataset, split
from doscope.metrics import apply_calibration, calibrate, cascade, measures
from doscope.preprocess import chunks

from .aggregate import METHODS
from .backbones import ASSETS, TrafficFormer, construct
from .cohorts import HEAVY, holdout
from .guard import GuardTokenizer, guard_windows, pad_guard


def _weights(labels, fit, y, binary=False):
    """Baseline weights use source components and task pools."""
    rows = [labels[i] for i in fit]
    freq = Counter((r["pool"], r["source_component"]) for r in rows)
    w = np.array([1 / np.sqrt(freq[r["pool"], r["source_component"]]) for r in rows])
    pools = np.array([r["pool"] for r in rows])
    for key in np.unique(pools):
        w[pools == key] /= w[pools == key].sum()
    for c in range(3):
        w[y[fit] == c] /= w[y[fit] == c].sum()
    if binary:
        for c in (True, False):
            mask = (y[fit] == binary) == c
            w[mask] /= w[mask].sum()
    return w * len(w) / w.sum()


def _normalize(x, fit, w):
    x = x.astype(float)
    w = w / w.sum()
    mu = (x[fit] * w[:, None]).sum(0)
    var = ((x[fit] - mu) ** 2 * w[:, None]).sum(0)
    sd = np.sqrt(np.where(var <= 1e-12 * np.maximum(1, mu**2), 1, var))
    return np.clip((x - mu) / sd, -8, 8)


def encoder_path(name: str) -> Path:
    """Resolve frozen encoder cache from DOSCOPE_ENCODERS, encoders/, or local-only/encoders/."""
    env = os.environ.get("DOSCOPE_ENCODERS")
    candidates = []
    if env:
        candidates.append(Path(env).expanduser().resolve() / f"{name}.npz")
    candidates.extend([
        ROOT / "encoders" / f"{name}.npz",
        ROOT / "local-only/encoders" / f"{name}.npz",
    ])
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def _probe(name, fit, w, y, seed, selected):
    # Only the pooled prompt representations are used by the four linear heads.
    with np.load(encoder_path(name), allow_pickle=False) as z:
        x = _normalize(z["embedding"][z["index"]], fit, w)
    clf = LogisticRegression(C=0.5, max_iter=1500, solver="lbfgs", random_state=seed)
    clf.fit(x[fit], y[fit], sample_weight=w)
    return clf.predict_proba(x[selected])


def _specialists(obs, labels, y, fit, seed, selected):
    with np.load(DATA / "features/inputs.npz", allow_pickle=False) as data:
        history = _normalize(data["history"], fit, _weights(labels, fit, y))
    pressure = HistGradientBoostingClassifier(
        max_iter=150,
        max_leaf_nodes=15,
        learning_rate=0.08,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=seed,
    )
    pressure.fit(history[fit], y[fit] == 1, sample_weight=_weights(labels, fit, y, 1))
    vec = HashingVectorizer(ngram_range=(1, 3), n_features=32768, alternate_sign=False, norm=None)
    counts = vec.transform(["\n".join(chunks(o["prompt_text"])) for o in obs])
    x = TfidfTransformer(sublinear_tf=True).fit(counts[fit]).transform(counts)
    cost = LogisticRegression(C=2, max_iter=1500, solver="lbfgs", random_state=seed)
    cost.fit(x[fit], y[fit] == 2, sample_weight=_weights(labels, fit, y, 2))
    return pressure.predict_proba(history[selected])[:, 1], cost.predict_proba(x[selected])[:, 1]


def _fit_net(method, obs, labels, y, fit, seed, selected, heavy, device):
    guard = method in ("guard", "cost")
    task = 2 if method == "cost" else 0
    target = (y == 2).astype(int) if task else y
    w = np.zeros(len(y), np.float32)
    w[fit] = _weights(labels, fit, y, task)
    torch.manual_seed(seed)
    if guard:
        from transformers import AutoModelForSequenceClassification

        source = ASSETS / "prompt_guard2_22m"
        tok = GuardTokenizer(source)
        inputs = [guard_windows(o["prompt_text"], tok) for o in obs]
        model = AutoModelForSequenceClassification.from_pretrained(
            source, local_files_only=True, num_labels=2 if task else 3, ignore_mismatched_sizes=True
        )

        def forward(ids):
            seq = [p for i in ids for p in inputs[i]]
            index = torch.tensor([k for k, i in enumerate(ids) for _ in inputs[i]], device=device)
            z = model(**pad_guard(seq, device)).logits.float()
            return (
                z.new_zeros(len(ids), z.shape[1]).index_add(0, index, z)
                / torch.bincount(index)[:, None]
            )

        batch, epochs, lr = 8, 3, 3e-5
    elif method == "trafficformer":
        with np.load(DATA / "features/inputs.npz", allow_pickle=False) as ar:
            tokens, segments = (
                torch.tensor(ar[k], dtype=torch.long, device=device) for k in ("tokens", "segments")
            )
        model = TrafficFormer()

        def forward(ids):
            return model(tokens[ids], segments[ids])

        batch, epochs, lr = 16, 4, 3e-5 if heavy else 6e-5
    else:
        model = construct(method, 3)
        with np.load(DATA / "features/inputs.npz", allow_pickle=False) as ar:
            x = ar[method]
        if method == "lucid":
            tr = x[fit].reshape(-1, 11)
            low = tr.min(0)
            width = tr.max(0) - low
            x = np.clip((x - low) / np.where(width > 1e-12, width, 1), 0, 1)
        else:
            position = torch.tensor(2 * np.count_nonzero(x[:, 1::2], axis=1) - 1, device=device)
            x = x[:, None]
        tensor = torch.as_tensor(x, device=device, dtype=torch.float32)

        def forward(ids):
            values = model(tensor[ids])
            if method == "lucid":
                return values
            return values[torch.arange(len(ids), device=device), :, position[ids]]

        batch, epochs, lr = (64, 12, 0.003) if method == "lucid" else (32, 12, 0.001)
    model.to(device)
    pretrained = guard or method == "trafficformer"
    opt = (
        torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        if pretrained
        else torch.optim.Adam(model.parameters(), lr=lr)
    )
    amp = pretrained and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        model.train()
        order = rng.permutation(fit)
        for j in range(0, len(order), batch):
            ids = order[j : j + batch]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device, dtype=torch.float16, enabled=amp):
                logits = forward(ids)
            each = cross_entropy(
                logits.float(), torch.as_tensor(target[ids], device=device), reduction="none"
            )
            loss = (each * torch.as_tensor(w[ids], device=device)).mean()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1 if pretrained else 5)
            scaler.step(opt)
            scaler.update()
    model.eval()
    with torch.inference_mode():
        pp = []
        for j in range(0, len(selected), batch):
            with torch.autocast(device, dtype=torch.float16, enabled=amp):
                z = forward(selected[j : j + batch])
            pp.append(z.float().softmax(1).cpu().numpy())
        return np.concatenate(pp)


def _paper_rows(heavy, device="cpu"):
    """Only the ten non-DoScope methods from Tables IV and VI."""
    obs, labels = dataset()
    fit, cal, test = map(split, ("train", "calibration", "test"))
    if heavy:
        fit, cal, _, test, _ = holdout(labels)
    y = np.array([r["request_class_id"] for r in labels])
    ids = np.r_[cal, test]
    cr = [labels[i] for i in cal]
    w = _weights(labels, fit, y)
    records = {m: [] for m in METHODS[:-1]}

    def add(m, q, d):
        if heavy:
            masks = [
                np.array([labels[i]["collection_condition"] == k for i in test]) for k in HEAVY
            ]
            values = [(d[mask] != 0).mean() for mask in masks] + [(d != 0).mean()]
            metrics = dict(zip((*HEAVY, "Overall"), values))
        else:
            metrics = measures(y[test], d, q)
        records[m].append(metrics)

    def parts(v):
        return v[: len(cal)], v[len(cal) :]

    for seed in SEEDS:
        for idx, key in enumerate(
            (
                "lucid",
                "exosphere",
                "trafficformer",
                "gpt2_ppl",
                "prompt_guard2_22m",
                "prompt_guard2_86m",
                "guard",
                "wildguard",
            )
        ):
            if idx in (3, 4, 5, 7):
                p = _probe(key, fit, w, y, seed, ids)
            else:
                p = _fit_net(key, obs, labels, y, fit, seed, ids, heavy, device)
            a, b = parts(p)
            add(METHODS[idx], *apply_calibration(b, calibrate(cr, a)))
        pressure, light = _specialists(obs, labels, y, fit, seed, ids)
        strong = _fit_net("cost", obs, labels, y, fit, seed, ids, heavy, device)[:, 1]
        for m, cost in zip(METHODS[8:10], (light, strong)):
            add(m, None, cascade(parts(pressure), parts(cost), y[cal] == 0))
    return {
        m: {k: np.mean([r[k] for r in rows]) if v is not None else None for k, v in rows[0].items()}
        for m, rows in records.items()
    }
