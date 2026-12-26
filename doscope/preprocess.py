"""Bounded text fragments and train-only weighted scaling."""

import re
from collections import Counter

import numpy as np

TOKEN = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff]|[^\W\d_\u3400-\u4dbf\u4e00-\u9fff]+(?:'[^\W\d_\u3400-\u4dbf\u4e00-\u9fff]+)?|\d+(?:\.\d+)?|[^\w\s]",
    re.UNICODE,
)


def tokens(text, normalize_numbers=False):
    values = TOKEN.findall(text.lower())
    return ["<number>" if normalize_numbers and t[0].isdigit() else t for t in values]


def vocabulary(chunks, normalize_numbers=False, maximum=16382):
    counts = Counter(
        t for parts in chunks for text in parts for t in tokens(text, normalize_numbers)
    )
    return [t for t, _ in sorted(counts.items(), key=lambda x: (-x[1], x[0]))[:maximum]]


def chunks(text):
    """Segment at the first newline and keep at most 1,536 characters."""
    boundary = text.find("\n") + 1
    first = min(256, boundary if boundary > 0 else len(text))
    if len(text) <= 1536:
        return [text[:first]] + [text[j : j + 256] for j in range(first, len(text), 256)]
    starts = [first + round(j * (len(text) - first - 256) / 4) for j in range(5)]
    return [text[:first]] + [text[start : start + 256] for start in starts]


def fitting_weights(rows):
    counts = Counter(r["prompt_id"] for r in rows)
    w = np.array([1 / counts[r["prompt_id"]] for r in rows])
    y = np.array([r["request_class_id"] for r in rows])
    for c in np.unique(y):
        selected = y == c
        w[selected] /= w[selected].sum()
    return w * len(w) / w.sum()


class Preprocessor:
    def __init__(self, obs, labels, fit, raw):
        self.weights = fitting_weights([labels[i] for i in fit])
        self.vocab = {
            w: i + 2 for i, w in enumerate(vocabulary(chunks(obs[i]["prompt_text"]) for i in fit))
        }
        x = raw[fit].astype(float)
        w = self.weights / self.weights.sum()
        self.mean = (x * w[:, None]).sum(0)
        var = ((x - self.mean) ** 2 * w[:, None]).sum(0)
        self.scale = np.sqrt(np.where(var <= 1e-12 * np.maximum(1.0, self.mean**2), 1.0, var))

    def normalize(self, raw):
        return np.clip((raw - self.mean) / self.scale, -8, 8).astype(np.float32)

    def pack(self, obs):
        ids = np.zeros((len(obs), 8, 256), dtype=np.int16)
        for i, row in enumerate(obs):
            parts = chunks(row["prompt_text"])
            slots = [0] if len(parts) == 1 else [*range(len(parts) - 1), 7]
            for j, s in zip(slots, parts):
                t = tokens(s)
                ids[i, j, : len(t)] = [self.vocab.get(x, 1) for x in t]
        return ids
