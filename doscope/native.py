"""Native CPU projection, using either dense convolutions or frozen EWP tables."""

from __future__ import annotations

import ctypes
import platform
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch


@lru_cache(maxsize=1)
def library():
    if platform.system() != "Linux":
        raise RuntimeError("Native C++17 kernel currently supports Linux hosts with g++.")
    compiler = shutil.which("g++")
    if compiler is None:
        raise RuntimeError("C++17 compiler 'g++' not found on PATH; install g++ to run native kernels.")
    source = Path(__file__).with_name("projection.cpp")
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "projection.so"
        flags = [
            "-O3",
            "-fno-fast-math",
            "-ffp-contract=off",
            "-std=c++17",
            "-shared",
            "-fPIC",
            "-march=native",
        ]
        subprocess.run([compiler, *flags, str(source), "-o", str(target)], check=True)
        loaded = ctypes.CDLL(str(target))
    loaded.doscope_project_pool.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    loaded.doscope_project_pool.restype = ctypes.c_int
    return loaded


def softmax(x):
    x = np.asarray(x)
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


class Native:
    def __init__(self, model, mode):
        if mode not in ("dense", "ewp") or model.variant != "doscope":
            raise ValueError("Requires a fitted DoScope model and a fixed kernel mode")
        self.mode = mode
        self.model = model.eval()
        self.rechecks = 0
        self.w = {
            k: np.array(v.detach().cpu().numpy(), dtype=np.float32, order="C", copy=True)
            for k, v in model.state_dict().items()
        }
        self.vocab_size = len(self.w["word_embedding.weight"])
        self.dense_kernels = [
            [
                np.ascontiguousarray(self.w[f"word_convolutions.{j}.weight"][:, :, k].T)
                for k in range(width)
            ]
            for j, width in enumerate((3, 5))
        ]
        self.tables = []
        if mode == "ewp":
            self.tables = [
                np.stack([self.w["word_embedding.weight"] @ kernel for kernel in block])
                for block in self.dense_kernels
            ]
        self.table_bytes = int(sum(t.nbytes for t in self.tables))
        if self.w["word_embedding.weight"].shape[1] != 48 or any(
            self.w[f"word_convolutions.{j}.weight"].shape != (32, 48, k)
            for j, k in enumerate((3, 5))
        ):
            raise ValueError(
                "Native kernel requires the fixed 48-dimensional embedding and 32-channel width-3/5 convolutions"
            )
        self.kernel = library()
        self.kernels = [np.ascontiguousarray(np.stack(k)) for k in self.dense_kernels]
        if np.any(self.w["word_embedding.weight"][0]):
            raise ValueError("PAD embedding must be exactly zero")

    def encode_spans(self, words):
        words = np.asarray(words)
        if words.ndim != 2 or words.shape[1] == 0 or words.dtype.kind not in "iu":
            raise ValueError("Integer two-dimensional word IDs required")
        if words.size and (words.min() < 0 or words.max() >= self.vocab_size):
            raise ValueError("Word ID outside frozen vocabulary")
        words = np.ascontiguousarray(words, dtype=np.int64)
        features = np.zeros((len(words), 64), dtype=np.float32)
        material = (words != 0).any(axis=1)
        for j, width in enumerate((3, 5)):
            table = self.tables[j].ctypes.data if self.mode == "ewp" else None
            code = self.kernel.doscope_project_pool(
                self.mode == "ewp",
                words.ctypes.data,
                len(words),
                words.shape[1],
                self.vocab_size,
                self.w["word_embedding.weight"].ctypes.data,
                self.kernels[j].ctypes.data,
                table,
                self.w[f"word_convolutions.{j}.bias"].ctypes.data,
                width,
                features.ctypes.data,
                64,
                j * 32,
            )
            if code:
                raise ValueError("Native kernel rejected an input ID")
        return features, material

    def linear(self, value, prefix):
        result = value @ self.w[prefix + ".weight"].T
        bias = self.w.get(prefix + ".bias")
        return result if bias is None else result + bias

    def logits(self, words, history):
        vectors, valid = self.encode_spans(words)
        score = self.linear(np.tanh(self.linear(vectors, "attention.0")), "attention.2").reshape(-1)
        score = np.where(valid, score, np.float32(-1e4))
        weights = softmax(score) * valid
        weights /= max(float(weights.sum()), 1e-12)
        text = (vectors * weights[:, None]).sum(axis=0)
        h = np.maximum(self.linear(history, "history.0"), 0)
        h = np.maximum(self.linear(h, "history.2"), 0)
        cost = self.linear(np.maximum(self.linear(text, "cost_head.0"), 0), "cost_head.2")
        pressure = self.linear(np.maximum(self.linear(h, "pressure_head.0"), 0), "pressure_head.2")
        return np.asarray([0.0, float(pressure[0]), float(cost[0])], dtype=np.float32)

    def probability(self, words, history, calibration):
        """Use PyTorch in the 1e-4 band around either decision boundary."""
        p = softmax(self.logits(words, history))
        q = softmax(np.log(np.clip(p.astype(float), 1.0e-12, 1)) / calibration["temperature"])
        if (
            np.diff(np.sort(p)[-2:])[0] <= 1e-4
            or abs(q[1:].sum() - calibration["attack_threshold"]) <= 1e-4
        ):
            self.rechecks += 1
            with torch.inference_mode():
                return (
                    self.model(
                        torch.as_tensor(words[None], dtype=torch.long),
                        torch.as_tensor(history[None], dtype=torch.float32),
                    )
                    .softmax(1)[0]
                    .numpy()
                )
        return p
