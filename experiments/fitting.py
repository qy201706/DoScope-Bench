"""Fixed training recipe and frozen-checkpoint inference for the paper cohorts."""

import os

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from doscope.data import DATA, SEEDS, dataset, split
from doscope.metrics import apply_calibration, calibrate, measures
from doscope.model import DoScope, frozen
from doscope.preprocess import Preprocessor


def resolve_device(device: str = "cpu") -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device not in ("cpu", "cuda"):
        raise ValueError(f"Unsupported device: {device!r} (choose 'cpu', 'cuda', or 'auto')")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    return device


class Study:
    def __init__(self, fit=None, flow=False, device="cpu"):
        self.obs, self.labels = dataset()
        self.device = resolve_device(device)
        self.fit = split("train") if fit is None else np.asarray(fit, dtype=int)
        if not len(self.fit) or not np.isin(self.fit, split("train")).all():
            raise ValueError("Only training rows may enter preprocessing")
        with np.load(DATA / "features/inputs.npz", allow_pickle=False) as arrays:
            raw = arrays["nfstream" if flow else "history"]
        self.pre = Preprocessor(self.obs, self.labels, self.fit, raw)
        self.words = torch.from_numpy(self.pre.pack(self.obs))
        self.history = torch.from_numpy(self.pre.normalize(raw))
        self.y = np.array([r["request_class_id"] for r in self.labels])
        self.weights = np.zeros(len(self.y), np.float32)
        self.weights[self.fit] = self.pre.weights

    def train(self, seed, variant="doscope"):
        if seed not in SEEDS or (variant == "nfstream") != (self.history.shape[1] == 19):
            raise ValueError("Unsupported fit")
        if self.device == "cuda":
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        torch.manual_seed(seed)
        if self.device == "cuda":
            torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(True)
        rng = np.random.default_rng(seed)
        model = DoScope(len(self.pre.vocab) + 2, variant).to(self.device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        for _ in range(24):
            order = rng.permutation(self.fit)
            for i in range(0, len(order), 64):
                ids = order[i : i + 64]
                opt.zero_grad(set_to_none=True)
                pred = model(
                    self.words[ids].long().to(self.device),
                    self.history[ids].to(self.device),
                )
                loss = (
                    cross_entropy(
                        pred,
                        torch.from_numpy(self.y[ids]).to(self.device),
                        reduction="none",
                    )
                    * torch.from_numpy(self.weights[ids]).to(self.device)
                ).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                opt.step()
        return model.cpu().eval()

    @torch.inference_mode()
    def probabilities(self, model, idx):
        device = self.device
        model = model.to(device).eval()
        batches = []
        for i in range(0, len(idx), 128):
            ids = idx[i : i + 128]
            out = model(
                self.words[ids].long().to(device),
                self.history[ids].to(device),
            )
            batches.append(out.softmax(1).cpu().numpy())
        model.cpu()
        return np.concatenate(batches)

    def evaluate(self, model, cal, test):
        if not np.isin(cal, split("calibration")).all() or not np.isin(test, split("test")).all():
            raise ValueError("Evaluation cohorts are not isolated")
        point = calibrate([self.labels[i] for i in cal], self.probabilities(model, cal))
        return apply_calibration(self.probabilities(model, test), point)


def main_scores(refit=False, variant="doscope", device="cpu"):
    study = Study(flow=variant == "nfstream", device=device)
    values = []
    for seed in SEEDS:
        model = study.train(seed, variant) if refit else frozen(seed)
        test = split("test")
        q, d = study.evaluate(model, split("calibration"), test)
        values.append(measures(study.y[test], d, q))
    return {k: np.mean([r[k] for r in values]) for k in values[0]}
