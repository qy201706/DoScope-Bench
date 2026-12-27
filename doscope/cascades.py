"""Frozen and locally-refittable Light & Strong specialist cascades (Tables IV, VII, VIII).

Both cascades share a behavioral HGB Pressure branch and Cost-first precedence:
  - Light cascade:  TF-IDF LogisticRegression Cost branch + behavioral HGB Pressure branch
  - Strong cascade: Fine-tuned binary (num_labels=2) Prompt Guard 2 22M Cost branch + behavioral HGB Pressure branch

Topologies:
  - full     (serial):       always runs Cost, then Pressure
  - short    (short-circuit): runs Cost first; skips Pressure iff cost_score > cost_threshold
  - parallel:                runs Cost and Pressure concurrently on a 2-thread pool

Strict asset discipline:
  - Strong cascade NEVER substitutes an un-finetuned base checkpoint, a 3-class model,
    or cached predictions. If fine-tuned binary weights or Prompt Guard 2 22M config/tokenizer
    are missing, loading fails immediately with actionable instructions.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

from doscope.data import DATA, ROOT, SEEDS, dataset, split
from doscope.preprocess import chunks


def _resolve_specialists_dir(explicit: Path | None = None) -> Path | None:
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit).expanduser().resolve())
    env = os.environ.get("DOSCOPE_SPECIALISTS")
    if env:
        candidates.append(Path(env).expanduser().resolve())
    candidates.extend([ROOT / "models/specialists", ROOT / "external/specialists"])
    for cand in candidates:
        if cand.is_dir():
            return cand
    return None


def _resolve_assets_dir(explicit: Path | None = None) -> Path:
    if explicit is not None:
        return Path(explicit).expanduser().resolve()
    env = os.environ.get("DOSCOPE_ASSETS")
    if env:
        return Path(env).expanduser().resolve()
    return (ROOT / "external").resolve()


def _resolve_strong_weights(
    explicit: Path | None = None,
    assets_dir: Path | None = None,
    seed: int = SEEDS[0],
) -> Path | None:
    candidates: list[Path] = []
    if explicit is not None:
        p = Path(explicit).expanduser().resolve()
        candidates.append(p / "weights.npz" if p.is_dir() else p)
    env = os.environ.get("DOSCOPE_STRONG_WEIGHTS")
    if env:
        p = Path(env).expanduser().resolve()
        candidates.append(p / "weights.npz" if p.is_dir() else p)
    assets = _resolve_assets_dir(assets_dir)
    candidates.extend(
        [
            assets / f"strong_cost_{seed}/weights.npz",
            assets / "strong_cost/weights.npz",
            ROOT / f"models/specialists/strong_cost_{seed}.npz",
        ]
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def load_specialist_calibration(
    specialists_dir: Path | None = None,
    strong_weights: Path | None = None,
    *,
    assets_dir: Path | None = None,
    seed: int = SEEDS[0],
) -> dict | None:
    """Load frozen CPU FP32 specialist thresholds if present."""
    candidates: list[Path] = []
    if specialists_dir is not None:
        candidates.append(Path(specialists_dir).expanduser().resolve() / "specialist-calibration.json")
    env = os.environ.get("DOSCOPE_SPECIALISTS")
    if env:
        candidates.append(Path(env).expanduser().resolve() / "specialist-calibration.json")
    candidates.extend(
        [
            ROOT / "paper/inputs/specialist-calibration.json",
            ROOT / "models/specialists/specialist-calibration.json",
        ]
    )
    cal = None
    for cand in candidates:
        if cand.is_file():
            cal = json.loads(cand.read_text(encoding="utf-8"))
            break
    # Allow local strong calibration override next to locally refitted strong weights
    # (honoring explicit CLI path, DOSCOPE_STRONG_WEIGHTS env var, and default assets lookup).
    resolved_sw = _resolve_strong_weights(strong_weights, assets_dir=assets_dir, seed=seed)
    if resolved_sw is not None:
        local_cal = (resolved_sw if resolved_sw.is_dir() else resolved_sw.parent) / "calibration.json"
        if local_cal.is_file():
            info = json.loads(local_cal.read_text(encoding="utf-8"))
            if "cost_threshold" in info:
                if cal is None:
                    cal = {}
                cal.setdefault("strong", {})
                cal["strong"]["cost_threshold"] = float(info["cost_threshold"])
    return cal


class PressureSpecialist:
    """Vectorized NumPy evaluator for the binary behavioral HGB Pressure branch."""

    def __init__(self, weights_path: Path):
        if not weights_path.is_file():
            raise FileNotFoundError(f"Pressure specialist weights not found: {weights_path}")
        self.weights_path = weights_path
        with np.load(weights_path, allow_pickle=False) as saved:
            mean = np.asarray(saved["scaler_mean"], dtype=np.float64)
            scale = np.asarray(saved["scaler_scale"], dtype=np.float64)
            # Legacy research format stores 3 leading header stats + 20 behavior features.
            self.mean = mean[3:] if len(mean) == 23 else mean
            self.scale = scale[3:] if len(scale) == 23 else scale
            if len(self.mean) != 20 or len(self.scale) != 20:
                raise ValueError(f"Expected 20 behavior scaler dims; got {len(self.mean)}")
            n_trees = int(saved["iterations"])
            trees = [saved[f"tree_{i}_0"] for i in range(n_trees)]
            width = max(len(t) for t in trees)
            self.nodes = np.zeros((n_trees, width), dtype=trees[0].dtype)
            self.nodes["is_leaf"] = 1
            for i, t in enumerate(trees):
                self.nodes[i, : len(t)] = t
            self.baseline = float(saved["baseline"].reshape(-1)[0])
        self.rows = np.arange(len(self.nodes))

    @classmethod
    def from_refit(cls, seed: int = SEEDS[0]) -> tuple["PressureSpecialist", float]:
        """Fit binary behavioral HGB from scratch on train split and calibrate on calibration split."""
        from sklearn.ensemble import HistGradientBoostingClassifier
        from experiments.baselines import _weights

        _, labels = dataset()
        fit, cal = split("train"), split("calibration")
        y = np.array([r["request_class_id"] for r in labels], dtype=np.int64)
        with np.load(DATA / "features/inputs.npz", allow_pickle=False) as data:
            raw_hist = data["history"].astype(np.float64)
        w_all = _weights(labels, fit, y)
        w_norm = w_all / w_all.sum()
        mu = (raw_hist[fit] * w_norm[:, None]).sum(0)
        var = ((raw_hist[fit] - mu) ** 2 * w_norm[:, None]).sum(0)
        sd = np.sqrt(np.where(var <= 1e-12 * np.maximum(1.0, mu**2), 1.0, var))
        hist_scaled = np.clip((raw_hist - mu) / sd, -8.0, 8.0)

        hgb = HistGradientBoostingClassifier(
            max_iter=150,
            max_leaf_nodes=15,
            learning_rate=0.08,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=seed,
        )
        hgb.fit(hist_scaled[fit], y[fit] == 1, sample_weight=_weights(labels, fit, y, 1))
        benign = y[cal] == 0
        p_cal = hgb.predict_proba(hist_scaled[cal])[:, 1]
        normal = np.sort(p_cal[benign])
        thr = float(normal[math.ceil(0.995 * len(normal)) - 1])

        obj = cls.__new__(cls)
        obj.weights_path = None
        obj.mean = mu
        obj.scale = sd
        trees = [p[0].nodes for p in hgb._predictors]
        width = max(len(t) for t in trees)
        obj.nodes = np.zeros((len(trees), width), dtype=trees[0].dtype)
        obj.nodes["is_leaf"] = 1
        for i, t in enumerate(trees):
            obj.nodes[i, : len(t)] = t
        obj.baseline = float(np.asarray(hgb._baseline_prediction).reshape(-1)[0])
        obj.rows = np.arange(len(trees))
        return obj, thr

    def score(self, history) -> float:
        x = np.clip((np.asarray(history, dtype=np.float64) - self.mean) / self.scale, -8.0, 8.0)
        at = np.zeros(len(self.nodes), dtype=int)
        for _ in range(self.nodes.shape[1]):
            node = self.nodes[self.rows, at]
            active = ~node["is_leaf"].astype(bool)
            if not active.any():
                break
            current = node[active]
            value = x[current["feature_idx"]]
            left = np.where(
                np.isnan(value), current["missing_go_to_left"], value <= current["num_threshold"]
            )
            at[active] = np.where(left, current["left"], current["right"])
        logit = self.baseline + float(self.nodes["value"][self.rows, at].sum())
        return float(1.0 / (1.0 + math.exp(-float(np.clip(logit, -700.0, 700.0)))))


class LightCostSpecialist:
    """Frozen (or locally refitted) TF-IDF LogisticRegression Cost branch."""

    def __init__(self, weights_path: Path):
        if not weights_path.is_file():
            raise FileNotFoundError(f"Light Cost specialist weights not found: {weights_path}")
        self.weights_path = weights_path
        with np.load(weights_path, allow_pickle=False) as saved:
            self.idf = np.asarray(saved["idf"], dtype=np.float64)
            self.coef = np.asarray(saved["coefficients"], dtype=np.float64)
            self.intercept = float(np.asarray(saved["intercept"], dtype=np.float64).reshape(-1)[0])
        self.vectorizer = HashingVectorizer(
            analyzer="word",
            ngram_range=(1, 3),
            n_features=32768,
            alternate_sign=False,
            norm=None,
            lowercase=True,
        )

    @classmethod
    def from_refit(cls, seed: int = SEEDS[0]) -> tuple["LightCostSpecialist", float]:
        from sklearn.feature_extraction.text import TfidfTransformer
        from sklearn.linear_model import LogisticRegression
        from experiments.baselines import _weights

        obs, labels = dataset()
        fit, cal = split("train"), split("calibration")
        y = np.array([r["request_class_id"] for r in labels], dtype=np.int64)
        vec = HashingVectorizer(
            analyzer="word",
            ngram_range=(1, 3),
            n_features=32768,
            alternate_sign=False,
            norm=None,
            lowercase=True,
        )
        counts = vec.transform(["\n".join(chunks(o["prompt_text"])) for o in obs])
        tfidf = TfidfTransformer(sublinear_tf=True).fit(counts[fit])
        x_text = tfidf.transform(counts)
        lr = LogisticRegression(C=2.0, max_iter=1500, solver="lbfgs", random_state=seed)
        lr.fit(x_text[fit], y[fit] == 2, sample_weight=_weights(labels, fit, y, 2))
        benign = y[cal] == 0
        c_cal = lr.predict_proba(x_text[cal])[:, 1]
        normal = np.sort(c_cal[benign])
        thr = float(normal[math.ceil(0.995 * len(normal)) - 1])

        obj = cls.__new__(cls)
        obj.weights_path = None
        obj.idf = np.asarray(tfidf.idf_, dtype=np.float64)
        obj.coef = np.asarray(lr.coef_, dtype=np.float64)
        obj.intercept = float(lr.intercept_[0])
        obj.vectorizer = vec
        return obj, thr

    def score(self, body: dict) -> float:
        text = "\n".join(m["content"] for m in body["messages"])
        x = self.vectorizer.transform(["\n".join(chunks(text))]).tocsr()
        if x.nnz:
            x.data = np.log(x.data) + 1.0
            x = x.multiply(self.idf).tocsr()
            norm = max(1e-12, float(math.sqrt(float(x.multiply(x).sum()))))
            x = x / norm
            logit = float((x @ self.coef.T)[0, 0]) + self.intercept
        else:
            logit = self.intercept
        return float(1.0 / (1.0 + math.exp(-float(np.clip(logit, -700.0, 700.0)))))


class StrongCostSpecialist:
    """Fine-tuned binary (num_labels=2) Prompt Guard 2 22M Cost branch on CPU FP32."""

    def __init__(
        self,
        *,
        assets_dir: Path | None = None,
        strong_weights: Path | None = None,
        seed: int = SEEDS[0],
    ):
        import torch

        try:
            from transformers import AutoConfig, AutoModelForSequenceClassification
        except ImportError as exc:
            raise RuntimeError(
                "Strong cascade requires `transformers` and `tokenizers` "
                "(install `pip install -e '.[baselines]'`)."
            ) from exc

        from experiments.guard import GuardTokenizer, guard_windows, pad_guard

        torch.set_num_threads(1)
        assets = _resolve_assets_dir(assets_dir)
        base_dir = assets / "prompt_guard2_22m"
        for fname in ("config.json", "tokenizer.json"):
            if not (base_dir / fname).is_file():
                raise FileNotFoundError(
                    f"Missing Prompt Guard 2 22M asset: {base_dir / fname}. "
                    "Obtain meta-llama/Llama-Prompt-Guard-2-22M "
                    "(revision 11614a155199674a0a95e6602d6ab0417b790ed0) under Meta's Llama "
                    "Community License and set --assets-dir or DOSCOPE_ASSETS."
                )

        weights_path = _resolve_strong_weights(strong_weights, assets_dir=assets, seed=seed)
        if weights_path is None:
            raise FileNotFoundError(
                "Fine-tuned binary Strong Cost checkpoint (weights.npz) not found. "
                "Strong cascade strictly requires the fine-tuned binary (num_labels=2) "
                "Prompt Guard 2 22M checkpoint (never substitutes an un-finetuned or 3-class model). "
                "Provide --strong-weights / DOSCOPE_STRONG_WEIGHTS, or train locally with "
                "`python -m doscope refit-strong-cost`."
            )

        with np.load(weights_path, allow_pickle=False) as z:
            if "classifier.weight" not in z.files:
                raise ValueError(f"Missing classifier.weight in {weights_path}")
            head_shape = tuple(z["classifier.weight"].shape)
            if head_shape[0] != 2:
                raise ValueError(
                    f"Strong Cost requires a binary (num_labels=2) classifier head; "
                    f"got classifier.weight shape {head_shape} in {weights_path}"
                )
            state = {k: torch.from_numpy(np.array(z[k], copy=True)) for k in z.files}

        cfg = AutoConfig.from_pretrained(base_dir, local_files_only=True)
        cfg.num_labels = 2
        self.model = AutoModelForSequenceClassification.from_config(cfg)
        self.model.load_state_dict(state, strict=True)
        self.model.float().eval()

        self.tokenizer = GuardTokenizer(base_dir)
        self._guard_windows = guard_windows
        self._pad_guard = pad_guard
        self.weights_path = weights_path
        self.base_dir = base_dir

    def score(self, body: dict) -> float:
        import torch

        text = "\n".join(m["content"] for m in body["messages"])
        batch = self._pad_guard(self._guard_windows(text, self.tokenizer), "cpu")
        with torch.inference_mode():
            logits = self.model(**batch).logits.float().mean(0, keepdim=True)
            return float(torch.softmax(logits, 1)[0, 1].item())


class SpecialistCascade:
    """Cost-first specialist cascade supporting full (serial), short (short-circuit), and parallel."""

    def __init__(
        self,
        kind: str,
        *,
        specialists_dir: Path | None = None,
        assets_dir: Path | None = None,
        strong_weights: Path | None = None,
        seed: int = SEEDS[0],
        allow_light_refit: bool = True,
    ):
        if kind not in ("light", "strong"):
            raise ValueError(f"Unknown cascade kind {kind!r}; expected 'light' or 'strong'")
        self.kind = kind
        self.pool = ThreadPoolExecutor(max_workers=2)
        self.last_detail: dict = {}

        spec_dir = _resolve_specialists_dir(specialists_dir)
        cal = load_specialist_calibration(
            spec_dir, strong_weights=strong_weights, assets_dir=assets_dir, seed=seed
        )

        # Load Pressure specialist (frozen weights preferred; optional deterministic refit fallback).
        p_path = None
        if spec_dir is not None:
            for cand in (
                spec_dir / f"behavior_pressure_{seed}.npz",
                spec_dir / "behavior_pressure.npz",
                spec_dir / f"behavior_pressure/seed-{seed}/weights.npz",
            ):
                if cand.is_file():
                    p_path = cand
                    break

        refit_p_thr = None
        if p_path is not None:
            self.pressure = PressureSpecialist(p_path)
            self.pressure_source = str(p_path)
        elif allow_light_refit:
            self.pressure, refit_p_thr = PressureSpecialist.from_refit(seed=seed)
            self.pressure_source = f"refit(seed={seed})"
        else:
            raise FileNotFoundError(
                f"Frozen Pressure specialist weights not found under {spec_dir}. "
                "Unpack DoScope-Bench-supplement-v1.0.1.tar.gz or pass --specialists-dir."
            )

        refit_c_thr = None
        if kind == "light":
            c_path = None
            if spec_dir is not None:
                for cand in (
                    spec_dir / f"tfidf_cost_{seed}.npz",
                    spec_dir / "tfidf_cost.npz",
                    spec_dir / f"tfidf_cost/seed-{seed}/weights.npz",
                ):
                    if cand.is_file():
                        c_path = cand
                        break
            if c_path is not None:
                self.cost = LightCostSpecialist(c_path)
                self.cost_source = str(c_path)
            elif allow_light_refit:
                self.cost, refit_c_thr = LightCostSpecialist.from_refit(seed=seed)
                self.cost_source = f"refit(seed={seed})"
            else:
                raise FileNotFoundError(
                    f"Frozen TF-IDF Cost specialist weights not found under {spec_dir}. "
                    "Unpack DoScope-Bench-supplement-v1.0.1.tar.gz or pass --specialists-dir."
                )
        else:
            self.cost = StrongCostSpecialist(
                assets_dir=assets_dir, strong_weights=strong_weights, seed=seed
            )
            self.cost_source = str(self.cost.weights_path)

        # Resolve thresholds strictly matching loaded weights.
        if kind == "light":
            if p_path is not None and c_path is not None and cal and "light" in cal:
                self.pressure_threshold = float(cal["light"]["pressure_threshold"])
                self.cost_threshold = float(cal["light"]["cost_threshold"])
            elif refit_p_thr is not None and refit_c_thr is not None:
                self.pressure_threshold = refit_p_thr
                self.cost_threshold = refit_c_thr
            else:
                # Recompute missing branch threshold cleanly on calibration split if only one was refit.
                self.pressure_threshold = (
                    float(cal["light"]["pressure_threshold"])
                    if (p_path is not None and cal and "light" in cal)
                    else refit_p_thr
                )
                self.cost_threshold = (
                    float(cal["light"]["cost_threshold"])
                    if (c_path is not None and cal and "light" in cal)
                    else refit_c_thr
                )
                if self.pressure_threshold is None or self.cost_threshold is None:
                    raise FileNotFoundError(
                        "specialist-calibration.json is required alongside frozen specialist weights."
                    )
        else:
            if not cal or "strong" not in cal or "cost_threshold" not in cal["strong"]:
                raise FileNotFoundError(
                    "CPU FP32 calibration threshold for Strong cascade not found. "
                    "Unpack DoScope-Bench-supplement-v1.0.1.tar.gz (paper/inputs/specialist-calibration.json) "
                    "or provide calibration.json next to the Strong Cost weights."
                )
            self.cost_threshold = float(cal["strong"]["cost_threshold"])
            if p_path is not None and "pressure_threshold" in cal["strong"]:
                self.pressure_threshold = float(cal["strong"]["pressure_threshold"])
            elif refit_p_thr is not None:
                self.pressure_threshold = refit_p_thr
            else:
                raise FileNotFoundError(
                    "Pressure threshold missing in specialist-calibration.json for Strong cascade."
                )

    def predict(self, body: dict, history, topology: str) -> int:
        if topology not in ("full", "short", "parallel"):
            raise ValueError(f"Invalid cascade topology: {topology!r}")
        branches: dict[str, dict] = {}
        if topology == "parallel":
            def _run_c():
                t0 = time.perf_counter_ns()
                val = self.cost.score(body)
                return val, dict(start_ns=t0, end_ns=time.perf_counter_ns())

            def _run_p():
                t0 = time.perf_counter_ns()
                val = self.pressure.score(history)
                return val, dict(start_ns=t0, end_ns=time.perf_counter_ns())

            cf = self.pool.submit(_run_c)
            pf = self.pool.submit(_run_p)
            c_score, branches["cost"] = cf.result()
            p_score, branches["pressure"] = pf.result()
            skipped = False
        else:
            t0 = time.perf_counter_ns()
            c_score = self.cost.score(body)
            branches["cost"] = dict(start_ns=t0, end_ns=time.perf_counter_ns())
            if topology == "short" and c_score > self.cost_threshold:
                self.last_detail = dict(
                    topology=topology,
                    cost_score=c_score,
                    pressure_score=None,
                    cost_threshold=self.cost_threshold,
                    pressure_threshold=self.pressure_threshold,
                    pressure_skipped=True,
                    branches_executed=["cost"],
                    branches=branches,
                )
                return 2
            t1 = time.perf_counter_ns()
            p_score = self.pressure.score(history)
            branches["pressure"] = dict(start_ns=t1, end_ns=time.perf_counter_ns())
            skipped = False

        decision = 2 if c_score > self.cost_threshold else 1 if p_score > self.pressure_threshold else 0
        self.last_detail = dict(
            topology=topology,
            cost_score=c_score,
            pressure_score=p_score,
            cost_threshold=self.cost_threshold,
            pressure_threshold=self.pressure_threshold,
            pressure_skipped=skipped,
            branches_executed=sorted(branches),
            branches=branches,
        )
        return decision

    def close(self) -> None:
        self.pool.shutdown(wait=True)
