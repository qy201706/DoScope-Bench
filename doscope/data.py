"""Model inputs are deliberately separated from labels and backend outcomes."""

import json
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def _find_root() -> Path:
    env = os.environ.get("DOSCOPE_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    pkg_parent = Path(__file__).resolve().parents[1]
    if (pkg_parent / "SHA256SUMS").is_file() or (pkg_parent / "pyproject.toml").is_file():
        return pkg_parent
    return Path.cwd().resolve()


ROOT = _find_root()
DATA = ROOT / "data"
SEEDS = tuple(range(2026102601, 2026102606))
ZENODO_DOI = "https://doi.org/10.5281/zenodo.25655955"


def require_data_bundle() -> None:
    required = [DATA / "observations.parquet", DATA / "labels.parquet", DATA / "manifest.json"]
    missing = [str(p.relative_to(ROOT)) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "DoScope-Bench core data bundle is not unpacked at "
            f"{ROOT} (missing: {', '.join(missing)}). "
            f"Download DoScope-Bench-core-v1.0.0.tar.gz from {ZENODO_DOI} "
            "and follow DATA.md to extract it into the repository root."
        )


def dataset():
    require_data_bundle()
    obs, labels = [
        pq.read_table(DATA / (name + ".parquet")).to_pylist() for name in ("observations", "labels")
    ]
    if (
        len(obs) != 11024
        or len(labels) != len(obs)
        or any(
            o["request_id"] != r["request_id"] or o["episode_id"] != r["episode_id"]
            for o, r in zip(obs, labels)
        )
    ):
        raise ValueError("Request alignment failed")
    return obs, labels


def split(name):
    require_data_bundle()
    if name not in ("train", "calibration", "test"):
        raise ValueError("Unknown split")
    return np.asarray(json.loads((DATA / "splits" / (name + ".json")).read_text()), dtype=np.int64)
