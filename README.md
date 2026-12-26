# DoScope-Bench

**v1.0.0 · Request-level detection benchmark for dual-vector DoS in LLM services**

[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![Dataset DOI](https://img.shields.io/badge/Zenodo%20Dataset%20(Restricted)-10.5281%2Fzenodo.25655955-informational.svg)](https://doi.org/10.5281/zenodo.25655955)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)

Official code, benchmark harness, and reproduction suite for:

> **Unified Request-Level Detection of Dual-Vector DoS in LLM Services**  
> *Yi Qing* (under review; full author list and venue will be updated upon acceptance)

**DoScope-Bench** links **11,024** gateway-observed LLM service requests to **7,806** distinct prompts across **316** controlled execution windows (including **41** matched four-arm dual-workload blocks). The request-level task classifies each incoming request at gateway inspection time as **Benign**, **P-DoS** (pressure), or **C-DoS** (computation/cost) under coupled single- and dual-vector traffic.

---

## Architecture: Public Code (GitHub) + Controlled Dataset Bundles (Zenodo)

To keep third-party prompt corpora, attack payloads, and large packet captures out of public Git history while enabling full end-to-end reproducibility, DoScope-Bench separates code from controlled data artifacts:

1. **GitHub repository (MIT License)**: All DoScope modeling, C++17 Dense/EWP kernels, live localhost gateway benchmark, PCAP wire extractor, frozen-encoder extractor, follow-up benchmark harness, figure renderers, and unit tests.
2. **Zenodo Controlled Bundles ([DOI: 10.5281/zenodo.25655955](https://doi.org/10.5281/zenodo.25655955), Restricted Access)**: Four modular archives hosted under a research data use agreement (see [DATA_ACCESS.md](DATA_ACCESS.md)):
   - `DoScope-Bench-core-v1.0.0.tar.gz` (~35 MB, **required**): `data/`, fitted `models/`, and `paper/inputs/`.
   - `DoScope-Bench-encoders-v1.0.0.tar.gz` (~115 MB, optional): Frozen prompt representations (`encoders/*.npz`) for `refit-baselines`.
   - `DoScope-Bench-pcaps-prefix-v1.0.0.tar.gz` (~13 MB, optional): 316 request-prefix PCAPs + `prefix-index.parquet` for NFStreamer/prefix audits.
   - `DoScope-Bench-pcaps-raw-v1.0.0.tar.gz` (~1.9 GB, optional): 316 full bidirectional raw PCAPs (with SSE LLM responses) to support new packet- or response-level research without rebuilding the vLLM collection stack.

---

## Quick Start

### 1. Clone and install

```sh
git clone https://github.com/qy201706/DoScope-Bench.git
cd DoScope-Bench
python3.11 -m venv .venv
source .venv/bin/activate

# Minimal installation (reproduce tables & figures, no PyTorch required):
python -m pip install -e .

# Full CPU installation (adds DoScope inference, C++ EWP check, gateway & wire tools):
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.5,<3.0"
python -m pip install -e ".[gateway,wire]"
```

Run data-free unit tests immediately (works before downloading Zenodo archives):

```sh
python -m unittest discover -s tests -p "test_unit.py" -v
```

### 2. Unpack the Zenodo core bundle and verify integrity

Request access at [https://doi.org/10.5281/zenodo.25655955](https://doi.org/10.5281/zenodo.25655955) (see [DATA_ACCESS.md](DATA_ACCESS.md)), extract `DoScope-Bench-core-v1.0.0.tar.gz` into the repository root, and verify:

```sh
tar -xzf DoScope-Bench-core-v1.0.0.tar.gz
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m doscope verify
python -m doscope reproduce
```

`reproduce` verifies `SHA256SUMS` and all dataset/split contracts, then rebuilds **Tables IV–VIII** under `outputs/tables/` and **Figures 1, 2, and 5–9** under `outputs/figures/` (with PNG proofs in `outputs/previews/`).

### 3. Evaluate DoScope, native C++ EWP, and live gateway load

```sh
python -m doscope evaluate            # 5 frozen DoScope checkpoints -> Table IV row
python -m doscope verify-native       # PyTorch vs C++ Dense vs EWP on all 11,024 requests (Linux + g++)
python -m doscope verify-projection   # Recompute 1,320 Figure 7 t-SNE coordinates
python -m doscope time-native         # Local CPU microbenchmark (Table VII native rows)
python -m unittest discover -s tests -v

# Live localhost gateway -> observer/router -> null-backend benchmark (Table VIII topology):
python -m doscope benchmark-gateway --modes no_detector ewp dense --rate 200 --seconds 30 --repeats 3
```

---

## Repository Layout

| Location | Contents |
|---|---|
| [doscope/](doscope/) | Public package API, 20-dim causal `BehaviorState`, bounded 1,536-char preprocessor, `DoScope` WordCNN, C++17 Dense/EWP kernel (`projection.cpp`), calibration/metrics, and live HTTP gateway benchmark (`gateway.py`) |
| [experiments/](experiments/) | Cohorts, training (`fitting.py`), frozen/custom benchmark harness (`benchmark.py`), baselines, transfer studies, encoder extraction (`encoders.py`), causal PCAP feature extraction (`wire.py`), and integrity checks (`verify.py`) |
| [plots/](plots/) | Manuscript figure renderers (Figures 1, 2, 5–9) |
| [examples/](examples/) | Runnable [online inference quickstart](examples/quickstart_inference.py) and [custom detector evaluation harness](examples/evaluate_custom_detector.py) |
| [paper/](paper/) | Frozen regression reference ([expected.json](paper/expected.json)) and provenance digests ([source-digests.json](paper/source-digests.json)) |
| [tests/](tests/) | Split data-free unit tests ([test_unit.py](tests/test_unit.py)) and Zenodo core-bundle integration tests ([test_release.py](tests/test_release.py)) |

---

## Using DoScope-Bench for Follow-Up Research

Future work can evaluate any 3-class probabilistic detector against DoScope-Bench with the exact manuscript splits, calibration-split temperature scaling + 1% target-FPR strict `>` threshold, held-out heavy-benign cohorts (Table VI), and cross-workflow / cross-family protocols (Figures 6 and 8):

```python
from experiments.benchmark import BenchmarkSuite

suite = BenchmarkSuite()
# fit_predict(train_idx, eval_idx) -> np.ndarray of shape (len(eval_idx), 3) for [Benign, P-DoS, C-DoS]
main = suite.run_main(my_detector_fit_predict)
heavy = suite.run_heavy_benign(my_detector_fit_predict)
wf_auroc = suite.run_workflow_transfer(my_detector_fit_predict)
fam_auroc = suite.run_family_transfer(my_detector_fit_predict)
```

See [examples/evaluate_custom_detector.py](examples/evaluate_custom_detector.py) and [examples/quickstart_inference.py](examples/quickstart_inference.py) for complete runnable scripts.

---

## Documentation & Governance

- [DATASET.md](DATASET.md) — Dataset card, per-table Parquet column data dictionary, split invariants, optional PCAP/encoder archives, and limitations.
- [REPRODUCING.md](REPRODUCING.md) — Exact computation scope for every paper table/figure, command runtime/hardware table, refit commands, and optional assets.
- [DATA_ACCESS.md](DATA_ACCESS.md) — Zenodo Restricted Access guide, research data use agreement (DUA), and checksum verification.
- [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) — Provenance and upstream licensing notices for all 17 prompt source groups, FreeInference, and baseline repositories.
- [SECURITY.md](SECURITY.md) — Defensive-use and dual-use research notice.

---

## Citation

Full author list, publication venue, and final bibliographic metadata will be updated upon manuscript acceptance.

```bibtex
@misc{qing2026doscope,
  title        = {Unified Request-Level Detection of Dual-Vector DoS in LLM Services},
  author       = {Yi Qing},
  year         = {2026},
  howpublished = {Preprint / Under Review; Code: \url{https://github.com/qy201706/DoScope-Bench}},
  doi          = {10.5281/zenodo.25655955},
  note         = {Full author list and venue will be updated upon acceptance.}
}
```
