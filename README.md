# DoScope-Bench

[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![Dataset on Zenodo](https://img.shields.io/badge/Dataset-Zenodo%20DOI%2010.5281%2Fzenodo.25655955-informational.svg)](https://doi.org/10.5281/zenodo.25655955)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)

Official code, benchmark harness, and reproduction suite for:

> **Unified Request-Level Detection of Dual-Vector DoS in LLM Services**
> Yi Qing, Kai Zhong, Xu Zhou, Wenqiang Jin, Zhibang Yang, and Kenli Li

**DoScope** detects dual-vector Denial-of-Service attacks in LLM services at the gateway before backend inference, classifying each request as **Benign**, **P-DoS** (request pressure), or **C-DoS** (computation/cost exhaustion). **DoScope-Opt** accelerates prompt encoding on CPU via Equivalent Word Projection (EWP) without altering the decision function. **DoScope-Bench** pairs prompts with gateway traffic observations for **11,024** labeled requests (**7,806** unique prompts across **316** execution windows, including **41** matched four-arm dual-workload blocks).

---

## Quick Start

### 1. Install

Requires **Python 3.11+** (and Linux `g++` for the C++17 Dense/EWP kernels):

```sh
git clone https://github.com/qy201706/DoScope-Bench.git
cd DoScope-Bench
python3.11 -m venv .venv && source .venv/bin/activate

# Install CPU PyTorch first, then pinned dependencies and package extras
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.0
pip install -r requirements.txt -e ".[gateway,wire]"
```

- **Minimal install (no PyTorch / no compiler)**: run `pip install -e .` — sufficient for data-free unit tests, `examples/synthetic_walkthrough.py`, `doscope verify`, and `doscope reproduce`.
- **Optional extras**: `pip install -e ".[baselines]"` (transformer baselines & Strong cascade), `pip install -e ".[wire-nfstream]"` (NFStreamer PCAP verification), or `pip install "bitsandbytes>=0.43"` (WildGuard 4-bit NF4 on CUDA).

### 2. Download Controlled Data (Zenodo)

Because the benchmark includes dual-use C-DoS prompts and loopback packet captures, the data bundles and checkpoints are hosted separately under **Restricted Access** on Zenodo:

> **Dataset & Checkpoints:** [https://doi.org/10.5281/zenodo.25655955](https://doi.org/10.5281/zenodo.25655955)
> *(See [DATA.md](DATA.md) for dataset schema, access terms, and checksum verification, and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream corpus licenses.)*

| Archive | Required? | Size | Contents |
|---|---|---:|---|
| `DoScope-Bench-core-v1.0.0.tar.gz` | **Required** | ~35 MB | Dataset tables (`data/`), 6 fitted DoScope checkpoints (`models/`), and paper inputs |
| `DoScope-Bench-supplement-v1.0.1.tar.gz` | Optional | ~422 KB | All-78 Sec. III-C CSV, full 54-cell gateway CSV, Light specialist weights & CPU thresholds |
| `DoScope-Bench-encoders-v1.0.0.tar.gz` | Optional | ~114 MB | Frozen prompt embeddings (`GPT-2`, `PG-22M/86M`, `WildGuard`) for `refit-baselines` |
| `DoScope-Bench-pcaps-prefix-v1.0.0.tar.gz` | Optional | ~13 MB | 316 request-prefix PCAPs for NFStreamer verification |
| `DoScope-Bench-pcaps-raw-v1.0.0.tar.gz` | Optional | ~1.9 GB | 316 full bidirectional loopback PCAPs for wire feature auditing |

Extract the required core archive (and optional supplement) in the repository root:

```sh
tar -xzf DoScope-Bench-core-v1.0.0.tar.gz
# Optional: tar -xzf DoScope-Bench-supplement-v1.0.1.tar.gz
```

### 3. Verify & Reproduce Paper Results

Pin single-threaded BLAS/OpenMP for deterministic numerical outputs:

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

python -m doscope verify        # Verify SHA-256 checksums, splits, and four-arm pairing
python -m doscope reproduce     # Rebuild Tables IV–VIII and Figures 1, 2, 5–9 in outputs/
python -m doscope evaluate      # Run the 5 frozen DoScope checkpoints on CPU (Table IV)
```

---

## Reproducing Key Experiments

| Task | Command | What It Runs |
|---|---|---|
| **Tables IV–VIII & Figs. 1, 2, 5–9** | `python -m doscope reproduce` | Verifies contracts and rebuilds all quantitative tables/figures from frozen inputs & pairs |
| **Table IV (DoScope frozen)** | `python -m doscope evaluate` | Live CPU inference across the 5 released DoScope models (`2026102601`–`2026102605`) |
| **Native / EWP equivalence** | `python -m doscope verify-native` | Compares PyTorch vs. C++17 Dense & EWP on all 11,024 requests (0 decision diffs) |
| **Figure 7 t-SNE check** | `python -m doscope verify-projection` | Recomputes 1,320 t-SNE coordinates (`scikit-learn==1.7.2` from `requirements.txt`) |
| **Table VII (CPU latency)** | `python -m doscope time-native` / `time-all` | Live CPU microbenchmark on the 160-request cohort (`time-all` covers all 8 runtimes) |
| **Table VIII (live gateway)** | `python -m doscope benchmark-gateway --modes no_detector ewp dense legacy_dense light_short --rate 50 --seconds 2 --repeats 1 --pin-cores 0,1` | Multi-process localhost `Gateway -> Observer -> NullBackend` load test (use `--rate 200 --seconds 30 --repeats 3` for sustained Table VIII load) |
| **From-scratch refits** | `python -m doscope refit-doscope` · `refit-heavy-doscope` · `refit-ablations` · `refit-transfer` · `refit-baselines` | Retrains fresh models from scratch (`--device cpu\|cuda`) for Tables IV–VI and Figs. 5, 6, 8 |
| **PCAP & wire features** | `python -m doscope extract-wire --verify` | Rebuilds network features from optional PCAPs (`--with-nfstream`, `--with-trafficformer`, `--workers N`) |

*(Figures 3–4 are architecture diagrams and Tables I–III, IX are descriptive; they are not generated by code.)*

<details>
<summary><strong>External Models & Assets (for Strong Cascade, <code>time-all</code>, and <code>refit-baselines</code>)</strong></summary>

Third-party repositories and gated checkpoints are **not** bundled in Git or Zenodo. Place them under `external/` (or set `DOSCOPE_ASSETS`):

| Local Path under `external/` | Upstream Repository / Model (Pinned Revision) |
|---|---|
| `prompt_guard2_22m/` | `meta-llama/Llama-Prompt-Guard-2-22M` @ `11614a155199674a0a95e6602d6ab0417b790ed0` (gated) |
| `prompt_guard2_86m/` | `meta-llama/Llama-Prompt-Guard-2-86M` @ `a8ded8e697ce7c355e395a0df51f94adb4a2fd27` (gated) |
| `gpt2_ppl/` | `openai-community/gpt2` @ `607a30d783dfa663caf39e06633721c8d4cfcd7e` |
| `wildguard/` | `allenai/wildguard` @ `cbba4823f3e8020e5a74a5e29bf85072def6f2ff` |
| `repos/exosphere/model.py` | `fuchuanpu/Exosphere` @ `d9d7c83627486d0cf64c391116a7309b13d35996` |
| `repos/trafficformer/` + `trafficformer-pretrained/nomoe_bertflow_pre-trained_model.bin-120000` | `IDP-code/TrafficFormer` @ `6d0ba64d82e74fb130c6c7301ef20885dbfbdf29` |

**Running Strong Cascade (`time-all` & `benchmark-gateway --modes strong_short`):**
After obtaining `Llama-Prompt-Guard-2-22M` under Meta's license, train the binary Strong Cost branch locally (or point `DOSCOPE_STRONG_WEIGHTS` / `--strong-weights` to your fitted `weights.npz`, with sibling `calibration.json` automatically loaded):

```sh
python -m doscope refit-strong-cost --device cpu --out external/strong_cost_2026102601
python -m doscope time-all --pin-cores 0,1 --out outputs/time-all.json
python -m doscope benchmark-gateway \
  --modes no_detector ewp dense legacy_dense light_short strong_short \
  --rate 200 --seconds 30 --repeats 3 --pin-cores 0,1 --out outputs/gateway-200rps.json
```

To regenerate frozen encoder caches from local models instead of downloading `encoders-v1.0.0`:
`python -m doscope extract-encoders --device cuda` (pass `--allow-download` to fetch pinned HF revisions).

</details>

<details>
<summary><strong>Live Gateway Architecture & Docker Execution</strong></summary>

- **Gateway isolation**: `benchmark-gateway` matches the paper's multi-process CPU isolation on localhost ephemeral ports (no LLM inference): the parent process runs the open-loop HTTP client and `NullBackend` outside `--pin-cores`, while a spawned Frontend subprocess runs `RawIngress` + `Observer/Router` pinned to `pin_cores[0]` with a persistent detector worker on `pin_cores[1]` (`ewp`/`dense`/`light_short`/`strong_short`), or shared `{pin_cores[0], pin_cores[1]}` with in-process PyTorch threads (`no_detector`/`legacy_dense`). Pass `--defense` only for active HTTP 429 rejection tests.
- **Docker**:
  ```sh
  docker build -t doscope-bench .
  docker run --rm -v "$PWD/data:/workspace/data:ro" -v "$PWD/models:/workspace/models:ro" \
    -v "$PWD/paper/inputs:/workspace/paper/inputs:ro" doscope-bench \
    sh -c "python -m doscope verify && python -m doscope evaluate && python -m doscope verify-native && python -m doscope verify-projection"
  ```

</details>

---

## Evaluating Your Own Detector

Use `BenchmarkSuite` to evaluate any 3-class probabilistic detector under the exact DoScope-Bench splits, calibration-only temperature scaling, and strict `>` 1% target-FPR operating point:

```python
from experiments.benchmark import BenchmarkSuite

suite = BenchmarkSuite()

# fit_predict(train_idx, eval_idx) -> (len(eval_idx), 3) probabilities for [Benign, P-DoS, C-DoS]
main   = suite.run_main(my_detector)              # Table IV protocol (single fit; paper averages 5 seeds)
heavy  = suite.run_heavy_benign(my_detector)      # Table VI heavy-benign holdout FPR
wf     = suite.run_workflow_transfer(my_detector) # Figure 6 (3x3 binary AUROC %)
family = suite.run_family_transfer(my_detector)   # Figure 8 (7x7 binary AUROC % with Overview)
```

Runnable examples:
- [examples/synthetic_walkthrough.py](examples/synthetic_walkthrough.py) — Data-free API walkthrough (no PyTorch or Zenodo bundle required).
- [examples/quickstart_inference.py](examples/quickstart_inference.py) — Online `BehaviorState` + C++17 EWP inference.
- [examples/evaluate_custom_detector.py](examples/evaluate_custom_detector.py) — Custom detector across all four benchmark protocols.

---

## Repository Structure

```text
├── doscope/                 # Core library: BehaviorState, DoScope model, C++17 EWP, cascades, gateway
├── experiments/             # Verification, evaluation, refits, timing, PCAP extraction, BenchmarkSuite
├── plots/                   # Manuscript figure renderers (Figures 1, 2, 5–9)
├── examples/                # Data-free walkthrough, online inference, and custom detector examples
├── tests/                   # Unit tests (no data/PyTorch needed) and release integration tests
├── DATA.md                  # Dataset card, Parquet/NPZ schema, Zenodo DUA, and privacy audit
├── THIRD_PARTY_NOTICES.md   # Upstream dataset/model provenance (17 groups / 46 sources) and licenses
└── requirements.txt         # Pinned CPU dependencies (Python 3.11)
```

---

## License & Citation

Source code is released under the [MIT License](LICENSE). Controlled dataset bundles are governed by the scoped Zenodo Data Use Agreement in [DATA.md](DATA.md) and upstream notices in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

```bibtex
@misc{qing2026doscope,
  title        = {Unified Request-Level Detection of Dual-Vector DoS in LLM Services},
  author       = {Yi Qing and Kai Zhong and Xu Zhou and Wenqiang Jin and Zhibang Yang and Kenli Li},
  year         = {2026},
  howpublished = {\url{https://github.com/qy201706/DoScope-Bench}},
  doi          = {10.5281/zenodo.25655955}
}
```
