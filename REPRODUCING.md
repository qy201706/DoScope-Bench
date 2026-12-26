# Reproduction Guide — DoScope-Bench v1.0.0

Run all commands from the repository root after extracting `DoScope-Bench-core-v1.0.0.tar.gz` from [Zenodo (DOI: 10.5281/zenodo.25655955)](https://doi.org/10.5281/zenodo.25655955). Use Python 3.11+ and restrict BLAS/OpenMP to a single thread when comparing numerical outputs across machines:

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m doscope verify
python -m doscope reproduce
```

Fixed manuscript verification commands (`verify`, `reproduce`, `evaluate`) accept no arbitrary metric, prediction-dump, or split-override flags and never launch training, external network requests, or GPU jobs.

---

## 1. Command Summary, Expected Runtime & Hardware

| Command (`python -m doscope ...`) | Scope | Hardware / Extras | Typical Runtime |
|---|---|---|---:|
| `verify` | Check `SHA256SUMS`, dataset/split contracts, `inputs.npz` history replay, and `paper/expected.json` | CPU only (core install) | ~2–5 s |
| `reproduce` | Run `verify` and regenerate Tables IV–VIII (`outputs/tables/`) and Figures 1, 2, 5–9 (`outputs/figures/`, `outputs/previews/`) | CPU only (core install) | ~10–25 s |
| `evaluate` | Fit train-only preprocessing, score all 5 frozen DoScope models, calibrate on calibration split, print Table IV row | CPU + `[model]` (PyTorch) | ~10–20 s |
| `verify-native` | Verify PyTorch vs C++17 Dense vs EWP equivalence on all 11,024 requests (`atol=1e-5`, 0 decision changes) | Linux + `g++` + `[model]` | ~25–45 s |
| `verify-projection` | Recompute 1,320 Figure 7 t-SNE coordinates (`perplexity=30`, `seed=42`) and verify `atol=5e-6` | CPU + `requirements-lock.txt` (`scikit-learn==1.7.2`) | ~15–30 s |
| `time-native` | Benchmark local C++ Dense & EWP latencies on the 160-request cohort × 7 paired runs (Table VII) | Linux + `g++` + `[model]` | ~5–15 s |
| `benchmark-gateway` | Live localhost `RawIngress` → HMAC observer/router → `NullBackend` open-loop load test (Table VIII topology) | Linux + `g++` + `[gateway]` | ~15 s (smoke) / ~4 min (200 rps × 30 s × 3) |
| `refit-doscope [--device cpu\|cuda]` | Train 5 fresh DoScope models from scratch and print Table IV row | `[model]` (CPU or GPU) | ~8–15 min (CPU) / ~1–2 min (GPU) |
| `refit-ablations [--device cpu\|cuda]` | Train 25 fresh Table V ablation fits (5 variants × 5 seeds) | `[model]` (CPU or GPU) | ~40–75 min (CPU) / ~5–10 min (GPU) |
| `refit-transfer [--device cpu\|cuda]` | Train fresh workflow & cross-family models and render Figures 5, 6, 8 into `outputs/refits/` | `[model]` (CPU or GPU) | ~60–120 min (CPU) / ~10–20 min (GPU) |
| `refit-baselines [--device cpu\|cuda]` | Train fresh fits for all 10 baseline rows in Tables IV and VI | `[baselines]` + Zenodo encoders + `external/` | GPU strongly recommended (~2–4 h GPU) |
| `extract-encoders` | Recompute `encoders/{gpt2_ppl,prompt_guard2_22m,prompt_guard2_86m,wildguard}.npz` from pretrained HF weights | `[baselines]` (+ GPU for WildGuard) | ~15–60 min (GPU) |
| `extract-wire [--episode ID] [--verify]` | Reconstruct HTTP/1.1 requests from PCAPs and extract/verify `exosphere`, `lucid`, `traffic_bytes` (+ optional `nfstream`, `tokens`) | `[wire]` (+ optional `nfstream`) + Zenodo PCAPs | ~1 s (1 episode) / ~3–8 min (all 316) |

> **Platform & version notes:** The C++17 native kernel (`doscope/projection.cpp`) compiles with `g++ -O3 -fno-fast-math -ffp-contract=off -std=c++17 -shared -fPIC -march=native` on Linux. On macOS/Windows, all PyTorch, table/figure reproduction, and Python benchmark commands run normally; use the included [Dockerfile](Dockerfile) to verify the native kernel on non-Linux hosts. For strict coordinate-level `verify-projection` parity (`atol=5e-6`), install the exact pinned numerical stack in [requirements-lock.txt](requirements-lock.txt) (`scikit-learn==1.7.2`); newer `scikit-learn` versions (e.g., 1.9.x) shift t-SNE coordinates slightly while preserving all other table, model, and kernel checks.

---

## 2. What Is Recomputed vs. Aggregated in `reproduce`

| Manuscript Item | Source & Calculation |
|---|---|
| Section III-C | Mean completion times over the 77 paired benign requests admitted across all compared configurations in `paper/inputs/completion.csv` (`B`, `F`, `LP`, `MIX`). |
| Figure 1 | Recomputed directly from `data/timing-pairs.parquet` (2,480 matched pairs): `log1p` + shared isolated-reference scaling, 0.25 s block medians, median Pearson $r$ across $\ge 2$ blocks, and same-prompt diagonal strips. |
| Figure 2 | Rebuilt from 4,182 aggregate bins in `paper/inputs/activity.csv` (FreeInference, Nixon et al., CC BY 4.0, reaggregated; zero account-level records). |
| Tables IV–V | 5-seed means from `paper/inputs/classification.csv` (cascade rows have hard decisions and no AUROC; NFStreamer is the matched CPU fit). |
| Table VI | Request-weighted FPR across 4 held-out heavy-benign `ACTIVE` cohorts (`228` requests per fit × 5 seeds) from `paper/inputs/active-workloads.csv`. |
| Figure 5 | Histogram of calibrated attack margin $s - \tau$ over 282 heavy-benign requests and 1,594 test attacks pooled over 5 seeds (`paper/inputs/score-histogram.json`). |
| Figure 6 | 3×3 Single / D1 / D2 cross-workflow binary AUROC matrix (`paper/inputs/workflows.csv`, test sizes 868 / 132 / 528). |
| Figure 7 | Frozen primary t-SNE coordinates (`paper/inputs/embedding.csv`, 660 requests × 2 representations). Independently verifiable via `python -m doscope verify-projection`. |
| Figure 8 | 6×6 cross-attack binary AUROC matrix + unweighted Overview row/column (`paper/inputs/families.csv`). |
| Table VII | 7 paired runs × 160 requests (`paper/inputs/cpu.csv`); local native rows independently measurable via `python -m doscope time-native`. |
| Figure 9 & Table VIII | 200 rps × 30 s × 3 runs (`18,000` issued requests/method) from `paper/inputs/gateway.csv` and `cdf.npz`; live localhost replication available via `python -m doscope benchmark-gateway`. |

Figures 3 and 4 are conceptual architecture diagrams; Tables I–III and IX are descriptive/related-work tables outside the experimental renderers.

---

## 3. Live Gateway Benchmark (Table VIII Topology)

To run a quick smoke check (2 s at 50 rps) or full sustained load measurement (30 s at 200 rps × 3 repeats) on your machine:

```sh
# Fast smoke test (~15 s, verifies causal 20-dim history exactness & null-backend body SHA256):
python -m doscope benchmark-gateway --modes no_detector ewp dense --rate 50 --seconds 2 --repeats 1

# Table VIII sustained rate (add --pin-cores 0,1 on Linux to pin gateway and worker to two physical cores):
python -m doscope benchmark-gateway --modes ewp dense legacy_dense light_short --rate 200 --seconds 30 --repeats 3
```

---

## 4. Reproducing PCAP Feature Extraction (`extract-wire`)

After extracting `DoScope-Bench-pcaps-raw-v1.0.0.tar.gz` (and optionally `DoScope-Bench-pcaps-prefix-v1.0.0.tar.gz` for NFStreamer) into the repository root:

```sh
# Audit a single window against data/features/inputs.npz (takes ~1 s):
python -m doscope extract-wire --episode v8-main-test-B0-000 --verify

# Audit all 316 windows (add --with-nfstream if nfstream is installed and prefix PCAPs are unpacked):
python -m doscope extract-wire --verify
```

---

## 5. Optional Baseline Assets (`refit-baselines` & `extract-encoders`)

The four linear probes read `encoders/{gpt2_ppl,prompt_guard2_22m,prompt_guard2_86m,wildguard}.npz` (override path with `DOSCOPE_ENCODERS`). You can either:
1. Unpack `DoScope-Bench-encoders-v1.0.0.tar.gz` from Zenodo directly into `encoders/`, **or**
2. Regenerate them from pretrained Hugging Face checkpoints:
   ```sh
   python -m doscope extract-encoders --allow-download --device cuda
   ```

A full `refit-baselines` run also requires trusted local copies of the pinned external repositories/checkpoints under `external/` (or `DOSCOPE_ASSETS`):

| Path under `external/` (or `DOSCOPE_ASSETS`) | Pinned Upstream Artifact |
|---|---|
| `repos/exosphere/model.py` | `fuchuanpu/Exosphere` @ `d9d7c83627486d0cf64c391116a7309b13d35996` |
| `repos/trafficformer/` | `IDP-code/TrafficFormer` @ `6d0ba64d82e74fb130c6c7301ef20885dbfbdf29` (including `uer`, BERT config, and vocab) |
| `trafficformer-pretrained/nomoe_bertflow_pre-trained_model.bin-120000` | Pretrained TrafficFormer checkpoint for that revision |
| `prompt_guard2_22m/` | `meta-llama/Llama-Prompt-Guard-2-22M` @ `11614a155199674a0a95e6602d6ab0417b790ed0` (`tokenizer.json`, `config.json`, `model.safetensors`) |

---

## 6. Reproducible Container Execution

```sh
docker build -t doscope-bench:1.0.0 .
docker run --rm -v "$PWD/data:/workspace/data:ro" \
                -v "$PWD/models:/workspace/models:ro" \
                -v "$PWD/paper/inputs:/workspace/paper/inputs:ro" \
                doscope-bench:1.0.0 \
                sh -c "python -m doscope verify && python -m doscope evaluate && python -m doscope verify-native"
```
