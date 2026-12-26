# Controlled Data Access — DoScope-Bench v1.0.0

All DoScope-Bench data bundles, fitted model checkpoints, frozen encoder caches, and packet captures are hosted on **Zenodo** under **Restricted Access**:

- **Zenodo DOI:** [https://doi.org/10.5281/zenodo.25655955](https://doi.org/10.5281/zenodo.25655955)
- **GitHub Code Repository:** [https://github.com/qy201706/DoScope-Bench](https://github.com/qy201706/DoScope-Bench)

---

## 1. Available Zenodo Archives

You only need the **Core** archive (~35 MB) to verify the benchmark, reproduce all manuscript tables/figures, run DoScope & C++ EWP inference, benchmark the localhost gateway, and evaluate new detectors. The remaining archives are optional modular downloads:

| Archive | Size | Unpacks To | Purpose |
|---|---:|---|---|
| **`DoScope-Bench-core-v1.0.0.tar.gz`** *(required)* | ~35 MB | `data/`, `models/`, `paper/inputs/` | Core dataset, splits, precomputed features, 6 DoScope checkpoints, and paper inputs |
| `DoScope-Bench-encoders-v1.0.0.tar.gz` *(optional)* | ~115 MB | `encoders/` | Frozen GPT-2, Prompt Guard 2 (22M/86M), and WildGuard representations for `refit-baselines` |
| `DoScope-Bench-pcaps-prefix-v1.0.0.tar.gz` *(optional)* | ~13 MB | `pcaps/prefix/`, `pcaps/prefix-index.parquet` | 316 request-prefix PCAPs for NFStreamer verification (`extract-wire --with-nfstream`) |
| `DoScope-Bench-pcaps-raw-v1.0.0.tar.gz` *(optional)* | ~1.9 GB | `pcaps/raw/`, `pcaps/manifest.json` | 316 full bidirectional loopback PCAPs (including SSE LLM responses) for wire auditing or response-side research without re-collection |

---

## 2. How to Request Access

1. Visit [https://doi.org/10.5281/zenodo.25655955](https://doi.org/10.5281/zenodo.25655955) and click **Request access**.
2. Provide your **name**, **institutional affiliation** (or research context), and a **one-sentence confirmation** that you agree to the Research Data Use Agreement below.
3. For peer reviewers / Artifact Evaluation committees: if a Zenodo Secret Access Link was supplied through the submission portal, it grants direct download access without waiting for approval.

---

## 3. Research Data Use Agreement (Access Conditions)

By requesting and downloading any DoScope-Bench Zenodo bundle, you agree to the following terms:

1. **Defensive & Academic Research Only**: The bundles contain 2,000 C-DoS attack prompts (OverThink, AutoDoS, ReasoningBomb, ThinkTrap) and traffic captures of simulated availability attacks. You will use these materials solely for non-commercial academic research, defensive detector development, and reproducible benchmarking. You will **not** use them to target, stress-test, or disrupt any third-party or production LLM service without explicit written authorization.
2. **No Unauthorized Redistribution**: Because `observations.parquet` and the raw PCAPs include selections and task adaptations derived from third-party datasets under independent upstream terms (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)), you will **not** publicly re-host or redistribute the Zenodo archives. Direct collaborators to request access via [https://doi.org/10.5281/zenodo.25655955](https://doi.org/10.5281/zenodo.25655955).
3. **Upstream License Compliance**: Your use of any subset derived from third-party datasets (including CC BY-SA corpora such as Databricks Dolly 15k and SQuAD v1.1, LongBench sub-datasets, and research attack corpora) remains subject to the respective upstream licenses and citation requirements listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
4. **No Warranty / Honest Reporting**: Dataset labels represent controlled stream assignments under a single serving stack (Qwen3.5-2B) with documented historical exposure (`independent_blind_test: false`). You agree not to misrepresent this fixed benchmark as a blind evaluation or fresh zero-day capture.
5. **Citation**: Please cite the DoScope-Bench paper and Zenodo DOI (`10.5281/zenodo.25655955`) in any publication or artifact derived from these bundles.

---

## 4. Unpacking and Verification

Place the downloaded `.tar.gz` file(s) in the root of your cloned `DoScope-Bench` repository and verify checksums against `ZENODO-SHA256SUMS` (available on the Zenodo record page):

```sh
# 1. Verify archive integrity (optional if you also downloaded ZENODO-SHA256SUMS):
sha256sum -c ZENODO-SHA256SUMS --ignore-missing

# 2. Extract the required core bundle:
tar -xzf DoScope-Bench-core-v1.0.0.tar.gz

# 3. Verify every unpacked file against the repository SHA256SUMS and dataset contracts:
python -m doscope verify

# 4. (Optional) Extract any additional archives into the same repository root:
tar -xzf DoScope-Bench-encoders-v1.0.0.tar.gz      # -> encoders/
tar -xzf DoScope-Bench-pcaps-prefix-v1.0.0.tar.gz  # -> pcaps/prefix/
tar -xzf DoScope-Bench-pcaps-raw-v1.0.0.tar.gz     # -> pcaps/raw/
```
