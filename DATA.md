# Dataset Card, Access Terms & Dual-Use Policy — DoScope-Bench

**Code Version:** `v1.0.1` ([GitHub](https://github.com/qy201706/DoScope-Bench))
**Core Data Bundle:** `DoScope-Bench-core-v1.0.0.tar.gz` (`DoScope-Bench-1.0.0`, unmodified SHA-256)
**Optional Supplement:** `DoScope-Bench-supplement-v1.0.1.tar.gz` (additive only; zero `v1.0.0` files modified)
**Zenodo Record (Restricted Access):** [https://doi.org/10.5281/zenodo.25655955](https://doi.org/10.5281/zenodo.25655955)

---

## 1. Population, Partitions & Invariants

| Partition | Source Folds | Distinct Texts | Requests | Windows |
|---|---|---:|---:|---:|
| Train | 0, 1 | 4,322 | 5,980 | 171 |
| Calibration | 2 | 1,956 | 2,736 | 78 |
| Test | 3 | 1,528 | 2,308 | 67 |
| **Total** | **0–3** | **7,806** | **11,024** | **316** |

| `request_class_id` | `request_class` | Total Obs. | Test Obs. | Distinct Texts |
|---:|---|---:|---:|---|
| 0 | `benign` | 3,544 | 714 | 2,806 |
| 1 | `pressure` (P-DoS) | 3,740 | 800 | 2,500 |
| 2 | `cost` (C-DoS) | 3,740 | 794 | **2,500** (`500` Prefill from 250 LongBench docs + `2,000` Decode across 4 families × 500) |

- **Scenarios & conditions**: Six paper scenarios `B`, `P`, `C1`, `C2`, `D1`, `D2` (`B` = `B0` + `B1`); 11 raw collection conditions (`B0`, `B1`, `P`, `C1`, `C2`, `D1`, `D2`, `H_RATE`, `H_BURST`, `H_CONTEXT`, `H_MIXED`). Retains `271` parent + `45` replacement (`v8-prefill8192-*`) windows; excludes `6` `H_SHARED` windows (`196` reqs).
- **41 matched four-arm dual blocks** (`8` D1 + `33` D2): each executed as four physical arms (`0`, `P`, `C`, `PC`) with exact multiset matching across `(prompt_id, principal_id, stage_offset_s, seed, max_tokens)`: `1,240` Pressure (`P` vs `PC`), `1,240` Cost (`C` vs `PC`), and `246` background Benign (`0/P/C/PC`). Never fabricate dual workloads by merging separate PCAPs.
- **Zero cross-split leakage**: zero overlap across `episode_id`, `prompt_id`, `prompt_text`, `source_component`, `paired_block_id`, and `principal_id`.
- **Anti-leakage detector boundary**: Only `prompt_text` and the 20 pre-arrival causal `BehaviorState` features (`history`) enter DoScope. `BehaviorState` resets per `episode_id`, orders events by `(timestamp_ns, arrival < parse, request_id)`, and snapshots history **before** incorporating the current request's arrival. Never feed `labels.parquet` or `outcomes.parquet` into detector inputs.
- **Honest evidence boundaries**: Labels reflect controlled stream assignments on a single Qwen3.5-2B serving stack (`independent_blind_test: false`, `historically_exposed: true`, `semantic_review: "PENDING"`). Do not present this fixed benchmark as an independent blind test or human-audited per-request attack-impact corpus.

---

## 2. Core Bundle Schema (`data/`)

| File | Rows | Key Columns / Role |
|---|---:|---|
| `observations.parquet` | 11,024 | Gateway-time inputs: `request_id`, `episode_id`, `service_id` (`"gateway"`), `principal_id` (`u00000`–`u00511`), `arrival_ns`, `parse_complete_ns` (`>= arrival_ns >= 0`), `input_tokens`, `max_output_tokens`, `prompt_bytes`, `prompt_text`. |
| `labels.parquet` | 11,024 | Targets & provenance: `request_id`, `episode_id`, `prompt_id`, `request_class`, `request_class_id`, `scenario`, `scenario_label`, `collection_condition`, `family` (4 Decode families or `null`), `phase` (`BASELINE`/`ACTIVE`/`ACTIVE_BACKGROUND`/`RECOVERY`), `paired_block_id`, `arm`, `source_component`, `source_fold`, `split`, `pool`, `historically_exposed`, `semantic_review`. |
| `prompts.parquet` | 7,806 | Provenance per unique `prompt_id`: `source_dataset` (46 values → 17 groups in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)), `source_record_id`, `lineage_id`, `source_unit`, `source_component`, `task_category`, `construction`, `family`, `messages_sha256`, `source_sha256` (source-file or generation-record granularity). |
| `windows.parquet` | 316 | Per-window metadata: `episode_id`, `collection_condition`, `dose`, `injection_width_s`, `paired_block_id`, `arm`, `requests`. |
| `schedule.parquet` | 11,024 | Planned dispatch schedule: `request_id`, `stage_offset_s`, `seed`, `max_tokens`, `sequence`. |
| `outcomes.parquet` | 11,024 | **Audit only (never model input)**: `complete_by_300`, `client_timeout`, `sse_complete`, `http_status`, `engine_{prompt,completion}_tokens`, `cap_truncated`, `latency_s`, `ttft_s`, `latency_slo_met`. |
| `timing-pairs.parquet` | 2,480 | **Figure 1 only (never model input)**: matched isolated-vs-mixed NetFlow timing pairs. |
| `splits/{train,calibration,test}.json` | — | Zero-based row indices into `observations.parquet` and `labels.parquet`. |
| `features/inputs.npz` | 11,024 | Load with `allow_pickle=False`: `history (11024, 20) f64`, `nfstream (11024, 19) f32`, `lucid (11024, 10, 11) f32`, `exosphere (11024, 1000) f32`, `traffic_bytes (11024, 10, 64) u8` (`X-MAPDOS-*` masked), `tokens (11024, 320) i32`, `segments (11024, 320) i32`. |
| `features/nfstream-columns.json` | 19 | Column names for `nfstream` (`src2dst_*` prefix features). |
| `manifest.json` | — | Core bundle revision (`DoScope-Bench-1.0.0`), population counts, and digests. |

---

## 3. Archive Compatibility, Unpacking & Verification

All downloaded `.tar.gz` archives and unpacked data directories are ignored by `.gitignore` and `.dockerignore`.

| Order | Archive | Size | Required? | Unpacks To |
|---:|---|---:|---|---|
| 1 | `DoScope-Bench-core-v1.0.0.tar.gz` | ~35 MB | **Yes** | `data/`, `models/`, `paper/inputs/` |
| 2 | `DoScope-Bench-supplement-v1.0.1.tar.gz` | ~432 KB | Optional | `paper/inputs/{completion-all78.csv,gateway-full.csv,specialist-calibration.json}`, `models/specialists/*.npz`, `SUPPLEMENT-SHA256SUMS` |
| 3 | `DoScope-Bench-encoders-v1.0.0.tar.gz` | ~115 MB | Optional | `encoders/*.npz`, `encoders/SHA256SUMS` |
| 4 | `DoScope-Bench-pcaps-prefix-v1.0.0.tar.gz` | ~13 MB | Optional | `pcaps/prefix/*.pcap.zst`, `pcaps/prefix-index.parquet`, `pcaps/prefix-SHA256SUMS` |
| 5 | `DoScope-Bench-pcaps-raw-v1.0.0.tar.gz` | ~1.9 GB | Optional | `pcaps/raw/*.pcap.zst`, `pcaps/manifest.json`, `pcaps/raw-SHA256SUMS` |

```sh
sha256sum -c ZENODO-SHA256SUMS --ignore-missing
tar -xzf DoScope-Bench-core-v1.0.0.tar.gz
python -m doscope verify

# Optional archives (each verified explicitly):
tar -xzf DoScope-Bench-supplement-v1.0.1.tar.gz && python -m doscope verify
tar -xzf DoScope-Bench-encoders-v1.0.0.tar.gz && python -m doscope verify --check-encoders
tar -xzf DoScope-Bench-pcaps-prefix-v1.0.0.tar.gz && tar -xzf DoScope-Bench-pcaps-raw-v1.0.0.tar.gz
python -m doscope verify --check-pcaps
```

---

## 4. Scoped Zenodo Data Use Agreement (DUA)

Request access at [https://doi.org/10.5281/zenodo.25655955](https://doi.org/10.5281/zenodo.25655955) by providing your name, affiliation, and agreement to the scoped terms below (reviewers may use any supplied secret access link):

1. **Creative Commons & Open-License Carve-Out (No Additional Restrictions)**:
   - Unmodified selections from **`databricks-dolly-15k`** (CC BY-SA 3.0), **`SQuAD-v1.1`** (CC BY-SA 4.0), **`LongGenBench`** (CC BY-ND 4.0), and underlying CC BY-SA excerpts within `LongBench` (e.g., `HotpotQA`, CC BY-SA 4.0) **remain governed exclusively by their respective upstream Creative Commons licenses**. No non-commercial, no-redistribution, or extra legal/technological restrictions in this DUA apply to those subsets.
   - Other benign benchmark selections retain their upstream open licenses and notices in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
2. **Scope of Restricted DUA Terms — Attack Corpora & Self-Collected Measurements Only**:
   - Clauses 3–4 apply **solely** to (a) the **2,500** C-DoS attack prompts (`500` Prefill + `2,000` Decode) and attack-role labels, and (b) self-collected DoScope telemetry, features, loopback PCAPs (including Apache-2.0 Qwen3.5-2B SSE outputs), and paper input tables.
3. **Defensive & Academic Research Only (for Clause 2 Materials)**:
   - Use strictly for defensive detection research, robustness evaluation, and reproducible benchmarking. Do **not** use prompts or derived artifacts to attack, probe, or degrade any external or production LLM service without explicit authorization.
4. **Controlled Distribution & Upstream Notices**:
   - Do not publicly re-host combined Clause 2 attack/capture bundles; direct others to the Zenodo DOI and preserve all notices in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) (including ReasoningBomb Research License, Meta "Built with Llama" notice, and `AutoDoS` `PENDING_AUTHOR_PERMISSION` status).

---

## 5. Dual-Use Policy & PCAP Privacy Audit Summary

- **No offensive tooling**: This repository contains zero external attack generators or live replay tools against third-party endpoints. `doscope/gateway.py` binds exclusively to `127.0.0.1` against a local HTTP `NullBackend`.
- **Full capture audit** (all `316` raw PCAPs / `93,016,275` packets + all `316` prefix PCAPs):
  - **Addresses & secrets**: `100%` loopback `127.0.0.1`; `0` external IPs, `0` `Authorization`/`X-API-Key`/`Cookie` headers, `0` API keys or host filesystem paths.
  - **Synthetic correlation headers**: `X-MAPDOS-Request-ID`, `X-Request-Id`, `X-MAPDOS-Principal` (32-hex synthetic hash), and `X-MAPDOS-Original-Peer` (`["127.0.0.1", <port>]`) appear on all `11,024` requests (`experiments/wire.py` masks `X-MAPDOS-*` before building `traffic_bytes`).
  - **Plaintext content**: Prefix PCAPs contain `0` response packets and plaintext request bodies; raw PCAPs additionally contain `46,452,279` response packets (`11,025` SSE `[DONE]` markers) from `Qwen/Qwen3.5-2B` (Apache-2.0).
  - **Anonymization disclaimer**: `.zst` compression, loopback capture, and restricted access do **not** constitute formal anonymization. Report security, privacy, or licensing concerns via GitHub Issues or the Zenodo record contact channel for prompt review/takedown.
