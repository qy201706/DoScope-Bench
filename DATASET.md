# Dataset Card — DoScope-Bench v1.0.0

**DOI:** [https://doi.org/10.5281/zenodo.25655955](https://doi.org/10.5281/zenodo.25655955) (Restricted Access)  
**Code:** [https://github.com/qy201706/DoScope-Bench](https://github.com/qy201706/DoScope-Bench)

---

## 1. Population and Fixed Partitions

| Partition | Source Folds | Distinct Texts | Requests | Windows |
|---|---|---:|---:|---:|
| Train | 0, 1 | 4,322 | 5,980 | 171 |
| Calibration | 2 | 1,956 | 2,736 | 78 |
| Test | 3 | 1,528 | 2,308 | 67 |
| **Total** | **0–3** | **7,806** | **11,024** | **316** |

| `request_class_id` | `request_class` | Total | Test |
|---:|---|---:|---:|
| 0 | `benign` | 3,544 | 714 |
| 1 | `pressure` (P-DoS) | 3,740 | 800 |
| 2 | `cost` (C-DoS) | 3,740 | 794 |

The six paper scenarios are `B`, `P`, `C1`, `C2`, `D1`, and `D2` (`B` combines `B0` and `B1`). Raw collection conditions (`B0`, `B1`, `P`, `C1`, `C2`, `D1`, `D2`, `H_RATE`, `H_BURST`, `H_CONTEXT`, `H_MIXED`) are preserved for the heavy-benign robustness study (Table VI).

The dataset contains **41 matched four-arm blocks** (`8` D1 blocks and `33` D2 blocks), each executed as four separate physical arms (`0`, `P`, `C`, `PC`). Always use physical `PC` arms for dual-workload evaluation; never fabricate a dual workload by merging two separate packet captures.

This release retains 271 parent windows and 45 replacement windows, and excludes 6 `H_SHARED` windows (196 requests). All split invariants enforce zero cross-split overlap across `episode_id`, `prompt_id`, `prompt_text`, `source_component`, `paired_block_id`, and `principal_id`.

---

## 2. Core Bundle File Contract (`DoScope-Bench-core-v1.0.0.tar.gz`)

All paths below are relative to `data/`. Labels reflect controlled stream assignment rather than inferred malicious intent, realized SLO degradation, or answer quality.

| File | Rows | Role |
|---|---:|---|
| `observations.parquet` | 11,024 | Gateway-time observable inputs and prompt text in fixed row order. |
| `labels.parquet` | 11,024 | Supervision targets, scenario/condition metadata, provenance closure, and audit flags. |
| `prompts.parquet` | 7,806 | One provenance record per unique `prompt_id` indexing upstream sources. |
| `windows.parquet` | 316 | One row per physical execution window and matched-block allocation. |
| `schedule.parquet` | 11,024 | Planned generator dispatch schedule, RNG seed, and token cap. |
| `outcomes.parquet` | 11,024 | Backend execution outcomes and SLO metrics. **Strictly excluded from detector inputs.** |
| `timing-pairs.parquet` | 2,480 | Matched isolated-vs-mixed flow timing pairs for Figure 1. **Excluded from model inputs.** |
| `splits/{train,calibration,test}.json` | — | Zero-based row indices into `observations.parquet` and `labels.parquet`. |
| `features/inputs.npz` | 11,024 | Precomputed fixed-order arrays (`history`, `nfstream`, `lucid`, `exosphere`, `traffic_bytes`, `tokens`, `segments`). Load with `allow_pickle=False`. |
| `features/nfstream-columns.json` | 19 | Column order for the 19 `src2dst_*` NFStreamer features in Table V. |
| `manifest.json` | — | Release version (`DoScope-Bench-1.0.0`), population counts, and upstream SHA-256 digests. |

### Detector Input Contract (Anti-Leakage Boundary)

Only `prompt_text` and the 20 pre-arrival causal `BehaviorState` features (`history`) enter DoScope:
- `BehaviorState` resets to empty state at the start of every `episode_id`.
- Events within a window are ordered strictly by `(timestamp_ns, arrival < parse, request_id)`.
- History is snapshotted **before** incorporating the current request's arrival.
- Timestamps (`arrival_ns`, `parse_complete_ns`) are relative to the first arrival in each window; never concatenate windows into a global timeline.
- `labels.parquet` and `outcomes.parquet` fields must never be concatenated into detector features.

---

## 3. Per-Table Column Data Dictionary

### `observations.parquet` (11,024 rows, 0 nulls)

| Column | Type | Description |
|---|---|---|
| `request_id` | `string` | Unique UUID per request observation (join key across request tables). |
| `episode_id` | `string` | Physical execution window ID (join key to `windows.parquet`). Naming prefixes such as `v8-main-*` and `v8-prefill8192-*` denote internal collection batch identifiers, not software versions. |
| `service_id` | `string` | Anonymized target service alias (constant `"gateway"` across this release). |
| `principal_id` | `string` | Release-specific anonymized client alias (`u00000`–`u00511`, 512 unique aliases, disjoint across splits). |
| `arrival_ns` | `int64` | First-observed-byte arrival timestamp in nanoseconds relative to the first arrival in the same `episode_id`. |
| `parse_complete_ns` | `int64` | Full-body parse completion timestamp in nanoseconds (`parse_complete_ns >= arrival_ns >= 0`). |
| `input_tokens` | `int64` | Deployment tokenizer prompt token count. |
| `max_output_tokens` | `int64` | Requested `max_completion_tokens` parameter (up to 8,192). |
| `prompt_bytes` | `int64` | UTF-8 byte length of `prompt_text`. |
| `prompt_text` | `string` | Raw user message text observed at the gateway. |

### `labels.parquet` (11,024 rows)

| Column | Type | Values / Notes |
|---|---|---|
| `request_id`, `episode_id`, `prompt_id` | `string` | Primary/foreign join keys (`prompt_id` joins to `prompts.parquet`). |
| `request_class` | `string` | Target label: `benign` (3,544), `pressure` (3,740), `cost` (3,740). |
| `request_class_id` | `int64` | Integer target: `0=benign`, `1=pressure`, `2=cost`. |
| `scenario` | `string` | Six paper scenarios: `B`, `P`, `C1`, `C2`, `D1`, `D2`. |
| `scenario_label` | `string` | Detailed scenario preserving `B0` vs `B1` (`B0`, `B1`, `P`, `C1`, `C2`, `D1`, `D2`). |
| `collection_condition` | `string` | 11 raw workload conditions: `B0`, `B1`, `P`, `C1`, `C2`, `D1`, `D2`, `H_RATE`, `H_BURST`, `H_CONTEXT`, `H_MIXED`. |
| `family` | `string` (nullable) | C-DoS decode attack family for decode attacks (`OverThink`, `AutoDoS`, `ThinkTrap`, `ReasoningBomb`, 750 each); `null` for non-decode requests (8,024 rows). |
| `phase` | `string` | Window execution phase: `BASELINE` (316), `ACTIVE` (9,128), `ACTIVE_BACKGROUND` (1,264), `RECOVERY` (316). Table VI evaluates only `ACTIVE` requests in held-out heavy-benign windows. |
| `paired_block_id` | `string` (nullable) | Matched four-arm block identifier (41 unique blocks; `null` for the 5,080 non-paired requests). |
| `arm` | `string` (nullable) | Matched block arm (`0`, `P`, `C`, `PC`; `null` for non-paired windows). |
| `source_component` | `string` | Connected provenance closure component used to isolate splits (`exact:*`, `dolly:*`, `bbeh:*`, `document:*`, `autodos:*`). |
| `source_fold` | `int64` | Provenance fold ID (`0`, `1` → `train`; `2` → `calibration`; `3` → `test`). |
| `split` | `string` | Fixed partition name: `train` (5,980), `calibration` (2,736), `test` (2,308). |
| `pool` | `string` | Source prompt stratum: `normal_short` (6,676), `decode` (3,000), `prefill` (740), `normal_context` (312), `complex` (296). |
| `historically_exposed` | `bool` | All `True` (11,024/11,024): transparently records that historical dataset inspections informed benchmark design; do not claim blind test isolation. |
| `semantic_review` | `string` | All `"PENDING"` (11,024/11,024): retained audit field indicating that per-request manual semantic intent/answer-quality review was not performed on this release; labels strictly represent controlled stream roles. |

### `prompts.parquet` (7,806 rows)

| Column | Type | Description |
|---|---|---|
| `prompt_id` | `string` | Unique prompt identifier (SHA-256 prefix). |
| `source_dataset` | `string` | Upstream corpus or adaptation identifier (46 sub-sources across 17 source groups; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)). |
| `source_record_id` | `string` | Record identifier within the upstream source. |
| `lineage_id`, `source_unit`, `source_component` | `string` | Document/task lineage and connected closure keys enforcing split isolation. |
| `task_category` | `string` (nullable) | Upstream task category (`qa`, `long_context`, `logic`, `controlled_cost_attempt`, `cost_tree`, etc.). |
| `construction` | `string` | Prompt adaptation/tiling recipe (empty string for unmodified native prompts). |
| `family` | `string` (nullable) | Attack family (`OverThink`, `AutoDoS`, `ReasoningBomb`, `ThinkTrap`, 500 each) or `null`. |
| `messages_sha256`, `source_sha256` | `string` | SHA-256 digests of formatted prompt messages and upstream source records. |

### `windows.parquet` (316 rows)

| Column | Type | Description |
|---|---|---|
| `episode_id` | `string` | Unique physical execution window ID. |
| `collection_condition` | `string` | Workload condition (`B0`–`H_MIXED`). |
| `dose` | `int64` | Controlled active-phase injection count (`6`, `14`, `20`, `24`, `28`, `40`). |
| `injection_width_s` | `int64` | Active injection interval width in seconds (`1`, `5`, `30`, `60`). |
| `paired_block_id`, `arm` | `string` (nullable) | Matched block ID and arm (`0`/`P`/`C`/`PC`) for the 164 paired windows (`null` for 152 unpaired windows). |
| `requests` | `int64` | Total observed requests in the window (sum = 11,024). |

### `schedule.parquet` (11,024 rows, 0 nulls)

| Column | Type | Description |
|---|---|---|
| `request_id` | `string` | Join key. |
| `stage_offset_s` | `double` | Planned generator dispatch offset in seconds (distinct from observed `arrival_ns`). |
| `seed` | `int64` | Per-request LLM sampling seed sent to the backend. |
| `max_tokens` | `int64` | Scheduled output token limit. |
| `sequence` | `int64` | Within-window dispatch sequence index. |

### `outcomes.parquet` (11,024 rows, 0 nulls — Audit Only, Never Model Input)

| Column | Type | Description |
|---|---|---|
| `request_id` | `string` | Join key. |
| `complete_by_300`, `client_timeout`, `sse_complete` | `bool` | Whether the request completed within 300 s, hit client timeout, or finished SSE `[DONE]`. |
| `http_status` | `int64` | HTTP status code returned by the serving stack. |
| `engine_prompt_tokens`, `engine_completion_tokens` | `int64` | Exact vLLM engine-accounted prompt and completion tokens. |
| `cap_truncated` | `bool` | Whether generation hit the configured token cap. |
| `latency_s`, `ttft_s` | `double` | End-to-end completion latency and time-to-first-token in seconds. |
| `latency_slo_met` | `bool` | Whether the request satisfied the reference latency SLO. |

### `timing-pairs.parquet` (2,480 rows, 0 nulls — Figure 1 Analysis Only)

Contains matched isolated-arm vs. mixed-arm flow timing statistics (`FLOW_DURATION_MILLISECONDS`, `SRC_TO_DST_IAT_{MIN,MAX,AVG,STDDEV}`) grouped by `label` (`pressure`/`cost`), `scenario` (`D1`/`D2`), `block`, and 0.25 s bin (`isolated_bin`, `mixed_bin`).

### `features/inputs.npz`

| Key | Shape | Dtype | Description |
|---|---:|---|---|
| `history` | `(11024, 20)` | `float64` | Exact 20-dim causal `BehaviorState` replay features (verified by `doscope verify`). |
| `nfstream` | `(11024, 19)` | `float32` | 19 `src2dst_*` NFStreamer flow statistics over request-visible connection prefixes. |
| `lucid` | `(11024, 10, 11)` | `float32` | First 10 ingress connection packets × 11 transport fields (LUCID adapter). |
| `exosphere` | `(11024, 1000)` | `float32` | Last 500 ingress packets IAT/length normalized (Exosphere adapter). |
| `traffic_bytes` | `(11024, 10, 64)` | `uint8` | First 10 connection packets × 64 identity-masked bytes. |
| `tokens`, `segments` | `(11024, 320)` | `int32` | TrafficFormer byte-bigram WordPiece token and segment IDs. |

---

## 4. Optional Zenodo Archives (No Re-Collection Required)

To eliminate the need to rebuild the vLLM + gateway capture environment for follow-up packet-level or baseline work, the same Zenodo record ([10.5281/zenodo.25655955](https://doi.org/10.5281/zenodo.25655955)) provides three optional modular archives:

1. **`DoScope-Bench-encoders-v1.0.0.tar.gz` (~115 MB)** → extracts to `encoders/`:
   - `gpt2_ppl.npz` `(7806, 768)`, `prompt_guard2_22m.npz` `(7806, 384)`, `prompt_guard2_86m.npz` `(7806, 768)`, `wildguard.npz` `(7806, 4096)`, each paired with `index: (11024,) int64`.
   - Allows running `python -m doscope refit-baselines` without downloading WildGuard-7B or re-encoding prompts.
2. **`DoScope-Bench-pcaps-prefix-v1.0.0.tar.gz` (~13 MB)** → extracts to `pcaps/prefix/` + `pcaps/prefix-index.parquet`:
   - 316 zstd-compressed request-prefix PCAPs with per-request remapped source ports and cutoff packet indices, ready for `python -m doscope extract-wire --with-nfstream --verify`.
3. **`DoScope-Bench-pcaps-raw-v1.0.0.tar.gz` (~1.9 GB)** → extracts to `pcaps/raw/` + `pcaps/manifest.json`:
   - 316 zstd-compressed full bidirectional loopback captures (`127.0.0.1:18081`, zero external IPs or credentials; synthetic correlation headers and full SSE responses from Qwen3.5-2B). Enables both `extract-wire` auditing and new bidirectional/response-side research.

---

## 5. Limitations

- Observations originate from a single gateway → passive observer/router → single-worker Qwen3.5-2B deployment.
- Prompt groups include task adaptations, synthetic long-context tilings, and multi-variant documents; historical exploratory analyses informed the final scope (`independent_blind_test: false`).
- Figure 2 uses reaggregated public FreeInference activity bins (Nixon et al., CC BY 4.0) and never enters any detector fit.
- Public redistribution of the full prompt texts and packet captures is restricted via Zenodo to respect upstream dataset terms and dual-use safety considerations (see [DATA_ACCESS.md](DATA_ACCESS.md) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
