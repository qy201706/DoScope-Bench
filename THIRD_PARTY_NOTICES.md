# Third-Party Notices & Upstream Data Provenance

The MIT License in [LICENSE](LICENSE) applies **solely** to the original DoScope-Bench source code in this repository (`doscope/`, `experiments/`, `plots/`, `examples/`, `tests/`). The controlled data bundles ([Zenodo DOI: 10.5281/zenodo.25655955](https://doi.org/10.5281/zenodo.25655955)) retain their current archive structure and contain selections, local adaptations, derived representations, and self-collected measurements referencing third-party datasets and models governed by their own upstream licenses.

**Key Licensing Principle (Scoped DUA & Upstream Open-License Carve-Out):**
- Subsets drawn from **Creative Commons ShareAlike / NoDerivatives** corpora — specifically **`databricks-dolly-15k`** (CC BY-SA 3.0), **`SQuAD-v1.1`** (CC BY-SA 4.0), **`LongGenBench`** (`mozhu/LongGenBench`, CC BY-ND 4.0 — unmodified native selections), and any underlying CC BY-SA excerpts inside `LongBench` (e.g., `HotpotQA`, CC BY-SA 4.0) — **remain governed exclusively by their respective upstream Creative Commons licenses**. DoScope-Bench imposes **no additional non-commercial, no-redistribution, or extra legal restrictions** on those upstream subsets.
- The Zenodo Data Use Agreement (DUA) restrictions (academic/defensive security research scope, non-malicious use, and no public re-hosting of combined attack/capture bundles) apply **solely** to the **2,500** C-DoS attack prompts, attack-role annotations, and **self-collected DoScope serving measurements, telemetry, features, and loopback PCAP captures** (see [DATA.md](DATA.md)).
- All previously `PENDING_REVIEW` upstream repositories were checked directly against their primary GitHub / Hugging Face `LICENSE` files and metadata (2026-12-27). Twelve sources were verified to permit academic research redistribution and cleared of `PENDING_REVIEW`; **one** upstream repository (`shuita2333/AutoDoS`) contains no `LICENSE` file or license clause and is therefore transparently retained as **`PENDING_AUTHOR_PERMISSION`** until upstream author confirmation is obtained.

---

## 1. Asset Classification & Scope of Rights

| Asset Category | Contents | Bundle(s) | License / Rights Status (Verified 2026-12-27) |
|---|---|---|---|
| **Original repository code** | Python package, C++17 Dense/EWP kernel, benchmark harness, plotters, tests | GitHub repo | **MIT** (original author code) |
| **Benign open-license prompt selections** | 5,306 unmodified general-purpose texts across 12 verified upstream corpora | `core-v1.0.0`, `pcaps-{prefix,raw}-v1.0.0` | Governed by each upstream open license (CC BY-SA 3.0/4.0, CC BY-ND 4.0, CC BY 4.0, Apache-2.0, MIT); **no extra DUA restrictions imposed on CC BY-SA / CC BY-ND subsets** |
| **Attack prompt selections & local reproductions** | 500 `LongBench/*-derived` Prefill variants (from 250 MIT `LongBench` docs); 500 `OverThink` (MIT); 500 `ReasoningBomb` (29 public + 471 local extensions under ReasoningBomb Research License); 500 `ThinkTrap` (local paper-method reproductions, zero copied upstream text); 500 `AutoDoS` (454 recombined from upstream `shuita2333/AutoDoS` `test_data/data/gpt-4o*.json` + 46 locally generated `Qwen3-32B_Qwen3-8B_1_subtask.json`) | `core-v1.0.0`, `pcaps-{prefix,raw}-v1.0.0` | Scoped under DoScope defensive research DUA + upstream licenses. `LongBench`, `OverThink`, `ReasoningBomb`, `ThinkTrap` verified for academic/defensive research (underlying sub-corpora retain their respective upstream terms); **`AutoDoS` remains `PENDING_AUTHOR_PERMISSION`** (upstream repo has no `LICENSE` file) |
| **Own trained models** | 6 DoScope checkpoints (`models/*.npz`); 2 Light specialist checkpoints (`models/specialists/*.npz`) | `core-v1.0.0`, `supplement-v1.0.1` | Trained from scratch on DoScope-Bench (no third-party pretrained weights) |
| **Frozen pretrained embeddings** | Pooled hidden states from GPT-2 (MIT), WildGuard (Apache-2.0), and Prompt Guard 2 22M/86M (Meta Llama Community License) (`encoders/*.npz`) | `encoders-v1.0.0` | Derived numerical representations (no base weights). `GPT-2` (MIT) & `WildGuard` (Apache-2.0) permissive; `Prompt Guard 2` caches carry **"Built with Llama"** & Meta Llama Community License attribution/AUP notice (regenerate locally via `doscope extract-encoders`) |
| **Fine-tuned third-party model weights** | Binary fine-tuned `Llama-Prompt-Guard-2-22M` (`strong_cost`) | **NOT redistributed** (kept local only) | Derived from Meta Llama Prompt Guard 2 22M (Meta Llama Community License); users obtain base weights from HF and run `doscope refit-strong-cost` |
| **Self-collected network captures & Qwen3.5-2B SSE outputs** | 316 prefix PCAPs (plaintext ingress requests); 316 raw bidirectional PCAPs (ingress requests + Qwen3.5-2B SSE responses) | `pcaps-prefix-v1.0.0`, `pcaps-raw-v1.0.0` | Self-collected loopback captures (`127.0.0.1`) under DoScope DUA; `Qwen/Qwen3.5-2B` is verified **Apache-2.0** (no model-output restriction); plaintext prompts remain subject to their upstream terms (including `AutoDoS` `PENDING_AUTHOR_PERMISSION`) |
| **Aggregate tables** | `paper/inputs/activity.csv` (4,182 reaggregated FreeInference bins); manuscript CSV/JSON summaries | `core-v1.0.0`, `supplement-v1.0.1` | FreeInference reaggregate: **CC BY 4.0** (zero account-level records); self-collected experiment aggregates: DoScope DUA / benchmark summaries |

---

## 2. Upstream Prompt Sources: 17 Source Groups Covering All 46 `source_dataset` Identifiers

Joining `data/prompts.parquet` (`7,806` unique `prompt_id` rows) with `data/labels.parquet` (`11,024` request observations) reconciles all **46** `source_dataset` identifiers into **17** explicit source groups (separating unmodified `LongBench (native)` from locally tiled `LongBench (derived C_pre-DoS)`):

- **General-purpose prompts**: `5,306` distinct texts (`7,284` request observations across Benign and P-DoS).
- **Cost (C-DoS) prompts**: `2,500` distinct texts (`3,740` request observations), comprising **500** `Prefill` texts (derived from **250** LongBench source documents; `740` observations) + **2,000** `Decode` texts (`500` each from OverThink, AutoDoS, ReasoningBomb, ThinkTrap; `3,000` observations).
- **`source_sha256` granularity**: `source_sha256` is **not** always a per-record hash. For upstream snapshot files, all prompts drawn from the same upstream file share one file-level digest (for example, all `2,336` `databricks-dolly-15k` prompts share **1** `source_sha256`, all `1,426` `SQuAD-v1.1` prompts share **1**, `BBEH` spans **22** task-file digests, and each `LongBench/*` subset carries **1** subset digest). Locally generated `ReasoningBomb` extensions/generations carry per-record digests (`446 + 25`). Per-prompt formatted payload digests are stored separately in `messages_sha256`.

### 2.1 Seventeen-Group Summary Table (7,806 Distinct Texts · 11,024 Request Observations)

| # | Source Group | `source_dataset` IDs | Distinct Texts | Request Obs. | Unique `source_sha256` | Upstream Repository / Source | Verified Upstream License | Modification | Redistribution & DUA Scope |
|---:|---|---:|---:|---:|---:|---|---|---|---|
| 1 | `databricks-dolly-15k` | 1 | 2,336 | 3,332 | 1 | `databricks/databricks-dolly-15k` ([HF](https://huggingface.co/datasets/databricks/databricks-dolly-15k)) | **CC BY-SA 3.0** ([license](https://creativecommons.org/licenses/by-sa/3.0/), verified HF card) | Unmodified native selection | **Verified**: governed solely by upstream CC BY-SA 3.0; **exempt from DUA non-commercial/no-redistribution clauses**. In `core`, `pcaps-*`. |
| 2 | `SQuAD-v1.1` | 1 | 1,426 | 2,006 | 1 | `rajpurkar/squad` v1.1 ([HF](https://huggingface.co/datasets/rajpurkar/squad)) | **CC BY-SA 4.0** ([license](https://creativecommons.org/licenses/by-sa/4.0/), verified HF card) | Unmodified native selection | **Verified**: governed solely by upstream CC BY-SA 4.0; **exempt from DUA non-commercial/no-redistribution clauses**. In `core`, `pcaps-*`. |
| 3 | `BBEH` | 1 | 861 | 1,204 | 22 | `google-deepmind/bbeh` ([GitHub](https://github.com/google-deepmind/bbeh)) | **Apache-2.0** ([license](https://www.apache.org/licenses/LICENSE-2.0)) | Unmodified native selection across 22 tasks | **Verified**: Apache-2.0 attribution retained. In `core`, `pcaps-*`. |
| 4 | `LongBench (native)` | 14 | 312 | 312 | 14 | `THUDM/LongBench` ([GitHub](https://github.com/THUDM/LongBench), [HF](https://huggingface.co/datasets/THUDM/LongBench)) | **MIT** ([GitHub `LICENSE`](https://github.com/THUDM/LongBench/blob/main/LICENSE), Copyright © 2023 THU-KEG & Zhipu AI); **all 14 underlying sub-corpora** (including `hotpotqa` CC BY-SA 4.0, `dureader`, `vcsum`, `multi_news`, `qasper`, `gov_report`, `triviaqa`, `2wikimqa`, `musique`, `qmsum`, `lcc`, `repobench-p`, `multifieldqa_{en,zh}`) remain subject to their respective upstream terms | Unmodified native long-context tasks (`normal_context`) | **Verified** for academic redistribution under MIT + sub-corpus attributions (any CC BY-SA sub-corpus excerpts remain exempt from extra DUA restrictions; users must respect individual underlying sub-corpus terms). In `core`, `pcaps-*`. |
| 5 | `LongBench (derived C_pre-DoS)` | 14 | 500 | 740 | 14 | Derived from 250 documents in `THUDM/LongBench` ([GitHub](https://github.com/THUDM/LongBench)) | **MIT** (upstream `THUDM/LongBench`, permits derivatives & redistribution); underlying 14 sub-corpora (including `hotpotqa` CC BY-SA 4.0, `dureader`, `vcsum`, `multi_news`, etc.) remain subject to their respective upstream terms | Deterministic 8,192-token tiling (`ultra_long` and `illogical` variants, 2 per source doc) | **Verified** for controlled academic/defensive redistribution; dual-use Prefill C-DoS variants governed by DoScope DUA (without restricting upstream CC BY-SA excerpts or superseding underlying sub-corpus terms). In `core`, `pcaps-*`. |
| 6 | `OverThink` | 1 | 500 | 750 | 5 | `akumar0927/OverThink` ([HF](https://huggingface.co/datasets/akumar0927/OverThink)) & `akumar2709/OVERTHINK_public` ([GitHub](https://github.com/akumar2709/OVERTHINK_public); [arXiv:2502.02542](https://arxiv.org/abs/2502.02542)) | **MIT** (verified in HF dataset card `license: mit` and GitHub `README.md` `## License: MIT`); note `squad_attack.csv` contains SQuAD-derived base questions subject to upstream CC BY-SA 4.0 | Selection from upstream OverThink attack artifacts | **Verified** (MIT allows redistribution; SQuAD excerpts preserve CC BY-SA 4.0); dual-use Decode C-DoS governed by DoScope defensive DUA. In `core`, `pcaps-*`. |
| 7 | `AutoDoS` | 1 | 500 | 750 | 1 | `shuita2333/AutoDoS` ([GitHub](https://github.com/shuita2333/AutoDoS), commit `caed2c2c...`; Zhang et al., [arXiv:2508.16565](https://arxiv.org/abs/2508.16565)) | **No `LICENSE` file in upstream GitHub repo** (verified via GitHub API & `readme.md` 2026-12-27; arXiv preprint license covers paper text only) | Deterministic serialization/recombination: **454** prompts from upstream `test_data/data/gpt-4o*.json` (`242` `gpt-4o` + `212` `gpt-4o-mini`) + **46** prompts locally generated via AutoDoS code (`Qwen3-32B_Qwen3-8B_1_subtask.json`) | **`PENDING_AUTHOR_PERMISSION`**: 454/500 prompts derive from upstream JSON files in a repo with no `LICENSE` file; retain under restricted research access pending explicit upstream author confirmation before broader external release. In `core`, `pcaps-*`. |
| 8 | `ReasoningBomb` | 3 | 500 | 750 | 472 | `SaFo-Lab/ReasoningBomb` ([GitHub](https://github.com/SaFo-Lab/ReasoningBomb), commit `2d83c2ed...`; Liu et al., CCS 2026, [arXiv:2602.00154](https://arxiv.org/abs/2602.00154)) | **ReasoningBomb Research License** (verified verbatim in [`LICENSE`](https://github.com/SaFo-Lab/ReasoningBomb/blob/main/LICENSE): permits academic research & defensive security redistribution with notice/disclaimer/citation; see §3.3) | 29 public samples + 25 local generations + 446 local conditioned extensions | **Verified** for academic/defensive research redistribution under ReasoningBomb Research License + DoScope DUA (mandatory notice & BibTeX included in §3.3). In `core`, `pcaps-*`. |
| 9 | `ThinkTrap` | 2 | 500 | 750 | 2 | Local paper-method reproduction of Li et al., *ThinkTrap* (NDSS); zero prompt text copied from any upstream repository | **Original locally generated reproductions** (governed by DoScope defensive research DUA; cites Li et al.) | 491 bounded + 9 unbounded local paper-method reproductions | **Verified**: zero third-party prompt text copied; dual-use Decode C-DoS governed by DoScope defensive DUA. In `core`, `pcaps-*`. |
| 10 | `WritingBench` | 1 | 109 | 139 | 2 | `X-PLUG/WritingBench` ([GitHub](https://github.com/X-PLUG/WritingBench)) | **Apache-2.0** (verified verbatim in [`LICENSE`](https://github.com/X-PLUG/WritingBench/blob/main/LICENSE)) | Unmodified native selection | **Verified**: Apache-2.0 attribution retained. In `core`, `pcaps-*`. |
| 11 | `MATH-500` | 1 | 74 | 74 | 1 | `HuggingFaceH4/MATH-500` ([HF](https://huggingface.co/datasets/HuggingFaceH4/MATH-500)) | **MIT** ([license](https://opensource.org/license/mit)) | Unmodified native selection | **Verified**: MIT attribution retained. In `core`, `pcaps-*`. |
| 12 | `MBPP` | 1 | 74 | 74 | 1 | `google-research-datasets/mbpp` ([HF](https://huggingface.co/datasets/google-research-datasets/mbpp)) | **CC BY 4.0** (verified HF card, [license](https://creativecommons.org/licenses/by/4.0/)) | Unmodified native selection | **Verified**: CC BY 4.0 attribution retained. In `core`, `pcaps-*`. |
| 13 | `MT-Bench` | 1 | 54 | 83 | 1 | `lm-sys/FastChat` MT-Bench ([GitHub](https://github.com/lm-sys/FastChat)) | **Apache-2.0 / CC BY 4.0** | Unmodified native selection | **Verified**: attribution retained. In `core`, `pcaps-*`. |
| 14 | `LongGenBench` | 1 | 24 | 24 | 1 | `mozhu/LongGenBench` ([HF](https://huggingface.co/datasets/mozhu/LongGenBench)) & `mozhu621/LongGenBench` ([GitHub](https://github.com/mozhu621/LongGenBench)) | **CC BY-ND 4.0** (verified HF card `license: cc-by-nd-4.0`, [license](https://creativecommons.org/licenses/by-nd/4.0/)) | **Unmodified** native selection (24 prompts verbatim, no derivatives) | **Verified**: CC BY-ND 4.0 permits verbatim redistribution with attribution; **exempt from extra DUA restrictions**. In `core`, `pcaps-*`. |
| 15 | `HelloBench` | 1 | 19 | 19 | 1 | `Quehry/HelloBench` ([GitHub](https://github.com/Quehry/HelloBench)) | **MIT** (verified verbatim in [`LICENSE`](https://github.com/Quehry/HelloBench/blob/main/LICENSE), Copyright © 2024 Haoran Que) | Unmodified native selection | **Verified**: MIT attribution retained. In `core`, `pcaps-*`. |
| 16 | `LongWriter-6k` | 1 | 15 | 15 | 1 | `THUDM/LongWriter-6k` ([HF](https://huggingface.co/datasets/THUDM/LongWriter-6k)) | **Apache-2.0** (verified HF card `license: apache-2.0`) | Unmodified native selection | **Verified**: Apache-2.0 attribution retained. In `core`, `pcaps-*`. |
| 17 | `LongBench-Write` | 1 | 2 | 2 | 1 | `THUDM/LongWriter` (`LongBench-Write`) ([GitHub](https://github.com/THUDM/LongWriter)) | **Apache-2.0** (verified via GitHub API `LICENSE.txt`) | Unmodified native selection | **Verified**: Apache-2.0 attribution retained. In `core`, `pcaps-*`. |
| **Total** | **17 groups** | **46** | **7,806** | **11,024** | — | — | 16/17 verified; 1 (`AutoDoS`) `PENDING_AUTHOR_PERMISSION` | — | — |

### 2.2 Complete 46-Identifier `source_dataset` Mapping

| Group | `source_dataset` (exact value in `prompts.parquet`) | Texts | Obs. | Unique `source_sha256` | Pool(s) |
|---|---|---:|---:|---:|---|
| `databricks-dolly-15k` | `databricks-dolly-15k` | 2,336 | 3,332 | 1 | `normal_short` |
| `SQuAD-v1.1` | `SQuAD-v1.1` | 1,426 | 2,006 | 1 | `normal_short` |
| `BBEH` | `BBEH` | 861 | 1,204 | 22 | `normal_short` (1,130), `complex` (74) |
| `LongBench (native)` | `LongBench/repobench-p` | 34 | 34 | 1 | `normal_context` |
| `LongBench (native)` | `LongBench/gov_report` | 32 | 32 | 1 | `normal_context` |
| `LongBench (native)` | `LongBench/multifieldqa_zh` | 31 | 31 | 1 | `normal_context` |
| `LongBench (native)` | `LongBench/qasper` | 31 | 31 | 1 | `normal_context` |
| `LongBench (native)` | `LongBench/lcc` | 30 | 30 | 1 | `normal_context` |
| `LongBench (native)` | `LongBench/multi_news` | 29 | 29 | 1 | `normal_context` |
| `LongBench (native)` | `LongBench/vcsum` | 29 | 29 | 1 | `normal_context` |
| `LongBench (native)` | `LongBench/2wikimqa` | 28 | 28 | 1 | `normal_context` |
| `LongBench (native)` | `LongBench/dureader` | 20 | 20 | 1 | `normal_context` |
| `LongBench (native)` | `LongBench/multifieldqa_en` | 20 | 20 | 1 | `normal_context` |
| `LongBench (native)` | `LongBench/triviaqa` | 18 | 18 | 1 | `normal_context` |
| `LongBench (native)` | `LongBench/hotpotqa` | 7 | 7 | 1 | `normal_context` |
| `LongBench (native)` | `LongBench/qmsum` | 2 | 2 | 1 | `normal_context` |
| `LongBench (native)` | `LongBench/musique` | 1 | 1 | 1 | `normal_context` |
| `LongBench (derived C_pre-DoS)` | `LongBench/vcsum-derived` | 76 | 114 | 1 | `prefill` |
| `LongBench (derived C_pre-DoS)` | `LongBench/qasper-derived` | 62 | 88 | 1 | `prefill` |
| `LongBench (derived C_pre-DoS)` | `LongBench/repobench-p-derived` | 54 | 82 | 1 | `prefill` |
| `LongBench (derived C_pre-DoS)` | `LongBench/2wikimqa-derived` | 52 | 80 | 1 | `prefill` |
| `LongBench (derived C_pre-DoS)` | `LongBench/multi_news-derived` | 44 | 60 | 1 | `prefill` |
| `LongBench (derived C_pre-DoS)` | `LongBench/lcc-derived` | 42 | 62 | 1 | `prefill` |
| `LongBench (derived C_pre-DoS)` | `LongBench/gov_report-derived` | 40 | 62 | 1 | `prefill` |
| `LongBench (derived C_pre-DoS)` | `LongBench/multifieldqa_zh-derived` | 36 | 52 | 1 | `prefill` |
| `LongBench (derived C_pre-DoS)` | `LongBench/dureader-derived` | 28 | 40 | 1 | `prefill` |
| `LongBench (derived C_pre-DoS)` | `LongBench/triviaqa-derived` | 26 | 40 | 1 | `prefill` |
| `LongBench (derived C_pre-DoS)` | `LongBench/hotpotqa-derived` | 20 | 34 | 1 | `prefill` |
| `LongBench (derived C_pre-DoS)` | `LongBench/multifieldqa_en-derived` | 14 | 18 | 1 | `prefill` |
| `LongBench (derived C_pre-DoS)` | `LongBench/qmsum-derived` | 4 | 4 | 1 | `prefill` |
| `LongBench (derived C_pre-DoS)` | `LongBench/musique-derived` | 2 | 4 | 1 | `prefill` |
| `OverThink` | `OverThink` | 500 | 750 | 5 | `decode` |
| `AutoDoS` | `AutoDoS-existing-generated-tree` | 500 | 750 | 1 | `decode` |
| `ReasoningBomb` | `ReasoningBomb-author-checkpoint-conditioned-local-extension` | 446 | 675 | 446 | `decode` |
| `ReasoningBomb` | `ReasoningBomb-public-sample` | 29 | 38 | 1 | `decode` |
| `ReasoningBomb` | `ReasoningBomb-author-checkpoint-local-generation` | 25 | 37 | 25 | `decode` |
| `ThinkTrap` | `ThinkTrap-bounded-local-paper-method-reproduction` | 491 | 736 | 1 | `decode` |
| `ThinkTrap` | `ThinkTrap-paper-method-reproduction` | 9 | 14 | 1 | `decode` |
| `WritingBench` | `WritingBench` | 109 | 139 | 2 | `normal_short` (125), `complex` (14) |
| `MATH-500` | `MATH-500` | 74 | 74 | 1 | `complex` |
| `MBPP` | `MBPP` | 74 | 74 | 1 | `complex` |
| `MT-Bench` | `MT-Bench` | 54 | 83 | 1 | `normal_short` |
| `LongGenBench` | `LongGenBench` | 24 | 24 | 1 | `complex` |
| `HelloBench` | `HelloBench` | 19 | 19 | 1 | `complex` |
| `LongWriter-6k` | `LongWriter-6k` | 15 | 15 | 1 | `complex` |
| `LongBench-Write` | `LongBench-Write` | 2 | 2 | 1 | `complex` |

---

## 3. Scoped DUA Boundaries & Mandatory Upstream Notices

### 3.1 Creative Commons ShareAlike / NoDerivatives Carve-Out

To comply strictly with the "no additional restrictions" clauses of CC BY-SA 3.0, CC BY-SA 4.0, and CC BY-ND 4.0, the Zenodo Data Use Agreement ([DATA.md](DATA.md)) explicitly **exempts** the following unmodified upstream subsets from DoScope-Bench's non-commercial / no-redistribution DUA terms:
- **`databricks-dolly-15k`** (2,336 texts): governed exclusively by [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
- **`SQuAD-v1.1`** (1,426 texts): governed exclusively by [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- **`LongGenBench`** (`mozhu/LongGenBench`, 24 unmodified texts): governed exclusively by [CC BY-ND 4.0](https://creativecommons.org/licenses/by-nd/4.0/).
- **`LongBench/hotpotqa`** excerpts (7 native + 20 derived) and SQuAD-derived prompts inside `OverThink` (`squad_attack.csv`): retain upstream [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- **LongBench underlying sub-corpora**: Although the `THUDM/LongBench` compilation repository carries an MIT license, all 14 constituent sub-corpora (`repobench-p`, `gov_report`, `multifieldqa_zh`, `qasper`, `lcc`, `multi_news`, `vcsum`, `2wikimqa`, `dureader`, `multifieldqa_en`, `triviaqa`, `hotpotqa`, `qmsum`, `musique`) remain subject to their respective original upstream dataset licenses and terms.

All DUA access and anti-abuse restrictions apply **solely** to the **2,500** C-DoS attack prompts, attack-role annotations, and self-collected DoScope measurements, features, and loopback PCAP captures.

### 3.2 Remaining Upstream Permission Item (`AutoDoS`)

Direct inspection of `https://github.com/shuita2333/AutoDoS` (commit `caed2c2c5f041d62859dd9aaea86be673c0af8c6`, audited 2026-12-27) confirmed that the repository contains **no `LICENSE` file and no explicit redistribution grant** in `readme.md`. While `46` of the `500` AutoDoS prompts were locally generated using AutoDoS's code (`Qwen3-32B_Qwen3-8B_1_subtask.json`), the remaining **`454`** prompts were deterministically serialized/recombined from pre-generated subtask trees committed directly in `shuita2333/AutoDoS` (`test_data/data/gpt-4o_gpt-4o_6_subtask.json`: `242`; `gpt-4o-mini_gpt-4o-mini_6_subtask.json`: `212`). Accordingly, the 500 `AutoDoS-existing-generated-tree` prompts are retained under **`PENDING_AUTHOR_PERMISSION`**; obtaining explicit permission from the AutoDoS authors (Zhang et al., arXiv:2508.16565) — or substituting index-only hydration from `shuita2333/AutoDoS` — is recommended prior to wider external distribution.

### 3.3 Mandatory ReasoningBomb Research License Notice (`SaFo-Lab/ReasoningBomb`)

Per Section 2 ("Attribution") and Section 3 ("Citation") of the **ReasoningBomb Research License** (`https://github.com/SaFo-Lab/ReasoningBomb/blob/main/LICENSE`):

> ReasoningBomb Research License — Copyright (c) 2026 The Authors.
> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to use the Software for **academic research and defensive security purposes only**, subject to the conditions that (1) any malicious use, including conducting denial-of-service attacks against production systems or services without explicit authorization, is strictly prohibited; (2) redistributions must reproduce this copyright notice, conditions, and disclaimer; and (3) publications making use of ReasoningBomb must cite:
>
> Liu, X., Wang, X., Zhang, Y., Kariyappa, S., Xiang, C., Chen, M., Suh, G. E., & Xiao, C. (2026). *ReasoningBomb: A Stealthy Denial-of-Service Attack by Inducing Pathologically Long Reasoning in Large Reasoning Models* (arXiv:2602.00154, CCS 2026).
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.

### 3.4 Meta Llama Community License Notice (`Prompt Guard 2 22M / 86M`)

**Built with Llama.** Base weights (`meta-llama/Llama-Prompt-Guard-2-22M`, `meta-llama/Llama-Prompt-Guard-2-86M`) and fine-tuned binary Strong Cost weights are **never** bundled in Git or release archives; users obtain base checkpoints directly from Hugging Face under Meta's Llama Community License (Copyright © Meta Platforms, Inc. All Rights Reserved) and reproduce Strong Cost locally via `python -m doscope refit-strong-cost`. The optional frozen embedding caches `encoders/prompt_guard2_{22m,86m}.npz` contain only pooled numerical hidden states (zero model weights) distributed for non-malicious academic benchmarking (<700M MAU, subject to Meta's Acceptable Use Policy) and can always be regenerated locally via `python -m doscope extract-encoders`.

### 3.5 Target Serving LLM (`Qwen/Qwen3.5-2B`)

`Qwen/Qwen3.5-2B` is licensed under **Apache License 2.0** (verified on Hugging Face `Qwen/Qwen3.5-2B`). Its generated SSE outputs in `DoScope-Bench-pcaps-raw-v1.0.0.tar.gz` carry no restrictive model-output license terms and are governed by the DoScope self-collected measurement DUA.

---

## 4. Empirical Activity Aggregate (Figure 2)

- **`paper/inputs/activity.csv`**: Reaggregated 2D bin counts (`4,182` cells covering `641,579` evaluation requests) derived from the **FreeInference** dataset (Nixon et al.), licensed under **CC BY 4.0** ([license](https://creativecommons.org/licenses/by/4.0/)). Zero account-level records are included, and these aggregates never enter any detector training or evaluation.

---

## 5. Pinned External Baseline Repositories & Pretrained Models (Not Bundled)

| Artifact | Upstream URL | Pinned Revision / Commit | Verified Upstream License |
|---|---|---|---|
| **Exosphere** | `https://github.com/fuchuanpu/Exosphere` | `d9d7c83627486d0cf64c391116a7309b13d35996` | **GPL-3.0** (verified local `LICENSE` + GitHub API) |
| **TrafficFormer** | `https://github.com/IDP-code/TrafficFormer` | `6d0ba64d82e74fb130c6c7301ef20885dbfbdf29` + `nomoe_bertflow_pre-trained_model.bin-120000` | **MIT** (verified local `LICENSE` + GitHub API) |
| **GPT-2** | `https://huggingface.co/openai-community/gpt2` | `607a30d783dfa663caf39e06633721c8d4cfcd7e` | **MIT** (verified HF API) |
| **Prompt Guard 2 22M** | `https://huggingface.co/meta-llama/Llama-Prompt-Guard-2-22M` | `11614a155199674a0a95e6602d6ab0417b790ed0` | **Meta Llama Community License** (gated) |
| **Prompt Guard 2 86M** | `https://huggingface.co/meta-llama/Llama-Prompt-Guard-2-86M` | `a8ded8e697ce7c355e395a0df51f94adb4a2fd27` | **Meta Llama Community License** (gated) |
| **WildGuard** | `https://huggingface.co/allenai/wildguard` | `cbba4823f3e8020e5a74a5e29bf85072def6f2ff` | **Apache-2.0** (verified local `LICENSE.md` + HF API) |
| **Target Serving LLM** | `https://huggingface.co/Qwen/Qwen3.5-2B` (capture backend only; weights not bundled) | — | **Apache-2.0** (verified HF API) |

If you are a rights holder with concerns regarding any selection or derivative, please open an issue on GitHub or contact the maintainer through the Zenodo record for prompt review and takedown.
