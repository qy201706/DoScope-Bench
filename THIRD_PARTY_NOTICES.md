# Third-Party Notices & Upstream Data Provenance

The MIT License in [LICENSE](LICENSE) applies **only** to the original DoScope-Bench source code in this repository. The controlled Zenodo data bundles ([DOI: 10.5281/zenodo.25655955](https://doi.org/10.5281/zenodo.25655955)) contain selections, adaptations, and measurements derived from third-party datasets and models governed by their own upstream terms. DoScope-Bench does not grant a blanket license over third-party material.

---

## 1. Upstream Prompt Sources in `data/prompts.parquet` (7,806 Distinct Prompts)

Every prompt carries exact upstream provenance keys (`source_dataset`, `source_record_id`, `source_sha256`) in `data/prompts.parquet`.

| Upstream Source Group | Distinct Prompts | Request Obs. | Typical Upstream License / Terms (Verify Upstream) |
|---|---:|---:|---|
| `databricks-dolly-15k` | 2,336 | 3,332 | CC BY-SA 3.0 (ShareAlike applies to derivatives) |
| `SQuAD-v1.1` | 1,426 | 2,006 | CC BY-SA 4.0 (ShareAlike applies to derivatives) |
| `BBEH` (BIG-Bench Extra Hard) | 861 | 1,204 | Apache-2.0 |
| `LongBench` (native & `-derived` long-context tilings across `vcsum`, `qasper`, `repobench-p`, `2wikimqa`, `multi_news`, `lcc`, `gov_report`, `multifieldqa_{zh,en}`, `dureader`, `triviaqa`, `hotpotqa`, `qmsum`, `musique`) | 812 | 1,052 | Mixed multi-source benchmark (MIT code; individual sub-corpora carry their own upstream licenses) |
| `OverThink` | 500 | 750 | Academic security research dataset; subject to original authors' terms |
| `AutoDoS` (`AutoDoS-existing-generated-tree`) | 500 | 750 | Academic security research dataset; subject to original authors' terms |
| `ReasoningBomb` (public sample + local extensions) | 500 | 750 | Academic security research dataset; subject to original authors' terms |
| `ThinkTrap` (local paper-method reproduction) | 500 | 750 | Academic security research method reproduction |
| `WritingBench` | 109 | 139 | Upstream benchmark license (verify repository) |
| `MBPP` | 74 | 74 | CC BY 4.0 |
| `MATH-500` | 74 | 74 | MIT |
| `MT-Bench` | 54 | 83 | Apache-2.0 / CC BY 4.0 |
| `LongGenBench` | 24 | 24 | Upstream benchmark license (verify repository) |
| `HelloBench` | 19 | 19 | Upstream benchmark license (verify repository) |
| `LongWriter-6k` | 15 | 15 | Upstream dataset license (verify repository) |
| `LongBench-Write` | 2 | 2 | Upstream benchmark license (verify repository) |

---

## 2. Empirical Activity Aggregate (Figure 2)

- **`paper/inputs/activity.csv`**: Reaggregated 2D bin counts derived from the **FreeInference** dataset (Nixon et al.), licensed under **CC BY 4.0**. Only aggregate bin counts (4,182 cells) are included; no account-level records are redistributed, and these data never enter any detector training or evaluation.

---

## 3. Target Serving Model Used During Capture

- Observations and raw SSE responses were collected against a single-worker **Qwen3.5-2B** instance under the upstream Qwen model license. Model weights are not redistributed.

---

## 4. Optional Third-Party Baseline Repositories & Checkpoints (Not Bundled)

Full baseline refits (`python -m doscope refit-baselines`) reference the following external open-source repositories and pretrained checkpoints, which users obtain directly under each upstream license:

- **Exosphere**: `fuchuanpu/Exosphere` (commit `d9d7c83627486d0cf64c391116a7309b13d35996`)
- **TrafficFormer**: `IDP-code/TrafficFormer` (commit `6d0ba64d82e74fb130c6c7301ef20885dbfbdf29`) and its pretrained `nomoe_bertflow` weights
- **Llama Prompt Guard 2 (22M / 86M)**: `meta-llama/Llama-Prompt-Guard-2-22M` (commit `11614a155199674a0a95e6602d6ab0417b790ed0`) and `meta-llama/Llama-Prompt-Guard-2-86M` (Meta Llama Community License)
- **WildGuard**: `allenai/wildguard` (Apache-2.0)
- **GPT-2**: `openai-community/gpt2` (MIT)

If you are a rights holder and have concerns regarding any prompt selection or derivative in the controlled Zenodo archives, please open an issue on GitHub or contact the maintainer via the Zenodo record for prompt review and takedown if warranted.
