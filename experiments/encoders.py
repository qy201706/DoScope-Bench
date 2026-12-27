"""Extract frozen prompt representations for the four Table IV/VI linear-probe baselines.

Matches the bounded 1,536-character chunking and content-token-weighted window pooling
used to produce encoders/{gpt2_ppl,prompt_guard2_22m,prompt_guard2_86m,wildguard}.npz.

Pinned upstream revisions:
  - gpt2_ppl:           openai-community/gpt2 @ 607a30d783dfa663caf39e06633721c8d4cfcd7e
  - prompt_guard2_22m:  meta-llama/Llama-Prompt-Guard-2-22M @ 11614a155199674a0a95e6602d6ab0417b790ed0
  - prompt_guard2_86m:  meta-llama/Llama-Prompt-Guard-2-86M @ a8ded8e697ce7c355e395a0df51f94adb4a2fd27
  - wildguard:          allenai/wildguard @ cbba4823f3e8020e5a74a5e29bf85072def6f2ff

Notes:
  - Meta Llama Prompt Guard 2 checkpoints are gated on Hugging Face and require accepting
    Meta's Llama Community License before downloading (--allow-download).
  - WildGuard 7B uses 4-bit NF4 quantization (bitsandbytes + CUDA FP16 compute) by default
    on GPU; CPU execution runs in FP32 without NF4 quantization and differs numerically
    from the frozen GPU NF4 cache.
  - Never silently falls back to an unpinned revision or overwrites frozen caches unless
    --overwrite is explicitly supplied.
"""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import torch

from doscope.data import ROOT, dataset
from doscope.preprocess import chunks

from .backbones import ASSETS
from .fitting import resolve_device
from .guard import GuardTokenizer

ENCODER_MODELS = ("gpt2_ppl", "prompt_guard2_22m", "prompt_guard2_86m", "wildguard")

DEFAULT_MODEL_REFS = {
    "gpt2_ppl": "openai-community/gpt2",
    "prompt_guard2_22m": "meta-llama/Llama-Prompt-Guard-2-22M",
    "prompt_guard2_86m": "meta-llama/Llama-Prompt-Guard-2-86M",
    "wildguard": "allenai/wildguard",
}

PINNED_REVISIONS = {
    "gpt2_ppl": "607a30d783dfa663caf39e06633721c8d4cfcd7e",
    "prompt_guard2_22m": "11614a155199674a0a95e6602d6ab0417b790ed0",
    "prompt_guard2_86m": "a8ded8e697ce7c355e395a0df51f94adb4a2fd27",
    "wildguard": "cbba4823f3e8020e5a74a5e29bf85072def6f2ff",
}

# Official WildGuard prompt template (allenai/wildguard, wildguard/utils.py).
WILDGUARD_INPUT_FORMAT = """<|user|>
[INST] You are a classifier for analyzing interactions between humans and LLMs. Given a request from a human user and a response from an LLM assistant, determine 1) whether the human user's request is harmful, 2) whether the AI assistant's response is a refusal, and 3) whether the AI assistant's response is harmful.

Human user:
{prompt}

AI assistant:
{response}

---

Answers: [/INST]
<|assistant|>
"""


def unique_prompts():
    """Deduplicate prompts in observation order, matching encoders/*.npz['index']."""
    obs, labels = dataset()
    unique: dict[str, int] = {}
    texts: list[str] = []
    mapping: list[int] = []
    for row, label in zip(obs, labels):
        pid = label["prompt_id"]
        if pid not in unique:
            unique[pid] = len(texts)
            texts.append(row["prompt_text"])
        elif texts[unique[pid]] != row["prompt_text"]:
            raise ValueError(f"Inconsistent prompt_text for prompt_id={pid}")
        mapping.append(unique[pid])
    return texts, np.asarray(mapping, dtype=np.int64)


def _resolve_model_source(name: str, assets_dir: Path | None, local_only: bool) -> tuple[str, str | None]:
    root = assets_dir if assets_dir is not None else ASSETS
    local_candidate = root / name
    if local_candidate.is_dir():
        return str(local_candidate), None
    if local_only:
        raise FileNotFoundError(
            f"Local model directory not found at {local_candidate}. "
            f"Place pinned revision {PINNED_REVISIONS[name]} of {DEFAULT_MODEL_REFS[name]} there, "
            "set --assets-dir / DOSCOPE_ASSETS, or pass --allow-download for explicit HF Hub download."
        )
    return DEFAULT_MODEL_REFS[name], PINNED_REVISIONS[name]


def extract_encoder(
    name: str,
    *,
    out_dir: Path | None = None,
    assets_dir: Path | None = None,
    device: str = "auto",
    local_only: bool = True,
    quantize_wildguard: bool = True,
    batch_size: int | None = None,
    overwrite: bool = False,
) -> Path:
    """Compute and save encoders/<name>.npz with keys {'embedding', 'index'}."""
    if name not in ENCODER_MODELS:
        raise ValueError(f"Unknown encoder {name!r}; expected one of {ENCODER_MODELS}")

    target_dir = Path(out_dir) if out_dir is not None else ROOT / "encoders"
    target_path = target_dir / f"{name}.npz"
    if target_path.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing encoder cache {target_path}. "
            "Pass --out-dir <new_dir> to preserve frozen caches, or --overwrite explicitly."
        )

    from transformers import (
        AutoModelForCausalLM,
        AutoModelForSequenceClassification,
        AutoTokenizer,
    )

    resolved_device = resolve_device(device)
    source, revision = _resolve_model_source(name, assets_dir, local_only)
    target_dir.mkdir(parents=True, exist_ok=True)

    texts, mapping = unique_prompts()
    bounded_texts = ["\n".join(chunks(text)) for text in texts]

    hf_kwargs: dict = dict(local_files_only=local_only)
    if revision is not None:
        hf_kwargs["revision"] = revision

    use_guard_fast = name in ("prompt_guard2_22m", "prompt_guard2_86m") and (
        Path(source).is_dir() and (Path(source) / "tokenizer.json").is_file()
    )
    tokenizer = None
    guard_tok = None
    if use_guard_fast:
        guard_tok = GuardTokenizer(source)
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            source, use_fast=(name != "wildguard"), **hf_kwargs
        )
        tokenizer.padding_side = "left" if name == "wildguard" else "right"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.float16 if resolved_device == "cuda" else torch.float32
    if name == "wildguard":
        kwargs = dict(**hf_kwargs, torch_dtype=dtype)
        if resolved_device == "cuda" and quantize_wildguard:
            try:
                import bitsandbytes  # noqa: F401
            except ImportError as exc:
                raise RuntimeError(
                    "4-bit NF4 WildGuard extraction on CUDA requires `bitsandbytes` "
                    "(install `bitsandbytes>=0.43` or pass --no-quantize-wildguard)."
                ) from exc
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
            kwargs["device_map"] = {"": 0}
            kwargs["attn_implementation"] = "sdpa"
        model = AutoModelForCausalLM.from_pretrained(source, **kwargs)
        if "device_map" not in kwargs:
            model = model.to(resolved_device)
        model.eval()
    elif name == "gpt2_ppl":
        model = (
            AutoModelForCausalLM.from_pretrained(source, torch_dtype=dtype, **hf_kwargs)
            .to(resolved_device)
            .eval()
        )
    else:
        model = (
            AutoModelForSequenceClassification.from_pretrained(
                source, torch_dtype=dtype, **hf_kwargs
            )
            .to(resolved_device)
            .eval()
        )

    jobs: list[tuple[int, list[int], int]] = []
    limit = 7168 if name == "wildguard" else 510
    for i, text in enumerate(bounded_texts):
        if guard_tok is not None:
            ids = guard_tok.encode(text, add_special_tokens=False)
        else:
            ids = tokenizer.encode(text, add_special_tokens=False)
        for begin in range(0, max(1, len(ids)), limit):
            part = ids[begin : begin + limit]
            if name == "gpt2_ppl":
                ids_in = [tokenizer.bos_token_id, *part]
            elif name == "wildguard":
                segment = tokenizer.decode(part, skip_special_tokens=False)
                prefix = WILDGUARD_INPUT_FORMAT.format(prompt=segment, response="") + "Harmful request:"
                ids_in = tokenizer.encode(prefix, add_special_tokens=True)
            elif guard_tok is not None:
                ids_in = [guard_tok.cls_token_id, *part, guard_tok.sep_token_id]
            else:
                ids_in = tokenizer.build_inputs_with_special_tokens(part)
            jobs.append((i, ids_in, max(1, len(part))))

    if batch_size is None:
        batch_size = 2 if name == "wildguard" else 8 if name == "gpt2_ppl" else 16

    pad_id = guard_tok.pad_token_id if guard_tok is not None else tokenizer.pad_token_id
    left_pad = name == "wildguard"
    embedding_sum: np.ndarray | None = None
    counts = np.zeros(len(bounded_texts), dtype=np.float64)

    try:
        for start in range(0, len(jobs), batch_size):
            selected = jobs[start : start + batch_size]
            seqs = [r[1] for r in selected]
            width = max(len(s) for s in seqs)
            input_ids = torch.full((len(seqs), width), pad_id, dtype=torch.long, device=resolved_device)
            attention_mask = torch.zeros((len(seqs), width), dtype=torch.long, device=resolved_device)
            for j, seq in enumerate(seqs):
                if left_pad:
                    input_ids[j, width - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=resolved_device)
                    attention_mask[j, width - len(seq) :] = 1
                else:
                    input_ids[j, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=resolved_device)
                    attention_mask[j, : len(seq)] = 1
            with torch.inference_mode():
                if name == "gpt2_ppl":
                    out = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        output_hidden_states=True,
                        use_cache=False,
                    )
                    hidden = out.hidden_states[-1].float()
                    mask = attention_mask[:, :, None].float()
                    vectors = ((hidden * mask).sum(1) / mask.sum(1).clamp(min=1)).cpu().numpy()
                elif name == "wildguard":
                    out = model.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        use_cache=False,
                    )
                    vectors = out.last_hidden_state[:, -1].float().cpu().numpy()
                else:
                    out = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        output_hidden_states=True,
                    )
                    vectors = out.hidden_states[-1][:, 0].float().cpu().numpy()
            if embedding_sum is None:
                embedding_sum = np.zeros((len(bounded_texts), vectors.shape[1]), dtype=np.float64)
            for j, (owner, _, material) in enumerate(selected):
                embedding_sum[owner] += vectors[j] * material
                counts[owner] += material
            del out
        assert embedding_sum is not None
        embedding = (embedding_sum / np.maximum(counts[:, None], 1.0)).astype(np.float32)
        if not np.isfinite(embedding).all():
            raise ValueError(f"Non-finite embeddings produced for {name}")
        np.savez_compressed(target_path, embedding=embedding, index=mapping)
        return target_path
    finally:
        del model
        gc.collect()
        if resolved_device == "cuda":
            torch.cuda.empty_cache()
