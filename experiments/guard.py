"""Pinned single-sequence DeBERTa input contract, independent of HF helper APIs."""

from doscope.preprocess import chunks


class GuardTokenizer:
    """Read the pinned fast-tokenizer JSON directly, preserving its normalizer.

    Transformers5 AutoTokenizer selects the slow SentencePiece path for these
    assets and produces different IDs; it is not an interchangeable adapter.
    """

    cls_token_id, sep_token_id, pad_token_id = 1, 2, 0

    def __init__(self, path):
        from pathlib import Path

        from tokenizers import Tokenizer

        self.backend = Tokenizer.from_file(str(Path(path) / "tokenizer.json"))
        self.backend.no_truncation()
        self.backend.no_padding()
        if [self.backend.token_to_id(s) for s in ["[CLS]", "[SEP]", "[PAD]"]] != [1, 2, 0]:
            raise ValueError("Pinned special-token vocabulary changed")

    def encode(self, text, add_special_tokens=False, verbose=False):
        return self.backend.encode(text, add_special_tokens=add_special_tokens).ids


def guard_windows(text, tokenizer):
    if (tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id) != (1, 2, 0):
        raise ValueError("Unexpected pinned Prompt Guard 2 tokenizer special IDs")
    ids = tokenizer.encode("\n".join(chunks(text)), add_special_tokens=False, verbose=False)
    return [[1, *ids[j : j + 510], 2] for j in range(0, max(1, len(ids)), 510)]


def pad_guard(sequences, device):
    import torch

    width = max(map(len, sequences))
    ids = torch.zeros((len(sequences), width), dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for i, sequence in enumerate(sequences):
        ids[i, : len(sequence)] = torch.as_tensor(sequence, device=device)
        mask[i, : len(sequence)] = 1
    return dict(input_ids=ids, attention_mask=mask)
