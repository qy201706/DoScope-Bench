"""WordCNN, attention pooling, and a shared benign logit."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import ROOT, SEEDS


class DoScope(nn.Module):
    def __init__(self, vocabulary_size, variant="doscope"):
        super().__init__()
        if variant not in ("doscope", "history", "text", "wordbag", "nfstream"):
            raise ValueError("Unknown Table V variant")
        self.variant = variant
        # The original factory initialized then discarded a character encoder.
        # Preserve its RNG draws so the following layers have the same seed.
        nn.Embedding(512, 24, padding_idx=0)
        for width in (3, 5):
            nn.Conv1d(24, 32, width, padding=width // 2)
        self.attention = nn.Sequential(nn.Linear(64, 32), nn.Tanh(), nn.Linear(32, 1, bias=False))
        self.history = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU())
        if variant in ("text", "history"):
            self.head = nn.Sequential(nn.Linear(96, 64), nn.ReLU(), nn.Linear(64, 3))
        else:
            self.cost_head = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
            self.pressure_head = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 1))
        self.word_embedding = nn.Embedding(vocabulary_size, 48, padding_idx=0)
        if variant == "wordbag":
            self.word_project = nn.Sequential(nn.Linear(96, 64), nn.ReLU())
        else:
            self.word_convolutions = nn.ModuleList(
                [nn.Conv1d(48, 32, k, padding=k // 2) for k in (3, 5)]
            )
        if variant == "nfstream":
            self.history[0] = nn.Linear(19, 32)

    def encode(self, words):
        n, s, length = words.shape
        words = words.reshape(-1, length)
        valid = words.ne(0)
        active = valid.any(1)
        ids = active.nonzero().flatten()
        out = self.word_embedding.weight.new_zeros((n * s, 64))
        if ids.numel():
            stop = int(valid[ids].nonzero()[:, 1].max()) + 1
            keep = valid[ids, :stop]
            x = self.word_embedding(words[ids, :stop])
            if self.variant == "wordbag":
                mean = (x * keep[:, :, None]).sum(1) / keep.sum(1, keepdim=True)
                maximum = x.masked_fill(~keep[:, :, None], -1e4).amax(1)
                vec = self.word_project(torch.cat((mean, maximum), 1))
            else:
                vec = torch.cat(
                    [
                        F.relu(conv(x.transpose(1, 2))).masked_fill(~keep[:, None, :], -1e4).amax(2)
                        for conv in self.word_convolutions
                    ],
                    1,
                )
            out = out.index_copy(0, ids, vec)
        z = out.view(n, s, 64)
        selected = active.view(n, s)
        a = self.attention(z).squeeze(-1).masked_fill(~selected, -1e4)
        w = torch.softmax(a, 1) * selected
        return (z * (w / w.sum(1, keepdim=True).clamp(min=1e-12))[:, :, None]).sum(1)

    def forward(self, words, history):
        if self.variant == "history":
            words = torch.zeros_like(words)
        if self.variant == "text":
            history = torch.zeros_like(history)
        t, h = self.encode(words), self.history(history)
        if self.variant in ("text", "history"):
            return self.head(torch.cat((t, h), 1))
        c = self.cost_head(t)
        return torch.cat((torch.zeros_like(c), self.pressure_head(h), c), 1)


def frozen(seed):
    if seed not in SEEDS:
        raise ValueError("Unknown fit")
    with np.load(ROOT / "models" / f"{seed}.npz", allow_pickle=False) as z:
        net = DoScope(len(z["word_embedding.weight"]))
        net.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files})
    return net.eval()
