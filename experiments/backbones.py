"""Local third-party model adapters for Table IV. No network downloads."""

import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from doscope.data import ROOT

ASSETS = Path(os.environ.get("DOSCOPE_ASSETS", ROOT / "external")).resolve()
REPO = ASSETS / "repos/trafficformer"
PRETRAIN = ASSETS / "trafficformer-pretrained/nomoe_bertflow_pre-trained_model.bin-120000"


def settings():
    base = json.loads((REPO / "models/bert/base_config.json").read_text())
    base.update(
        mask="fully_visible",
        parameter_sharing=False,
        factorized_embedding_parameterization=False,
        layernorm_positioning="post",
        relative_position_embedding=False,
        is_moe=False,
        remove_transformer_bias=False,
        remove_attention_scale=False,
        feed_forward="dense",
        layernorm="normal",
        remove_embedding_layernorm=False,
        relative_attention_buckets_num=32,
        moebert_expert_dim=3072,
        moebert_expert_num=1,
        moebert_route_method="hash-random",
        moebert_route_hash_list=None,
        moebert_load_balance=0.0,
        spm_model_path=None,
        vocab_path=str(REPO / "models/encryptd_vocab.txt"),
    )
    return SimpleNamespace(**base)


class TrafficFormer(nn.Module):
    def __init__(self, classes=3, pretrained=True):
        super().__init__()
        sys.path.insert(0, str(REPO))
        from uer.encoders.transformer_encoder import TransformerEncoder
        from uer.layers.embeddings import WordPosSegEmbedding

        args = settings()
        self.embedding = WordPosSegEmbedding(args, 60005)
        self.encoder = TransformerEncoder(args)
        self.output_layer_1 = nn.Linear(768, 768)
        self.output_layer_2 = nn.Linear(768, classes)
        if pretrained:
            saved = torch.load(PRETRAIN, map_location="cpu", weights_only=True)
            backbone = {k: v for k, v in saved.items() if k.startswith(("embedding.", "encoder."))}
            missing, unexpected = self.load_state_dict(backbone, strict=False)
            if unexpected or set(missing) != {
                "output_layer_1.weight",
                "output_layer_1.bias",
                "output_layer_2.weight",
                "output_layer_2.bias",
            }:
                raise ValueError(
                    "Original pretrained TrafficFormer backbone does not match official architecture"
                )

    def encode(self, tokens, segments):
        return self.encoder(self.embedding(tokens, segments), segments)[:, 0]

    def forward(self, tokens, segments):
        return self.output_layer_2(torch.tanh(self.output_layer_1(self.encode(tokens, segments))))


class Lucid(nn.Module):
    """Original Conv2D3x11/ReLU/global-max/dense, with an explicit task head."""

    def __init__(self, classes=3):
        super().__init__()
        self.conv = nn.Conv2d(1, 64, (3, 11))
        self.head = nn.Linear(64, classes)

    def forward(self, x):
        return self.head(torch.relu(self.conv(x[:, None])).amax(dim=(2, 3)))


def construct(method, classes):
    if method == "lucid":
        return Lucid(classes)
    if method != "exosphere":
        raise ValueError(method)
    path = ASSETS / "repos/exosphere/model.py"
    spec = importlib.util.spec_from_file_location("_v8_official_exosphere", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Exosphere(in_ch=1, out_ch=classes)
