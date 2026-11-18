"""The ConvNeXt V2 ladder from timm, each with one output logit."""

import timm
import torch

LADDER = {
    "atto": "convnextv2_atto.fcmae_ft_in1k",
    "pico": "convnextv2_pico.fcmae_ft_in1k",
    "nano": "convnextv2_nano.fcmae_ft_in1k",
    "base": "convnextv2_base.fcmae_ft_in1k",
}


def create_model(name: str, pretrained: bool = True) -> torch.nn.Module:
    if name not in LADDER:
        raise ValueError(f"unknown model {name!r}, expected one of {list(LADDER)}")
    return timm.create_model(LADDER[name], pretrained=pretrained, num_classes=1)


def param_count(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def normalization(model: torch.nn.Module):
    cfg = model.pretrained_cfg
    return cfg["mean"], cfg["std"]
