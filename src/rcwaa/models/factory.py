"""Model factory. Architecture is fixed across all methods (PROTOCOL §4)."""
from __future__ import annotations

import torch.nn as nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


def build_model(name: str = "mobilenet_v3_small", num_classes: int = 43,
                pretrained: bool = True, dropout: float = 0.2) -> nn.Module:
    if name != "mobilenet_v3_small":
        raise ValueError(f"Unsupported model {name!r}")
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    model = mobilenet_v3_small(weights=weights)
    # classifier = [Linear(576,1024), Hardswish, Dropout, Linear(1024,1000)]
    model.classifier[2].p = dropout
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, num_classes)
    return model


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
