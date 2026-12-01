"""Checkpoint-compatible STARLINC model definitions."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torchvision.models import resnet18, resnet34, resnet50


class TrailClassifier(nn.Module):
    """Trail classifier/localizer using one image and 29 difference maps."""

    def __init__(
        self,
        backbone: str = "resnet34",
        input_channels: int = 1,
        num_comparisons: int = 29,
    ) -> None:
        super().__init__()
        builders = {"resnet18": resnet18, "resnet34": resnet34, "resnet50": resnet50}
        if backbone not in builders:
            raise ValueError(f"Unsupported backbone {backbone!r}; choose one of {sorted(builders)}")

        self.backbone_name = backbone
        self.num_comparisons = int(num_comparisons)
        self.resnet = builders[backbone](weights=None)

        self.ssim_compression = nn.Sequential(
            nn.Conv2d(self.num_comparisons * 3, 128, kernel_size=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, kernel_size=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.original_conv = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 3, kernel_size=3, padding=1),
            nn.BatchNorm2d(3),
            nn.ReLU(inplace=True),
        )
        self.resnet.conv1 = nn.Conv2d(67, 64, kernel_size=7, stride=2, padding=3, bias=False)

        num_features = 2048 if backbone == "resnet50" else 512
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.feature_extractor = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
        )
        self.line_exists_head = nn.Sequential(nn.Linear(128, 1), nn.Sigmoid())
        self.center_x_head = nn.Sequential(nn.Linear(128, 1), nn.Tanh())
        self.center_y_head = nn.Sequential(nn.Linear(128, 1), nn.Tanh())

    def forward(self, original: torch.Tensor, differences: torch.Tensor) -> torch.Tensor:
        if differences.ndim != 5 or differences.shape[1] != self.num_comparisons:
            raise ValueError(
                "differences must have shape "
                f"[B, {self.num_comparisons}, 3, H, W], got {tuple(differences.shape)}"
            )
        batch, _, _, height, width = differences.shape
        differences = differences.reshape(batch, -1, height, width)
        combined = torch.cat(
            [self.original_conv(original), self.ssim_compression(differences)], dim=1
        )

        x = self.resnet.conv1(combined)
        x = self.resnet.bn1(x)
        x = self.resnet.relu(x)
        x = self.resnet.maxpool(x)
        x = self.resnet.layer1(x)
        x = self.resnet.layer2(x)
        x = self.resnet.layer3(x)
        x = self.resnet.layer4(x)
        features = self.feature_extractor(torch.flatten(self.adaptive_pool(x), 1))

        line_exists = self.line_exists_head(features)
        center_x = (self.center_x_head(features) + 1.0) / 2.0
        center_y = (self.center_y_head(features) + 1.0) / 2.0
        return torch.cat([line_exists, center_x, center_y], dim=1)


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.block(inputs)


class UNetSmall(nn.Module):
    """Three-channel U-Net used by the released STARLINC segmenter."""

    def __init__(self, in_channels: int = 3, out_channels: int = 1, base: int = 32) -> None:
        super().__init__()
        self.enc1 = ConvBlock(in_channels, base)
        self.enc2 = ConvBlock(base, base * 2)
        self.enc3 = ConvBlock(base * 2, base * 4)
        self.enc4 = ConvBlock(base * 4, base * 8)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(base * 8, base * 16)
        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, 2, stride=2)
        self.dec4 = ConvBlock(base * 16, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = ConvBlock(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = ConvBlock(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = ConvBlock(base * 2, base)
        self.out_conv = nn.Conv2d(base, out_channels, kernel_size=1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(inputs)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        bottleneck = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up4(bottleneck), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        return self.out_conv(self.dec1(torch.cat([self.up1(d2), e1], dim=1)))


def extract_state_dict(checkpoint: Any) -> dict[str, torch.Tensor]:
    """Extract a state dictionary from common checkpoint containers."""
    if isinstance(checkpoint, Mapping):
        for key in ("model_state_dict", "state_dict", "model", "net"):
            value = checkpoint.get(key)
            if isinstance(value, Mapping):
                checkpoint = value
                break
    if not isinstance(checkpoint, Mapping) or not checkpoint:
        raise ValueError("Checkpoint does not contain a model state dictionary")
    if not all(isinstance(value, torch.Tensor) for value in checkpoint.values()):
        raise ValueError("Checkpoint mapping contains non-tensor values")

    state = dict(checkpoint)
    if all(key.startswith("module.") for key in state):
        state = {key.removeprefix("module."): value for key, value in state.items()}
    return state


def load_weights(model: nn.Module, path: str | Path) -> None:
    """Load a checkpoint strictly so architecture/weight mismatches fail early."""
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=False)
    model.load_state_dict(extract_state_dict(checkpoint), strict=True)

