"""End-to-end STARLINC inference pipeline."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional
from tqdm import tqdm

from .io import list_frames, read_grayscale, to_u8, write_image
from .models import TrailClassifier, UNetSmall, load_weights
from .ssim import build_difference_stack


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        value = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def _gradcam(
    model: TrailClassifier,
    original: torch.Tensor,
    differences: torch.Tensor,
) -> tuple[np.ndarray, float]:
    activations: dict[str, torch.Tensor] = {}
    gradients: dict[str, torch.Tensor] = {}

    def save_activation(_module, _inputs, output):
        activations["value"] = output

    def save_gradient(_module, _grad_inputs, grad_outputs):
        gradients["value"] = grad_outputs[0]

    target = model.resnet.layer4[-1]
    forward_handle = target.register_forward_hook(save_activation)
    backward_handle = target.register_full_backward_hook(save_gradient)
    try:
        model.zero_grad(set_to_none=True)
        output = model(original.float(), differences.float())
        output[0, 0].backward()
        activation = activations["value"]
        gradient = gradients["value"]
        weights = gradient.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * activation).sum(dim=1))[0]
        cam = cam.detach().cpu().numpy()
        low, high = float(cam.min()), float(cam.max())
        cam = (cam - low) / (high - low) if high > low else np.zeros_like(cam)
        return cam.astype(np.float32), float(output[0, 0].detach().cpu())
    finally:
        forward_handle.remove()
        backward_handle.remove()


def _segment(
    model: UNetSmall,
    original: np.ndarray,
    cam_gray: np.ndarray,
    difference_average: np.ndarray,
    device: torch.device,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = original.shape
    inputs = np.stack([original, cam_gray, difference_average], axis=0)
    tensor = torch.from_numpy(inputs).unsqueeze(0).to(device)
    pad_height = (-height) % 16
    pad_width = (-width) % 16
    tensor = functional.pad(tensor, (0, pad_width, 0, pad_height))
    with torch.inference_mode():
        probability = torch.sigmoid(model(tensor))[0, 0, :height, :width].cpu().numpy()
    return probability, probability >= threshold


@dataclass
class STARLINCPipeline:
    classifier: TrailClassifier
    segmenter: UNetSmall
    device: torch.device
    threshold: float = 0.5
    align: bool = True
    group_size: int = 30

    @classmethod
    def from_checkpoints(
        cls,
        classifier_checkpoint: str | Path,
        segmenter_checkpoint: str | Path,
        device: str = "auto",
        backbone: str = "resnet34",
        threshold: float = 0.5,
        align: bool = True,
    ) -> STARLINCPipeline:
        resolved_device = resolve_device(device)
        classifier = TrailClassifier(backbone=backbone)
        segmenter = UNetSmall()
        load_weights(classifier, classifier_checkpoint)
        load_weights(segmenter, segmenter_checkpoint)
        classifier.to(resolved_device).eval()
        segmenter.to(resolved_device).eval()
        return cls(classifier, segmenter, resolved_device, threshold, align)

    def predict_directory(
        self,
        input_dir: str | Path,
        output_dir: str | Path,
        pairwise_dir: str | Path | None = None,
        average_dir: str | Path | None = None,
    ) -> list[dict]:
        paths = list_frames(input_dir)
        if len(paths) < 2:
            raise ValueError(f"At least two frames are required, found {len(paths)}")
        output_dir = Path(output_dir)
        pairwise_dir = Path(pairwise_dir) if pairwise_dir is not None else None
        average_dir = Path(average_dir) if average_dir is not None else None
        if pairwise_dir is not None and not pairwise_dir.is_dir():
            raise FileNotFoundError(f"Pairwise cue directory not found: {pairwise_dir}")
        if average_dir is not None and not average_dir.is_dir():
            raise FileNotFoundError(f"Average cue directory not found: {average_dir}")
        for name in ("masks", "probabilities", "overlays", "gradcam", "ssim_average"):
            (output_dir / name).mkdir(parents=True, exist_ok=True)

        records: list[dict] = []
        for start in range(0, len(paths), self.group_size):
            group_paths = paths[start : start + self.group_size]
            if len(group_paths) < 2 and pairwise_dir is None:
                raise ValueError(
                    "The final temporal group contains only one frame. Split sequences "
                    "differently or add another adjacent frame."
                )
            frames = [read_grayscale(path) for path in group_paths]
            expected_shape = frames[0].shape
            if any(frame.shape != expected_shape for frame in frames):
                raise ValueError(f"All frames in a temporal group must have shape {expected_shape}")

            for index, (path, original) in enumerate(
                tqdm(list(zip(group_paths, frames)), desc=f"STARLINC group {start // self.group_size + 1}")
            ):
                original = original.astype(np.float32)
                if pairwise_dir is None:
                    comparisons = [frame for other, frame in enumerate(frames) if other != index]
                    stack, average, comparison_count = build_difference_stack(
                        original, comparisons, count=29, align=self.align
                    )
                else:
                    nested = pairwise_dir / path.stem
                    cue_paths = sorted(nested.glob("*.png")) if nested.is_dir() else []
                    if not cue_paths:
                        cue_paths = sorted(pairwise_dir.glob(f"{path.stem}_*.png"))
                    cue_paths = cue_paths[:29]
                    if not cue_paths:
                        raise ValueError(f"No precomputed pairwise cues found for {path.name}")
                    cues = [read_grayscale(cue_path) for cue_path in cue_paths]
                    if any(cue.shape != original.shape for cue in cues):
                        raise ValueError(f"Precomputed cue shape mismatch for {path.name}")
                    comparison_count = len(cues)
                    if average_dir is not None:
                        average_path = average_dir / f"{path.stem}.png"
                        average = read_grayscale(average_path)
                    else:
                        average = np.mean(cues, axis=0, dtype=np.float32)
                    cues.extend(np.zeros_like(original) for _ in range(29 - len(cues)))
                    stack = np.stack(
                        [np.repeat(cue[None, ...], 3, axis=0) for cue in cues], axis=0
                    ).astype(np.float32)
                original_tensor = torch.from_numpy(original).unsqueeze(0).unsqueeze(0).to(self.device)
                difference_tensor = torch.from_numpy(stack).unsqueeze(0).to(self.device)
                cam, line_probability = _gradcam(
                    self.classifier, original_tensor, difference_tensor
                )
                cam = cv2.resize(cam, (original.shape[1], original.shape[0]), interpolation=cv2.INTER_LINEAR)
                cam_u8 = to_u8(cam)
                cam_color = cv2.applyColorMap(cam_u8, cv2.COLORMAP_JET)
                cam_gray = cv2.cvtColor(cam_color, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

                probability, mask = _segment(
                    self.segmenter,
                    original,
                    cam_gray,
                    average,
                    self.device,
                    self.threshold,
                )
                stem = path.stem
                mask_u8 = mask.astype(np.uint8) * 255
                original_u8 = to_u8(original)
                overlay = cv2.cvtColor(original_u8, cv2.COLOR_GRAY2BGR)
                overlay[mask] = (0, 0, 255)

                write_image(output_dir / "masks" / f"{stem}.png", mask_u8)
                write_image(output_dir / "probabilities" / f"{stem}.png", to_u8(probability))
                write_image(output_dir / "overlays" / f"{stem}.png", overlay)
                write_image(output_dir / "gradcam" / f"{stem}.png", cam_color)
                write_image(output_dir / "ssim_average" / f"{stem}.png", to_u8(average))
                records.append(
                    {
                        "filename": path.name,
                        "line_probability": line_probability,
                        "positive_pixel_ratio": float(mask.mean()),
                        "comparisons": comparison_count,
                    }
                )

        with (output_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        metadata = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "input_dir": str(Path(input_dir).resolve()),
            "num_frames": len(paths),
            "device": str(self.device),
            "threshold": self.threshold,
            "registration": "ecc_translation" if self.align else "disabled",
            "group_size": self.group_size,
            "pairwise_dir": str(pairwise_dir.resolve()) if pairwise_dir else None,
            "average_dir": str(average_dir.resolve()) if average_dir else None,
        }
        (output_dir / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        return records
