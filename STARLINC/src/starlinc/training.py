"""Datasets and training loops for the two-stage STARLINC model."""

from __future__ import annotations

import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

from .io import list_frames, read_grayscale, to_u8, write_image
from .models import TrailClassifier, UNetSmall, load_weights
from .ssim import difference_map


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_labels(path: str | Path) -> dict[str, dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or "filename" not in rows[0]:
        raise ValueError("Label CSV must contain a filename column")
    return {row["filename"]: row for row in rows}


def prepare_cues(
    input_dir: str | Path, output_dir: str | Path, group_size: int = 30, align: bool = True
) -> None:
    """Precompute pairwise SSIM differences and per-frame average maps."""
    paths = list_frames(input_dir)
    output_dir = Path(output_dir)
    for start in range(0, len(paths), group_size):
        group_paths = paths[start : start + group_size]
        if len(group_paths) < 2:
            raise ValueError("Every temporal group needs at least two frames")
        images = [read_grayscale(path) for path in group_paths]
        for index, (path, reference) in enumerate(tqdm(
            list(zip(group_paths, images)), desc=f"Cues group {start // group_size + 1}"
        )):
            cue_dir = output_dir / "pairwise" / path.stem
            maps = []
            for other_index, comparison in enumerate(images):
                if other_index == index:
                    continue
                cue = difference_map(reference, comparison, align=align)
                maps.append(cue)
                write_image(cue_dir / f"{other_index:03d}.png", to_u8(cue))
            write_image(output_dir / "average" / f"{path.stem}.png", to_u8(np.mean(maps, axis=0)))


def prepare_gradcams(
    image_dir: Path,
    cue_dir: Path,
    checkpoint: Path,
    output_dir: Path,
    device: torch.device,
    backbone: str = "resnet34",
) -> None:
    """Generate classifier Grad-CAM inputs needed for segmenter training."""
    from .inference import _gradcam

    model = TrailClassifier(backbone)
    load_weights(model, checkpoint)
    model.to(device).eval()
    output_dir.mkdir(parents=True, exist_ok=True)
    for path in tqdm(list_frames(image_dir), desc="Grad-CAM cues"):
        original = read_grayscale(path)
        cue_paths = sorted((cue_dir / "pairwise" / path.stem).glob("*.png"))[:29]
        if not cue_paths:
            raise ValueError(f"No cues found for {path.name}; run prepare-cues first")
        cues = [read_grayscale(item) for item in cue_paths]
        cues.extend(np.zeros_like(original) for _ in range(29 - len(cues)))
        stack = np.stack([np.repeat(cue[None], 3, axis=0) for cue in cues]).astype(np.float32)
        cam, _ = _gradcam(
            model,
            torch.from_numpy(original[None, None]).to(device),
            torch.from_numpy(stack[None]).to(device),
        )
        cam = cv2.resize(cam, (original.shape[1], original.shape[0]), interpolation=cv2.INTER_LINEAR)
        write_image(output_dir / f"{path.stem}.png", cv2.applyColorMap(to_u8(cam), cv2.COLORMAP_JET))


class ClassifierDataset(Dataset):
    def __init__(self, image_dir: Path, cue_dir: Path, label_csv: Path) -> None:
        self.image_dir, self.cue_dir = image_dir, cue_dir
        labels = read_labels(label_csv)
        self.items = [(image_dir / name, row) for name, row in labels.items() if (image_dir / name).is_file()]
        if not self.items:
            raise ValueError("No labeled classifier samples were found")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        path, row = self.items[index]
        original = read_grayscale(path)
        cue_paths = sorted((self.cue_dir / "pairwise" / path.stem).glob("*.png"))[:29]
        if not cue_paths:
            raise ValueError(f"No cues found for {path.name}; run prepare-cues first")
        cues = [read_grayscale(item) for item in cue_paths]
        cues.extend(np.zeros_like(original) for _ in range(29 - len(cues)))
        stack = np.stack([np.repeat(cue[None], 3, axis=0) for cue in cues])
        probability = float(row.get("line_probability", row.get("label", 0)))
        target = torch.tensor([
            probability, float(row.get("center_x", 0)), float(row.get("center_y", 0))
        ], dtype=torch.float32)
        return {
            "original": torch.from_numpy(original[None]),
            "differences": torch.from_numpy(stack.astype(np.float32)),
            "target": target,
        }


def _classifier_collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    height = max(item["original"].shape[-2] for item in batch)
    width = max(item["original"].shape[-1] for item in batch)
    height, width = ((height + 31) // 32) * 32, ((width + 31) // 32) * 32
    originals, differences = [], []
    for item in batch:
        pad = (0, width - item["original"].shape[-1], 0, height - item["original"].shape[-2])
        originals.append(functional.pad(item["original"], pad))
        differences.append(functional.pad(item["differences"], pad))
    return {
        "original": torch.stack(originals),
        "differences": torch.stack(differences),
        "target": torch.stack([item["target"] for item in batch]),
    }


@dataclass
class SegmentItem:
    original: Path
    gradcam: Path
    average: Path
    row: dict[str, str]


class SegmenterDataset(Dataset):
    def __init__(self, image_dir: Path, gradcam_dir: Path, average_dir: Path, label_csv: Path,
                 thickness: int = 3) -> None:
        self.thickness = thickness
        labels = read_labels(label_csv)
        self.items = []
        for name, row in labels.items():
            stem = Path(name).stem
            candidates = [gradcam_dir / f"{stem}.png", gradcam_dir / f"{stem}_gradcam_heatmap.png"]
            gradcam = next((path for path in candidates if path.is_file()), candidates[0])
            item = SegmentItem(image_dir / name, gradcam, average_dir / f"{stem}.png", row)
            if item.original.is_file() and item.gradcam.is_file() and item.average.is_file():
                self.items.append(item)
        if not self.items:
            raise ValueError("No complete segmenter samples were found")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = self.items[index]
        channels = [read_grayscale(item.original), read_grayscale(item.gradcam), read_grayscale(item.average)]
        height, width = channels[0].shape
        mask = np.zeros((height, width), dtype=np.uint8)
        if float(item.row.get("line_probability", item.row.get("label", 0))) > 0.5:
            start = (round(float(item.row.get("x1", 0))), round(float(item.row.get("y1", 0))))
            end = (round(float(item.row.get("x2", 0))), round(float(item.row.get("y2", 0))))
            if start != end:
                cv2.line(mask, start, end, 1, self.thickness, cv2.LINE_AA)
        return {
            "image": torch.from_numpy(np.stack(channels).astype(np.float32)),
            "mask": torch.from_numpy((mask > 0).astype(np.float32)[None]),
        }


def _segmenter_collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    height = ((max(item["image"].shape[-2] for item in batch) + 31) // 32) * 32
    width = ((max(item["image"].shape[-1] for item in batch) + 31) // 32) * 32
    images, masks = [], []
    for item in batch:
        pad = (0, width - item["image"].shape[-1], 0, height - item["image"].shape[-2])
        images.append(functional.pad(item["image"], pad))
        masks.append(functional.pad(item["mask"], pad))
    return {"image": torch.stack(images), "mask": torch.stack(masks)}


def _split_loaders(dataset: Dataset, batch_size: int, val_ratio: float, seed: int,
                   workers: int, collate) -> tuple[DataLoader, DataLoader]:
    indices = list(range(len(dataset)))
    random.Random(seed).shuffle(indices)
    val_count = max(1, round(len(indices) * val_ratio))
    if val_count >= len(indices):
        raise ValueError("Training requires at least two samples")
    train, val = Subset(dataset, indices[val_count:]), Subset(dataset, indices[:val_count])
    kwargs = {"batch_size": batch_size, "num_workers": workers, "collate_fn": collate}
    return DataLoader(train, shuffle=True, **kwargs), DataLoader(val, shuffle=False, **kwargs)


def _fit(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, device: torch.device,
         output: Path, epochs: int, learning_rate: float, patience: int, step) -> dict:
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=5, min_lr=1e-7)
    best_loss, best_epoch, stale = float("inf"), 0, 0
    history = []
    output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        values = []
        for training, loader in ((True, train_loader), (False, val_loader)):
            model.train(training)
            total, count = 0.0, 0
            for batch in tqdm(loader, desc=f"epoch {epoch} {'train' if training else 'val'}", leave=False):
                with torch.set_grad_enabled(training):
                    loss, size = step(model, batch, device)
                    if training:
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        optimizer.step()
                total += float(loss.detach()) * size
                count += size
            values.append(total / max(count, 1))
        train_loss, val_loss = values
        scheduler.step(val_loss)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        print(f"epoch={epoch} train_loss={train_loss:.6f} val_loss={val_loss:.6f}")
        if val_loss < best_loss:
            best_loss, best_epoch, stale = val_loss, epoch, 0
            torch.save(model.state_dict(), output)
        else:
            stale += 1
            if stale >= patience:
                break
    summary = {"best_val_loss": best_loss, "best_epoch": best_epoch, "history": history}
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def train_classifier(image_dir: Path, cue_dir: Path, label_csv: Path, output: Path,
                     device: torch.device, backbone: str = "resnet34", epochs: int = 300,
                     batch_size: int = 8, learning_rate: float = 1e-4, val_ratio: float = 0.2,
                     seed: int = 42, workers: int = 4, patience: int = 10,
                     center_weight: float = 0.0) -> dict:
    set_seed(seed)
    dataset = ClassifierDataset(image_dir, cue_dir, label_csv)
    loaders = _split_loaders(dataset, batch_size, val_ratio, seed, workers, _classifier_collate)
    model = TrailClassifier(backbone)

    def step(model, batch, device):
        target = batch["target"].to(device)
        prediction = model(batch["original"].to(device), batch["differences"].to(device))
        loss = functional.binary_cross_entropy(prediction[:, 0], target[:, 0])
        if center_weight:
            positive = target[:, 0] > 0.5
            if positive.any():
                loss += center_weight * functional.mse_loss(prediction[positive, 1:], target[positive, 1:])
        return loss, target.shape[0]

    return _fit(model, *loaders, device, output, epochs, learning_rate, patience, step)


def train_segmenter(image_dir: Path, gradcam_dir: Path, average_dir: Path, label_csv: Path,
                    output: Path, device: torch.device, epochs: int = 400, batch_size: int = 8,
                    learning_rate: float = 1e-4, val_ratio: float = 0.2, seed: int = 42,
                    workers: int = 4, patience: int = 20, thickness: int = 3) -> dict:
    set_seed(seed)
    dataset = SegmenterDataset(image_dir, gradcam_dir, average_dir, label_csv, thickness)
    loaders = _split_loaders(dataset, batch_size, val_ratio, seed, workers, _segmenter_collate)
    model = UNetSmall()

    def step(model, batch, device):
        target = batch["mask"].to(device)
        logits = model(batch["image"].to(device))
        bce = functional.binary_cross_entropy_with_logits(logits, target)
        probability = torch.sigmoid(logits)
        intersection = (probability * target).sum(dim=(1, 2, 3))
        denominator = probability.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
        dice = 1 - ((2 * intersection + 1e-6) / (denominator + 1e-6)).mean()
        return 0.5 * bce + 0.5 * dice, target.shape[0]

    return _fit(model, *loaders, device, output, epochs, learning_rate, patience, step)
