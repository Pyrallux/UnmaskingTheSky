"""End-to-end STARLINC training orchestration."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .inference import resolve_device
from .synthetic import generate_dataset
from .training import prepare_cues, prepare_gradcams, train_classifier, train_segmenter


def train_end_to_end(
    input_dir: str | Path,
    work_dir: str | Path,
    *,
    device: str = "auto",
    backbone: str = "resnet34",
    group_size: int = 30,
    line_ratio: float = 0.5,
    seed: int = 42,
    batch_size: int = 8,
    learning_rate: float = 1e-4,
    classifier_epochs: int = 300,
    segmenter_epochs: int = 400,
    val_ratio: float = 0.2,
    workers: int = 4,
    classifier_patience: int = 10,
    segmenter_patience: int = 20,
    line_thickness: int = 3,
    align: bool = True,
) -> dict:
    """Run synthesis, cue generation, classifier training, and U-Net training."""
    input_dir, work_dir = Path(input_dir), Path(work_dir)
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    if group_size < 2:
        raise ValueError("group_size must be at least 2")

    synthetic_dir = work_dir / "synthetic"
    cue_dir = work_dir / "cues"
    gradcam_dir = work_dir / "gradcam"
    checkpoint_dir = work_dir / "checkpoints"
    classifier_checkpoint = checkpoint_dir / f"starlinc_{backbone}.pth"
    segmenter_checkpoint = checkpoint_dir / "starlinc_unet.pth"
    work_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] Generating synthetic trails")
    labels = generate_dataset(input_dir, synthetic_dir, line_ratio=line_ratio, seed=seed)

    print("[2/5] Computing inter-frame cues")
    prepare_cues(synthetic_dir, cue_dir, group_size=group_size, align=align)

    resolved_device = resolve_device(device)
    print("[3/5] Training trail classifier")
    classifier_summary = train_classifier(
        image_dir=synthetic_dir,
        cue_dir=cue_dir,
        label_csv=labels,
        output=classifier_checkpoint,
        device=resolved_device,
        backbone=backbone,
        epochs=classifier_epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        val_ratio=val_ratio,
        seed=seed,
        workers=workers,
        patience=classifier_patience,
    )

    print("[4/5] Generating Grad-CAM cues")
    prepare_gradcams(
        synthetic_dir,
        cue_dir,
        classifier_checkpoint,
        gradcam_dir,
        resolved_device,
        backbone,
    )

    print("[5/5] Training U-Net segmenter")
    segmenter_summary = train_segmenter(
        image_dir=synthetic_dir,
        gradcam_dir=gradcam_dir,
        average_dir=cue_dir / "average",
        label_csv=labels,
        output=segmenter_checkpoint,
        device=resolved_device,
        epochs=segmenter_epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        val_ratio=val_ratio,
        seed=seed,
        workers=workers,
        patience=segmenter_patience,
        thickness=line_thickness,
    )

    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input_dir": str(input_dir.resolve()),
        "work_dir": str(work_dir.resolve()),
        "device": str(resolved_device),
        "classifier_checkpoint": str(classifier_checkpoint.resolve()),
        "segmenter_checkpoint": str(segmenter_checkpoint.resolve()),
        "classifier_best_epoch": classifier_summary["best_epoch"],
        "segmenter_best_epoch": segmenter_summary["best_epoch"],
    }
    (work_dir / "training_run.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary
