"""Command-line interface for STARLINC."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .evaluation import evaluate_predictions
from .inference import STARLINCPipeline
from .pipeline import train_end_to_end
from .synthetic import generate_dataset
from .training import prepare_cues, prepare_gradcams, train_classifier, train_segmenter


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="starlinc", description="STARLINC training and inference")
    subparsers = parser.add_subparsers(dest="command", required=True)
    infer = subparsers.add_parser("infer", help="segment satellite trails in one frame sequence")
    infer.add_argument("--input-dir", type=Path, required=True)
    infer.add_argument("--classifier-checkpoint", type=Path, required=True)
    infer.add_argument("--segmenter-checkpoint", type=Path, required=True)
    infer.add_argument("--output-dir", type=Path, required=True)
    infer.add_argument("--backbone", choices=("resnet18", "resnet34", "resnet50"), default="resnet34")
    infer.add_argument("--threshold", type=float, default=0.5)
    infer.add_argument("--device", default="auto", help="auto, cpu, cuda, or e.g. cuda:1")
    infer.add_argument("--no-align", action="store_true", help="disable ECC translation registration")
    infer.add_argument("--pairwise-dir", type=Path, help="optional precomputed pairwise SSIM maps")
    infer.add_argument("--average-dir", type=Path, help="optional precomputed average SSIM maps")

    train = subparsers.add_parser("train", help="run the complete training pipeline")
    train.add_argument("--input-dir", type=Path, required=True, help="clean image sequence")
    train.add_argument("--work-dir", type=Path, required=True, help="all generated training outputs")
    train.add_argument("--device", default="auto", help="auto, cpu, cuda, or e.g. cuda:1")
    train.add_argument("--backbone", choices=("resnet18", "resnet34", "resnet50"), default="resnet34")
    train.add_argument("--group-size", type=int, default=30)
    train.add_argument("--line-ratio", type=float, default=0.5)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--batch-size", type=int, default=8)
    train.add_argument("--learning-rate", type=float, default=1e-4)
    train.add_argument("--classifier-epochs", type=int, default=300)
    train.add_argument("--segmenter-epochs", type=int, default=400)
    train.add_argument("--val-ratio", type=float, default=0.2)
    train.add_argument("--workers", type=int, default=4)
    train.add_argument("--classifier-patience", type=int, default=10)
    train.add_argument("--segmenter-patience", type=int, default=20)
    train.add_argument("--line-thickness", type=int, default=3)
    train.add_argument("--no-align", action="store_true")

    evaluate = subparsers.add_parser("evaluate", help="compute prediction metrics")
    evaluate.add_argument("--prediction-dir", type=Path, required=True)
    evaluate.add_argument("--ground-truth-dir", type=Path, required=True)
    evaluate.add_argument("--classification-labels", type=Path, required=True)
    evaluate.add_argument("--output", type=Path)

    synthetic = subparsers.add_parser("synthesize", help="create synthetic trail training images")
    synthetic.add_argument("--input-dir", type=Path, required=True)
    synthetic.add_argument("--output-dir", type=Path, required=True)
    synthetic.add_argument("--line-ratio", type=float, default=0.5)
    synthetic.add_argument("--seed", type=int, default=42)
    synthetic.add_argument("--min-width", type=float, default=0.2)
    synthetic.add_argument("--max-width", type=float, default=1.5)
    synthetic.add_argument("--psf-sigma", type=float, default=1.15)
    synthetic.add_argument("--psf-jitter", type=float, default=0.25)
    synthetic.add_argument("--gain", type=float, default=1.0)
    synthetic.add_argument("--read-noise", type=float, default=1.0)

    cues = subparsers.add_parser("prepare-cues", help="precompute inter-frame SSIM cues")
    cues.add_argument("--input-dir", type=Path, required=True)
    cues.add_argument("--output-dir", type=Path, required=True)
    cues.add_argument("--group-size", type=int, default=30)
    cues.add_argument("--no-align", action="store_true")

    gradcam = subparsers.add_parser("prepare-gradcam", help="generate Grad-CAM training cues")
    gradcam.add_argument("--image-dir", type=Path, required=True)
    gradcam.add_argument("--cue-dir", type=Path, required=True)
    gradcam.add_argument("--checkpoint", type=Path, required=True)
    gradcam.add_argument("--output-dir", type=Path, required=True)
    gradcam.add_argument("--backbone", choices=("resnet18", "resnet34", "resnet50"), default="resnet34")
    gradcam.add_argument("--device", default="auto")

    classifier = subparsers.add_parser("train-classifier", help="train the trail classifier")
    _add_training_data_arguments(classifier, include_cues=True)
    classifier.add_argument("--backbone", choices=("resnet18", "resnet34", "resnet50"), default="resnet34")
    classifier.add_argument("--center-weight", type=float, default=0.0)
    classifier.set_defaults(epochs=300, patience=10)

    segmenter = subparsers.add_parser("train-segmenter", help="train the three-channel U-Net")
    _add_training_data_arguments(segmenter, include_cues=False)
    segmenter.add_argument("--gradcam-dir", type=Path, required=True)
    segmenter.add_argument("--average-dir", type=Path, required=True)
    segmenter.add_argument("--line-thickness", type=int, default=3)
    segmenter.set_defaults(epochs=400, patience=20)
    return parser


def _add_training_data_arguments(parser: argparse.ArgumentParser, include_cues: bool) -> None:
    parser.add_argument("--image-dir", type=Path, required=True)
    if include_cues:
        parser.add_argument("--cue-dir", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=10)


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "train":
        summary = train_end_to_end(
            input_dir=args.input_dir,
            work_dir=args.work_dir,
            device=args.device,
            backbone=args.backbone,
            group_size=args.group_size,
            line_ratio=args.line_ratio,
            seed=args.seed,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            classifier_epochs=args.classifier_epochs,
            segmenter_epochs=args.segmenter_epochs,
            val_ratio=args.val_ratio,
            workers=args.workers,
            classifier_patience=args.classifier_patience,
            segmenter_patience=args.segmenter_patience,
            line_thickness=args.line_thickness,
            align=not args.no_align,
        )
        print(f"Training complete. Checkpoints: {Path(summary['classifier_checkpoint']).parent}")
        return
    if args.command == "evaluate":
        report = evaluate_predictions(
            args.prediction_dir, args.ground_truth_dir, args.classification_labels, args.output
        )
        print(json.dumps(report, indent=2))
        return
    if args.command == "synthesize":
        csv_path = generate_dataset(
            args.input_dir, args.output_dir, args.line_ratio, args.seed, args.min_width,
            args.max_width, args.psf_sigma, args.psf_jitter, args.gain, args.read_noise,
        )
        print(f"Synthetic dataset written to {args.output_dir}; labels: {csv_path}")
        return
    if args.command == "prepare-cues":
        prepare_cues(args.input_dir, args.output_dir, args.group_size, not args.no_align)
        print(f"Inter-frame cues written to {args.output_dir}")
        return
    if args.command == "prepare-gradcam":
        from .inference import resolve_device

        prepare_gradcams(
            args.image_dir, args.cue_dir, args.checkpoint, args.output_dir,
            resolve_device(args.device), args.backbone,
        )
        print(f"Grad-CAM cues written to {args.output_dir}")
        return
    if args.command in {"train-classifier", "train-segmenter"}:
        from .inference import resolve_device

        common = {
            "image_dir": args.image_dir,
            "label_csv": args.labels,
            "output": args.output,
            "device": resolve_device(args.device),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "val_ratio": args.val_ratio,
            "seed": args.seed,
            "workers": args.workers,
            "patience": args.patience,
        }
        if args.command == "train-classifier":
            summary = train_classifier(
                cue_dir=args.cue_dir,
                backbone=args.backbone,
                center_weight=args.center_weight,
                **common,
            )
        else:
            summary = train_segmenter(
                gradcam_dir=args.gradcam_dir,
                average_dir=args.average_dir,
                thickness=args.line_thickness,
                **common,
            )
        print(f"Best epoch: {summary['best_epoch']}; checkpoint: {args.output}")
        return

    if not 0.0 <= args.threshold <= 1.0:
        raise SystemExit("--threshold must be between 0 and 1")
    for checkpoint in (args.classifier_checkpoint, args.segmenter_checkpoint):
        if not checkpoint.is_file():
            raise SystemExit(f"checkpoint not found: {checkpoint}")

    pipeline = STARLINCPipeline.from_checkpoints(
        classifier_checkpoint=args.classifier_checkpoint,
        segmenter_checkpoint=args.segmenter_checkpoint,
        device=args.device,
        backbone=args.backbone,
        threshold=args.threshold,
        align=not args.no_align,
    )
    records = pipeline.predict_directory(
        args.input_dir, args.output_dir, args.pairwise_dir, args.average_dir
    )
    print(f"Processed {len(records)} frames. Results: {args.output_dir}")


if __name__ == "__main__":
    main()
