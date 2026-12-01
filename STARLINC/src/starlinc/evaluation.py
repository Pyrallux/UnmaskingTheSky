"""Evaluation utilities for STARLINC predictions."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _labelme_mask(path: Path, fallback_shape: tuple[int, int]) -> np.ndarray:
    if not path.is_file():
        return np.zeros(fallback_shape, dtype=bool)
    annotation = json.loads(path.read_text(encoding="utf-8"))
    height = int(annotation.get("imageHeight", fallback_shape[0]))
    width = int(annotation.get("imageWidth", fallback_shape[1]))
    mask = np.zeros((height, width), dtype=np.uint8)
    for shape in annotation.get("shapes", []):
        points = shape.get("points", [])
        if len(points) >= 3:
            polygon = np.rint(np.asarray(points, dtype=np.float32)).astype(np.int32)
            cv2.fillPoly(mask, [polygon], 1)
    if mask.shape != fallback_shape:
        mask = cv2.resize(mask, (fallback_shape[1], fallback_shape[0]), interpolation=cv2.INTER_NEAREST)
    return mask > 0


def _safe_ratio(numerator: float, denominator: float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def evaluate_predictions(
    prediction_dir: str | Path,
    ground_truth_dir: str | Path,
    classification_labels: str | Path,
    output: str | Path | None = None,
) -> dict:
    """Evaluate segmentation, classification, AUC, and preservation metrics."""
    prediction_dir, ground_truth_dir = Path(prediction_dir), Path(ground_truth_dir)
    with (prediction_dir / "predictions.csv").open(newline="", encoding="utf-8") as handle:
        predictions = list(csv.DictReader(handle))
    with Path(classification_labels).open(newline="", encoding="utf-8") as handle:
        labels = {row["filename"]: int(float(row["line_existence"])) for row in csv.DictReader(handle)}

    tp = fp = fn = tn = predicted_pixels = total_pixels = 0
    y_true, classifier_scores, mask_scores = [], [], []
    for row in predictions:
        filename = row["filename"]
        mask_path = prediction_dir / "masks" / f"{Path(filename).stem}.png"
        mask_image = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask_image is None:
            raise FileNotFoundError(f"Prediction mask not found: {mask_path}")
        predicted = mask_image >= 128
        ground_truth = _labelme_mask(
            ground_truth_dir / f"{Path(filename).stem}.json", predicted.shape
        )
        tp += int(np.logical_and(predicted, ground_truth).sum())
        fp += int(np.logical_and(predicted, ~ground_truth).sum())
        fn += int(np.logical_and(~predicted, ground_truth).sum())
        tn += int(np.logical_and(~predicted, ~ground_truth).sum())
        predicted_pixels += int(predicted.sum())
        total_pixels += int(predicted.size)
        y_true.append(labels[filename])
        classifier_scores.append(float(row["line_probability"]))
        mask_scores.append(float(row["positive_pixel_ratio"]))

    classifier_binary = [score >= 0.5 for score in classifier_scores]
    segmentation = {
        "mIoU": _safe_ratio(tp, tp + fp + fn),
        "Dice": _safe_ratio(2 * tp, 2 * tp + fp + fn),
        "Precision": _safe_ratio(tp, tp + fp),
        "Recall": _safe_ratio(tp, tp + fn),
        "ROC_AUC": float(roc_auc_score(y_true, mask_scores)),
        "PR_AUC": float(average_precision_score(y_true, mask_scores)),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }
    classification = {
        "Accuracy": float(accuracy_score(y_true, classifier_binary)),
        "Precision": float(precision_score(y_true, classifier_binary, zero_division=0)),
        "Recall": float(recall_score(y_true, classifier_binary, zero_division=0)),
        "F1": float(f1_score(y_true, classifier_binary, zero_division=0)),
        "ROC_AUC": float(roc_auc_score(y_true, classifier_scores)),
        "PR_AUC": float(average_precision_score(y_true, classifier_scores)),
    }
    positives = sum(y_true)
    preservation = {
        "whole_image_baseline": 1.0 - positives / len(y_true),
        "STARLINC": 1.0 - predicted_pixels / total_pixels,
    }
    report = {
        "num_images": len(predictions),
        "num_positive_images": positives,
        "segmentation": segmentation,
        "classification": classification,
        "preservation": preservation,
    }
    output = Path(output) if output else prediction_dir / "metrics.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
