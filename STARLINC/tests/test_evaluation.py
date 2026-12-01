import csv
import json

import cv2
import numpy as np

from starlinc.evaluation import evaluate_predictions


def test_evaluate_predictions(tmp_path):
    predictions = tmp_path / "predictions"
    truth = tmp_path / "truth"
    (predictions / "masks").mkdir(parents=True)
    truth.mkdir()

    positive = np.full((4, 4), 255, dtype=np.uint8)
    negative = np.zeros((4, 4), dtype=np.uint8)
    cv2.imwrite(str(predictions / "masks" / "positive.png"), positive)
    cv2.imwrite(str(predictions / "masks" / "negative.png"), negative)
    (truth / "positive.json").write_text(
        json.dumps(
            {
                "imageHeight": 4,
                "imageWidth": 4,
                "shapes": [{"points": [[0, 0], [3, 0], [3, 3], [0, 3]]}],
            }
        ),
        encoding="utf-8",
    )

    with (predictions / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["filename", "line_probability", "positive_pixel_ratio"]
        )
        writer.writeheader()
        writer.writerows(
            [
                {"filename": "positive.png", "line_probability": 0.9, "positive_pixel_ratio": 1.0},
                {"filename": "negative.png", "line_probability": 0.1, "positive_pixel_ratio": 0.0},
            ]
        )

    labels = tmp_path / "labels.csv"
    with labels.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["filename", "line_existence"])
        writer.writeheader()
        writer.writerows(
            [
                {"filename": "positive.png", "line_existence": 1},
                {"filename": "negative.png", "line_existence": 0},
            ]
        )

    report = evaluate_predictions(predictions, truth, labels)

    assert report["segmentation"]["mIoU"] == 1.0
    assert report["segmentation"]["ROC_AUC"] == 1.0
    assert report["classification"]["F1"] == 1.0
    assert report["preservation"]["whole_image_baseline"] == 0.5
    assert (predictions / "metrics.json").is_file()
