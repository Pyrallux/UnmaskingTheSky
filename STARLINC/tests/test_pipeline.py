import json
from pathlib import Path

from starlinc import pipeline


def test_train_end_to_end_connects_all_stages(tmp_path, monkeypatch):
    input_dir = tmp_path / "clean"
    work_dir = tmp_path / "run"
    input_dir.mkdir()
    calls = []

    def generate(input_path, output_path, **kwargs):
        calls.append(("synthetic", input_path, output_path, kwargs))
        output_path.mkdir(parents=True)
        labels = output_path / "line_info.csv"
        labels.touch()
        return labels

    def cues(input_path, output_path, **kwargs):
        calls.append(("cues", input_path, output_path, kwargs))
        (output_path / "average").mkdir(parents=True)

    def classifier(**kwargs):
        calls.append(("classifier", kwargs))
        kwargs["output"].parent.mkdir(parents=True)
        kwargs["output"].touch()
        return {"best_epoch": 3}

    def gradcams(*args):
        calls.append(("gradcam", args))
        Path(args[3]).mkdir(parents=True)

    def segmenter(**kwargs):
        calls.append(("segmenter", kwargs))
        kwargs["output"].touch()
        return {"best_epoch": 7}

    monkeypatch.setattr(pipeline, "generate_dataset", generate)
    monkeypatch.setattr(pipeline, "prepare_cues", cues)
    monkeypatch.setattr(pipeline, "train_classifier", classifier)
    monkeypatch.setattr(pipeline, "prepare_gradcams", gradcams)
    monkeypatch.setattr(pipeline, "train_segmenter", segmenter)
    monkeypatch.setattr(pipeline, "resolve_device", lambda _value: "cpu")

    result = pipeline.train_end_to_end(input_dir, work_dir, classifier_epochs=1,
                                       segmenter_epochs=1, workers=0)

    assert [call[0] for call in calls] == [
        "synthetic", "cues", "classifier", "gradcam", "segmenter"
    ]
    assert result["classifier_best_epoch"] == 3
    assert result["segmenter_best_epoch"] == 7
    assert Path(result["classifier_checkpoint"]).name == "starlinc_resnet34.pth"
    assert json.loads((work_dir / "training_run.json").read_text())["device"] == "cpu"
