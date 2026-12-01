import torch

from starlinc.models import TrailClassifier, UNetSmall, extract_state_dict


def test_classifier_output_shape() -> None:
    model = TrailClassifier(backbone="resnet18").eval()
    with torch.inference_mode():
        output = model(torch.zeros(1, 1, 64, 64), torch.zeros(1, 29, 3, 64, 64))
    assert output.shape == (1, 3)


def test_unet_output_shape() -> None:
    model = UNetSmall(base=4).eval()
    with torch.inference_mode():
        output = model(torch.zeros(1, 3, 32, 48))
    assert output.shape == (1, 1, 32, 48)


def test_extract_state_dict_removes_dataparallel_prefix() -> None:
    state = extract_state_dict({"state_dict": {"module.weight": torch.ones(1)}})
    assert list(state) == ["weight"]

