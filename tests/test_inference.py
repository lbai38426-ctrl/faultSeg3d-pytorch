import numpy as np
import pytest
import torch
import torch.nn.functional as F
from pathlib import Path

from inference import predict_volume, window_starts
from unet3 import FaultUNet


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


class PointwiseModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.seen_shapes = []

    def forward(self, x):
        self.seen_shapes.append(tuple(x.shape))
        return x.sigmoid()


@pytest.mark.parametrize("shape,patch,overlap", [((13, 19, 25), 8, 3), ((3, 5, 7), 8, 4), ((1, 17, 8), 8, 0), ((9, 10, 11), 8, 7)])
def test_windows_cover_boundaries_and_keep_device_input_bounded(shape, patch, overlap):
    volume = np.random.default_rng(5).normal(size=shape).astype(np.float32)
    model = PointwiseModel()
    result = predict_volume(model, volume, "cpu", patch, overlap)
    np.testing.assert_allclose(result, 1 / (1 + np.exp(-volume)), atol=3e-7, rtol=2e-6)
    assert result.shape == shape
    assert all(all(size <= patch for size in recorded[2:]) for recorded in model.seen_shapes)


@pytest.mark.parametrize("length,patch,overlap", [(0, 8, 2), (8, 0, 0), (8, 8, -1), (8, 8, 8)])
def test_invalid_window_configuration(length, patch, overlap):
    with pytest.raises(ValueError):
        window_starts(length, patch, overlap)


def test_single_window_and_whole_volume_match_direct_model():
    model = FaultUNet().eval()
    volume = np.random.default_rng(1).normal(size=(8, 16, 24)).astype(np.float32)
    with torch.inference_mode():
        expected = model(torch.from_numpy(volume)[None, None])[0, 0].numpy()
    for patch in (32, None):
        result = predict_volume(model, volume, "cpu", patch_size=patch, overlap=8)
        np.testing.assert_allclose(result, expected, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("shape", [(17, 16, 9), (1, 2, 3), (8, 16, 24)])
def test_model_padding_matches_explicit_padding_and_crop(shape):
    model = FaultUNet().eval()
    x = torch.randn(1, 1, *shape)
    padding = tuple(value for size in reversed(shape) for value in (0, -size % 8))
    with torch.inference_mode():
        output = model(x)
        padded = model(F.pad(x, padding))
    assert output.shape == x.shape
    torch.testing.assert_close(output, padded[..., :shape[0], :shape[1], :shape[2]])
    assert torch.isfinite(output).all()
    assert ((0 <= output) & (output <= 1)).all()


def test_odd_shape_supports_training_backward():
    model = FaultUNet()
    x = torch.randn(1, 1, 9, 8, 7)
    loss = F.binary_cross_entropy(model(x), torch.rand_like(x))
    loss.backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters())


def test_bundled_checkpoint_remains_compatible():
    checkpoint = Path(__file__).resolve().parents[1] / "check1/pytorch_baseline/best.pth"
    model = FaultUNet().eval()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    with torch.inference_mode():
        output = model(torch.randn(1, 1, 8, 16, 24))
    assert output.shape == (1, 1, 8, 16, 24)
    assert torch.isfinite(output).all()


def test_invalid_model_output_is_rejected():
    class Broken(torch.nn.Module):
        def forward(self, x):
            return x * float("nan")
    with pytest.raises(ValueError, match="NaN"):
        predict_volume(Broken(), np.ones((8, 8, 8), np.float32), "cpu")
