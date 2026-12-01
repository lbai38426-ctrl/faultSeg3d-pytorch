import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from utils import FaultDataset, collate_faultseg, read_training_volume, standardize_volume


@pytest.mark.parametrize("batch_size", [1, 2, 3])
def test_collate_preserves_every_original_and_flipped_sample(batch_size):
    items = [(torch.full((2, 1, 2, 2, 2), i), torch.full((2, 1, 2, 2, 2), i + 10)) for i in range(5)]
    batches = list(DataLoader(items, batch_size=batch_size, collate_fn=collate_faultseg))
    x = torch.cat([pair[0] for pair in batches])
    y = torch.cat([pair[1] for pair in batches])
    assert x[:, 0, 0, 0, 0].tolist() == [i for i in range(5) for _ in range(2)]
    assert torch.equal(y, x + 10)


def test_normalization_preserves_baseline_for_valid_data():
    volume = np.random.default_rng(42).normal(size=(7, 9, 11)).astype(np.float32)
    expected = (volume - volume.mean()) / volume.std()
    np.testing.assert_array_equal(standardize_volume(volume), expected)


@pytest.mark.parametrize("volume", [np.zeros((2, 2, 2)), np.full((2, 2, 2), np.nan), np.full((2, 2, 2), np.inf), np.zeros((0, 2, 2)), np.zeros((2, 2))])
def test_normalization_rejects_invalid_input_with_source(volume):
    with pytest.raises(ValueError, match="broken.dat"):
        standardize_volume(volume, "broken.dat")


def test_training_reader_reports_truncated_file(tmp_path):
    path = tmp_path / "truncated.dat"
    np.zeros(7, dtype=np.float32).tofile(path)
    with pytest.raises(ValueError, match="truncated.dat.*expected.*got 7"):
        read_training_volume(path)


def test_real_dataset_axis_flip_and_invalid_labels(tmp_path):
    seismic_dir, label_dir = tmp_path / "seis", tmp_path / "fault"
    seismic_dir.mkdir()
    label_dir.mkdir()
    volume = np.random.default_rng(10).normal(size=(128, 128, 128)).astype(np.float32)
    label = (volume > 1).astype(np.float32)
    volume.tofile(seismic_dir / "0.dat")
    label.tofile(label_dir / "0.dat")
    dataset = FaultDataset(seismic_dir, label_dir, [0])
    x, y = dataset[0]
    assert x.shape == y.shape == (2, 1, 128, 128, 128)
    np.testing.assert_array_equal(x[0, 0].numpy(), standardize_volume(volume).transpose(2, 1, 0))
    np.testing.assert_array_equal(y[0, 0].numpy(), label.transpose(2, 1, 0))
    assert torch.equal(x[1], x[0].flip(1))
    assert torch.equal(y[1], y[0].flip(1))
    for invalid in (2.0, -1.0, np.nan):
        label[0, 0, 0] = invalid
        label.tofile(label_dir / "0.dat")
        with pytest.raises(ValueError, match="0.dat.*labels"):
            dataset[0]
    np.zeros_like(volume).tofile(seismic_dir / "0.dat")
    with pytest.raises(ValueError, match="0.dat.*standard deviation"):
        dataset[0]
