import csv
import math
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import predict
import train
import visualize


def test_predict_uses_selected_checkpoint_global_normalization_and_axis_order(tmp_path, monkeypatch):
    class Pointwise(torch.nn.Module):
        def forward(self, x):
            return x.sigmoid()
    monkeypatch.setattr(predict, "FaultUNet", Pointwise)
    volume = np.random.default_rng(8).normal(size=(11, 9, 13)).astype(np.float32)
    input_path, checkpoint = tmp_path / "input.npy", tmp_path / "custom.pth"
    output_path = tmp_path / "results/fault.npy"
    np.save(input_path, volume)
    torch.save({}, checkpoint)
    predict.main(["--input", str(input_path), "--checkpoint", str(checkpoint), "--output", str(output_path), "--device", "cpu", "--patch-size", "8", "--overlap", "3"])
    normalized = (volume - volume.mean()) / volume.std()
    np.testing.assert_allclose(np.load(output_path), 1 / (1 + np.exp(-normalized)), atol=3e-7, rtol=2e-6)


def test_training_uses_selected_paths_and_weights_partial_batch_loss(tmp_path, monkeypatch):
    seen_paths = []
    class TinyDataset:
        def __init__(self, seis_dir, fault_dir, data_IDs):
            seen_paths.append((seis_dir, fault_dir))
        def __len__(self):
            return 3
        def __getitem__(self, i):
            return torch.zeros(2, 1, 2, 2, 2), torch.full((2, 1, 2, 2, 2), float(i == 2))
    class ConstantModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.logit = torch.nn.Parameter(torch.tensor(math.log(1 / 3)))
        def forward(self, x):
            return self.logit.sigmoid().expand_as(x)
    monkeypatch.setattr(train, "FaultDataset", TinyDataset)
    monkeypatch.setattr(train, "FaultUNet", ConstantModel)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    run_dir, data_root = tmp_path / "run", tmp_path / "custom-data"
    train.main(["--run-dir", str(run_dir), "--data-root", str(data_root), "--epochs", "1", "--batch-size", "2", "--learning-rate", "1e-30"])
    assert seen_paths == [(data_root / "train/seis", data_root / "train/fault"), (data_root / "validation/seis", data_root / "validation/fault")]
    with (run_dir / "training_log.csv").open() as stream:
        row = next(csv.DictReader(stream))
    expected_loss = -(2 * math.log(.75) + math.log(.25)) / 3
    assert float(row["Train Loss"]) == pytest.approx(expected_loss, abs=1e-6)
    assert float(row["Val Loss"]) == pytest.approx(expected_loss, abs=1e-6)
    assert (run_dir / "best.pth").is_file()
    with pytest.raises(FileExistsError):
        train.main(["--run-dir", str(run_dir), "--epochs", "1"])


def test_visualizer_preserves_probabilities_and_stops_servers(tmp_path, monkeypatch):
    gx = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    fp = np.linspace(0, 1, 24, dtype=np.float32).reshape(gx.shape)
    input_path, pred_path = tmp_path / "input.npy", tmp_path / "prediction.npy"
    np.save(input_path, gx)
    np.save(pred_path, fp)
    calls, stopped = [], []
    def create_server(port):
        return SimpleNamespace(stop=lambda: stopped.append(port))
    def slices(volume, **kwargs):
        assert kwargs["pos"] == [1, 2, 3]
        return [volume]
    def mask(nodes, volume, **kwargs):
        calls.append(volume.copy())
        return nodes
    backend = SimpleNamespace(create_server=create_server, link_servers=lambda servers: None, create_slices=slices, add_mask=mask, plot3D=lambda *args, **kwargs: None, run=lambda: None)
    monkeypatch.setitem(sys.modules, "cigvis", SimpleNamespace(viserplot=backend))
    visualize.main(["--input", str(input_path), "--prediction", str(pred_path)])
    np.testing.assert_array_equal(np.load(pred_path), fp)
    np.testing.assert_array_equal(calls[0], np.where(fp < .5, 0, fp))
    assert stopped == [8080, 8081]
    with pytest.raises(ValueError, match="outside"):
        visualize.main(["--input", str(input_path), "--prediction", str(pred_path), "--position", "99", "0", "0"])


def test_plot_uses_selected_log_and_output(tmp_path):
    import plot_metrics
    log_path, output = tmp_path / "log.csv", tmp_path / "plots/curves.png"
    metrics = ["Loss", "Accuracy", "Dice", "IoU", "Precision", "Recall"]
    columns = ["Epoch"] + [f"{split} {metric}" for split in ["Train", "Val"] for metric in metrics]
    with log_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        for epoch in (1, 2):
            writer.writerow({key: epoch if key == "Epoch" else .5 for key in columns})
    plot_metrics.main(["--log", str(log_path), "--output", str(output)])
    assert output.read_bytes().startswith(b"\x89PNG")
