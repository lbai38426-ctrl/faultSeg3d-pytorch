import argparse
import time
from pathlib import Path

import numpy as np
import torch

from inference import predict_volume
from unet3 import FaultUNet
from utils import standardize_volume


ROOT = Path(__file__).resolve().parent


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Predict fault probabilities in a 3D .npy volume")
    parser.add_argument("--input", type=Path, default=ROOT.parent / "F3.npy")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "check1/pytorch_baseline/best.pth")
    parser.add_argument("--output", type=Path, default=ROOT / "results/F3/F3_fault.npy")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda:0, ...")
    parser.add_argument("--patch-size", type=int, default=128, help="Cubic window size in model axes")
    parser.add_argument("--overlap", type=int, default=32, help="Overlap in voxels between windows")
    parser.add_argument("--whole-volume", action="store_true", help="Use the original, memory-intensive inference path")
    args = parser.parse_args(argv)
    if args.patch_size <= 0 or not 0 <= args.overlap < args.patch_size:
        parser.error("require --patch-size > 0 and 0 <= --overlap < --patch-size")
    return args


def main(argv=None):
    args = parse_args(argv)
    start = time.perf_counter()
    if args.device == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print("Device:", device)
    print("Input:", args.input.resolve())
    print("Checkpoint:", args.checkpoint.resolve())
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(device))
        torch.cuda.reset_peak_memory_stats(device)

    gx = standardize_volume(np.load(args.input, allow_pickle=False), str(args.input))
    original_shape = gx.shape
    # Use the same axis convention and whole-volume statistics as the baseline.
    gx = np.transpose(gx, (2, 1, 0))
    model = FaultUNet().to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    prediction = predict_volume(
        model, gx, device,
        patch_size=None if args.whole_volume else args.patch_size,
        overlap=args.overlap,
    )
    fp = np.ascontiguousarray(prediction.transpose(2, 1, 0), dtype=np.float32)
    if fp.shape != original_shape or not np.isfinite(fp).all():
        raise ValueError("Prediction must be finite and match the original volume shape")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, fp)
    print("Probability volume shape:", fp.shape)
    print("Probability min/max/mean:", fp.min(), fp.max(), fp.mean())
    print("Fraction of voxels >= 0.5:", (fp >= 0.5).mean())
    if device.type == "cuda":
        print("Peak allocated GPU memory (GiB):", torch.cuda.max_memory_allocated(device) / 1024**3)
    print("Elapsed time (s):", time.perf_counter() - start)
    print("Saved:", args.output.resolve())


if __name__ == "__main__":
    main()
