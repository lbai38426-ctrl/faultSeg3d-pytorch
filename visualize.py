import argparse
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Show seismic data and predicted faults in linked CIGVis views")
    parser.add_argument("--input", type=Path, default=ROOT.parent / "F3.npy")
    parser.add_argument("--prediction", type=Path, default=ROOT / "results/F3/F3_fault.npy")
    parser.add_argument("--ports", type=int, nargs=2, default=[8080, 8081])
    parser.add_argument("--position", type=int, nargs=3, help="Initial slice indices in input-array axis order")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args(argv)
    if not 0 <= args.threshold <= 1:
        parser.error("threshold must be in [0, 1]")
    if len(set(args.ports)) != 2 or any(not 1 <= port <= 65535 for port in args.ports):
        parser.error("ports must be distinct integers between 1 and 65535")
    return args


def main(argv=None):
    args = parse_args(argv)
    gx = np.load(args.input, allow_pickle=False)
    fp = np.load(args.prediction, allow_pickle=False)
    if gx.ndim != 3 or any(size == 0 for size in gx.shape) or gx.shape != fp.shape:
        raise ValueError("Seismic and probability arrays must have the same nonempty 3D shape")
    if not np.isfinite(gx).all() or not np.isfinite(fp).all():
        raise ValueError("Seismic and probability arrays must contain only finite values")
    if np.any((fp < 0) | (fp > 1)):
        raise ValueError("Fault probabilities must be in [0, 1]")
    position = args.position
    if position is None:
        position = [min(index, size - 1) for index, size in zip([12, 9, 102], gx.shape)]
    if any(index < 0 or index >= size for index, size in zip(position, gx.shape)):
        raise ValueError(f"Slice position {position} is outside volume shape {gx.shape}")

    # Import only when starting a viewer, so --help and imports have no servers.
    from cigvis import viserplot

    print("Seismic input:", args.input.resolve())
    print("Prediction:", args.prediction.resolve())
    print("Volume shape:", gx.shape)
    clim = np.percentile(gx, [2, 98]).tolist()
    mask = fp.copy()
    mask[mask < args.threshold] = 0

    servers = []
    try:
        for port in args.ports:
            servers.append(viserplot.create_server(port))
        viserplot.link_servers(servers)
        nodes1 = viserplot.create_slices(gx, pos=position, cmap="gray", clim=clim)
        nodes2 = viserplot.create_slices(gx, pos=position, cmap="gray", clim=clim)
        nodes2 = viserplot.add_mask(nodes2, mask, cmap="jet", clim=[0, 1], alpha=0.8, excpt="min")
        viserplot.plot3D(nodes1, server=servers[0], run_app=False)
        viserplot.plot3D(nodes2, server=servers[1], run_app=False)
        viserplot.run()
    finally:
        for server in servers:
            server.stop()


if __name__ == "__main__":
    main()
