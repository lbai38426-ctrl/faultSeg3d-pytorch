
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent

LOG_PATH = ROOT / "check1/pytorch_baseline/training_log.csv"
SAVE_DIR = ROOT / "results/curves"

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Plot metrics from a training run")
    parser.add_argument("--log", type=Path, default=LOG_PATH)
    parser.add_argument("--output", type=Path, default=SAVE_DIR / "training_curves.png")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    print("Training log:", args.log.resolve())

    # 1. Read the training log
    with open(args.log, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    epochs = [int(row["Epoch"]) for row in rows]

    # 2. Plot each metric
    metrics = [
        "Loss",
        "Accuracy",
        "Dice",
        "IoU",
        "Precision",
        "Recall"
    ]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    for ax, metric in zip(axes.flat, metrics):

        train = [
            float(row[f"Train {metric}"])
            for row in rows
        ]

        val = [
            float(row[f"Val {metric}"])
            for row in rows
        ]

        ax.plot(
            epochs, train,
            label="Training",
            linewidth=1.8
        )

        ax.plot(
            epochs, val,
            label="Validation",
            linewidth=1.8
        )

        ax.set_title(metric, fontsize=14)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(metric)

        ax.grid(alpha=0.3)
        ax.legend()

    fig.suptitle(
        "FaultSeg3D - PyTorch Training Results",
        fontsize=20
    )

    plt.tight_layout()

    save_path = args.output

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("训练曲线保存至:", save_path)


if __name__ == "__main__":
    main()
