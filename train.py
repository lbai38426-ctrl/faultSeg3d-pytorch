import os
import csv
import random
import argparse
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

from utils import FaultDataset, collate_faultseg
from unet3 import FaultUNet


def set_seed():
    random.seed(12345)
    np.random.seed(12345)
    torch.manual_seed(1234)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(1234)


def calculate_metrics(prediction, target):
    predicted = prediction >= 0.5
    target = target >= 0.5

    tp = (predicted & target).sum().item()
    fp = (predicted & ~target).sum().item()
    fn = (~predicted & target).sum().item()
    tn = (~predicted & ~target).sum().item()

    return tp, fp, fn, tn


def compute_scores(tp, fp, fn, tn):
    eps = 1e-7

    total = tp + fp + fn + tn

    accuracy = (tp + tn) / (total + eps)
    dice = (2 * tp) / (2 * tp + fp + fn + eps)
    iou = tp / (tp + fp + fn + eps)
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)

    return accuracy, dice, iou, precision, recall


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train FaultSeg3D on synthetic volumes")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--run-dir", type=Path, default=Path("check1/pytorch_baseline"))
    parser.add_argument("--batch-size", type=int, default=1, help="Original volumes per batch (each yields two augmented samples)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=0.0001)
    args = parser.parse_args(argv)
    if args.batch_size <= 0 or args.epochs <= 0 or not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("batch size, epochs and learning rate must be positive and finite")
    return args


def main(argv=None):
    args = parse_args(argv)
    set_seed()

    epochs = args.epochs
    learning_rate = args.learning_rate
    print("Data:", args.data_root.resolve())
    print("Run directory:", args.run_dir.resolve())

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("训练设备：", device)

    # 1. Initialize the training dataset
    dataset = FaultDataset(
        seis_dir=args.data_root / "train/seis",
        fault_dir=args.data_root / "train/fault",
        data_IDs=range(200)
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_faultseg
    )

    # 2. Initialize the validation dataset
    valid_dataset = FaultDataset(
        seis_dir=args.data_root / "validation/seis",
        fault_dir=args.data_root / "validation/fault",
        data_IDs=range(20)
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_faultseg
    )

    # 3. Initialize the model, loss function, and optimizer
    model = FaultUNet().to(device)

    criterion = torch.nn.BCELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    print("模型参数量：",
          sum(p.numel() for p in model.parameters()))
    print("训练批次数：", len(loader))
    print("验证批次数：", len(valid_loader))

    # 4. Create a separate experiment directory
    save_dir = args.run_dir
    os.makedirs(save_dir, exist_ok=False)

    log_path = os.path.join(save_dir, "training_log.csv")

    columns = [
        "Epoch",
        "Train Loss", "Train Accuracy",
        "Train Dice", "Train IoU",
        "Train Precision", "Train Recall",
        "Val Loss", "Val Accuracy",
        "Val Dice", "Val IoU",
        "Val Precision", "Val Recall"
    ]

    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)

    best_val_dice = -1.0
    best_epoch = 0

    # 5. Training loop
    for epoch in range(epochs):
        model.train()

        running_loss = 0.0
        train_voxels = 0
        train_tp = train_fp = train_fn = train_tn = 0

        for batch_index, (X, Y) in enumerate(loader):
            X = X.to(device)
            Y = Y.to(device)

            optimizer.zero_grad()

            prediction = model(X)
            loss = criterion(prediction, Y)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * Y.numel()
            train_voxels += Y.numel()

            with torch.no_grad():
                tp, fp, fn, tn = calculate_metrics(
                    prediction, Y
                )

            train_tp += tp
            train_fp += fp
            train_fn += fn
            train_tn += tn

            print(
                "Epoch：{}/{}，Batch：{}/{}, Loss：{:.6f}".format(
                    epoch + 1,
                    epochs,
                    batch_index + 1,
                    len(loader),
                    loss.item()
                )
            )

        train_loss = running_loss / train_voxels

        train_acc, train_dice, train_iou, train_precision, train_recall = (
            compute_scores(
                train_tp, train_fp, train_fn, train_tn
            )
        )

        # 6. Validation loop
        model.eval()

        val_running_loss = 0.0
        val_voxels = 0
        val_tp = val_fp = val_fn = val_tn = 0

        with torch.no_grad():
            for X, Y in valid_loader:
                X = X.to(device)
                Y = Y.to(device)

                prediction = model(X)
                loss = criterion(prediction, Y)

                val_running_loss += loss.item() * Y.numel()
                val_voxels += Y.numel()

                tp, fp, fn, tn = calculate_metrics(
                    prediction, Y
                )

                val_tp += tp
                val_fp += fp
                val_fn += fn
                val_tn += tn

        val_loss = val_running_loss / val_voxels

        val_acc, val_dice, val_iou, val_precision, val_recall = (
            compute_scores(
                val_tp, val_fp, val_fn, val_tn
            )
        )

        # 7. Report metrics for the current epoch
        print("\n========== Epoch {} / {} ==========".format(
            epoch + 1, epochs
        ))

        print(
            "Train Loss: {:.6f} | Accuracy: {:.6f} | "
            "Dice: {:.6f} | IoU: {:.6f} | "
            "Precision: {:.6f} | Recall: {:.6f}".format(
                train_loss, train_acc, train_dice,
                train_iou, train_precision, train_recall
            )
        )

        print(
            "Val Loss:   {:.6f} | Accuracy: {:.6f} | "
            "Dice: {:.6f} | IoU: {:.6f} | "
            "Precision: {:.6f} | Recall: {:.6f}".format(
                val_loss, val_acc, val_dice,
                val_iou, val_precision, val_recall
            )
        )

        # 8. Append metrics to the CSV log
        with open(log_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch + 1,
                train_loss, train_acc,
                train_dice, train_iou,
                train_precision, train_recall,
                val_loss, val_acc,
                val_dice, val_iou,
                val_precision, val_recall
            ])

        # 9. Save the weights after each epoch
        save_path = os.path.join(
            save_dir,
            "fseg-{:02d}.pth".format(epoch + 1)
        )

        torch.save(model.state_dict(), save_path)
        print("当前模型已保存：", save_path)

        # 10. Save the checkpoint with the highest validation Dice
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            best_epoch = epoch + 1

            best_path = os.path.join(save_dir, "best.pth")
            torch.save(model.state_dict(), best_path)

            print(
                "更新最佳模型！Best Val Dice：{:.6f}，Epoch：{}".format(
                    best_val_dice, best_epoch
                )
            )

        print(
            "当前 Best Val Dice：{:.6f}，Best Epoch：{}\n".format(
                best_val_dice, best_epoch
            )
        )

    # 11. Save the final model
    final_path = os.path.join(save_dir, "fseg.pth")
    torch.save(model.state_dict(), final_path)

    print("\n========== 训练完成 ==========")
    print("总 Epoch：", epochs)
    print("最佳验证 Dice：{:.6f}".format(best_val_dice))
    print("最佳 Epoch：", best_epoch)
    print("最终模型：", final_path)
    print("最佳模型：", os.path.join(save_dir, "best.pth"))
    print("训练日志：", log_path)
    script_root = Path(__file__).resolve().parent
    print(f'Predict this run: python "{script_root / "predict.py"}" --checkpoint "{(save_dir / "best.pth").resolve()}"')
    print(f'Plot this run: python "{script_root / "plot_metrics.py"}" --log "{Path(log_path).resolve()}" --output "{(save_dir / "training_curves.png").resolve()}"')


if __name__ == "__main__":
    main()
