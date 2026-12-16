"""Gorev 2: ResNet18'i Animals-10 uzerinde ince ayar (fine-tune) yapar.

Kullanim:
    python src/train.py                 # varsayilan ayarlar
    python src/train.py --epochs 8 --lr 0.0001

Ciktilar:
    models/best_model.pth              -> en yuksek val accuracy'li checkpoint
    results/training_history.json      -> epoch bazli loss / accuracy
    results/training_config.json       -> egitim parametreleri + donanim bilgisi
    results/training_curves.png        -> loss ve accuracy egrileri
"""
import argparse
import json
import platform
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from tqdm import tqdm

from data import IMAGE_SIZE, build_loaders
from model import CHECKPOINT_PATH, build_model
from utils import MODELS_DIR, RESULTS_DIR, SEED, set_seed


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=0)
    return p.parse_args()


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None, desc=""):
    """Bir epoch calistirir. optimizer verilirse egitim, verilmezse degerlendirme."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    use_amp = device.type == "cuda"
    with torch.set_grad_enabled(training):
        for images, labels, _ in tqdm(loader, desc=desc, leave=False):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                outputs = model(images)
                loss = criterion(outputs, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            n += labels.size(0)
    return total_loss / n, correct / n


def plot_curves(history, path):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, history["train_loss"], "o-", label="Train")
    axes[0].plot(epochs, history["val_loss"], "o-", label="Validation")
    axes[0].set_title("Loss")
    axes[1].plot(epochs, history["train_acc"], "o-", label="Train")
    axes[1].plot(epochs, history["val_acc"], "o-", label="Validation")
    axes[1].set_title("Accuracy")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    set_seed(SEED)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Cihaz: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    loaders, split = build_loaders(args.batch_size, args.num_workers, splits=("train", "val"))
    class_names = split["class_names"]
    print(f"Train: {len(loaders['train'].dataset)} | Val: {len(loaders['val'].dataset)}")

    model = build_model(len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    config = {
        "model": "ResNet18 (torchvision, ImageNet1K_V1 pretrained), fc -> 10 classes",
        "fine_tuning": "all layers trained",
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "optimizer": "Adam",
        "loss": "CrossEntropyLoss",
        "image_size": IMAGE_SIZE,
        "mixed_precision": device.type == "cuda",
        "augmentation_train": "RandomResizedCrop(0.7-1.0), HorizontalFlip, Rotation(15), ColorJitter(0.2)",
        "model_selection": "best validation accuracy",
        "seed": SEED,
        "hardware": {
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else platform.processor(),
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        },
    }

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "epoch_time_s": []}
    best_acc, best_epoch = -1.0, -1
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, loaders["train"], criterion, device, optimizer, scaler,
                                    desc=f"Epoch {epoch} train")
        va_loss, va_acc = run_epoch(model, loaders["val"], criterion, device, desc=f"Epoch {epoch} val")
        dt = time.time() - t0
        for k, v in zip(history.keys(), (tr_loss, tr_acc, va_loss, va_acc, dt)):
            history[k].append(v)
        print(f"Epoch {epoch}/{args.epochs} | train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
              f"val loss {va_loss:.4f} acc {va_acc:.4f} | {dt:.0f}s")

        if va_acc > best_acc:
            best_acc, best_epoch = va_acc, epoch
            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "epoch": epoch,
                "val_acc": va_acc,
                "val_loss": va_loss,
                "config": config,
            }, CHECKPOINT_PATH)
            print(f"  -> Yeni en iyi model kaydedildi (val acc {va_acc:.4f})")

    config["best_epoch"] = best_epoch
    config["best_val_acc"] = best_acc
    with open(RESULTS_DIR / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    with open(RESULTS_DIR / "training_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    plot_curves(history, RESULTS_DIR / "training_curves.png")
    print(f"\nBitti. En iyi epoch: {best_epoch} (val acc {best_acc:.4f})")
    print(f"Checkpoint: {CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()
