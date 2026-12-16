"""Gorev 2 degerlendirme: en iyi modeli test (ve karsilastirma icin train/val) uzerinde olcer.

Kullanim:
    python src/evaluate.py                     # train, val ve test
    python src/evaluate.py --splits test       # sadece test

Ciktilar (results/):
    metrics.json                     -> split basina accuracy, precision, recall, macro F1
    classification_report_test.txt  -> sinif bazli rapor
    confusion_matrix.png             -> test karisiklik matrisi
    test_predictions.csv             -> her test goruntusu icin tahmin + guven (Adim 8'de lazim)

Not: train metrikleri augmentation OLMADAN hesaplanir, boylece uc kume adil karsilastirilir.
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)
from tqdm import tqdm

from data import build_loaders
from model import CHECKPOINT_PATH, load_checkpoint
from utils import RESULTS_DIR, SEED, set_seed


@torch.no_grad()
def predict(model, loader, device):
    all_idx, all_true, all_pred, all_conf = [], [], [], []
    for images, labels, idx in tqdm(loader, leave=False):
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(images.to(device, non_blocking=True))
        probs = torch.softmax(logits.float(), dim=1)
        conf, pred = probs.max(1)
        all_idx += idx.tolist()
        all_true += labels.tolist()
        all_pred += pred.cpu().tolist()
        all_conf += conf.cpu().tolist()
    return np.array(all_idx), np.array(all_true), np.array(all_pred), np.array(all_conf)


def compute_metrics(y_true, y_pred):
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": p,
        "recall_macro": r,
        "f1_macro": f1,
        "n": int(len(y_true)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=0)
    args = ap.parse_args()

    set_seed(SEED)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, class_names, ckpt = load_checkpoint(CHECKPOINT_PATH, device)
    print(f"Model yuklendi: epoch {ckpt['epoch']}, val acc {ckpt['val_acc']:.4f}")

    loaders, _ = build_loaders(args.batch_size, args.num_workers, splits=args.splits,
                               augment_train=False)
    all_metrics = {}
    for name in args.splits:
        idx, y_true, y_pred, conf = predict(model, loaders[name], device)
        m = compute_metrics(y_true, y_pred)
        m["mean_confidence"] = float(conf.mean())
        all_metrics[name] = m
        print(f"{name:>5}: acc {m['accuracy']:.4f} | precision {m['precision_macro']:.4f} | "
              f"recall {m['recall_macro']:.4f} | macro F1 {m['f1_macro']:.4f}")

        if name == "test":
            report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
            print("\n" + report)
            (RESULTS_DIR / "classification_report_test.txt").write_text(report, encoding="utf-8")

            cm = confusion_matrix(y_true, y_pred)
            fig, ax = plt.subplots(figsize=(9, 8))
            ConfusionMatrixDisplay(cm, display_labels=class_names).plot(
                ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False)
            ax.set_title("Confusion Matrix - Test Set")
            fig.tight_layout()
            fig.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=150)
            plt.close(fig)

            pd.DataFrame({
                "index": idx,
                "true_label": [class_names[i] for i in y_true],
                "pred_label": [class_names[i] for i in y_pred],
                "confidence": conf.round(4),
                "correct": y_true == y_pred,
            }).to_csv(RESULTS_DIR / "test_predictions.csv", index=False)

    with open(RESULTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\nSonuclar kaydedildi: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
