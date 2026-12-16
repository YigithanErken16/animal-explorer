"""Gorev 1: Veri setini indirir ve 70/15/15 stratified split olusturur.

Kullanim:
    python src/prepare_data.py

Ciktilar (data/ klasoru):
    split_indices.json  -> her alt kume icin ornek indeksleri + sinif isimleri
    split_info.csv      -> index, label, label_name, split (her satir bir goruntu)
    split_summary.csv   -> sinif basina train/val/test sayilari
"""
import json
import platform
import sys

import pandas as pd
from datasets import ClassLabel, load_dataset
from sklearn.model_selection import train_test_split

from utils import DATA_DIR, DATASET_NAME, SEED, set_seed


def find_columns(ds):
    """Goruntu ve etiket kolonlarini otomatik bulur."""
    image_col, label_col = None, None
    for name, feat in ds.features.items():
        type_name = type(feat).__name__
        if type_name == "Image" and image_col is None:
            image_col = name
        elif isinstance(feat, ClassLabel) and label_col is None:
            label_col = name
    if label_col is None:
        # Etiket ClassLabel degil de metin olabilir
        for cand in ("label", "labels", "class", "animal", "category"):
            if cand in ds.features:
                label_col = cand
                break
    if image_col is None or label_col is None:
        raise ValueError(f"Kolonlar bulunamadi. Mevcut kolonlar: {ds.features}")
    return image_col, label_col


def main():
    set_seed(SEED)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Veri seti indiriliyor: {DATASET_NAME} (ilk seferde biraz surebilir)")
    ds_dict = load_dataset(DATASET_NAME)
    print(ds_dict)
    # Tum split'leri tek havuzda topla, sonra kendi split'imizi yapacagiz
    split_names = list(ds_dict.keys())
    ds = ds_dict[split_names[0]]
    if len(split_names) > 1:
        from datasets import concatenate_datasets
        ds = concatenate_datasets([ds_dict[s] for s in split_names])

    image_col, label_col = find_columns(ds)
    print(f"Goruntu kolonu: {image_col} | Etiket kolonu: {label_col}")

    feat = ds.features[label_col]
    raw_labels = ds[label_col]
    if isinstance(feat, ClassLabel):
        class_names = feat.names
        labels = list(raw_labels)
    else:
        class_names = sorted(set(raw_labels))
        name_to_id = {n: i for i, n in enumerate(class_names)}
        labels = [name_to_id[x] for x in raw_labels]

    indices = list(range(len(ds)))
    print(f"Toplam goruntu: {len(indices)} | Sinif sayisi: {len(class_names)}")

    # 1) %70 train, %30 gecici
    train_idx, temp_idx, _, temp_y = train_test_split(
        indices, labels, test_size=0.30, stratify=labels, random_state=SEED
    )
    # 2) Gecici %30'u esit ikiye bol: %15 val, %15 test
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.50, stratify=temp_y, random_state=SEED
    )

    # Kumelerin ayrik oldugunu dogrula
    s_tr, s_va, s_te = set(train_idx), set(val_idx), set(test_idx)
    assert not (s_tr & s_va) and not (s_tr & s_te) and not (s_va & s_te), "Kumeler kesisiyor!"
    assert len(s_tr | s_va | s_te) == len(indices), "Eksik ornek var!"

    split_data = {
        "dataset": DATASET_NAME,
        "seed": SEED,
        "image_column": image_col,
        "label_column": label_col,
        "class_names": class_names,
        "proportions": {"train": 0.70, "val": 0.15, "test": 0.15},
        "train": sorted(train_idx),
        "val": sorted(val_idx),
        "test": sorted(test_idx),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
        },
    }
    with open(DATA_DIR / "split_indices.json", "w", encoding="utf-8") as f:
        json.dump(split_data, f, indent=2)

    split_of = {}
    for name, idxs in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
        for i in idxs:
            split_of[i] = name
    df = pd.DataFrame({
        "index": indices,
        "label": labels,
        "label_name": [class_names[l] for l in labels],
        "split": [split_of[i] for i in indices],
    })
    df.to_csv(DATA_DIR / "split_info.csv", index=False)

    summary = pd.crosstab(df["label_name"], df["split"])[["train", "val", "test"]]
    summary["total"] = summary.sum(axis=1)
    summary.loc["TOTAL"] = summary.sum()
    summary.to_csv(DATA_DIR / "split_summary.csv")

    print("\nSinif basina dagilim:")
    print(summary)
    print(f"\nKaydedildi: {DATA_DIR}")


if __name__ == "__main__":
    main()
