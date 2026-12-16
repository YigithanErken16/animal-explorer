"""Veri seti yardimcilari: split'i yukleme, transform'lar ve PyTorch Dataset."""
import json

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from utils import DATA_DIR, DATASET_NAME, SEED, seed_worker

IMAGE_SIZE = 224
# ImageNet istatistikleri (pretrained model bu sekilde egitildi)
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def load_split():
    """prepare_data.py'nin kaydettigi split bilgisini okur."""
    path = DATA_DIR / "split_indices.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} yok. Once 'python src/prepare_data.py' calistirin.")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def get_transforms(train: bool):
    """Augmentation SADECE egitim kumesine uygulanir."""
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])
    # Val / test / inference: sabit, rastgelelik yok
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


class AnimalDataset(Dataset):
    """Hugging Face veri setinin belirli indekslerini PyTorch Dataset olarak sunar."""

    def __init__(self, hf_ds, indices, image_col, label_col, transform):
        self.ds = hf_ds
        self.indices = list(indices)
        self.image_col = image_col
        self.label_col = label_col
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        item = self.ds[idx]
        image = item[self.image_col].convert("RGB")
        return self.transform(image), int(item[self.label_col]), idx


def build_loaders(batch_size=32, num_workers=4, splits=("train", "val", "test"),
                  augment_train=True):
    """Istenen split'ler icin DataLoader'lari dondurur: (loaders, split_info)."""
    split = load_split()
    hf_ds = load_dataset(DATASET_NAME, split="train")  # yerel cache'ten gelir
    loaders = {}
    for name in splits:
        is_train = name == "train"
        tf = get_transforms(train=is_train and augment_train)
        ds = AnimalDataset(hf_ds, split[name], split["image_column"],
                           split["label_column"], tf)
        g = torch.Generator()
        g.manual_seed(SEED)
        loaders[name] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=is_train and augment_train,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            worker_init_fn=seed_worker,
            generator=g,
            persistent_workers=num_workers > 0,
        )
    return loaders, split
