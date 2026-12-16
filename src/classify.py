"""Gorev 2: Tek bir goruntu icin cikarim (inference) fonksiyonu.

Kullanim:
    python src/classify.py yol/kedi.jpg
"""
import sys
from functools import lru_cache

import torch
from PIL import Image

from data import get_transforms
from model import CHECKPOINT_PATH, load_checkpoint


@lru_cache(maxsize=1)
def _load():
    """Modeli bir kez yukler ve bellekte tutar."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, class_names, _ = load_checkpoint(CHECKPOINT_PATH, device)
    return model, class_names, device, get_transforms(train=False)


@torch.no_grad()
def classify(image_path, top_k: int = 3) -> dict:
    """Goruntuyu siniflandirir.

    Returns:
        {"label": "Cat", "confidence": 0.97, "top_k": [("Cat", 0.97), ("Dog", 0.02), ...]}
    """
    model, class_names, device, tf = _load()
    image = Image.open(image_path).convert("RGB")
    x = tf(image).unsqueeze(0).to(device)
    probs = torch.softmax(model(x).float(), dim=1)[0].cpu()
    conf, idx = probs.topk(top_k)
    top = [(class_names[i], round(float(c), 4)) for c, i in zip(conf, idx)]
    return {"label": top[0][0], "confidence": top[0][1], "top_k": top}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Kullanim: python src/classify.py <goruntu_yolu>")
        sys.exit(1)
    result = classify(sys.argv[1])
    print(f"Tahmin: {result['label']} (guven {result['confidence']:.2%})")
    for name, c in result["top_k"]:
        print(f"  {name:<10} {c:.4f}")
