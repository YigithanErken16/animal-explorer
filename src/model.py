"""Model olusturma ve checkpoint yukleme."""
import torch
import torch.nn as nn
from torchvision import models

from utils import MODELS_DIR

CHECKPOINT_PATH = MODELS_DIR / "best_model.pth"


def build_model(num_classes: int = 10, pretrained: bool = True) -> nn.Module:
    """ImageNet ile on-egitilmis ResNet18; son katman 10 sinifa uyarlanir."""
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def load_checkpoint(path=CHECKPOINT_PATH, device="cpu"):
    """Kaydedilmis en iyi modeli yukler. (model, class_names, checkpoint) dondurur."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    class_names = ckpt["class_names"]
    model = build_model(len(class_names), pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model, class_names, ckpt
