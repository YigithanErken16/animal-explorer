"""Ortak yardimci fonksiyonlar: seed ayari ve proje yollari."""
import os
import random
from pathlib import Path

import numpy as np
import torch

SEED = 42

# Proje kok klasoru (animal-explorer/)
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
KB_DIR = ROOT_DIR / "knowledge_base"

DATASET_NAME = "Rapidata/Animals-10"


def set_seed(seed: int = SEED, deterministic: bool = True) -> None:
    """Python, NumPy, PyTorch ve CUDA icin seed'i sabitler."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        # Tekrarlanabilirlik icin; biraz yavaslatabilir.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    """DataLoader worker'lari icin seed (torch dokumantasyonundaki onerilen yontem)."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
