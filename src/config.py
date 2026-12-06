"""Shared paths, class names and reproducibility settings for the whole project."""
from pathlib import Path
import random

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_SYNTHETIC = ROOT / "data" / "synthetic"
OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"
HISTOGRAMS = OUTPUTS / "histograms"
METRICS = OUTPUTS / "metrics"
SAVED_MODELS = ROOT / "saved_models"

# Known (closed-set) classes the classifier is trained on.
# "clutter" covers wind-blown trash / ground clutter seen during training;
# truly unseen debris is flagged separately by the anomaly autoencoder.
CLASSES = ["bird", "drone", "clutter"]

IMG_SIZE = 224          # network input: 224 x 224 x 3
SEED = 42


def set_seed(seed: int = SEED) -> None:
    """Fix every random generator so runs are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device():
    """Return the CUDA device; the project is meant to train on the RTX 3050."""
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
