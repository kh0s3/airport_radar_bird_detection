"""Shared inference core for the classroom demo (used by app_demo.py, export_samples.py and
the automated tests). Works from any working directory: it locates the project root from
this file's own path.

Pipeline (identical to src/evaluate.py):
    raw power (128 x 49) -> enhance_spectrogram (log / gamma / alpha) -> [Doppler roll | dual-bird merge]
    -> bicubic resize 224 x 224 -> 3 channels -> model-specific normalisation -> CNN
Decision: ResNet50 class, overridden by "unknown" when the kNN distance on S3 features exceeds tau.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

DEMO = Path(__file__).resolve().parent
ROOT = DEMO.parent
SAMPLES = DEMO / "samples"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from src import cv_preprocessing as cv  # noqa: E402
from src import dataset_loader as dl  # noqa: E402
from src.config import CLASSES, IMG_SIZE, SAVED_MODELS  # noqa: E402
from src.dataset_loader import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402

VEL_PER_ROW = float(np.abs(np.diff(dl.velocity_axis_ms())).mean())     # 0.258 m/s per Doppler bin
VELOCITY = dl.velocity_axis_ms()
TIME_MS = dl.time_axis_ms()
EXTENT = [TIME_MS[0], TIME_MS[-1], VELOCITY[-1], VELOCITY[0]]

MODEL_FILES = {
    "ResNet50 fine-tuned": "resnet50_finetuned.pth",       # primary classifier
    "Baseline CNN (S5_movers)": "baseline_cnn.pth",
    "S3 CNN (no Doppler augmentation)": "phase3/S3.pth",   # shows the hovering-drone shortcut
}
ACTIONS = {
    "bird": ("BIRD / FLOCK DETECTED", "Trigger acoustic bird cannons and runway strobe deterrents", "#f2a600", "#191919"),
    "drone": ("DRONE INCURSION DETECTED", "Alert airport perimeter security and the counter-UAS team", "#dc3c3d", "#ffffff"),
    "clutter": ("STATIC / TRASH CLUTTER", "Suppress false alarm: no deterrent action", "#0aac23", "#ffffff"),
    "unknown": ("UNKNOWN ANOMALY FLAGGED", "Unrecognised perimeter signature: dispatch visual / camera inspection",
                "#6a4ce2", "#ffffff"),
}


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_models() -> dict:
    """All checkpoints + the kNN unknown-object detector (call once; cache in the app)."""
    from src.train import load_model
    dev = device()
    out = {"device": dev, "models": {}}
    for name, f in MODEL_FILES.items():
        model, ck = load_model(SAVED_MODELS / f, dev)
        model.eval()
        out["models"][name] = (model, ck["norm"])
    knn = torch.load(SAVED_MODELS / "anomaly_knn.pt", map_location="cpu", weights_only=False)
    backbone, ck = load_model(SAVED_MODELS / knn["backbone"], dev)
    backbone.eval()
    bank = knn["bank"].float().to(dev)
    out["knn"] = {"backbone": backbone, "norm": ck["norm"], "bank": bank, "k": int(knn["k"]),
                  "threshold": float(knn["threshold"])}
    return out


# ---------------------------------------------------------------------------- preprocessing
def enhance(power: np.ndarray) -> np.ndarray:
    return cv.enhance_spectrogram(power.astype(np.float32))


def raw_db(power: np.ndarray) -> np.ndarray:
    return cv.minmax(10 * np.log10(np.maximum(power, 1e-12)))


def shift(img: np.ndarray, velocity_ms: float) -> np.ndarray:
    """Exact Doppler shift: circular roll of the frequency axis (positive = approaching faster)."""
    return cv.doppler_roll(img, int(round(velocity_ms / VEL_PER_ROW)))


def merge(img1: np.ndarray, img2: np.ndarray, doppler_ms: float, time_ms: float, alpha: float) -> np.ndarray:
    """Dual-bird merger with explicit parameters: I = alpha*I1 + (1-alpha)*shift(I2), rescaled."""
    frame_ms = float(np.mean(np.diff(TIME_MS)))
    img2s = cv.shift_image(img2, -doppler_ms / VEL_PER_ROW, time_ms / frame_ms)   # rows grow downwards
    m = cv.alpha_blend(img1, img2s, alpha)
    return m / max(float(m.max()), 1e-12)


def to_tensor(img: np.ndarray, norm) -> torch.Tensor:
    x = cv.to_three_channels(cv.resize_image(img, IMG_SIZE)).transpose(2, 0, 1)
    mean, std = (IMAGENET_MEAN, IMAGENET_STD) if norm == "imagenet" else norm
    x = (torch.from_numpy(np.ascontiguousarray(x)) - torch.tensor(mean).view(3, 1, 1)) / torch.tensor(std).view(3, 1, 1)
    return x.float()


# ---------------------------------------------------------------------------- inference
@torch.no_grad()
def predict(bundle: dict, imgs: list[np.ndarray], name: str = "ResNet50 fine-tuned") -> np.ndarray:
    """Class probabilities (n x 3) of one model for a list of enhanced spectrograms."""
    model, norm = bundle["models"][name]
    x = torch.stack([to_tensor(i, norm) for i in imgs]).to(bundle["device"])
    with torch.autocast("cuda", dtype=torch.float16, enabled=bundle["device"].type == "cuda"):
        logits = model(x)
    return torch.softmax(logits.float(), 1).cpu().numpy()


@torch.no_grad()
def knn_score(bundle: dict, img: np.ndarray) -> float:
    """1 - cosine similarity to the 10th nearest training feature of the S3 CNN."""
    k = bundle["knn"]
    x = to_tensor(img, k["norm"])[None].to(bundle["device"])
    with torch.autocast("cuda", dtype=torch.float16, enabled=bundle["device"].type == "cuda"):
        f = k["backbone"].embed(x)
    f = torch.nn.functional.normalize(f.float(), dim=1)
    return float(1 - (f @ k["bank"].T).topk(k["k"], dim=1).values[0, -1])


def decide(bundle: dict, img: np.ndarray) -> dict:
    p = predict(bundle, [img])[0]
    s = knn_score(bundle, img)
    tau = bundle["knn"]["threshold"]
    decision = "unknown" if s > tau else CLASSES[int(p.argmax())]
    return {"probs": dict(zip(CLASSES, map(float, p))), "knn_score": s, "threshold": tau, "decision": decision,
            "action": ACTIONS[decision]}


def shift_sweep(bundle: dict, img: np.ndarray, velocities=range(-8, 9)) -> dict:
    """Drone probability of each model when the sample is shifted to each radial speed."""
    imgs = [shift(img, v) for v in velocities]
    return {name: predict(bundle, imgs, name)[:, CLASSES.index("drone")] for name in MODEL_FILES}


# ---------------------------------------------------------------------------- samples
def list_samples() -> list[dict]:
    return json.loads((SAMPLES / "manifest.json").read_text(encoding="utf-8"))


def load_sample(file: str) -> dict:
    d = np.load(SAMPLES / file, allow_pickle=False)
    meta = json.loads(str(d["meta"]))
    return {"power": d["power"].astype(np.float32), **meta}
