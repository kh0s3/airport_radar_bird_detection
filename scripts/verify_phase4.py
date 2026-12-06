"""Phase 4 check: reload the tuned CNN and both ResNet50 checkpoints and RECOMPUTE their
validation macro-F1 and Doppler-shifted worst-case drone F1 on the GPU.

Run from the project root:  .venv\\Scripts\\python scripts\\verify_phase4.py
"""
import csv
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import dataset_loader as dl  # noqa: E402
from src.config import FIGURES, METRICS, SAVED_MODELS, get_device  # noqa: E402
from src.engine import make_loader, shifted_eval  # noqa: E402
from src.models import count_parameters  # noqa: E402
from src.train import evaluate, load_model  # noqa: E402

ok = True


def check(name, got, logged, tol=0.005):
    global ok
    good = abs(got - logged) <= tol
    ok &= good
    print(f"  {'OK ' if good else 'BAD'} {name:<40} recomputed {got:.3f}   logged {logged:.3f}")


device = get_device()
print(f"Device: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}")
rows = list(csv.DictReader(open(METRICS / "tuning_results.csv", encoding="utf-8")))
tune = json.loads((METRICS / "tuning_results.json").read_text())
print(f"\n[1] Tuning log: {len(rows)} trials in tuning_results.csv, best = {tune['best_trial']} "
      f"{tune['best_cfg']['optimizer']} lr {tune['best_cfg']['lr']} dropout {tune['best_cfg']['dropout']} "
      f"batch {tune['best_cfg']['batch_size']}; search {tune['total_gpu_time_s'] / 60:.1f} GPU-min")
ok &= len(rows) == 8

data = dl.load_processed()
comp = {r["checkpoint"]: r for r in json.loads((METRICS / "model_comparison.json").read_text())}
for i, f in enumerate(("tuned_cnn.pth", "resnet50_frozen.pth", "resnet50_finetuned.pth"), start=2):
    model, ck = load_model(SAVED_MODELS / f, device)
    if ck["cfg"]["arch"] == "resnet50":
        model.set_trainable(tuple(ck["cfg"].get("blocks", ())))
    print(f"\n[{i}] {f}: {comp[f]['model']}, {count_parameters(model, False):,} params "
          f"({count_parameters(model):,} trainable in its stage), best epoch {ck['epoch']}")
    ev = evaluate(model, make_loader(dl.RadarSpectrogramDataset(data, "val", normalize=ck["norm"]), 64, False,
                                     workers=0), device)
    sh = shifted_eval(model, data, ck["norm"], device)
    check("val macro-F1", ev["macro_f1"], comp[f]["val_macro_f1"])
    check("worst shifted-drone F1 (-8..+8 m/s)", sh["worst_drone_f1"], comp[f]["worst_shift_drone_f1"])
    del model
    torch.cuda.empty_cache()

fig = FIGURES / "fig16_model_comparison.png"
print(f"\n[5] {fig.name}: {'found' if fig.exists() else 'MISSING'}")
ok &= fig.exists()
print("\nPHASE 4 VERIFIED: checkpoints reproduce the logged metrics." if ok else
      "\nMISMATCH: see BAD lines above.")
sys.exit(0 if ok else 1)
