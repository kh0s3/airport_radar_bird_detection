"""Phase 3 check: reload every saved model and RECOMPUTE its headline metrics on the GPU.

Run from the project root:  .venv\\Scripts\\python scripts\\verify_phase3.py
Compares the recomputed numbers with the logged ones in outputs/metrics/phase3/.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import dataset_loader as dl  # noqa: E402
from src.config import CLASSES, METRICS, SAVED_MODELS, get_device  # noqa: E402
from src.models import ConvAutoencoder, count_parameters  # noqa: E402
from src.train import evaluate, load_model, make_loader  # noqa: E402
from src.train_autoencoder import cnn_outputs, knn_score, recon_error, tensors  # noqa: E402

M = METRICS / "phase3"
ok = True


def check(name, got, logged, tol=0.005):
    global ok
    good = abs(got - logged) <= tol
    ok &= good
    print(f"  {'OK ' if good else 'BAD'} {name:<34} recomputed {got:.3f}   logged {logged:.3f}")


device = get_device()
print(f"Device: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}")
for f in ("baseline_cnn.pth", "anomaly_ae.pth", "anomaly_knn.pt", "phase3/S3.pth"):
    p = SAVED_MODELS / f
    print(f"  {'found  ' if p.exists() else 'MISSING'} saved_models/{f}  ({p.stat().st_size / 1e6:.1f} MB)" if p.exists()
          else f"  MISSING saved_models/{f}")
data = dl.load_processed()

# 1. Final baseline CNN on the validation split
final = json.loads((M / "final_choice.json").read_text())["final"]
logged = {r["name"]: r for r in json.loads((M / "summary.json").read_text())}[final]
model, ck = load_model(SAVED_MODELS / "baseline_cnn.pth", device)
print(f"\n[1] baseline_cnn.pth = {final}: {count_parameters(model):,} params, activation {ck['cfg'].get('activation')}, "
      f"best epoch {ck['epoch']}")
torch.cuda.reset_peak_memory_stats()
t = time.time()
ev = evaluate(model, make_loader(dl.RadarSpectrogramDataset(data, "val", normalize=ck["norm"]), 64, False), device)
print(f"  validation inference: {len(ev['y'])} spectrograms in {time.time() - t:.1f} s, "
      f"peak VRAM {torch.cuda.max_memory_allocated() / 2 ** 20:.0f} MB")
check("val accuracy", ev["acc"], logged["val_acc"])
check("val macro-F1", ev["macro_f1"], logged["val_macro_f1"])
for c in CLASSES:
    check(f"val recall {c}", ev["recall"][c], logged["val_recall"][c])
print("  confusion matrix (rows = true bird/drone/clutter):", ev["cm"])
diag = json.loads((M / "doppler_diagnostic.json").read_text())[final]
print(f"  Doppler diagnostic (logged): drone recall at -8/0/+8 m/s = "
      f"{diag['-8']['drones_only']['drone_recall']:.3f} / {diag['0']['drones_only']['drone_recall']:.3f} / "
      f"{diag['8']['drones_only']['drone_recall']:.3f}")

# 2. Unknown-object detectors on validation known classes vs the 720 unseen humans
an = json.loads((M / "anomaly.json").read_text())["scores"]
print("\n[2] Unknown-object detection (validation known classes vs 720 humans)")
knn = torch.load(SAVED_MODELS / "anomaly_knn.pt", weights_only=False)
feats = cnn_outputs(data, SAVED_MODELS / knn["backbone"], device, ("val", "anomaly"))
bank = knn["bank"].float().numpy()
s_va = knn_score(feats["val"]["feat"], bank, knn["k"], device)
s_an = knn_score(feats["anomaly"]["feat"], bank, knn["k"], device)
y = np.r_[np.zeros(len(s_va)), np.ones(len(s_an))]
key = [k for k in an if k.startswith("feature kNN")][0]
check("kNN AUROC", roc_auc_score(y, np.r_[s_va, s_an]), an[key]["auroc"])
check("kNN detection rate @ threshold", float((s_an > knn["threshold"]).mean()), an[key]["detection_rate"])
check("kNN false-alarm rate (val)", float((s_va > knn["threshold"]).mean()), an[key]["false_alarm_rate_val"])

ae_ck = torch.load(SAVED_MODELS / "anomaly_ae.pth", weights_only=False)
ae = ConvAutoencoder().to(device)
ae.load_state_dict(ae_ck["state_dict"])
normal = np.isin(data["cls"], CLASSES)
e_va = recon_error(ae, tensors(data, normal & (data["split"] == "val"), device))
e_an = recon_error(ae, tensors(data, data["split"] == "anomaly", device))
check("autoencoder AUROC", roc_auc_score(y, np.r_[e_va, e_an]), an["autoencoder (reconstruction MSE)"]["auroc"])

print("\nPHASE 3 VERIFIED: all recomputed metrics match the logs." if ok else
      "\nMISMATCH: some recomputed metrics differ from the logs (see BAD lines).")
sys.exit(0 if ok else 1)
