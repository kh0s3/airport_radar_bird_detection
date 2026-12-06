"""Phase 5 check: the submission notebook is fully executed without errors, and the held-out
test metrics recomputed from the checkpoints match outputs/metrics/test_evaluation.json.

Run from the project root:  .venv\\Scripts\\python scripts\\verify_phase5.py
"""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import dataset_loader as dl  # noqa: E402
from src.config import METRICS, SAVED_MODELS, get_device  # noqa: E402
from src.evaluate import MODELS, deterministic, model_report, two_stage  # noqa: E402
from src.train import load_model  # noqa: E402

ok = True


def check(name, got, logged, tol=1e-6):
    global ok
    good = abs(got - logged) <= tol
    ok &= good
    print(f"  {'OK ' if good else 'BAD'} {name:<44} recomputed {got:.4f}   logged {logged:.4f}")


# 1. Notebook
nb = json.loads((ROOT / "MIAI504_Radar_Project.ipynb").read_text(encoding="utf-8"))
codes = [c for c in nb["cells"] if c["cell_type"] == "code"]
errors = [i for i, c in enumerate(codes) if any(o.get("output_type") == "error" for o in c["outputs"])]
unrun = [i for i, c in enumerate(codes) if c.get("execution_count") is None]
images = sum("image/png" in o.get("data", {}) for c in codes for o in c["outputs"])
headings = [l for c in nb["cells"] if c["cell_type"] == "markdown" for l in "".join(c["source"]).splitlines()
            if l.startswith("## ")]
print(f"[1] MIAI504_Radar_Project.ipynb: {len(nb['cells'])} cells ({len(codes)} code), {images} embedded figures, "
      f"errors in {errors or 'no'} cells, unexecuted: {unrun or 'none'}")
for h in headings:
    print("     " + h)
ok &= not errors and not unrun

# 2. Test metrics, recomputed
device = get_device()
deterministic()
data = dl.load_processed()
logged = json.loads((METRICS / "test_evaluation.json").read_text())
print(f"\n[2] Held-out test split: {logged['test_samples']} spectrograms + {logged['anomaly_samples']} unseen humans")
raw = None
for name, f in MODELS:
    model, ck = load_model(SAVED_MODELS / f, device)
    r = model_report(model, ck, data, device)
    L = logged["models"][name]
    print(f"  {name}")
    for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "worst_shift_drone_f1"):
        check(k, r[k], L[k])
    if name == "ResNet50 fine-tuned":
        raw = (r["_probs"], r["_y"])
    del model
    torch.cuda.empty_cache()

# 3. Two-stage pipeline
ts = two_stage(data, device, *raw)
L = logged["two_stage_pipeline"]
print("  Two-stage pipeline (ResNet50 + kNN unknown gate)")
for k in ("unknown_detection_rate", "false_unknown_rate_test_known", "known_accuracy_after_gate", "four_way_accuracy"):
    check(k, ts[k], L[k])

print("\nPHASE 5 VERIFIED: notebook executed cleanly and all test metrics reproduce exactly." if ok else
      "\nMISMATCH: see BAD lines above.")
sys.exit(0 if ok else 1)
