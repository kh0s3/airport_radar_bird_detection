"""Phase 4.4: compare the four candidate classifiers on the validation split.

Every model is re-evaluated here with the same code: validation accuracy / macro-F1 /
per-class recall, worst-case scores with validation drones shifted to -8, -4, +4, +8 m/s,
parameters, training time, peak training VRAM and GPU inference speed.

Usage:  .venv\\Scripts\\python -m src.compare_models
Outputs: outputs/metrics/model_comparison.{json,csv}, outputs/figures/fig16_model_comparison.png
"""
from __future__ import annotations

import csv
import json
import time

import numpy as np
import torch

from src import dataset_loader as dl
from src.config import CLASSES, FIGURES, METRICS, SAVED_MODELS, get_device
from src.engine import make_loader, shifted_eval
from src.models import count_parameters
from src.train import evaluate, load_model

MODELS = [
    ("Baseline CNN (S5_movers)", "baseline_cnn.pth"),
    ("Tuned custom CNN", "tuned_cnn.pth"),
    ("ResNet50 frozen (Stage A)", "resnet50_frozen.pth"),
    ("ResNet50 fine-tuned (Stage B)", "resnet50_finetuned.pth"),
]


def training_cost() -> dict:
    p3 = {r["name"]: r for r in json.loads((METRICS / "phase3" / "summary.json").read_text())}["S5_movers"]
    tune = json.loads((METRICS / "tuning_results.json").read_text())
    tr = json.loads((METRICS / "transfer_results.json").read_text())
    best = tune["final"][tune["best_trial"]]
    return {
        "Baseline CNN (S5_movers)": {"train_min": p3["train_time_s"] / 60, "peak_vram_mb": p3["peak_vram_mb"],
                                     "trainable": None},
        "Tuned custom CNN": {"train_min": tune.get("final_retrain", best)["train_time_s"] / 60,
                             "peak_vram_mb": tune.get("final_retrain", tune)["peak_vram_mb"],
                             "trainable": None, "search_total_min": tune["total_gpu_time_s"] / 60},
        "ResNet50 frozen (Stage A)": {"train_min": tr["stage_a"]["train_time_s"] / 60,
                                      "peak_vram_mb": tr["stage_a"]["peak_vram_mb"],
                                      "trainable": tr["stage_a"]["trainable_params"]},
        "ResNet50 fine-tuned (Stage B)": {"train_min": (tr["stage_a"]["train_time_s"] + tr["stage_b"]["train_time_s"]) / 60,
                                          "peak_vram_mb": tr["stage_b"]["peak_vram_mb"],
                                          "trainable": tr["stage_b"]["trainable_params"]},
    }


def main() -> None:
    device = get_device()
    torch.backends.cudnn.benchmark = True
    data = dl.load_processed()
    cost = training_cost()
    rows = []
    for name, f in MODELS:
        model, ck = load_model(SAVED_MODELS / f, device)
        ds = dl.RadarSpectrogramDataset(data, "val", normalize=ck["norm"])
        evaluate(model, make_loader(ds, 64, False, workers=0), device)               # warm-up (cuDNN autotune)
        torch.cuda.synchronize()
        t = time.time()
        ev = evaluate(model, make_loader(ds, 64, False, workers=0), device)
        torch.cuda.synchronize()
        sec = time.time() - t
        sh = shifted_eval(model, data, ck["norm"], device)
        total = count_parameters(model, trainable_only=False)
        c = cost[name]
        rows.append({"model": name, "checkpoint": f, "val_acc": ev["acc"], "val_macro_f1": ev["macro_f1"],
                     **{f"val_recall_{k}": v for k, v in ev["recall"].items()},
                     "worst_shift_macro_f1": sh["worst_macro_f1"], "worst_shift_drone_f1": sh["worst_drone_f1"],
                     "params_total": total, "params_trainable": c["trainable"] or total,
                     "train_min": c["train_min"], "peak_train_vram_mb": c["peak_vram_mb"],
                     "val_pass_ms_per_image": 1000 * sec / len(ds), "confusion_matrix": ev["cm"],
                     "shifted": sh["per_shift"]})
        r = rows[-1]
        print(f"{name:<32} val F1 {r['val_macro_f1']:.3f}  worst shifted F1 {r['worst_shift_macro_f1']:.3f}  "
              f"worst shifted-drone F1 {r['worst_shift_drone_f1']:.3f}  {r['val_pass_ms_per_image']:.2f} ms/img",
              flush=True)
        del model
        torch.cuda.empty_cache()
    (METRICS / "model_comparison.json").write_text(json.dumps(rows, indent=1))
    keys = [k for k in rows[0] if k not in ("confusion_matrix", "shifted")]
    with open(METRICS / "model_comparison.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{r[k]:.4f}" if isinstance(r[k], float) else r[k]) for k in keys})
    plot(rows)


def plot(rows) -> None:
    from src.plot_style import INK_2, apply_style, plt
    apply_style()
    metrics = [("val_macro_f1", "validation macro-F1", "#9dc8f7"),
               ("worst_shift_macro_f1", "worst-case macro-F1, drones shifted", "#338ced"),
               ("worst_shift_drone_f1", "worst-case drone F1, drones shifted", "#0e3d7e")]
    fig, ax = plt.subplots(figsize=(12, 4.8))
    x = np.arange(len(rows))
    w = 0.26
    for j, (k, lab, col) in enumerate(metrics):
        vals = [r[k] for r in rows]
        bars = ax.bar(x + (j - 1) * w, vals, w * 0.92, color=col, label=lab)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.3f}", ha="center", va="bottom", fontsize=8,
                    color=INK_2)
    names = [f"{r['model']}\n{r['params_trainable'] / 1e6:.2f}M trainable / {r['params_total'] / 1e6:.1f}M" for r in rows]
    ax.set_xticks(x, names, fontsize=9)
    lo = min(r[k] for r in rows for k, *_ in metrics)
    ax.set_ylim(max(0, lo - 0.1), 1.0)
    ax.set_ylabel("F1 on the validation split")
    ax.grid(axis="y")
    ax.legend(loc="upper left", fontsize=8, ncols=3)
    ax.set_title("Model comparison: standard vs Doppler-shifted worst case (drones at -8 ... +8 m/s)")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig16_model_comparison.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
