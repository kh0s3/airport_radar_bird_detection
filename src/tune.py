"""Phase 4.1: hyperparameter tuning of the custom CNN by successive halving.

Search space (Lecture 04: learning rate, regularisation, optimiser, mini-batch size)
    learning rate   {1e-3, 3e-4, 1e-4}
    dropout         {0.2, 0.4}
    optimiser       Adam + L2 penalty 1e-4   vs   AdamW (decoupled weight decay 1e-2)
    batch size      {16, 32}
Design: the 8 trials form a full 2 x 2 x 2 factorial over (dropout, optimiser, batch size), so
the average effect of each factor can be read off; the learning rate is balanced across them
(3 / 3 / 2 trials). Budget (successive halving = random search with early stopping):
    round 1: every trial trains 6 epochs
    round 2: the best 3 RESUME (same weights, optimiser and scheduler) up to epoch 20,
             early stopping with patience 4
Selection score = mean(validation macro-F1, worst-case shifted-drone F1), so a trial cannot
win by re-learning the hovering-drone shortcut. Every run keeps the Doppler-shift
augmentation on moving targets only (bird, drone).

Usage:  .venv\\Scripts\\python -m src.tune
Outputs: outputs/metrics/tuning_results.{csv,json}, saved_models/tuned_cnn.pth,
         outputs/figures/fig17_tuning.png
"""
from __future__ import annotations

import csv
import json
import time

import numpy as np
import torch
from torch import nn

from src import dataset_loader as dl
from src.config import CLASSES, FIGURES, METRICS, SAVED_MODELS, SEED, get_device, set_seed
from src.engine import MOVING, Run, make_loader, shifted_eval
from src.models import DeepCNN, count_parameters
from src.train import FULL_AUG, class_weights

TRIALS = [
    dict(id="T1", lr=1e-3, dropout=0.2, optimizer="adam", batch_size=32),
    dict(id="T2", lr=3e-4, dropout=0.2, optimizer="adam", batch_size=16),
    dict(id="T3", lr=1e-4, dropout=0.2, optimizer="adamw", batch_size=32),
    dict(id="T4", lr=3e-4, dropout=0.2, optimizer="adamw", batch_size=16),
    dict(id="T5", lr=3e-4, dropout=0.4, optimizer="adam", batch_size=32),
    dict(id="T6", lr=1e-4, dropout=0.4, optimizer="adam", batch_size=16),
    dict(id="T7", lr=1e-3, dropout=0.4, optimizer="adamw", batch_size=32),
    dict(id="T8", lr=1e-3, dropout=0.4, optimizer="adamw", batch_size=16),
]
WEIGHT_DECAY = {"adam": 1e-4, "adamw": 1e-2}
ROUND1_EPOCHS, FINAL_EPOCHS, KEEP, PATIENCE = 6, 20, 3, 4


def make_optimizer(model, t):
    """Adam adds the L2 penalty to the gradient (then rescaled by Adam's adaptive denominator);
    AdamW applies the Lecture 04 shrink factor w <- (1 - eta*alpha) w directly ("decoupled")."""
    cls = torch.optim.Adam if t["optimizer"] == "adam" else torch.optim.AdamW
    return cls(model.parameters(), lr=t["lr"], weight_decay=WEIGHT_DECAY[t["optimizer"]])


def score(r: dict) -> float:
    return 0.5 * (r["val_macro_f1"] + r["worst_shift_drone_f1"])


def main() -> None:
    device = get_device()
    torch.backends.cudnn.benchmark = True
    data = dl.load_processed()
    norm = dl.zscore_stats(data)
    crit = nn.CrossEntropyLoss(weight=class_weights(data).to(device))
    val_ld = make_loader(dl.RadarSpectrogramDataset(data, "val", normalize=norm), 64, False, workers=0)

    def train_loader(bs, seed):
        ds = dl.RadarSpectrogramDataset(data, "train", train=True, normalize=norm, doppler_classes=MOVING,
                                        seed=seed, **FULL_AUG)
        return make_loader(ds, bs, True, workers=2, seed=seed)

    runs, rows, t_start = {}, {}, time.time()
    torch.cuda.reset_peak_memory_stats()

    def record(t, run, rnd):
        last = {k: v.detach().clone() for k, v in run.model.state_dict().items()}
        run.load_best()                                  # evaluate the best epoch ...
        sh = shifted_eval(run.model, data, norm, device)
        run.model.load_state_dict(last)                  # ... but resume round 2 from the last state
        rows[t["id"]] = {**{k: t[k] for k in ("id", "lr", "dropout", "optimizer", "batch_size")},
                         "weight_decay": WEIGHT_DECAY[t["optimizer"]], "round": rnd, "epochs_run": run.epoch,
                         "best_epoch": run.best["epoch"], "val_acc": run.best["acc"],
                         "val_macro_f1": run.best["macro_f1"], "worst_shift_drone_f1": sh["worst_drone_f1"],
                         "worst_shift_macro_f1": sh["worst_macro_f1"],
                         **{f"val_recall_{c}": run.best["recall"][c] for c in CLASSES},
                         "train_time_s": run.train_time, "sec_per_epoch": run.train_time / run.epoch}
        rows[t["id"]]["score"] = score(rows[t["id"]])
        r = rows[t["id"]]
        print(f"  -> {t['id']} round {rnd}: val F1 {r['val_macro_f1']:.3f}, worst shifted-drone F1 "
              f"{r['worst_shift_drone_f1']:.3f}, score {r['score']:.3f}", flush=True)

    # ---------------- round 1: all trials, 6 epochs
    for t in TRIALS:
        set_seed(SEED)
        model = DeepCNN(activation="relu", dropout=t["dropout"]).to(device)
        opt = make_optimizer(model, t)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
        run = Run(model, opt, crit, device, sched)
        print(f"\n=== {t['id']} lr={t['lr']:g} dropout={t['dropout']} {t['optimizer']} batch={t['batch_size']}",
              flush=True)
        run.fit(train_loader(t["batch_size"], SEED), val_ld, ROUND1_EPOCHS, PATIENCE, t["id"])
        record(t, run, 1)
        runs[t["id"]] = run
    round1 = {k: dict(v) for k, v in rows.items()}

    # ---------------- round 2: best 3 resume to 20 epochs
    keep = sorted(rows, key=lambda k: rows[k]["score"], reverse=True)[:KEEP]
    print(f"\nRound 2 (resume to epoch {FINAL_EPOCHS}): {keep}", flush=True)
    for tid in keep:
        t = next(x for x in TRIALS if x["id"] == tid)
        run = runs[tid]
        run.fit(train_loader(t["batch_size"], SEED + 1000), val_ld, FINAL_EPOCHS, PATIENCE, tid)
        record(t, run, 2)

    best_id = max(keep, key=lambda k: rows[k]["score"])
    best_t, best_run = next(x for x in TRIALS if x["id"] == best_id), runs[best_id]
    best_run.load_best()
    cfg = {"arch": "deep", "activation": "relu", "dropout": best_t["dropout"], "lr": best_t["lr"],
           "optimizer": best_t["optimizer"], "weight_decay": WEIGHT_DECAY[best_t["optimizer"]],
           "batch_size": best_t["batch_size"], "doppler_classes": MOVING}
    torch.save({"state_dict": best_run.model.state_dict(), "cfg": cfg, "aug": FULL_AUG, "classes": CLASSES,
                "norm": norm, "epoch": best_run.best["epoch"], "val_macro_f1": best_run.best["macro_f1"],
                "trial": best_id}, SAVED_MODELS / "tuned_cnn.pth")

    total = time.time() - t_start
    vram = torch.cuda.max_memory_allocated() / 2 ** 20 if device.type == "cuda" else 0
    # factor main effects on the round-1 (equal-budget) results
    effects = {}
    for f in ("lr", "dropout", "optimizer", "batch_size"):
        levels = sorted({t[f] for t in TRIALS}, key=str)
        effects[f] = {str(l): float(np.mean([round1[t["id"]]["score"] for t in TRIALS if t[f] == l])) for l in levels}
    out = {"design": "successive halving: 8 trials x 6 epochs, best 3 resumed to 20 epochs (patience 4)",
           "selection": "score = mean(val macro-F1, worst-case shifted-drone F1 over -8,-4,+4,+8 m/s)",
           "best_trial": best_id, "best_cfg": cfg, "params": count_parameters(best_run.model),
           "total_gpu_time_s": total, "peak_vram_mb": vram, "round1": round1, "final": rows,
           "round1_main_effects_on_score": effects,
           "best_history": best_run.history}
    METRICS.mkdir(parents=True, exist_ok=True)
    (METRICS / "tuning_results.json").write_text(json.dumps(out, indent=1))
    fields = list(next(iter(rows.values())).keys())
    with open(METRICS / "tuning_results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for k in sorted(rows):
            w.writerow({f: (f"{v:.4f}" if isinstance(v, float) else v) for f, v in rows[k].items()})
    print(f"\nBest trial {best_id}: {cfg}\n  val macro-F1 {rows[best_id]['val_macro_f1']:.3f}, worst shifted-drone F1 "
          f"{rows[best_id]['worst_shift_drone_f1']:.3f}; tuning took {total / 60:.1f} min, peak VRAM {vram:.0f} MB")
    print("Main effects (round-1 mean score):", json.dumps(effects))
    plot(out)


def final_retrain() -> None:
    """Retrain the winning configuration from scratch with the FULL budget used for the Phase 3
    baseline (30 epochs, patience 6), so tuned and baseline models are compared fairly."""
    device = get_device()
    torch.backends.cudnn.benchmark = True
    out = json.loads((METRICS / "tuning_results.json").read_text())
    t = next(x for x in TRIALS if x["id"] == out["best_trial"])
    data = dl.load_processed()
    norm = dl.zscore_stats(data)
    crit = nn.CrossEntropyLoss(weight=class_weights(data).to(device))
    val_ld = make_loader(dl.RadarSpectrogramDataset(data, "val", normalize=norm), 64, False, workers=0)
    ds = dl.RadarSpectrogramDataset(data, "train", train=True, normalize=norm, doppler_classes=MOVING, seed=SEED,
                                    **FULL_AUG)
    set_seed(SEED)
    model = DeepCNN(activation="relu", dropout=t["dropout"]).to(device)
    opt = make_optimizer(model, t)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
    torch.cuda.reset_peak_memory_stats()
    print(f"\n=== final retrain of {t['id']} with the full budget (30 epochs, patience 6)", flush=True)
    run = Run(model, opt, crit, device, sched).fit(make_loader(ds, t["batch_size"], True, workers=2, seed=SEED),
                                                   val_ld, 30, 6, t["id"] + "-full")
    run.load_best()
    sh = shifted_eval(model, data, norm, device)
    cfg = out["best_cfg"]
    torch.save({"state_dict": model.state_dict(), "cfg": cfg, "aug": FULL_AUG, "classes": CLASSES, "norm": norm,
                "epoch": run.best["epoch"], "val_macro_f1": run.best["macro_f1"], "trial": t["id"]},
               SAVED_MODELS / "tuned_cnn.pth")
    out["final_retrain"] = {"trial": t["id"], "epochs_run": run.epoch, "best_epoch": run.best["epoch"],
                            "val_acc": run.best["acc"], "val_macro_f1": run.best["macro_f1"],
                            "val_recall": run.best["recall"], "worst_shift_drone_f1": sh["worst_drone_f1"],
                            "worst_shift_macro_f1": sh["worst_macro_f1"], "train_time_s": run.train_time,
                            "peak_vram_mb": torch.cuda.max_memory_allocated() / 2 ** 20, "history": run.history}
    (METRICS / "tuning_results.json").write_text(json.dumps(out, indent=1))
    r = out["final_retrain"]
    print(f"Final {t['id']}: val macro-F1 {r['val_macro_f1']:.3f} (epoch {r['best_epoch']}), worst shifted-drone F1 "
          f"{r['worst_shift_drone_f1']:.3f}, {r['train_time_s'] / 60:.1f} min -> saved_models/tuned_cnn.pth", flush=True)


def plot(out: dict) -> None:
    from src.plot_style import INK_2, apply_style, plt
    apply_style()
    r1, fin = out["round1"], out["final"]
    ids = [t["id"] for t in TRIALS]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    x = np.arange(len(ids))
    ax.bar(x - 0.2, [r1[i]["val_macro_f1"] for i in ids], 0.38, color="#84b9f3", label="val macro-F1 (round 1)")
    ax.bar(x + 0.2, [r1[i]["worst_shift_drone_f1"] for i in ids], 0.38, color="#1757ac",
           label="worst shifted-drone F1 (round 1)")
    for i in ids:
        if fin[i]["round"] == 2:
            k = ids.index(i)
            ax.plot([k - 0.2, k + 0.2], [fin[i]["val_macro_f1"], fin[i]["worst_shift_drone_f1"]], "D", color="#f47230",
                    ms=7, label="after round 2" if k == min(ids.index(j) for j in ids if fin[j]["round"] == 2) else None)
    labels = [f"{t['id']}\nlr {t['lr']:g}\nd {t['dropout']}\n{t['optimizer']}\nbs {t['batch_size']}" for t in TRIALS]
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylim(0.4, 1.0)
    ax.set_ylabel("F1")
    ax.grid(axis="y")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title(f"Successive halving: 8 trials x {ROUND1_EPOCHS} epochs, best {KEEP} resumed to {FINAL_EPOCHS} "
                 f"(best = {out['best_trial']})", fontsize=10)
    ax = axes[1]
    eff = out["round1_main_effects_on_score"]
    names, vals = [], []
    for f, lv in eff.items():
        for l, v in lv.items():
            names.append(f"{f} = {l}")
            vals.append(v)
    ax.barh(range(len(vals)), vals, color="#257de0", height=0.6)
    for k, v in enumerate(vals):
        ax.text(v + 0.002, k, f"{v:.3f}", va="center", fontsize=8, color=INK_2)
    ax.set_yticks(range(len(vals)), names, fontsize=8)
    ax.set_xlim(min(vals) - 0.05, max(vals) + 0.03)
    ax.invert_yaxis()
    ax.set_xlabel("mean round-1 score")
    ax.set_title("Main effect of each hyperparameter level", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig17_tuning.png")
    plt.close(fig)


if __name__ == "__main__":
    import sys
    if "--final-only" in sys.argv:
        final_retrain()
    else:
        main()
        final_retrain()
