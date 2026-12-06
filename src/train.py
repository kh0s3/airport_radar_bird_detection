"""Phase 3: train the step-by-step custom CNN experiments on the GPU.

Usage (from the project root):
    .venv\\Scripts\\python -m src.train --exp all            # every step S1 ... S5 + ablation
    .venv\\Scripts\\python -m src.train --exp S1 S2           # selected steps
    .venv\\Scripts\\python -m src.train --diagnostic-only     # Doppler-shift check on saved models

Everything is selected on the VALIDATION split; the test split is kept for Phase 5.
Outputs: outputs/metrics/phase3/*.json, outputs/figures/fig12-fig13, saved_models/baseline_cnn.pth
"""
from __future__ import annotations

import argparse
import json
import shutil
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src import dataset_loader as dl
from src.config import CLASSES, FIGURES, METRICS, SAVED_MODELS, SEED, get_device, set_seed
from src.models import build_cnn, count_parameters

OUT = METRICS / "phase3"
CKPT = SAVED_MODELS / "phase3"
NO_AUG = dict(p_doppler=0.0, p_affine=0.0, p_merge=0.0, p_wingbeat=0.0, p_clutter=0.0)
FULL_AUG = dict(p_doppler=0.5, p_affine=0.5, p_merge=0.25, p_wingbeat=0.3, p_clutter=0.3)

# One idea changes per step. lr / batch size / epochs are fixed here and tuned in Phase 4.
EXPERIMENTS = {
    "S1":  dict(arch="baseline", desc="2 conv blocks + FC, default init, no BN", aug=NO_AUG),
    "S2":  dict(arch="baseline", batchnorm=True, init="he", desc="S1 + He init + BatchNorm", aug=NO_AUG),
    "S3":  dict(arch="deep", activation="relu", desc="4 conv blocks + GAP, ReLU", aug=NO_AUG),
    "S4_leakyrelu": dict(arch="deep", activation="leakyrelu", desc="S3 with LeakyReLU", aug=NO_AUG),
    "S4_elu":  dict(arch="deep", activation="elu", desc="S3 with ELU", aug=NO_AUG),
    "S4_gelu": dict(arch="deep", activation="gelu", desc="S3 with GELU", aug=NO_AUG),
    "S5a": dict(arch="deep", activation="best", dropout=0.3, weight_decay=1e-4,
                desc="best activation + Dropout 0.3 + L2 weight decay", aug=NO_AUG),
    "S5":  dict(arch="deep", activation="best", dropout=0.3, weight_decay=1e-4, epochs=30,
                desc="S5a + full augmentation incl. Doppler shift (FINAL baseline)", aug=FULL_AUG),
    "S5_movers": dict(arch="deep", activation="best", dropout=0.3, weight_decay=1e-4, epochs=30,
                      desc="S5 with Doppler shift only for moving targets (bird, drone), not static clutter",
                      aug=FULL_AUG, doppler_classes=["bird", "drone"]),
    "S5_noshift": dict(arch="deep", activation="best", dropout=0.3, weight_decay=1e-4, epochs=30,
                       desc="ablation: S5 without the Doppler-shift augmentation",
                       aug={**FULL_AUG, "p_doppler": 0.0}),
}
DEFAULTS = dict(lr=1e-3, batch_size=32, epochs=20, patience=6, weight_decay=0.0, dropout=0.0)
VEL_PER_ROW = float(np.abs(np.diff(dl.velocity_axis_ms())).mean())        # 0.258 m/s per Doppler bin


# ---------------------------------------------------------------------------------------
def class_weights(data: dict) -> torch.Tensor:
    """w_c = N / (K * N_c): rarer classes weigh more in the cross-entropy."""
    y = data["cls"][data["split"] == "train"]
    counts = np.array([(y == c).sum() for c in CLASSES], dtype=float)
    return torch.tensor(counts.sum() / (len(CLASSES) * counts), dtype=torch.float32)


def macro_f1(cm: np.ndarray) -> float:
    tp = np.diag(cm).astype(float)
    prec = tp / np.maximum(cm.sum(0), 1)
    rec = tp / np.maximum(cm.sum(1), 1)
    return float(np.mean(2 * prec * rec / np.maximum(prec + rec, 1e-12)))


@torch.no_grad()
def evaluate(model, loader, device, criterion=None) -> dict:
    """Loss, accuracy, macro-F1, confusion matrix and softmax probabilities on a loader."""
    model.eval()
    probs, ys, loss_sum, n = [], [], 0.0, 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(x)
        if criterion is not None and (y >= 0).all():
            loss_sum += criterion(logits.float(), y).item() * len(y)
        n += len(y)
        probs.append(torch.softmax(logits.float(), 1).cpu())
        ys.append(y.cpu())
    p = torch.cat(probs).numpy()
    y = torch.cat(ys).numpy()
    out = {"probs": p, "y": y}
    if (y >= 0).all():
        pred = p.argmax(1)
        cm = np.zeros((len(CLASSES), len(CLASSES)), int)
        np.add.at(cm, (y, pred), 1)
        out.update(loss=loss_sum / max(n, 1), acc=float((pred == y).mean()), macro_f1=macro_f1(cm),
                   cm=cm.tolist(), recall={c: float(cm[i, i] / max(cm[i].sum(), 1)) for i, c in enumerate(CLASSES)})
    return out


def make_loader(ds, batch_size, shuffle):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0, pin_memory=True,
                      drop_last=shuffle)


def train_one(name: str, cfg: dict, data: dict, norm, device, best_activation: str | None = None) -> dict:
    cfg = {**DEFAULTS, **cfg}
    if cfg.get("activation") == "best":
        cfg["activation"] = best_activation or "relu"
    set_seed(SEED)
    train_ds = dl.RadarSpectrogramDataset(data, "train", train=True, normalize=norm,
                                          doppler_classes=cfg.get("doppler_classes"), **cfg["aug"])
    val_ds = dl.RadarSpectrogramDataset(data, "val", normalize=norm)
    train_ld = make_loader(train_ds, cfg["batch_size"], True)
    val_ld = make_loader(val_ds, 64, False)

    model = build_cnn(cfg).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights(data).to(device))
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    torch.cuda.reset_peak_memory_stats()

    hist, best, bad, t0 = [], {"macro_f1": -1}, 0, time.time()
    n_params = count_parameters(model)
    print(f"\n=== {name}: {cfg['desc']}  ({n_params:,} params, activation={cfg.get('activation')})", flush=True)
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        te = time.time()
        loss_sum, correct, n = 0.0, 0, 0
        for x, y in train_ld:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()          # mixed precision: scaled fp16 gradients
            scaler.step(opt)
            scaler.update()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
        v = evaluate(model, val_ld, device, criterion)
        sched.step(v["macro_f1"])
        row = dict(epoch=epoch, train_loss=loss_sum / n, train_acc=correct / n, val_loss=v["loss"],
                   val_acc=v["acc"], val_macro_f1=v["macro_f1"], lr=opt.param_groups[0]["lr"],
                   epoch_s=time.time() - te)
        hist.append(row)
        print(f"  ep {epoch:2d}  train {row['train_loss']:.3f}/{row['train_acc']:.3f}  "
              f"val {row['val_loss']:.3f}/{row['val_acc']:.3f}  F1 {row['val_macro_f1']:.3f}  "
              f"{row['epoch_s']:.0f}s", flush=True)
        if v["macro_f1"] > best["macro_f1"] + 1e-4:
            best = {**v, "epoch": epoch}
            bad = 0
            CKPT.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "cfg": {k: v_ for k, v_ in cfg.items() if k != "aug"},
                        "aug": cfg["aug"], "classes": CLASSES, "norm": norm, "epoch": epoch,
                        "val_macro_f1": v["macro_f1"]}, CKPT / f"{name}.pth")
        else:
            bad += 1
            if bad >= cfg["patience"]:          # early stopping (Lecture 04 stopping criteria)
                print(f"  early stop: no val macro-F1 gain for {bad} epochs", flush=True)
                break
    res = {"name": name, "desc": cfg["desc"], "activation": cfg.get("activation"), "params": n_params,
           "cfg": {k: v_ for k, v_ in cfg.items() if k != "aug"}, "aug": cfg["aug"], "history": hist,
           "best_epoch": best["epoch"], "val_acc": best["acc"], "val_macro_f1": best["macro_f1"],
           "val_loss": best["loss"], "val_recall": best["recall"], "val_cm": best["cm"],
           "train_time_s": time.time() - t0, "sec_per_epoch": float(np.mean([h["epoch_s"] for h in hist])),
           "peak_vram_mb": torch.cuda.max_memory_allocated() / 2 ** 20 if device.type == "cuda" else 0}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(res, indent=1))
    print(f"  best epoch {res['best_epoch']}: val acc {res['val_acc']:.3f}, macro-F1 {res['val_macro_f1']:.3f}, "
          f"{res['train_time_s'] / 60:.1f} min, peak VRAM {res['peak_vram_mb']:.0f} MB", flush=True)
    return res


def load_model(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build_cnn(ck["cfg"]).to(device)
    model.load_state_dict(ck["state_dict"])
    return model, ck


FINAL_CANDIDATES = ("S3", "S5a", "S5", "S5_movers", "S5_noshift")


def doppler_diagnostic(data: dict, device, names=FINAL_CANDIDATES,
                       shifts_ms=(-8, -6, -4, -2, 0, 2, 4, 6, 8)) -> dict:
    """Shift ONLY the validation drones by a fixed radial speed and measure drone recall.

    A model that learned "drone = energy at 0 m/s" loses drones as soon as they move; a
    model that learned the rotor micro-Doppler keeps recognising them.
    """
    res = {}
    for name in names:
        path = CKPT / f"{name}.pth"
        if not path.exists():
            continue
        model, ck = load_model(path, device)
        res[name] = {}
        for v in shifts_ms:
            rows = int(round(v / VEL_PER_ROW))
            out = {}
            for scope, classes in (("drones_only", ["drone"]), ("all_classes", None)):
                ds = dl.RadarSpectrogramDataset(data, "val", normalize=ck["norm"], eval_shift_rows=rows,
                                                eval_shift_classes=classes)
                ev = evaluate(model, make_loader(ds, 64, False), device)
                out[scope] = {"drone_recall": ev["recall"]["drone"], "acc": ev["acc"], "macro_f1": ev["macro_f1"],
                              "recall": ev["recall"]}
            res[name][str(v)] = out
            print(f"  {name:<11} shift {v:+d} m/s ({rows:+d} rows): drone recall "
                  f"{out['drones_only']['drone_recall']:.3f} | all shifted: acc {out['all_classes']['acc']:.3f}",
                  flush=True)
    (OUT / "doppler_diagnostic.json").write_text(json.dumps(res, indent=1))
    return res


# ---------------------------------------------------------------------------------------
def plot_results(results: dict, diag: dict) -> None:
    from src.plot_style import CLASS_COLORS, INK_2, apply_style, plt
    apply_style()
    order = [k for k in EXPERIMENTS if k in results]
    # fig12: learning curves (one small multiple per step)
    fig, axes = plt.subplots(2, len(order), figsize=(2.6 * len(order), 5.2), sharey="row")
    for j, name in enumerate(order):
        h = results[name]["history"]
        ep = [r["epoch"] for r in h]
        for row, (tk, vk, lab) in enumerate((("train_loss", "val_loss", "loss"), ("train_acc", "val_acc", "accuracy"))):
            ax = axes[row, j]
            ax.plot(ep, [r[tk] for r in h], color="#84b9f3", lw=2, label="train")
            ax.plot(ep, [r[vk] for r in h], color="#0e3d7e", lw=2, label="validation")
            ax.axvline(results[name]["best_epoch"], color=INK_2, lw=0.8, ls=":")
            ax.grid(axis="y")
            if row == 0:
                ax.set_title(name, fontsize=9)
            else:
                ax.set_xlabel("epoch")
            if j == 0:
                ax.set_ylabel(lab)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Phase 3 learning curves (dotted line = best epoch by validation macro-F1)", y=1.01)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig12_phase3_learning_curves.png")
    plt.close(fig)

    # fig13: Doppler-shift diagnostic
    if diag:
        fig, ax = plt.subplots(figsize=(7.5, 4))
        styles = {"S3": ("#00b894", ":", "S3: no regularisation, no augmentation"),
                  "S5a": ("#6a4ce2", ":", "S5a: dropout + L2, no augmentation"),
                  "S5": ("#f47230", "-", "S5: Doppler shift on all classes"),
                  "S5_movers": ("#257de0", "-", "S5_movers: Doppler shift on bird + drone only"),
                  "S5_noshift": ("#8a8a8a", "--", "S5_noshift: no Doppler shift (ablation)")}
        for name, r in diag.items():
            xs = sorted(int(k) for k in r)
            c, ls, lab = styles.get(name, ("#257de0", "-", name))
            ax.plot(xs, [r[str(x)]["drones_only"]["drone_recall"] for x in xs], color=c, ls=ls, lw=2,
                    marker="o", ms=6, label=lab)
        ax.set_xlabel("radial speed added to validation drones (m/s)")
        ax.set_ylabel("drone recall")
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y")
        ax.legend(loc="lower center")
        ax.set_title("Hovering-drone shortcut test: are moving drones still recognised?")
        fig.tight_layout()
        fig.savefig(FIGURES / "fig13_doppler_shift_diagnostic.png")
        plt.close(fig)


def load_results() -> dict:
    return {p.stem: json.loads(p.read_text()) for p in OUT.glob("S*.json")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="+", default=["all"])
    ap.add_argument("--diagnostic-only", action="store_true")
    args = ap.parse_args()
    device = get_device()
    torch.backends.cudnn.benchmark = True
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    data = dl.load_processed()
    norm = dl.zscore_stats(data)
    print(f"z-score normalisation from training images: mean {norm[0][0]:.4f}, std {norm[1][0]:.4f}")

    results = load_results()
    if not args.diagnostic_only:
        names = list(EXPERIMENTS) if args.exp == ["all"] else args.exp
        for name in names:
            s4 = {k: v for k, v in results.items() if k == "S3" or k.startswith("S4_")}
            best_act = max(s4.values(), key=lambda r: r["val_macro_f1"])["activation"] if s4 else None
            results[name] = train_one(name, EXPERIMENTS[name], data, norm, device, best_act)
    diag = doppler_diagnostic(data, device)
    plot_results(results, diag)

    # Final baseline = the S5 variant with the best ROBUST macro-F1: the validation macro-F1
    # averaged over every Doppler shift of the diagnostic (all classes shifted), so a model
    # that only works for hovering drones cannot win.
    robust = {n: float(np.mean([v["all_classes"]["macro_f1"] for v in r.values()])) for n, r in diag.items()}
    for n, v in robust.items():
        if n in results:
            results[n]["robust_macro_f1"] = v
            results[n]["worst_drone_recall_shifted"] = float(min(x["drones_only"]["drone_recall"]
                                                                 for x in diag[n].values()))
    if robust:
        final = max(robust, key=robust.get)
        shutil.copy(CKPT / f"{final}.pth", SAVED_MODELS / "baseline_cnn.pth")
        (OUT / "final_choice.json").write_text(json.dumps({"final": final, "robust_macro_f1": robust}, indent=1))
        print("\nFinal baseline -> saved_models/baseline_cnn.pth"
              f" = {final} (robust macro-F1 {robust[final]:.3f}); "
              f"candidates {robust}")
    summary = [{k: r[k] for k in ("name", "desc", "activation", "params", "best_epoch", "val_acc", "val_macro_f1",
                                  "val_loss", "val_recall", "train_time_s", "sec_per_epoch", "peak_vram_mb")}
                | {k: r[k] for k in ("robust_macro_f1", "worst_drone_recall_shifted") if k in r}
               for r in (results[k] for k in EXPERIMENTS if k in results)]
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print("\nStep | val acc | val macro-F1 | params | min | peak VRAM MB")
    for r in summary:
        print(f"{r['name']:<13}| {r['val_acc']:.3f} | {r['val_macro_f1']:.3f} | {r['params']:,} | "
              f"{r['train_time_s'] / 60:.1f} | {r['peak_vram_mb']:.0f}")


if __name__ == "__main__":
    main()
