"""Phase 3: unknown-object ("else") detection.

1. Convolutional autoencoder (AE), trained ONLY on known classes (bird, drone, clutter;
   training split) with MSE. Anomaly score = reconstruction error
       e(x) = mean_ij (x_ij - x_hat_ij)^2
2. Two further scores for comparison, both from CNNs trained in src/train.py:
   * softmax confidence of the final classifier:  s(x) = 1 - max_c p_c(x)
   * feature-space distance (S3 CNN, 256-d global-average-pooled features, L2-normalised):
       kNN score  = 1 - cos(f(x), 10th nearest training feature)
       Mahalanobis = min_c (f - mu_c)^T Sigma^-1 (f - mu_c)   (shared covariance)
Every threshold tau = 95th percentile of the score on VALIDATION known-class samples (5%
false alarms by construction). The 720 human recordings (human_walk / human_run) are never
used to train or tune anything (k = 10 is fixed a priori); they only measure detection.

Usage:  .venv\\Scripts\\python -m src.train_autoencoder
Outputs: saved_models/anomaly_ae.pth, saved_models/anomaly_knn.pt,
         outputs/metrics/phase3/anomaly.json, outputs/figures/fig14-fig15
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from torch import nn

from src import dataset_loader as dl
from src.config import CLASSES, FIGURES, METRICS, SAVED_MODELS, SEED, get_device, set_seed
from src.models import ConvAutoencoder, count_parameters

OUT = METRICS / "phase3"
W = 48                       # time frames used (49 -> 48 so 128 x 48 divides by 8)
EPOCHS, BATCH, LR, PATIENCE, PCT = 60, 64, 1e-3, 8, 95
MAX_ROLL = int(0.3 * 128)    # Doppler-roll augmentation range (+/- ~10 m/s)
KNN_K = 10
FEATURE_BACKBONE = "S3"      # phase-3 CNN whose features are used for the distance scores


def tensors(data: dict, mask: np.ndarray, device) -> torch.Tensor:
    enh = dl.enhance_all(data)[mask][:, :, :W]
    return torch.from_numpy(enh).unsqueeze(1).to(device)            # (n, 1, 128, 48)


def doppler_roll_batch(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Per-sample circular shift along the Doppler (row) axis, done on the GPU."""
    n, _, h, w = x.shape
    shift = torch.randint(-MAX_ROLL, MAX_ROLL + 1, (n,), generator=gen, device="cpu").to(x.device)
    keep = torch.rand(n, generator=gen, device="cpu").to(x.device) < 0.5
    shift = torch.where(keep, shift, torch.zeros_like(shift))
    rows = (torch.arange(h, device=x.device)[None, :] + shift[:, None]) % h       # (n, h)
    return torch.gather(x, 2, rows[:, None, :, None].expand(n, 1, h, w))


@torch.no_grad()
def recon_error(model, x: torch.Tensor, bs: int = 256) -> np.ndarray:
    model.eval()
    errs = []
    for i in range(0, len(x), bs):
        xb = x[i:i + bs]
        errs.append(((model(xb) - xb) ** 2).mean(dim=(1, 2, 3)).float().cpu())
    return torch.cat(errs).numpy()


def train_autoencoder(x_tr, x_va, device) -> tuple:
    model = ConvAutoencoder().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    gen = torch.Generator().manual_seed(SEED)
    mse = nn.MSELoss()
    torch.cuda.reset_peak_memory_stats()
    hist, best, best_state, bad, t0 = [], np.inf, None, 0, time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(x_tr), generator=gen).to(device)
        tot = 0.0
        for i in range(0, len(x_tr), BATCH):
            xb = doppler_roll_batch(x_tr[perm[i:i + BATCH]], gen)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                loss = mse(model(xb).float(), xb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * len(xb)
        val = float(recon_error(model, x_va).mean())
        sched.step(val)
        hist.append({"epoch": epoch, "train_mse": tot / len(x_tr), "val_mse": val})
        if val < best - 1e-7:
            best, bad = val, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if epoch % 10 == 0:
            print(f"  ep {epoch:2d} train MSE {tot / len(x_tr):.5f}  val MSE {val:.5f}", flush=True)
        if bad >= PATIENCE:
            print(f"  early stop at epoch {epoch}")
            break
    model.load_state_dict(best_state)
    vram = torch.cuda.max_memory_allocated() / 2 ** 20 if device.type == "cuda" else 0
    return model, hist, time.time() - t0, vram


@torch.no_grad()
def cnn_outputs(data: dict, ckpt_path, device, splits=("train", "val", "anomaly")) -> dict:
    """Softmax probabilities and 256-d GAP features of a saved Phase 3 CNN."""
    from src.train import load_model, make_loader
    model, ck = load_model(ckpt_path, device)
    model.eval()
    out = {}
    for split in splits:
        ds = dl.RadarSpectrogramDataset(data, split, normalize=ck["norm"])
        P, F, Y = [], [], []
        for x, y in make_loader(ds, 64, False):
            x = x.to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                f = model.embed(x)
                logits = model.classifier(f[:, :, None, None])
            F.append(f.float().cpu())
            P.append(torch.softmax(logits.float(), 1).cpu())
            Y.append(y)
        out[split] = {"probs": torch.cat(P).numpy(), "feat": torch.cat(F).numpy(), "y": torch.cat(Y).numpy()}
    return out


def l2n(f: np.ndarray) -> np.ndarray:
    return f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-12)


def knn_score(f: np.ndarray, bank: np.ndarray, k: int = KNN_K, device="cpu") -> np.ndarray:
    """1 - cosine similarity to the k-th nearest training feature (bigger = more unfamiliar)."""
    q = torch.tensor(l2n(f), device=device)
    b = torch.tensor(bank, device=device)
    return (1 - (q @ b.T).topk(k, dim=1).values[:, -1]).cpu().numpy()


def summarise(s_va, s_an, va_cls, an_lab) -> dict:
    tau = float(np.percentile(s_va, PCT))
    y = np.r_[np.zeros(len(s_va)), np.ones(len(s_an))]
    return {"auroc": float(roc_auc_score(y, np.r_[s_va, s_an])), "threshold": tau,
            "detection_rate": float((s_an > tau).mean()), "false_alarm_rate_val": float((s_va > tau).mean()),
            "detection_by_label": {l: float((s_an[an_lab == l] > tau).mean()) for l in np.unique(an_lab)},
            "false_alarm_by_class": {c: float((s_va[va_cls == c] > tau).mean()) for c in CLASSES},
            "median": {"val_known": float(np.median(s_va)), "anomaly": float(np.median(s_an))}}


def main() -> None:
    set_seed()
    device = get_device()
    data = dl.load_processed()
    normal = np.isin(data["cls"], CLASSES)
    x_tr = tensors(data, normal & (data["split"] == "train"), device)
    x_va = tensors(data, normal & (data["split"] == "val"), device)
    anom_mask = data["split"] == "anomaly"
    x_an = tensors(data, anom_mask, device)
    va_cls = data["cls"][normal & (data["split"] == "val")]
    an_lab = data["label"][anom_mask]
    print(f"AE data: train {len(x_tr)}, val {len(x_va)} (known classes), anomaly {len(x_an)}")

    # ---------------- 1. convolutional autoencoder
    ae, hist, train_time, vram = train_autoencoder(x_tr, x_va, device)
    e_va, e_an = recon_error(ae, x_va), recon_error(ae, x_an)
    scores = {"autoencoder (reconstruction MSE)": (e_va, e_an)}

    # ---------------- 2. CNN softmax confidence (final classifier)
    final = cnn_outputs(data, SAVED_MODELS / "baseline_cnn.pth", device, ("val", "anomaly"))
    scores["CNN softmax (1 - max p)"] = (1 - final["val"]["probs"].max(1), 1 - final["anomaly"]["probs"].max(1))
    anomalies_predicted_as = {c: float((final["anomaly"]["probs"].argmax(1) == i).mean())
                              for i, c in enumerate(CLASSES)}

    # ---------------- 3. feature-space distances (S3 backbone)
    bb_path = SAVED_MODELS / "phase3" / f"{FEATURE_BACKBONE}.pth"
    feats = cnn_outputs(data, bb_path, device)
    f_tr, y_tr = feats["train"]["feat"], feats["train"]["y"]
    bank = l2n(f_tr).astype(np.float32)
    scores[f"feature kNN ({FEATURE_BACKBONE}, k={KNN_K})"] = (
        knn_score(feats["val"]["feat"], bank, device=device), knn_score(feats["anomaly"]["feat"], bank, device=device))
    mus = np.stack([f_tr[y_tr == c].mean(0) for c in range(len(CLASSES))])
    centred = np.concatenate([f_tr[y_tr == c] - mus[c] for c in range(len(CLASSES))])
    prec = np.linalg.pinv(np.cov(centred.T) + 1e-3 * np.eye(centred.shape[1]))

    def maha(f):
        return np.min([np.einsum("ij,jk,ik->i", f - m, prec, f - m) for m in mus], axis=0)

    scores[f"feature Mahalanobis ({FEATURE_BACKBONE})"] = (maha(feats["val"]["feat"]), maha(feats["anomaly"]["feat"]))

    res = {"threshold_percentile": PCT, "anomaly_samples": int(len(x_an)), "val_known_samples": int(len(x_va)),
           "autoencoder_training": {"params": count_parameters(ae), "epochs_run": len(hist),
                                    "train_time_s": train_time, "peak_vram_mb": vram, "history": hist},
           "cnn_anomalies_predicted_as": anomalies_predicted_as,
           "scores": {n: summarise(sv, sa, va_cls, an_lab) for n, (sv, sa) in scores.items()}}
    primary = f"feature kNN ({FEATURE_BACKBONE}, k={KNN_K})"
    res["primary_detector"] = primary
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "anomaly.json").write_text(json.dumps(res, indent=1))

    torch.save({"state_dict": ae.state_dict(), "threshold_mse": res["scores"]["autoencoder (reconstruction MSE)"]
                ["threshold"], "percentile": PCT, "input_hw": (128, W)}, SAVED_MODELS / "anomaly_ae.pth")
    torch.save({"backbone": f"phase3/{FEATURE_BACKBONE}.pth", "bank": torch.tensor(bank, dtype=torch.float16),
                "k": KNN_K, "threshold": res["scores"][primary]["threshold"], "percentile": PCT},
               SAVED_MODELS / "anomaly_knn.pt")
    print(f"AE: {res['autoencoder_training']['epochs_run']} epochs, {train_time:.0f} s, peak VRAM {vram:.0f} MB")
    for n, r in res["scores"].items():
        print(f"{n:<36} AUROC {r['auroc']:.3f}  detection {r['detection_rate']:.3f}  "
              f"(walk {r['detection_by_label']['human_walk']:.3f}, run {r['detection_by_label']['human_run']:.3f})  "
              f"false alarms {r['false_alarm_rate_val']:.3f}")

    # ---------------- figures
    from src.plot_style import CLASS_COLORS, INK_2, SPEC_CMAP, apply_style, plt
    apply_style()
    rng = np.random.default_rng(SEED)
    picks = [(c, x_va[int(rng.choice(np.flatnonzero(va_cls == c)))]) for c in CLASSES]
    picks += [(f"UNKNOWN: {l}", x_an[int(rng.choice(np.flatnonzero(an_lab == l)))])
              for l in ("human_walk", "human_run")]
    tau_ae = res["scores"]["autoencoder (reconstruction MSE)"]["threshold"]
    ae.eval()
    fig, axes = plt.subplots(3, len(picks), figsize=(3 * len(picks), 7.5))
    with torch.no_grad():
        for j, (name, x) in enumerate(picks):
            xh = ae(x[None])[0]
            err = ((xh - x) ** 2)[0].cpu().numpy()
            e = float(err.mean())
            panels = ((x[0].cpu().numpy(), name), (xh[0].cpu().numpy(), "reconstruction"),
                      (err / max(err.max(), 1e-9), f"error map, MSE {e:.5f}" + (" > tau" if e > tau_ae else "")))
            for i, (img, t) in enumerate(panels):
                ax = axes[i, j]
                ax.imshow(img, aspect="auto", cmap=SPEC_CMAP, vmin=0, vmax=1)
                ax.set_title(t, fontsize=9)
                ax.set_xticks([])
                ax.set_yticks([])
    fig.suptitle(f"Autoencoder reconstructions (tau = {tau_ae:.5f}, {PCT}th pct of validation known classes): "
                 "unknown humans reconstruct as well as known targets", y=1.0)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig14_ae_reconstructions.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(18, 4.4))
    for ax, name in zip(axes[:2], ("autoencoder (reconstruction MSE)", primary)):
        sv, sa = scores[name]
        bins = np.linspace(np.percentile(np.r_[sv, sa], 0.5), np.percentile(np.r_[sv, sa], 99.5), 60)
        for c in CLASSES:
            ax.hist(sv[va_cls == c], bins=bins, histtype="step", lw=2, color=CLASS_COLORS[c], density=True,
                    label=f"{c} (val)")
        ax.hist(sa, bins=bins, histtype="step", lw=2, color=CLASS_COLORS["anomaly"], density=True,
                label="unknown: humans")
        t = res["scores"][name]["threshold"]
        ax.axvline(t, color=INK_2, ls="--", lw=1)
        ax.text(t, ax.get_ylim()[1] * 0.92, f" threshold ({PCT}th pct)", color=INK_2, fontsize=8)
        ax.set_xlabel("anomaly score")
        ax.set_ylabel("density")
        ax.set_title(f"{name}\nAUROC {res['scores'][name]['auroc']:.3f}", fontsize=10)
        ax.legend(fontsize=8)
    ax = axes[2]
    y = np.r_[np.zeros(len(va_cls)), np.ones(len(an_lab))]
    colors = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
    for (name, (sv, sa)), col in zip(scores.items(), colors):
        fpr, tpr, _ = roc_curve(y, np.r_[sv, sa])
        ax.plot(fpr, tpr, color=col, lw=2, label=f"{name}  {res['scores'][name]['auroc']:.3f}")
    ax.plot([0, 1], [0, 1], color="#c2c2c2", lw=1)
    ax.axvline(0.05, color=INK_2, ls=":", lw=1)
    ax.set_xlabel("false-alarm rate (known classes flagged)")
    ax.set_ylabel("detection rate (humans flagged)")
    ax.set_title("ROC: validation known classes vs unseen humans (AUROC in legend)", fontsize=10)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig15_anomaly_scores.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
