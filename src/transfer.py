"""Phase 4.2-4.3: transfer learning with an ImageNet-pretrained ResNet50 (Lecture 05).

Stage A, feature extraction ("freeze the network"):
    all 23.5M backbone weights frozen (BatchNorm statistics frozen too); only the new
    Dropout + Linear(2048 -> 3) head is trained (6,147 parameters), Adam lr 1e-3.
Stage B, fine-tuning ("unfreeze the top blocks"), starting from the best Stage-A weights:
    layer3 + layer4 unfrozen (22.1M trainable), discriminative learning rates
        head 1e-4, layer3/layer4 1e-5 (10x lower, so the pretrained filters change gently)
    early stopping on validation macro-F1.
Inputs: the same enhanced spectrograms, grey replicated to 3 channels, ImageNet mean/std
normalisation; same augmentation, Doppler shift on moving targets (bird, drone) only.
Also tests whether kNN distance on ResNet50's 2048-d penultimate features detects the
unseen humans better than the S3 CNN features (AUROC 0.873).

Usage:  .venv\\Scripts\\python -m src.transfer
Outputs: saved_models/resnet50_frozen.pth, saved_models/resnet50_finetuned.pth,
         outputs/metrics/transfer_results.json
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from src import dataset_loader as dl
from src.config import CLASSES, METRICS, SAVED_MODELS, SEED, get_device, set_seed
from src.engine import MOVING, Run, make_loader, shifted_eval
from src.models import ResNet50Classifier, count_parameters
from src.train import FULL_AUG, class_weights
from src.train_autoencoder import KNN_K, PCT, cnn_outputs, knn_score, l2n

STAGE_A = dict(epochs=8, patience=3, lr_head=1e-3)
STAGE_B = dict(epochs=14, patience=4, lr_head=1e-4, lr_backbone=1e-5, blocks=("layer3", "layer4"))
BATCH, DROPOUT = 32, 0.3
FROZEN_STEM = ("conv1", "bn1", "layer1", "layer2")


def save(model, path, stage, run, extra=None):
    torch.save({"state_dict": model.state_dict(),
                "cfg": {"arch": "resnet50", "dropout": DROPOUT, "stage": stage, **(extra or {})},
                "aug": FULL_AUG, "classes": CLASSES, "norm": "imagenet", "epoch": run.best["epoch"],
                "val_macro_f1": run.best["macro_f1"]}, path)


def knn_anomaly(data, ckpt, device) -> dict:
    """kNN (k=10) distance on a model's penultimate features: val known classes vs 720 humans."""
    o = cnn_outputs(data, ckpt, device)
    bank = l2n(o["train"]["feat"]).astype(np.float32)
    s_va = knn_score(o["val"]["feat"], bank, KNN_K, device)
    s_an = knn_score(o["anomaly"]["feat"], bank, KNN_K, device)
    tau = float(np.percentile(s_va, PCT))
    y = np.r_[np.zeros(len(s_va)), np.ones(len(s_an))]
    lab = data["label"][data["split"] == "anomaly"]
    return {"auroc": float(roc_auc_score(y, np.r_[s_va, s_an])), "threshold": tau,
            "detection_rate": float((s_an > tau).mean()),
            "detection_by_label": {l: float((s_an[lab == l] > tau).mean()) for l in np.unique(lab)},
            "feature_dim": int(o["train"]["feat"].shape[1])}


def main() -> None:
    device = get_device()
    torch.backends.cudnn.benchmark = True
    data = dl.load_processed()
    crit = nn.CrossEntropyLoss(weight=class_weights(data).to(device))
    val_ld = make_loader(dl.RadarSpectrogramDataset(data, "val", normalize="imagenet"), 64, False, workers=0)

    def train_loader(seed):
        ds = dl.RadarSpectrogramDataset(data, "train", train=True, normalize="imagenet", doppler_classes=MOVING,
                                        seed=seed, **FULL_AUG)
        return make_loader(ds, BATCH, True, workers=2, seed=seed)

    res = {"batch_size": BATCH, "stage_a": dict(STAGE_A), "stage_b": dict(STAGE_B)}
    set_seed(SEED)
    model = ResNet50Classifier(dropout=DROPOUT).to(device)
    res["total_params"] = count_parameters(model, trainable_only=False)

    # ---------------- Stage A: frozen backbone, train the head only
    model.set_trainable(())
    res["stage_a"]["trainable_params"] = count_parameters(model)

    def mode_a(m):
        m.train()
        m.backbone.eval()                        # frozen BatchNorm statistics

    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=STAGE_A["lr_head"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
    torch.cuda.reset_peak_memory_stats()
    print(f"\n=== Stage A: feature extraction, {res['stage_a']['trainable_params']:,} trainable of "
          f"{res['total_params']:,}", flush=True)
    run_a = Run(model, opt, crit, device, sched, mode_a).fit(train_loader(SEED), val_ld, STAGE_A["epochs"],
                                                             STAGE_A["patience"], "A")
    run_a.load_best()
    res["stage_a"].update(best_epoch=run_a.best["epoch"], val_acc=run_a.best["acc"],
                          val_macro_f1=run_a.best["macro_f1"], val_recall=run_a.best["recall"],
                          history=run_a.history, train_time_s=run_a.train_time,
                          peak_vram_mb=torch.cuda.max_memory_allocated() / 2 ** 20,
                          shifted=shifted_eval(model, data, "imagenet", device))
    save(model, SAVED_MODELS / "resnet50_frozen.pth", "A", run_a)

    # ---------------- Stage B: unfreeze layer3 + layer4, 10x lower LR on the backbone
    model.set_trainable(STAGE_B["blocks"])
    res["stage_b"]["trainable_params"] = count_parameters(model)

    def mode_b(m):
        m.train()
        for name in FROZEN_STEM:                 # frozen blocks keep ImageNet BN statistics
            getattr(m.backbone, name).eval()

    backbone_params = [p for n, p in model.backbone.named_parameters() if p.requires_grad]
    opt = torch.optim.Adam([{"params": backbone_params, "lr": STAGE_B["lr_backbone"]},
                            {"params": model.classifier.parameters(), "lr": STAGE_B["lr_head"]}])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
    torch.cuda.reset_peak_memory_stats()
    print(f"\n=== Stage B: fine-tuning {STAGE_B['blocks']}, {res['stage_b']['trainable_params']:,} trainable", flush=True)
    run_b = Run(model, opt, crit, device, sched, mode_b)
    run_b.best = {"macro_f1": run_a.best["macro_f1"], "epoch": 0, "state": run_a.best["state"],
                  **{k: run_a.best[k] for k in ("acc", "loss", "recall", "cm")}}   # must beat Stage A to count
    run_b.fit(train_loader(SEED + 1), val_ld, STAGE_B["epochs"], STAGE_B["patience"], "B")
    run_b.load_best()
    res["stage_b"].update(best_epoch=run_b.best["epoch"], val_acc=run_b.best["acc"],
                          val_macro_f1=run_b.best["macro_f1"], val_recall=run_b.best["recall"],
                          history=run_b.history, train_time_s=run_b.train_time,
                          peak_vram_mb=torch.cuda.max_memory_allocated() / 2 ** 20,
                          improved_on_stage_a=run_b.best["epoch"] > 0,
                          shifted=shifted_eval(model, data, "imagenet", device))
    save(model, SAVED_MODELS / "resnet50_finetuned.pth", "B", run_b, {"blocks": list(STAGE_B["blocks"])})

    # ---------------- kNN unknown-object detection on ResNet50 features
    res["knn_anomaly"] = {"S3 custom CNN (Phase 3 reference)": json.loads(
        (METRICS / "phase3" / "anomaly.json").read_text())["scores"]["feature kNN (S3, k=10)"]}
    for name, ck in (("ResNet50 ImageNet features (frozen)", "resnet50_frozen.pth"),
                     ("ResNet50 fine-tuned features", "resnet50_finetuned.pth"),
                     ("tuned custom CNN features", "tuned_cnn.pth")):
        if (SAVED_MODELS / ck).exists():
            t = time.time()
            res["knn_anomaly"][name] = knn_anomaly(data, SAVED_MODELS / ck, device)
            print(f"  kNN on {name}: AUROC {res['knn_anomaly'][name]['auroc']:.3f}, detection "
                  f"{res['knn_anomaly'][name]['detection_rate']:.3f} ({time.time() - t:.0f} s)", flush=True)
    (METRICS / "transfer_results.json").write_text(json.dumps(res, indent=1))
    for s in ("stage_a", "stage_b"):
        r = res[s]
        print(f"{s}: val macro-F1 {r['val_macro_f1']:.3f} (epoch {r['best_epoch']}), worst shifted-drone F1 "
              f"{r['shifted']['worst_drone_f1']:.3f}, {r['train_time_s'] / 60:.1f} min, peak VRAM {r['peak_vram_mb']:.0f} MB")


if __name__ == "__main__":
    main()
