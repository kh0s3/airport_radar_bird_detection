"""Phase 5.1: the first and only evaluation on the held-out TEST split.

Nothing in Phases 2-4 looked at the test split (1,081 spectrograms from 30 recordings that
are in neither train nor validation). Evaluated here:
  * Baseline CNN (S5_movers), Tuned custom CNN, ResNet50 fine-tuned:
      accuracy, macro precision / recall / F1, per-class P/R/F1, sub-label recall,
      one-vs-rest ROC / PR, robustness with test drones shifted to +/-4 and +/-8 m/s
  * The two-stage airport pipeline: ResNet50 classifies; the kNN unknown-object gate
    (S3 features, k = 10, threshold fixed on VALIDATION) overrides with "unknown".
    Evaluated on the 1,081 test samples + the 720 unseen human recordings.

Usage:  .venv\\Scripts\\python -m src.evaluate
Outputs: outputs/metrics/test_evaluation.json, test_summary.csv, test_sublabels.csv,
         outputs/figures/fig18-fig22
"""
from __future__ import annotations

import csv
import json

import numpy as np
import torch
from sklearn.metrics import (average_precision_score, classification_report, precision_recall_curve,
                             roc_auc_score, roc_curve)

from src import dataset_loader as dl
from src.config import CLASSES, FIGURES, METRICS, SAVED_MODELS, get_device
from src.engine import make_loader, per_class_f1
from src.train import VEL_PER_ROW, evaluate, load_model
from src.train_autoencoder import cnn_outputs, knn_score

MODELS = [("Baseline CNN (S5_movers)", "baseline_cnn.pth"),
          ("Tuned custom CNN", "tuned_cnn.pth"),
          ("ResNet50 fine-tuned", "resnet50_finetuned.pth")]
FINAL = "ResNet50 fine-tuned"
SHIFTS = (-8, -4, 4, 8)
SUBLABEL_NOTES = {"raven": "species never seen in training", "seagull and black-headed gull": "real mixed flock",
                  "sim_flock": "physics-simulated flock", "sim_pigeon": "physics-simulated pigeon (no real pigeon in test)"}


def deterministic() -> None:
    """Fixed cuDNN kernels: the test numbers are bit-for-bit reproducible (script = notebook)."""
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def test_dataset(data, norm, shift_ms=0):
    return dl.RadarSpectrogramDataset(data, "test", normalize=norm, eval_shift_rows=int(round(shift_ms / VEL_PER_ROW)),
                                      eval_shift_classes=["drone"] if shift_ms else None)


def model_report(model, ck, data, device) -> dict:
    ds = test_dataset(data, ck["norm"])
    ev = evaluate(model, make_loader(ds, 64, False, workers=0), device)
    y, p = ev["y"], ev["probs"]
    pred = p.argmax(1)
    rep = classification_report(y, pred, target_names=CLASSES, output_dict=True, zero_division=0)
    labels = data["label"][ds.idx]
    sub = {}
    for lab in sorted(set(labels)):
        m = labels == lab
        c = CLASSES.index(data["cls"][ds.idx][m][0])
        sub[str(lab)] = {"class": CLASSES[c], "n": int(m.sum()), "recall": float((pred[m] == c).mean()),
                         "predicted_as": {k: float((pred[m] == i).mean()) for i, k in enumerate(CLASSES)}}
    ovr = {}
    for i, c in enumerate(CLASSES):
        t = (y == i).astype(int)
        ovr[c] = {"roc_auc": float(roc_auc_score(t, p[:, i])), "avg_precision": float(average_precision_score(t, p[:, i]))}
    shifted = {}
    for v in SHIFTS:
        e = evaluate(model, make_loader(test_dataset(data, ck["norm"], v), 64, False, workers=0), device)
        shifted[str(v)] = {"macro_f1": e["macro_f1"], "drone_f1": per_class_f1(e["cm"])["drone"],
                           "drone_recall": e["recall"]["drone"], "acc": e["acc"]}
    return {"n": int(len(y)), "accuracy": ev["acc"], "macro_precision": rep["macro avg"]["precision"],
            "macro_recall": rep["macro avg"]["recall"], "macro_f1": rep["macro avg"]["f1-score"],
            "per_class": {c: {k: rep[c][k] for k in ("precision", "recall", "f1-score", "support")} for c in CLASSES},
            "confusion_matrix": ev["cm"], "one_vs_rest": ovr, "sublabels": sub, "shifted": shifted,
            "worst_shift_drone_f1": min(s["drone_f1"] for s in shifted.values()),
            "worst_shift_macro_f1": min(s["macro_f1"] for s in shifted.values()),
            "_probs": p, "_y": y, "_labels": labels, "_idx": ds.idx}


def two_stage(data, device, final_probs, final_y) -> dict:
    """ResNet50 class decision, overridden by 'unknown' when the kNN gate fires."""
    knn = torch.load(SAVED_MODELS / "anomaly_knn.pt", weights_only=False)
    o = cnn_outputs(data, SAVED_MODELS / knn["backbone"], device, ("test", "anomaly"))
    bank = knn["bank"].float().numpy()
    s_te = knn_score(o["test"]["feat"], bank, knn["k"], device)
    s_an = knn_score(o["anomaly"]["feat"], bank, knn["k"], device)
    tau = knn["threshold"]
    # ResNet50 predictions on the anomaly set (what the classifier alone would have said)
    model, ck = load_model(SAVED_MODELS / "resnet50_finetuned.pth", device)
    ev_an = evaluate(model, make_loader(dl.RadarSpectrogramDataset(data, "anomaly", normalize=ck["norm"]), 64, False,
                                        workers=0), device)
    names = CLASSES + ["unknown"]
    U = len(CLASSES)
    pred_te = np.where(s_te > tau, U, final_probs.argmax(1))
    pred_an = np.where(s_an > tau, U, ev_an["probs"].argmax(1))
    y_true = np.r_[final_y, np.full(len(s_an), U)]
    y_pred = np.r_[pred_te, pred_an]
    cm = np.zeros((U + 1, U + 1), int)
    np.add.at(cm, (y_true, y_pred), 1)
    rep = classification_report(y_true, y_pred, target_names=names, output_dict=True, zero_division=0)
    yb = np.r_[np.zeros(len(s_te)), np.ones(len(s_an))]
    lab_an = data["label"][data["split"] == "anomaly"]
    known_ok = pred_te == final_y
    return {"threshold": tau, "k": knn["k"], "backbone": knn["backbone"],
            "gate_auroc_test": float(roc_auc_score(yb, np.r_[s_te, s_an])),
            "unknown_detection_rate": float((s_an > tau).mean()),
            "unknown_detection_by_label": {l: float((s_an[lab_an == l] > tau).mean()) for l in np.unique(lab_an)},
            "false_unknown_rate_test_known": float((s_te > tau).mean()),
            "false_unknown_by_class": {c: float((s_te[final_y == i] > tau).mean()) for i, c in enumerate(CLASSES)},
            "known_accuracy_classifier_only": float((final_probs.argmax(1) == final_y).mean()),
            "known_accuracy_after_gate": float(known_ok.mean()),
            "four_way_accuracy": float((y_true == y_pred).mean()), "four_way_macro_f1": rep["macro avg"]["f1-score"],
            "four_way_per_class_f1": {n: rep[n]["f1-score"] for n in names},
            "confusion_matrix_4way": cm.tolist(),
            "humans_classified_as_without_gate": {c: float((ev_an["probs"].argmax(1) == i).mean())
                                                  for i, c in enumerate(CLASSES)},
            "_s_te": s_te, "_s_an": s_an}


def main() -> None:
    device = get_device()
    deterministic()
    data = dl.load_processed()
    res, raw = {"test_samples": int((data["split"] == "test").sum()), "anomaly_samples":
                int((data["split"] == "anomaly").sum()), "models": {}}, {}
    for name, f in MODELS:
        model, ck = load_model(SAVED_MODELS / f, device)
        r = model_report(model, ck, data, device)
        raw[name] = {k: r.pop(k) for k in ("_probs", "_y", "_labels", "_idx")}
        res["models"][name] = r
        print(f"{name:<26} acc {r['accuracy']:.3f}  macro P {r['macro_precision']:.3f}  R {r['macro_recall']:.3f}  "
              f"F1 {r['macro_f1']:.3f}  | worst shifted-drone F1 {r['worst_shift_drone_f1']:.3f}", flush=True)
        del model
        torch.cuda.empty_cache()
    ts = two_stage(data, device, raw[FINAL]["_probs"], raw[FINAL]["_y"])
    gate_scores = {k: ts.pop(k) for k in ("_s_te", "_s_an")}
    res["two_stage_pipeline"] = ts
    print(f"Two-stage pipeline: 4-way acc {ts['four_way_accuracy']:.3f}, unknown detection "
          f"{ts['unknown_detection_rate']:.3f}, false-unknown on known {ts['false_unknown_rate_test_known']:.3f}, "
          f"known acc {ts['known_accuracy_classifier_only']:.3f} -> {ts['known_accuracy_after_gate']:.3f}", flush=True)

    # validation-vs-test comparison (generalisation gap)
    comp = {r["model"]: r for r in json.loads((METRICS / "model_comparison.json").read_text())}
    vmap = {"Baseline CNN (S5_movers)": "Baseline CNN (S5_movers)", "Tuned custom CNN": "Tuned custom CNN",
            "ResNet50 fine-tuned": "ResNet50 fine-tuned (Stage B)"}
    for n in res["models"]:
        res["models"][n]["val_macro_f1"] = comp[vmap[n]]["val_macro_f1"]
    (METRICS / "test_evaluation.json").write_text(json.dumps(res, indent=1))
    with open(METRICS / "test_summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "accuracy", "macro_precision", "macro_recall", "macro_f1", "val_macro_f1",
                    *[f"f1_{c}" for c in CLASSES], "worst_shift_drone_f1", "worst_shift_macro_f1"])
        for n, r in res["models"].items():
            w.writerow([n, *(f"{r[k]:.4f}" for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1",
                                                    "val_macro_f1")),
                        *(f"{r['per_class'][c]['f1-score']:.4f}" for c in CLASSES),
                        f"{r['worst_shift_drone_f1']:.4f}", f"{r['worst_shift_macro_f1']:.4f}"])
    with open(METRICS / "test_sublabels.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["sublabel", "class", "n", "note", *[f"recall_{n}" for n in res["models"]]])
        for lab, s in res["models"][FINAL]["sublabels"].items():
            w.writerow([lab, s["class"], s["n"], SUBLABEL_NOTES.get(lab, ""),
                        *(f"{res['models'][n]['sublabels'][lab]['recall']:.4f}" for n in res["models"])])
    plots(res, raw, gate_scores, data)
    print("Saved outputs/metrics/test_evaluation.json, test_summary.csv, test_sublabels.csv and fig18-fig22")


def plots(res, raw, gate, data) -> None:
    from src.plot_style import CLASS_COLORS, INK_2, SPEC_CMAP, apply_style, plt
    apply_style()
    names = list(res["models"])
    mcol = {"Baseline CNN (S5_movers)": ("#8a8a8a", "--"), "Tuned custom CNN": ("#6a4ce2", ":"),
            "ResNet50 fine-tuned": ("#0e3d7e", "-")}

    # fig18: confusion matrices side by side (row-normalised colour, counts written)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, n in zip(axes, names):
        cm = np.array(res["models"][n]["confusion_matrix"])
        nm = cm / cm.sum(1, keepdims=True)
        ax.imshow(nm, cmap=SPEC_CMAP, vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cm[i, j]}\n{nm[i, j]:.0%}", ha="center", va="center", fontsize=10,
                        color="white" if nm[i, j] > 0.55 else "#191919")
        ax.set_xticks(range(3), CLASSES)
        ax.set_yticks(range(3), CLASSES)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        r = res["models"][n]
        ax.set_title(f"{n}\nacc {r['accuracy']:.3f}, macro-F1 {r['macro_f1']:.3f}", fontsize=10)
    fig.suptitle(f"Test-set confusion matrices ({res['test_samples']} spectrograms, recordings never seen before)", y=1.03)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig18_test_confusion_matrices.png")
    plt.close(fig)

    # fig19: one-vs-rest ROC and PR per class
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.4))
    for j, c in enumerate(CLASSES):
        for n in names:
            y = (raw[n]["_y"] == j).astype(int)
            s = raw[n]["_probs"][:, j]
            col, ls = mcol[n]
            fpr, tpr, _ = roc_curve(y, s)
            axes[0, j].plot(fpr, tpr, color=col, ls=ls, lw=2, label=f"{n}  AUC {res['models'][n]['one_vs_rest'][c]['roc_auc']:.3f}")
            pr, rc, _ = precision_recall_curve(y, s)
            axes[1, j].plot(rc, pr, color=col, ls=ls, lw=2, label=f"{n}  AP {res['models'][n]['one_vs_rest'][c]['avg_precision']:.3f}")
        axes[0, j].plot([0, 1], [0, 1], color="#c2c2c2", lw=1)
        axes[0, j].set_title(f"ROC: {c} vs rest", color=CLASS_COLORS[c])
        axes[0, j].set_xlabel("false-positive rate")
        axes[0, j].set_ylabel("true-positive rate")
        axes[1, j].axhline(y.mean(), color="#c2c2c2", lw=1)
        axes[1, j].set_title(f"Precision-recall: {c}", color=CLASS_COLORS[c])
        axes[1, j].set_xlabel("recall")
        axes[1, j].set_ylabel("precision")
        for a in (axes[0, j], axes[1, j]):
            a.legend(fontsize=7.5, loc="lower right" if a is axes[0, j] else "lower left")
            a.grid(axis="y")
    fig.suptitle("Test set: one-vs-rest ROC and precision-recall curves", y=1.0)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig19_test_roc_pr.png")
    plt.close(fig)

    # fig20: two-stage pipeline
    ts = res["two_stage_pipeline"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1, 1.25]})
    cm = np.array(ts["confusion_matrix_4way"])
    nm = cm / cm.sum(1, keepdims=True)
    ax = axes[0]
    ax.imshow(nm, cmap=SPEC_CMAP, vmin=0, vmax=1)
    labs = CLASSES + ["unknown"]
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cm[i, j]}\n{nm[i, j]:.0%}", ha="center", va="center", fontsize=9,
                    color="white" if nm[i, j] > 0.55 else "#191919")
    ax.set_xticks(range(4), labs)
    ax.set_yticks(range(4), labs[:3] + ["unknown\n(humans)"])
    ax.set_xlabel("pipeline decision")
    ax.set_ylabel("true")
    ax.set_title(f"ResNet50 + kNN unknown gate: 4-way acc {ts['four_way_accuracy']:.3f}", fontsize=10)
    ax = axes[1]
    s_te, s_an = gate["_s_te"], gate["_s_an"]
    bins = np.linspace(0, np.percentile(np.r_[s_te, s_an], 99.5), 60)
    y_te = raw[FINAL]["_y"]
    for i, c in enumerate(CLASSES):
        ax.hist(s_te[y_te == i], bins=bins, histtype="step", lw=2, color=CLASS_COLORS[c], density=True, label=f"{c} (test)")
    ax.hist(s_an, bins=bins, histtype="step", lw=2, color=CLASS_COLORS["anomaly"], density=True, label="unknown: humans")
    ax.axvline(ts["threshold"], color=INK_2, ls="--", lw=1)
    ax.text(ts["threshold"], ax.get_ylim()[1] * 0.92, " threshold (fixed on validation)", color=INK_2, fontsize=8)
    ax.set_xlabel("kNN distance to training features (S3)")
    ax.set_ylabel("density")
    ax.set_title(f"Gate: {ts['unknown_detection_rate']:.0%} of humans flagged, "
                 f"{ts['false_unknown_rate_test_known']:.1%} of known test targets flagged", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig20_two_stage_pipeline.png")
    plt.close(fig)

    # fig21: error analysis - the most confident mistakes of the final model
    p, y, labs_, idx = raw[FINAL]["_probs"], raw[FINAL]["_y"], raw[FINAL]["_labels"], raw[FINAL]["_idx"]
    pred = p.argmax(1)
    wrong = np.flatnonzero(pred != y)
    wrong = wrong[np.argsort(-p[wrong, pred[wrong]])][:12]
    enh = dl.enhance_all(data)
    t, v = dl.time_axis_ms(), dl.velocity_axis_ms()
    fig, axes = plt.subplots(2, 6, figsize=(18, 6.4))
    for ax, k in zip(axes.ravel(), wrong):
        ax.imshow(enh[idx[k]], aspect="auto", cmap=SPEC_CMAP, vmin=0, vmax=1, extent=[t[0], t[-1], v[-1], v[0]])
        ax.set_title(f"{labs_[k]} -> {CLASSES[pred[k]]}\np = {p[k, pred[k]]:.2f}, SNR {data['snr_db'][idx[k]]:.0f} dB",
                     fontsize=9)
        ax.set_xticks([])
        ax.tick_params(labelsize=7)
    for ax in axes.ravel()[len(wrong):]:
        ax.axis("off")
    fig.suptitle(f"{FINAL}: the 12 most confident test errors ({len(np.flatnonzero(pred != y))} errors in total), "
                 "true label -> prediction", y=1.0)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig21_error_analysis.png")
    plt.close(fig)

    # fig22: sub-label recall + shifted robustness
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1.6, 1]})
    sub = res["models"][FINAL]["sublabels"]
    order = sorted(sub, key=lambda l: (CLASSES.index(sub[l]["class"]), l))
    x = np.arange(len(order))
    w = 0.27
    for j, n in enumerate(names):
        col, _ = mcol[n]
        axes[0].bar(x + (j - 1) * w, [res["models"][n]["sublabels"][l]["recall"] for l in order], w * 0.92,
                    color=col, label=n)
    axes[0].set_xticks(x, [f"{l}\n(n={sub[l]['n']})" for l in order], rotation=35, ha="right", fontsize=8)
    axes[0].set_ylabel("recall (correct class)")
    axes[0].set_ylim(0, 1.22)
    axes[0].set_yticks(np.arange(0, 1.01, 0.2))
    axes[0].grid(axis="y")
    axes[0].legend(fontsize=8, loc="upper center", ncols=3)
    axes[0].set_title("Test recall per original label (raven = species never seen in training)", fontsize=10)
    ax = axes[1]
    for n in names:
        col, ls = mcol[n]
        xs = [-8, -4, 0, 4, 8]
        ys = [res["models"][n]["shifted"][str(s)]["drone_f1"] if s else res["models"][n]["per_class"]["drone"]["f1-score"]
              for s in xs]
        ax.plot(xs, ys, color=col, ls=ls, lw=2, marker="o", ms=6, label=n)
    ax.set_xlabel("radial speed added to test drones (m/s)")
    ax.set_ylabel("drone F1")
    ax.set_ylim(0.5, 1.0)
    ax.grid(axis="y")
    ax.legend(fontsize=8, loc="lower center")
    ax.set_title("Test robustness to moving drones", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig22_test_sublabels_shift.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
