"""Phase 2: build the processed dataset, explore it, and save every preprocessing figure.

Run from the project root:  .venv\\Scripts\\python scripts\\explore_and_preprocess.py
Outputs:
  data/processed/spectrograms.npz, data/processed/build_report.json
  outputs/metrics/dataset_card.json, outputs/metrics/histogram_stats.json
  outputs/figures/fig01..fig11_*.png, outputs/histograms/*.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import cv_preprocessing as cv  # noqa: E402
from src import dataset_loader as dl  # noqa: E402
from src import radar_sim as sim  # noqa: E402
from src.config import FIGURES, HISTOGRAMS, METRICS, SEED, set_seed  # noqa: E402
from src.plot_style import CLASS_COLORS, INK_2, SPEC_CMAP, apply_style, plt  # noqa: E402

set_seed()
apply_style()
FIGURES.mkdir(parents=True, exist_ok=True)
HISTOGRAMS.mkdir(parents=True, exist_ok=True)
METRICS.mkdir(parents=True, exist_ok=True)

T_MS = dl.time_axis_ms()
V_MS = dl.velocity_axis_ms()
EXTENT = [T_MS[0], T_MS[-1], V_MS[-1], V_MS[0]]          # time (ms) x radial velocity (m/s)
CLASS_ORDER = ["bird", "drone", "clutter", "anomaly"]


def show(ax, img, title, axes_labels=True, extent=EXTENT):
    ax.imshow(img, aspect="auto", cmap=SPEC_CMAP, vmin=0, vmax=1, extent=extent, interpolation="nearest")
    ax.set_title(title, fontsize=9)
    if axes_labels:
        ax.set_xlabel("time (ms)")
        ax.set_ylabel("radial velocity (m/s)")
    else:
        ax.set_xticks([])
        ax.set_yticks([])


def pick(data, mask, rng, n=1, by_snr=True):
    idx = np.flatnonzero(mask)
    if by_snr:                         # representative: from the upper-middle SNR range
        snr = data["snr_db"][idx]
        idx = idx[(snr >= np.percentile(snr, 50)) & (snr <= np.percentile(snr, 90))]
    return rng.choice(idx, size=min(n, len(idx)), replace=False)


def main() -> None:
    rng = np.random.default_rng(SEED)
    data = dl.build_processed_dataset(force="--rebuild" in sys.argv)
    report = json.loads((dl.DATA_PROCESSED / "build_report.json").read_text())
    n = len(data["cls"])
    print(f"Processed dataset: {n} spectrograms of shape {data['power'].shape[1:]}")

    # ------------------------------------------------------------------ dataset card
    card = {"total": n, "image_shape": list(data["power"].shape[1:]), "cleaning": report["cleaning"],
            "calibration": report["calibration"], "stft": report["stft"], "min_snr_db": report["min_snr_db"],
            "per_label": {}, "per_class_split": {}, "measurements_per_class": {}}
    for lab in sorted(set(data["label"])):
        m = data["label"] == lab
        card["per_label"][lab] = {"class": str(data["cls"][m][0]), "source": str(data["source"][m][0]),
                                  "count": int(m.sum()), "measurements": int(len(set(data["group"][m]))),
                                  "snr_db_median": round(float(np.median(data["snr_db"][m])), 1)}
    for c in CLASS_ORDER:
        m = data["cls"] == c
        card["per_class_split"][c] = {s: int((m & (data["split"] == s)).sum())
                                      for s in ("train", "val", "test", "anomaly")}
        card["measurements_per_class"][c] = int(len(set(data["group"][m])))
    (METRICS / "dataset_card.json").write_text(json.dumps(card, indent=2))
    print(json.dumps(card["per_class_split"], indent=1))

    # ------------------------------------------------------------------ fig01 class distribution
    labs = sorted(card["per_label"], key=lambda l: (CLASS_ORDER.index(card["per_label"][l]["class"]), l))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [2.2, 1]})
    ax = axes[0]
    counts = [card["per_label"][l]["count"] for l in labs]
    cols = [CLASS_COLORS[card["per_label"][l]["class"]] for l in labs]
    hatches = ["//" if card["per_label"][l]["source"] == "sim" else "" for l in labs]
    bars = ax.bar(range(len(labs)), counts, color=cols, width=0.7, edgecolor="white", linewidth=1)
    for b, h in zip(bars, hatches):
        b.set_hatch(h)
    names = [f"{l}\n({dl.DRONE_NAMES[l]})" if l in dl.DRONE_NAMES else l.replace(" and ", " +\n") for l in labs]
    ax.set_xticks(range(len(labs)), names, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("spectrograms")
    ax.set_title("Samples per original label (hatched = physics-based simulation)")
    ax.grid(axis="y")
    for c in CLASS_ORDER:
        ax.bar(0, 0, color=CLASS_COLORS[c], label=c)
    ax.legend(loc="upper right")
    ax = axes[1]
    splits = ["train", "val", "test", "anomaly"]
    bottom = np.zeros(len(splits))
    for c in CLASS_ORDER:
        vals = np.array([card["per_class_split"][c][s] for s in splits])
        ax.bar(splits, vals, bottom=bottom, color=CLASS_COLORS[c], label=c, width=0.6, edgecolor="white", linewidth=2)
        bottom += vals
    for i, v in enumerate(bottom):
        ax.text(i, v, f"{int(v)}", ha="center", va="bottom", color=INK_2, fontsize=9)
    ax.set_ylim(0, bottom.max() * 1.15)
    ax.set_title("Split by measurement (no leakage)", pad=12)
    ax.legend()
    ax.grid(axis="y")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig01_class_distribution.png")
    plt.close(fig)

    # ------------------------------------------------------------------ fig02 sample grid
    grid_labels = [("seagull", "bird"), ("black-headed gull", "bird"), ("seagull and black-headed gull", "bird flock"),
                   ("sim_pigeon", "bird (sim)"), ("D1", "drone"), ("D2", "drone"), ("D6", "drone"),
                   ("D4", "drone"), ("CR", "clutter"), ("sim_trash", "clutter (sim)"),
                   ("human_walk", "unknown"), ("human_run", "unknown")]
    fig, axes = plt.subplots(3, 4, figsize=(13, 9))
    for ax, (lab, kind) in zip(axes.ravel(), grid_labels):
        i = pick(data, data["label"] == lab, rng)[0]
        title = dl.DRONE_NAMES.get(lab, lab)
        show(ax, cv.enhance_spectrogram(data["power"][i]), f"{title}\n[{kind}]  SNR {data['snr_db'][i]:.0f} dB")
    fig.suptitle("Enhanced micro-Doppler spectrograms, 77 GHz, 15 ms dwell (one sample per label)", y=1.0)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig02_sample_grid.png")
    plt.close(fig)

    # ------------------------------------------------------------------ fig03 STFT pipeline
    raw = np.load(dl.RAW, allow_pickle=False)
    j = int(pick({"snr_db": np.ones(len(raw["label"]))}, raw["label"] == "D2", rng, by_snr=False)[0])
    x = raw["iq"][j].reshape(sim.N_RANGE, sim.N_SLOW)
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    tms = np.arange(sim.N_SLOW) / sim.PRF * 1e3
    for r in range(sim.N_RANGE):
        axes[0].plot(tms, np.abs(x[r]), lw=1, color=["#cce3fd", "#84b9f3", "#257de0", "#1757ac", "#0e3d7e"][r],
                     label=f"range cell {r}")
    axes[0].set_title("1. Raw IQ magnitude |x[n]| (5 range cells)", fontsize=9)
    axes[0].set_xlabel("slow time (ms)")
    axes[0].legend(fontsize=7)
    axes[1].plot(tms, np.unwrap(np.angle(x[np.argmax(np.abs(x).sum(1))])), lw=1.5, color="#257de0")
    axes[1].set_title("2. Unwrapped phase of strongest cell", fontsize=9)
    axes[1].set_xlabel("slow time (ms)")
    axes[1].set_ylabel("rad")
    P = dl.segment_to_spectrogram(raw["iq"][j])
    show(axes[2], cv.minmax(10 * np.log10(P)), "3. STFT power 10 log10|X[m,k]|^2")
    show(axes[3], cv.enhance_spectrogram(P), "4. Enhanced (log, gamma, alpha blend)")
    fig.suptitle(f"From raw radar IQ to a spectrogram image: {dl.DRONE_NAMES['D2']}", y=1.03)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig03_stft_pipeline.png")
    plt.close(fig)

    # ------------------------------------------------------------------ fig04 enhancement steps
    i = pick(data, data["label"] == "seagull", rng)[0]
    final, steps = cv.enhance_spectrogram(data["power"][i], return_steps=True)
    fig, axes = plt.subplots(1, 6, figsize=(17, 3.4))
    titles = {"raw_linear": "raw linear power\n(min-max)", "raw_db": "raw dB\n10 log10 P (min-max)",
              "log": "log transform\ns = c log(1 + r)", "denoised": "noise suppression\n(< 3x noise floor -> 0)",
              "gamma": "gamma correction\ns^0.6", "final": "alpha blend\n0.7 gamma + 0.3 dB"}
    for ax, (k, t) in zip(axes, titles.items()):
        show(ax, steps[k], t, axes_labels=(k == "raw_linear"))
    fig.suptitle("Image enhancement chain on a seagull spectrogram", y=1.06)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig04_enhancement_steps.png")
    plt.close(fig)

    # ------------------------------------------------------------------ histograms
    hist_stats = {}
    for c in ["bird", "drone", "clutter"]:
        i = pick(data, (data["cls"] == c) & (data["source"] == "real"), rng)[0]
        _, st = cv.enhance_spectrogram(data["power"][i], return_steps=True)
        hist_stats[f"example_{c}"] = cv.save_histogram_comparison(
            st["raw_db"], st["final"], HISTOGRAMS / f"hist_{c}_before_after.png",
            f"{c}: pixel intensity before vs after enhancement", labels=("before: raw dB (min-max)", "after: enhanced"))
    # aggregate over many samples per class
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), sharey=True)
    agg = {}
    for c in ["bird", "drone", "clutter"]:
        idx = pick(data, data["cls"] == c, rng, n=200, by_snr=False)
        stacks = {"raw linear (min-max)": [], "raw dB (min-max)": [], "enhanced": []}
        noise_px, target_px = {k: [] for k in stacks}, {k: [] for k in stacks}
        for i in idx:
            P = data["power"][i]
            _, st = cv.enhance_spectrogram(P, return_steps=True)
            is_noise = P < 3 * np.median(P)                    # pixels at the noise floor
            for k, img in zip(stacks, (st["raw_linear"], st["raw_db"], st["final"])):
                stacks[k].append(img.ravel())
                noise_px[k].append(img[is_noise].mean())
                target_px[k].append(img[~is_noise].mean())
        agg[c] = {k: {"noise_floor_mean": round(float(np.mean(noise_px[k])), 3),
                      "target_mean": round(float(np.mean(target_px[k])), 3),
                      "contrast_target_minus_noise": round(float(np.mean(target_px[k]) - np.mean(noise_px[k])), 3)}
                  for k in stacks}
        for ax, (k, v) in zip(axes, stacks.items()):
            ax.hist(np.concatenate(v), bins=60, range=(0, 1), histtype="step", lw=2, color=CLASS_COLORS[c],
                    label=c, density=True)
            ax.set_title(k)
            ax.set_xlabel("pixel intensity")
            ax.set_yscale("log")
    axes[0].set_ylabel("density (log)")
    axes[0].legend()
    fig.suptitle("Pixel-intensity histograms over 200 spectrograms per class", y=1.03)
    fig.tight_layout()
    fig.savefig(HISTOGRAMS / "hist_aggregate_by_class.png")
    plt.close(fig)
    hist_stats["aggregate_200_per_class"] = agg
    (METRICS / "histogram_stats.json").write_text(json.dumps(hist_stats, indent=2))

    # ------------------------------------------------------------------ fig05 interpolation
    i = pick(data, data["label"] == "D1", rng)[0]
    img = cv.enhance_spectrogram(data["power"][i])
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    show(axes[0], img, f"original {img.shape[0]} x {img.shape[1]}", extent=None)
    for ax, m in zip(axes[1:], ["nearest", "bilinear", "bicubic"]):
        r = cv.resize_image(img, 224, m)
        show(ax, r[60:120, 60:120], f"{m}: 224 x 224 (zoom)", axes_labels=False, extent=None)
    fig.suptitle("Image sampling: upsampling 128 x 49 -> 224 x 224 with different interpolation", y=1.04)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig05_interpolation.png")
    plt.close(fig)

    # ------------------------------------------------------------------ fig06 affine
    i = pick(data, data["label"] == "seagull", rng)[0]
    img = cv.enhance_spectrogram(data["power"][i])
    h, w = img.shape
    ctr = (w / 2, cv.body_line_row(img))
    cases = [("original", cv.affine_matrix()),
             ("scale (1.1, 0.9)", cv.affine_matrix(scale=(1.1, 0.9), center=ctr)),
             ("shear k = 0.04", cv.affine_matrix(shear=0.04, center=ctr)),
             ("rotation 2 deg", cv.affine_matrix(rotation_deg=2, center=ctr)),
             ("translation (3, -8)", cv.affine_matrix(translation=(3, -8))),
             ("ALL combined: one 3x3 M", cv.affine_matrix(scale=(1.1, 0.9), shear=0.04, rotation_deg=2,
                                                         translation=(3, -8), center=ctr))]
    fig, axes = plt.subplots(1, 6, figsize=(17, 3.6))
    for ax, (t, M) in zip(axes, cases):
        show(ax, cv.apply_affine(img, M), t, axes_labels=False, extent=None)
    M = cases[-1][1]
    fig.text(0.5, -0.12, "M = T(t) T(c) R(theta) Sh(k) S(s) T(-c) =\n" + np.array2string(M, precision=3,
             suppress_small=True), ha="center", family="monospace", fontsize=9)
    fig.suptitle("Single-calculation 2D affine transform (physically constrained)", y=1.06)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig06_affine_transform.png")
    plt.close(fig)

    # ------------------------------------------------------------------ fig07 dual-bird merge
    i1, i2 = pick(data, data["label"] == "seagull", rng, n=2)
    a, b = cv.enhance_spectrogram(data["power"][i1]), cv.enhance_spectrogram(data["power"][i2])
    merged, info = cv.merge_two_birds(a, b, rng, alpha=0.5)
    b_shift = cv.shift_image(b, info["doppler_shift_rows"], info["time_offset_cols"])
    k = pick(data, data["label"] == "seagull and black-headed gull", rng)[0]
    f = pick(data, data["label"] == "sim_flock", rng)[0]
    fig, axes = plt.subplots(1, 6, figsize=(17, 3.6))
    show(axes[0], a, "bird 1 (I1)")
    show(axes[1], b, "bird 2", axes_labels=False)
    show(axes[2], b_shift, f"bird 2 shifted (I2)\nDoppler {info['doppler_shift_rows']:+.1f} bins, "
         f"time {info['time_offset_cols']:+.1f} frames", axes_labels=False)
    show(axes[3], merged, "merged: 0.5 I1 + 0.5 I2", axes_labels=False)
    show(axes[4], cv.enhance_spectrogram(data["power"][k]), "REAL flock\n(seagull + black-headed gull)",
         axes_labels=False)
    show(axes[5], cv.enhance_spectrogram(data["power"][f]), "physics-simulated flock", axes_labels=False)
    fig.suptitle("Overlapping birds: synthetic dual-bird merger vs. real and simulated flocks", y=1.06)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig07_dual_bird_merge.png")
    plt.close(fig)

    # ------------------------------------------------------------------ fig08 domain adaptation
    srng = np.random.default_rng(7)
    seag = dl.segment_to_spectrogram(sim.simulate_bird(srng, "seagull", f_flap=4.0, snr_db=30)[0].ravel())
    pige = dl.segment_to_spectrogram(sim.simulate_bird(srng, "pigeon", f_flap=8.5, snr_db=30)[0].ravel())
    real = cv.enhance_spectrogram(data["power"][pick(data, data["label"] == "seagull", rng)[0]])
    gclut = cv.enhance_spectrogram(dl.segment_to_spectrogram(sim.simulate_ground_clutter(srng, 25)[0].ravel()))
    trash = cv.enhance_spectrogram(dl.segment_to_spectrogram(sim.simulate_trash(srng, 20)[0].ravel()))
    fig, axes = plt.subplots(1, 6, figsize=(17, 3.6))
    show(axes[0], cv.enhance_spectrogram(seag), "simulated seagull\n4 Hz wing beat")
    show(axes[1], cv.enhance_spectrogram(pige), "simulated pigeon\n8.5 Hz wing beat", axes_labels=False)
    show(axes[2], real, "real seagull", axes_labels=False)
    show(axes[3], cv.wingbeat_scale(real, 1.3, 0.95), "wing-beat scaled x1.3\n(pigeon-like spread)", axes_labels=False)
    show(axes[4], cv.inject_clutter(real, gclut, 0.3), "+ ground clutter\nbeta = 0.3", axes_labels=False)
    show(axes[5], cv.inject_clutter(real, trash, 0.3), "+ wind-blown trash\nbeta = 0.3", axes_labels=False)
    fig.suptitle("Airport domain adaptation: wing-beat frequency scaling and perimeter clutter injection", y=1.06)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig08_domain_adaptation.png")
    plt.close(fig)

    # ------------------------------------------------------------------ fig09 mean Doppler profiles
    fig, ax = plt.subplots(figsize=(8, 4))
    for c in CLASS_ORDER:
        idx = np.flatnonzero(data["cls"] == c)
        prof = np.mean([cv.enhance_spectrogram(data["power"][i]).mean(axis=1) for i in idx[::max(1, len(idx) // 300)]],
                       axis=0)
        ax.plot(V_MS, prof, lw=2, color=CLASS_COLORS[c], label=c)
    ax.set_xlabel("radial velocity (m/s)")
    ax.set_ylabel("mean enhanced intensity")
    ax.set_title("Mean Doppler profile per class")
    ax.grid(axis="y")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "fig09_mean_doppler_profile.png")
    plt.close(fig)

    # ------------------------------------------------------------------ fig10 SNR distribution
    fig, ax = plt.subplots(figsize=(8, 4))
    for c in CLASS_ORDER:
        ax.hist(data["snr_db"][data["cls"] == c], bins=40, range=(10, 60), histtype="step", lw=2,
                color=CLASS_COLORS[c], label=c, density=True)
    ax.axvline(dl.MIN_SNR_DB, color=INK_2, ls="--", lw=1)
    ax.text(dl.MIN_SNR_DB + 0.5, ax.get_ylim()[1] * 0.9, f"cut-off {dl.MIN_SNR_DB:.0f} dB", color=INK_2, fontsize=8)
    ax.set_xlabel("peak-to-noise ratio (dB)")
    ax.set_ylabel("density")
    ax.set_title("Signal-to-noise ratio per class (after cleaning)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "fig10_snr_distribution.png")
    plt.close(fig)

    # ------------------------------------------------------------------ fig11 augmented batch
    ds = dl.RadarSpectrogramDataset(data, "train", train=True, p_affine=0.7, p_merge=0.4, p_wingbeat=0.4,
                                    p_clutter=0.4)
    x0, y0 = ds[0]
    print(f"Training dataset: {len(ds)} items, tensor {tuple(x0.shape)} {x0.dtype}, label {y0}")
    fig, axes = plt.subplots(2, 6, figsize=(16, 6))
    for ax, k in zip(axes.ravel(), rng.choice(len(ds), 12, replace=False)):
        img = ds.image(int(k))
        c = ds.classes[ds.label_index(int(ds.idx[k]))]
        ax.imshow(img[..., 0], cmap=SPEC_CMAP, vmin=0, vmax=1)
        ax.set_title(c, color=CLASS_COLORS[c], fontsize=10, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Augmented 224 x 224 training inputs (random affine, dual-bird merge, wing-beat scaling, clutter)",
                 y=1.0)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig11_augmented_training_batch.png")
    plt.close(fig)
    print("Figures written to", FIGURES, "and", HISTOGRAMS)


if __name__ == "__main__":
    main()
