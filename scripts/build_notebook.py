"""Build MIAI504_Radar_Project.ipynb (the submission notebook) from source.

Run from the project root:
    .venv\\Scripts\\python scripts\\build_notebook.py
    .venv\\Scripts\\jupyter nbconvert --to notebook --execute --inplace MIAI504_Radar_Project.ipynb
The notebook loads the saved checkpoints and metrics (no 75-minute retraining) and recomputes
the key numbers live, so it executes in about two minutes on the RTX 3050.
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(s: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s: str) -> None:
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


# =====================================================================================
md(r"""
# Airport Perimeter Radar Micro-Doppler Classification
## Birds vs. Drones vs. Clutter, with Detection of Unknown Objects

**MIAI 504: Neural Networks & Deep Learning** · Dr. Zein Al Abidin Ibrahim · 2026/2027
**Repository:** https://github.com/kh0s3/airport_radar_bird_detection

This notebook is the project deliverable. It follows the eight steps of the project specification and is organised by the seven grading criteria. Every result is produced by the code in `src/` and `scripts/`; the notebook loads the saved checkpoints and metrics and **recomputes the key numbers live** (no 75-minute retraining), so it runs in about two minutes on a laptop RTX 3050 (4 GB).

| Section | Specification step | Grading criterion |
|---|---|---|
| 1 | Problem and context | |
| 2 | 1. Dataset selection | **Dataset Selection & Exploration (10%)** |
| 3 | 2. Data preprocessing | **Data Preprocessing (20%)** |
| 4 | 3. Step-by-step model creation, 6. Integration of course topics | **Step-by-Step Model Creation (20%)**, **Integration of Course Topics (10%)** |
| 5 | 4. Hyperparameter tuning | **Hyperparameter Tuning (20%)** |
| 6 | 5. Transfer learning | **Transfer Learning (15%)** |
| 7 | 7. Evaluation and interpretation | **Evaluation & Interpretation (5%)** |
| 8 | 8. Delivery: conclusions, challenges, reproducibility | |

**Headline results on the held-out test set** (recordings never used for any decision):

| Model | Test accuracy | Test macro-F1 |
|---|---|---|
| Baseline custom CNN (built step by step) | 0.852 | 0.849 |
| Tuned custom CNN | 0.846 | 0.835 |
| **ResNet50, ImageNet-pretrained, fine-tuned** | **0.887** | **0.882** |
""")

code(r"""
# Setup: project modules, GPU, reproducibility.
# All heavy lifting lives in src/ (documented modules); this notebook calls it.
%matplotlib inline
import json, sys, time, inspect
from pathlib import Path
import numpy as np, pandas as pd, torch, cv2
from IPython.display import Image, display, Markdown, Code

# project root: this folder (repository) or ./resources (submission package)
ROOT = next(p for p in (Path.cwd(), Path.cwd() / "resources", Path.cwd().parent) if (p / "src" / "config.py").exists())
sys.path.insert(0, str(ROOT))
from src import dataset_loader as dl, cv_preprocessing as cv, radar_sim as sim, models
from src.config import CLASSES, set_seed, get_device
from src.plot_style import apply_style, CLASS_COLORS, SPEC_CMAP, plt
apply_style()
set_seed()
device = get_device()
torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = False, True   # reproducible numbers
M, F = ROOT / "outputs" / "metrics", ROOT / "outputs" / "figures"
pd.set_option("display.precision", 3)

def show(fig_name, width=1100):
    display(Image(filename=str(F / fig_name), width=width))

def source(obj):
    display(Code(inspect.getsource(obj), language="python"))

print(f"Python {sys.version.split()[0]} | PyTorch {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
print(f"GPU: {torch.cuda.get_device_name(0)}, {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB")
""")

# =====================================================================================
md(r"""
## 1. Problem Statement: Birds, Drones and Trash at the Airport Perimeter

Landfills and open trash near airports attract large flocks of **seagulls** and **pigeons** that cross runways and approach paths; bird strikes damage engines at take-off and landing. Small **commercial drones** are a growing perimeter threat, and **wind-blown trash** (plastic bags, sheets) produces false alarms. A perimeter radar sees all of them as small moving targets of similar size and speed.

What separates them is the **micro-Doppler signature**: the extra Doppler modulation of parts that move relative to the body. A target with radial speed $v_r$ shifts the frequency of a radar with wavelength $\lambda$ by

$$f_D = \frac{2 v_r}{\lambda}, \qquad \lambda = \frac{c}{f_c} = 3.89\ \text{mm at } f_c = 77\ \text{GHz}.$$

| Target | Moving parts | Micro-Doppler signature |
|---|---|---|
| Seagull | large, slow wings (3–5 Hz beat) | body line + wing-tip velocity spread |
| Pigeon | small, fast wings (7–10 Hz beat) | larger wing-tip speed $v_{tip} = 2\pi f_{flap}\theta_0 L$ |
| Drone | rotor blades at thousands of RPM | fast **blade flashes** spread over ±15 m/s |
| Clutter / trash | static or tumbling | 0 m/s line / irregular smear |
| Unknown (e.g. a person) | limbs | must be flagged, not forced into a class |

**Goal:** turn radar returns into time–frequency images (spectrograms) and train CNNs that classify **bird / drone / clutter**, cope with **overlapping birds (flocks)**, stay correct for **moving drones**, and **flag unknown objects**. The output drives an airport action: bird deterrent for birds, security alert for drones.
""")

# =====================================================================================
md(r"""
## 2. Dataset Selection & Exploration (10%)

### 2.1 Dataset card

| Item | Value |
|---|---|
| Name | *Radar measurements on drones, birds and humans with a 77 GHz FMCW sensor* |
| Source | Zenodo record 5845259 (CC-BY-4.0); Karlsson, Jansson, Hämäläinen, IEEE Radar Conference 2022 |
| Sensor | SAAB SIRS 1600 FMCW radar, 77 GHz, 160 MHz bandwidth (≈ 1 m range resolution), PRF 17 kHz, scanning antenna (10 Hz) |
| One sample | a scan segment: 5 range cells × 256 sweeps (15 ms) of complex IQ = 1,280 complex values |
| Full dataset | 130 measurements, 75,868 segments, 1.55 GB |
| Used here | **6,976 segments** downloaded (143 MB instead of 1.55 GB, see below) + 1,200 physics-based simulations |
| Target variable | class ∈ {bird, drone, clutter}; humans kept aside as **unseen unknown objects** |

**Why this dataset:** it contains **real raw radar IQ** (so our own STFT is needed), the airport-relevant birds (**seagulls, pigeons**, gulls, herons, ravens), a real **mixed-flock** label (*seagull + black-headed gull*), **six drone types**, a corner reflector (static clutter) and walking/running people.

**Smart partial download** (`scripts/download_data.py`): the file is one pickled numpy array. The script walks the byte stream with HTTP range requests, never unpickling it (no code from the internet is executed), and fetches only the selected 20 KB segment blocks, with pacing to respect Zenodo's rate limit.

### 2.2 Exploring the processed dataset
""")

code(r"""
# Load the processed dataset (built by scripts/explore_and_preprocess.py).
data = dl.load_processed()
df = pd.DataFrame({k: data[k] for k in ("label", "cls", "source", "split", "group", "snr_db")})
print(f"{len(df)} spectrograms of {data['power'].shape[1]} Doppler bins x {data['power'].shape[2]} time frames")
summary = (df.groupby(["cls", "label", "source"])
             .agg(spectrograms=("label", "size"), recordings=("group", "nunique"), median_snr_db=("snr_db", "median"))
             .reset_index())
summary
""")

code(r"""
# Split sizes per class. Humans form the 'anomaly' set and are never used for training.
pd.crosstab(df["cls"], df["split"], margins=True).loc[["bird", "drone", "clutter", "anomaly", "All"],
                                                     ["train", "val", "test", "anomaly", "All"]]
""")

md(r"""
**Class balance.** Training holds 2,429 birds, 1,555 drones and 1,180 clutter samples, a moderate imbalance that is corrected later with a class-weighted loss. Rare cases are supplemented by physics-based simulation (§3.3): pigeons (1 real recording), flocks (4 real recordings) and wind-blown trash (none in the dataset).
""")

code(r"""show("fig01_class_distribution.png")""")

code(r"""show("fig02_sample_grid.png")""")

md(r"""
**What the spectrograms show.** Birds: a narrow body line at their flight speed. Drones: a body line near 0 m/s plus **rotor blade flashes** spread over ±15 m/s. Corner reflector: a strong 0 m/s line. Humans: limb swing within ±5 m/s. An important observation for later: the dataset's drones mostly **hover** (body line at 0 m/s), a cue a network could exploit as a shortcut.
""")

code(r"""
# Mean Doppler profile per class and SNR distribution (exploration)
show("fig09_mean_doppler_profile.png", 700); show("fig10_snr_distribution.png", 700)
""")

# =====================================================================================
md(r"""
## 3. Data Preprocessing & Computer-Vision Pipeline (20%)

### 3.1 Missing values, duplicates, outliers and the split
""")

code(r"""
report = json.loads((ROOT / "data" / "processed" / "build_report.json").read_text())
pd.Series(report["cleaning"], name="segments").to_frame()
""")

md(r"""
| Step | Rule |
|---|---|
| Duplicates | identical (measurement, segment) pairs removed |
| Missing values | segments containing NaN / ±inf (none found) |
| Edge-truncated segments | dataset flag: missing sweeps were **filled with noise** by the data provider → removed |
| Low-SNR outliers | peak-to-noise ratio < 12 dB: target not distinguishable from noise → removed. The noise floor is estimated with the **median** pixel, a robust statistic (Lecture 04 robust scaling) |
| Pixel outliers | clipped at the 99.9th percentile inside each image |

**Split without leakage.** The dataset's own split puts segments of the *same recording* in train, validation and test. Consecutive scans of one bird are 100 ms apart and nearly identical, so that split would leak. Here **each recording goes entirely to one split** (70 / 15 / 15 per class). The check below proves no recording is shared.
""")

code(r"""
groups = {s: set(df.loc[df.split == s, "group"]) for s in ("train", "val", "test", "anomaly")}
shared = {(a, b): len(groups[a] & groups[b]) for a in groups for b in groups if a < b}
print("recordings shared between splits:", shared)
assert all(v == 0 for v in shared.values())
""")

md(r"""
### 3.2 From raw IQ to a spectrogram: the Short-Time Fourier Transform

A single FFT loses *when* the wings or blades move, so the slow-time signal $x[n]$ is cut into overlapping Hann-windowed frames:

$$X[m,k] = \sum_{n=0}^{N-1} x[n+mH]\,w[n]\,e^{-j2\pi kn/N_{fft}}, \qquad P[m,k] = |X[m,k]|^2$$

| Parameter | Value | Consequence |
|---|---|---|
| Sampling rate (PRF) | 17 kHz | velocities ±16.5 m/s |
| Window $N$ | 64 (3.8 ms) | resolution $\Delta v = \lambda f_s / (2N) = 0.52$ m/s |
| Hop $H$, $N_{fft}$ | 4, 128 | **128 × 49** image (Doppler × time) |

Each of the 5 range cells gets its own STFT and the powers are summed (non-coherent integration). The implementation, written out explicitly:
""")

code(r"""source(dl.stft_power)""")

code(r"""
# Live check: our STFT vs scipy's, and a raw drone segment turned into a spectrogram.
from scipy import signal
x = np.exp(2j * np.pi * 2000 * np.arange(256) / sim.PRF) + 0.1 * np.random.default_rng(0).standard_normal(256)
P = dl.stft_power(x)
f, t, Z = signal.stft(x, fs=sim.PRF, window=np.hanning(64), nperseg=64, noverlap=60, nfft=128,
                      return_onesided=False, boundary=None, padded=False, scaling="spectrum")
Ps = np.flip(np.fft.fftshift(np.abs(Z * np.hanning(64).sum()) ** 2, axes=0), axis=0)
print(f"max relative difference vs scipy.signal.stft: {np.abs(P - Ps).max() / P.max():.1e}")
print(f"a 2 kHz test tone appears at {dl.doppler_axis_hz()[P.mean(1).argmax()]:.0f} Hz "
      f"= {dl.velocity_axis_ms()[P.mean(1).argmax()]:.2f} m/s")
show("fig03_stft_pipeline.png")
""")

md(r"""
### 3.3 Physics-based supplements for sparse cases

`src/radar_sim.py` simulates IQ **in exactly the real format** (77 GHz, 17 kHz, 5 × 256) as a sum of point scatterers $x[n] = \sum_k a_k e^{j4\pi r_k(t_n)/\lambda}$: flapping birds (flap angle $\theta(t) = \theta_0\sin(2\pi f_{flap}t + \varphi)$, seagull 3–5 Hz, pigeon 7–10 Hz), flocks of 2–4 birds, and wind-blown trash (fast irregular flutter, no periodic beat). It is **calibrated on the real data** (measured beam envelope, noise level, SNR range). A first version with a Gaussian beam produced hard time edges that real data never has, a shortcut a CNN could have learned, so it was replaced by the measured envelope.
""")

md(r"""
### 3.4 Image enhancement: log transform, gamma correction, alpha blending

| # | Operation | Formula |
|---|---|---|
| 1 | Outlier clipping | $P \leftarrow \min(P, P_{99.9\%})$ |
| 2 | Noise-floor normalisation (robust) | $r = P / \mathrm{median}(P)$ |
| 3 | **Log transform** (Lecture 04: $x' = \log(x+1)$) | $s = c\log(1+r),\ c = 1/\log(1+r_{max})$ |
| 4 | Noise suppression | $s' = \max\!\big(0, \frac{s-t}{1-t}\big)$, $t = c\log(1+3)$ |
| 5 | **Gamma correction** | $s'' = (s')^{\gamma},\ \gamma = 0.6 < 1$ (lifts faint wing-tip echoes) |
| 6 | **Alpha blending** | $I = \alpha s'' + (1-\alpha)\,\mathrm{minmax}(10\log_{10}P)$, $\alpha = 0.7$ |
""")

code(r"""
# Live: every enhancement step on one seagull spectrogram
i = int(np.flatnonzero((data["label"] == "seagull") & (data["snr_db"] > 25))[0])
final, steps = cv.enhance_spectrogram(data["power"][i], return_steps=True)
fig, axes = plt.subplots(1, 6, figsize=(17, 3))
for ax, (k, img) in zip(axes, steps.items()):
    ax.imshow(img, aspect="auto", cmap=SPEC_CMAP, vmin=0, vmax=1); ax.set_title(k); ax.set_xticks([]); ax.set_yticks([])
plt.show()
""")

code(r"""
# Histogram evidence: noise floor pushed down, target contrast raised (200 spectrograms per class)
hs = json.loads((M / "histogram_stats.json").read_text())["aggregate_200_per_class"]
pd.DataFrame({c: {"noise floor, raw dB": v["raw dB (min-max)"]["noise_floor_mean"],
                  "noise floor, enhanced": v["enhanced"]["noise_floor_mean"],
                  "contrast, raw dB": v["raw dB (min-max)"]["contrast_target_minus_noise"],
                  "contrast, enhanced": v["enhanced"]["contrast_target_minus_noise"]} for c, v in hs.items()}).T
""")

code(r"""show("../histograms/hist_aggregate_by_class.png")""")

md(r"""
**Observation.** In raw dB the noise floor is a broad hump at 0.2–0.4 that overlaps the target pixels. After enhancement the noise-floor mean drops by **70%** (e.g. bird 0.312 → 0.094) and target-to-noise contrast rises by **23–25%** for every class.

### 3.5 Image sampling and the single 3 × 3 affine matrix

Spectrograms are resized 128 × 49 → **224 × 224 × 3** with **bicubic** interpolation (area averaging when downsampling) and the grey image is repeated over 3 channels. Scaling, shear, rotation and translation are composed into **one homogeneous matrix** about the body-line centre $c$:

$$M = T(t)\,T(c)\,R(\theta)\,Sh(k)\,S(s_x,s_y)\,T(-c)$$

All pixel coordinates are mapped in **one matrix product** $P_{src} = M^{-1}P$. To keep the axes physical, rotation is limited to ±2° and shear to ±0.04; a translation along the frequency axis **is a Doppler shift**, along time a time offset.
""")

code(r"""source(cv.affine_matrix)""")

code(r"""
img = cv.enhance_spectrogram(data["power"][i])
Mx = cv.affine_matrix(scale=(1.1, 0.9), shear=0.04, rotation_deg=2, translation=(3, -8),
                      center=(img.shape[1] / 2, cv.body_line_row(img)))
print("M =\n", np.round(Mx, 4))
ours = cv.apply_affine(img, Mx, fill=0.0)
ref = cv2.warpAffine(img, Mx[:2].astype(np.float32), img.shape[::-1], flags=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
print(f"single-product warp vs cv2.warpAffine, max difference: {np.abs(ours - ref)[5:-5, 5:-5].max():.1e}")
print("resized to", cv.to_three_channels(cv.resize_image(img, 224)).shape)
show("fig06_affine_transform.png")
""")

md(r"""
### 3.6 Overlapping birds and airport domain adaptation

* **Dual-bird merger:** bird 2 gets a slightly different radial speed (Doppler shift of 3–10% of the band) and wing phase (time offset of 5–25%), then $I_{merged} = \alpha I_1 + (1-\alpha) I_2$, $\alpha \sim U(0.4, 0.6)$. Training also includes **440 real flock** spectrograms and 300 physics-simulated flocks.
* **Wing-beat scaling:** one affine matrix scales the Doppler axis around the body line by 0.75–1.35 (a pigeon's wing tips move ≈ 1.3× faster than a seagull's).
* **Perimeter clutter injection:** $I = (1-\beta)I + \beta C$, $\beta \sim U(0.1, 0.3)$, with simulated ground clutter or wind-blown trash $C$.
""")

code(r"""show("fig07_dual_bird_merge.png"); show("fig08_domain_adaptation.png")""")

md(r"""
### 3.7 Normalisation and the training tensors

Custom CNNs use **z-score** normalisation $x' = (x-\mu)/\sigma$ with statistics of the training images (Lecture 04); ResNet50 uses the ImageNet mean/std it was trained with. Augmentation runs on the fly, and only on the training split.
""")

code(r"""
norm = dl.zscore_stats(data)
train_ds = dl.RadarSpectrogramDataset(data, "train", train=True, normalize=norm, doppler_classes=["bird", "drone"])
xb, yb = train_ds[0]
print(f"z-score: mean {norm[0][0]:.3f}, std {norm[1][0]:.3f} | one training item: {tuple(xb.shape)} {xb.dtype}, "
      f"label {CLASSES[yb]} | training items: {len(train_ds)}")
show("fig11_augmented_training_batch.png")
""")

# =====================================================================================
md(r"""
## 4. Step-by-Step Model Creation (20%) & Integration of Course Topics (10%)

### 4.1 Training set-up and course concepts

| Concept (lecture) | Used as |
|---|---|
| Cross-entropy + Softmax (L04) | class-weighted loss $J(\theta) = -\frac{1}{n}\sum_i w_{y_i}\log\hat y_{i,y_i}$, $w_c = \frac{N}{K N_c}$ |
| Mini-batch gradient descent, **Adam** (L04) | batch 32, $\eta = 10^{-3}$, bias-corrected moments |
| Learning-rate schedule (L02) | halve $\eta$ when validation macro-F1 stalls |
| **He initialisation** (L04) | $w \sim \mathcal N(0, \sqrt{2/n_{in}})$ for ReLU layers |
| Activations (L02, L04) | ReLU vs LeakyReLU vs ELU vs GELU compared |
| Convolution, ReLU, pooling, FC (L06) | the four CNN operations in every model |
| Output size, parameter count (L06) | $o = \lfloor (i-k+2p)/s\rfloor + 1$, params $=(k_hk_wd_{in}+1)d_{out}$ |
| **Dropout**, **L2 weight decay**, data augmentation (L04) | regularisation in S5 |
| Early stopping (L04) | patience 6 on validation macro-F1 |
| $N = O(W/\varepsilon)$ (L04) | explains S1's overfitting |
| Transfer learning (L05) | ResNet50, §6 |
| BatchNorm (beyond the notes) | z-score normalisation inside the network |

Mixed precision (fp16) keeps peak VRAM ≤ 846 MB on the 4 GB GPU.

### 4.2 The architectures
""")

code(r"""
source(models.conv_block); source(models.BaselineCNN); source(models.DeepCNN)
for name, m in [("S1/S2 BaselineCNN", models.BaselineCNN()), ("S3-S5 DeepCNN", models.DeepCNN())]:
    out = m(torch.zeros(1, 3, 224, 224))
    print(f"{name}: {models.count_parameters(m):,} parameters, output {tuple(out.shape)}")
fc = models.BaselineCNN().classifier[1]
print(f"S1's single FC layer: {fc.in_features:,} inputs x 3 + 3 = {sum(p.numel() for p in fc.parameters()):,} parameters "
      f"(98% of the model); DeepCNN replaces it with global average pooling (classifier = 771 parameters)")
""")

md(r"""
### 4.3 Step-by-step progression (validation split)

Each step changes **one** idea so its effect is measurable. S1–S4 use no augmentation; S5 adds regularisation and augmentation.
""")

code(r"""
s3 = pd.DataFrame(json.loads((M / "phase3" / "summary.json").read_text()))
s3["recall bird/drone/clutter"] = s3["val_recall"].map(lambda r: " / ".join(f"{r[c]:.3f}" for c in CLASSES))
s3["train min"] = s3["train_time_s"] / 60
s3[["name", "desc", "params", "best_epoch", "val_acc", "val_macro_f1", "recall bird/drone/clutter", "train min",
    "peak_vram_mb"]]
""")

code(r"""show("fig12_phase3_learning_curves.png")""")

md(r"""
**What each step showed**
* **S1 overfits at once:** 99.7% training accuracy by epoch 6 while validation loss rises 0.61 → 1.66. With ~306k parameters and 5,164 training images, Lecture 04's $N = O(W/\varepsilon)$ is far from met.
* **S2 (He + BatchNorm)** gives no gain on a 2-layer net and is over-confident (validation loss 3.5–6.3); these tools matter for *deep* networks.
* **S3 (4 conv blocks + global average pooling)** is the best plain model (0.877) with only 27% more parameters: parameters moved from one huge FC layer into shared convolution filters (Lecture 06 weight sharing).
* **Activations (S4):** ReLU 0.877 ≥ ELU 0.868 ≥ GELU 0.863 ≥ LeakyReLU 0.860, a spread within run-to-run noise; ReLU is at least as good and cheapest (Lecture 06's choice).
* **S5a** (Dropout 0.3 + L2) changes little; **S5** variants add augmentation, see the shortcut study next.

### 4.4 Discovery and fix of a shortcut: the hovering drones

The dataset's drones mostly hover, so their body line sits at 0 m/s. A network can learn "energy at 0 m/s = drone" instead of the rotor micro-Doppler. **Test:** shift the validation drones to a fixed radial speed (an exact circular roll of the Doppler axis, 0.258 m/s per bin) and measure drone recall.
""")

code(r"""
diag = json.loads((M / "phase3" / "doppler_diagnostic.json").read_text())
pd.DataFrame({n: {f"{int(k):+d} m/s": v["drones_only"]["drone_recall"] for k, v in sorted(r.items(), key=lambda kv: int(kv[0]))}
              for n, r in diag.items()}).T
""")

code(r"""show("fig13_doppler_shift_diagnostic.png", 800)""")

md(r"""
* **The shortcut was real:** S3 recognises 0.905 of hovering drones but only 0.704 when they move.
* **Doppler-shift augmentation removes it**, but shifting *every* class (S5) is physically wrong: a static corner reflector shifted to flight speed looks like a bird's body line, so bird/drone recall dropped.
* **Shifting only targets that can move (bird, drone)** keeps the invariance (worst case 0.817, only −2 points) → **S5_movers is the Phase-3 baseline**, selected by *robust* macro-F1 averaged over all shifts.

### 4.5 Unknown objects: autoencoder vs. feature-space distance

A **convolutional autoencoder** (65,817 parameters, MSE loss) was trained on known classes only; reconstruction error was meant to flag unseen objects. Thresholds are the 95th percentile of validation known-class scores (5% false alarms); the 720 human recordings were never trained on.
""")

code(r"""
an = json.loads((M / "phase3" / "anomaly.json").read_text())["scores"]
pd.DataFrame({n: {"AUROC": r["auroc"], "humans detected": r["detection_rate"],
                  "false alarms (val known)": r["false_alarm_rate_val"]} for n, r in an.items()}).T
""")

code(r"""show("fig14_ae_reconstructions.png"); show("fig15_anomaly_scores.png")""")

md(r"""
**The autoencoder fails (AUROC 0.574)**, and the reason is instructive: reconstruction error measures image *complexity*, not *novelty*. Humans are recorded at high SNR and give smooth spectrograms that are easy to rebuild, while low-SNR birds are grainy and hard to rebuild (smaller latents and dense bottlenecks were also tried: AUROC 0.36–0.57). **Distance in the CNN's learned feature space** works: the cosine distance to the 10th nearest training feature of the S3 CNN reaches **AUROC 0.873** and flags 41% of humans at 5% false alarms. This kNN detector (`saved_models/anomaly_knn.pt`) is the system's unknown-object gate.
""")

# =====================================================================================
md(r"""
## 5. Hyperparameter Tuning (20%)

**Search space** (Lecture 04): learning rate {1e-3, 3e-4, 1e-4}, dropout {0.2, 0.4}, optimiser {Adam + L2 1e-4, **AdamW** decoupled decay 1e-2}, batch size {16, 32}. AdamW applies the Lecture 04 shrink $w \leftarrow (1-\eta\alpha)w$ directly instead of passing the L2 gradient through Adam's adaptive denominator.

**Method: successive halving** (random/grid search with early stopping). The 8 trials form a full 2×2×2 factorial over dropout × optimiser × batch size with the learning rate balanced across them. Round 1: all 8 train 6 epochs. Round 2: the best 3 **resume** to 20 epochs (patience 4). **Selection score** = mean(validation macro-F1, worst-case shifted-drone F1), so no trial can win through the hovering shortcut. Every run keeps the moving-targets-only Doppler shift. Total: 13.0 GPU-minutes.
""")

code(r"""
tune = json.loads((M / "tuning_results.json").read_text())
tt = pd.read_csv(M / "tuning_results.csv")
tt[["id", "lr", "dropout", "optimizer", "batch_size", "round", "epochs_run", "best_epoch", "val_macro_f1",
    "worst_shift_drone_f1", "score"]].sort_values("score", ascending=False)
""")

code(r"""
print("Main effect of each level (mean round-1 score):")
display(pd.DataFrame([(f, lvl, v) for f, lv in tune["round1_main_effects_on_score"].items() for lvl, v in lv.items()],
                     columns=["hyperparameter", "level", "mean score"]))
fr = tune["final_retrain"]
print(f"Winner {tune['best_trial']}: {tune['best_cfg']['optimizer']}, lr {tune['best_cfg']['lr']}, dropout "
      f"{tune['best_cfg']['dropout']}, batch {tune['best_cfg']['batch_size']} -> retrained with the full budget "
      f"(30 epochs, patience 6): val macro-F1 {fr['val_macro_f1']:.3f}, worst shifted-drone F1 {fr['worst_shift_drone_f1']:.3f}")
show("fig17_tuning.png")
""")

md(r"""
**Interpretation.** lr 3e-4 > 1e-3 > 1e-4 (1e-4 is too slow for the budget), dropout 0.2 > 0.4, batch 16 > 32 (more, noisier updates), Adam ≈ AdamW. All effects are 1–1.5 points, smaller than the epoch-to-epoch noise of validation F1 (T1 jumps from 0.53 to 0.77 between epochs 7 and 8), so they are tendencies, not proofs. **The tuned model (0.831) does not beat the baseline (0.841)**: the winner is almost the baseline's own configuration, which shows the baseline already sat in the best region. The larger gain came from transfer learning.
""")

# =====================================================================================
md(r"""
## 6. Transfer Learning (15%)

**Lecture 05 conditions:** (1) same input format: yes, after resizing to 224 × 224 × 3 with ImageNet normalisation; (2) far more data for Task A: 1.28 M ImageNet photos vs 5,164 spectrograms; (3) useful low-level features: *uncertain*, since Lecture 05 warns that photo models can transfer poorly to spectrograms (negative transfer). So it was tested.

**Model:** torchvision ResNet50 (`IMAGENET1K_V2`), the 1000-class layer replaced by Dropout 0.3 → Linear 2048 → 3.
* **Stage A, feature extraction ("freeze the network"):** whole backbone frozen, including BatchNorm statistics; only the new head trains (lr 1e-3).
* **Stage B, fine-tuning:** from the best Stage-A weights, **unfreeze `layer3` + `layer4`** with **discriminative learning rates**: head 1e-4, unfrozen blocks **1e-5 (10× lower)** so the pretrained filters change gently. Early stopping on validation macro-F1.
""")

code(r"""
source(models.ResNet50Classifier)
r50 = models.ResNet50Classifier()
for stage, blocks in [("Stage A (frozen)", ()), ("Stage B (layer3 + layer4)", ("layer3", "layer4"))]:
    r50.set_trainable(blocks)
    print(f"{stage}: {models.count_parameters(r50):,} trainable of {models.count_parameters(r50, False):,}")
del r50
""")

code(r"""
tr = json.loads((M / "transfer_results.json").read_text())
pd.DataFrame({s: {"trainable params": tr[k]["trainable_params"], "epochs (best)": f"{len(tr[k]['history'])} ({tr[k]['best_epoch']})",
                  "val acc": tr[k]["val_acc"], "val macro-F1": tr[k]["val_macro_f1"],
                  "worst shifted-drone F1": tr[k]["shifted"]["worst_drone_f1"],
                  "GPU min": tr[k]["train_time_s"] / 60, "peak VRAM MB": tr[k]["peak_vram_mb"]}
              for s, k in [("Stage A: frozen", "stage_a"), ("Stage B: fine-tuned", "stage_b")]}).T
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
for ax, k in zip(axes, ("stage_a", "stage_b")):
    h = pd.DataFrame(tr[k]["history"])
    ax.plot(h.epoch, h.train_loss, color="#84b9f3", lw=2, label="train loss")
    ax.plot(h.epoch, h.val_loss, color="#0e3d7e", lw=2, label="validation loss")
    ax.plot(h.epoch, h.val_macro_f1, color="#f47230", lw=2, label="validation macro-F1")
    ax.set_title(k.replace("_", " ").title()); ax.set_xlabel("epoch"); ax.grid(axis="y")
axes[0].legend(); plt.show()
""")

code(r"""
comp = pd.read_csv(M / "model_comparison.csv")
display(comp[["model", "params_trainable", "params_total", "val_macro_f1", "worst_shift_macro_f1",
              "worst_shift_drone_f1", "train_min", "peak_train_vram_mb", "val_pass_ms_per_image"]])
show("fig16_model_comparison.png")
""")

md(r"""
**Interpretation.**
* **Transfer works despite the domain gap:** a single linear layer on frozen photo features reaches 0.805, with much calmer validation loss than the custom CNNs.
* **Fine-tuning layer3 + layer4 gives the best model of the project** (validation macro-F1 0.877; worst-case 0.864), at the cost of 60× more parameters and ~2× slower inference (3 ms per spectrogram, still far faster than the radar's 10 Hz scan).
* **ResNet50 features do not detect unknown objects better** (kNN AUROC 0.728 ImageNet / 0.688 fine-tuned vs 0.873 for S3): the more invariant a model is trained to be, the more it maps any moving target into the known classes. Hence the final system uses **two models**: ResNet50 to classify, S3 features to flag unknowns.
""")

code(r"""
pd.DataFrame({n: {"AUROC": r["auroc"], "humans detected @ 5% false alarms": r["detection_rate"]}
              for n, r in tr["knn_anomaly"].items()}).T
""")

# =====================================================================================
md(r"""
## 7. Final Test-Set Evaluation & Interpretation (5%)

The test split (1,081 spectrograms from 34 recordings: 27 real, 7 simulated groups) was used **once**, after every design decision was fixed on validation. The cell below **recomputes the final model's test metrics live** from its checkpoint.
""")

code(r"""
from sklearn.metrics import classification_report, confusion_matrix
from src.train import load_model, evaluate
from src.engine import make_loader
t0 = time.time()
model, ck = load_model(ROOT / "saved_models" / "resnet50_finetuned.pth", device)
test_ds = dl.RadarSpectrogramDataset(data, "test", normalize=ck["norm"])
ev = evaluate(model, make_loader(test_ds, 64, False, workers=0), device)
pred = ev["probs"].argmax(1)
print(f"ResNet50 fine-tuned on {len(test_ds)} test spectrograms ({time.time() - t0:.1f} s):\n")
print(classification_report(ev["y"], pred, target_names=CLASSES, digits=3))
print("confusion matrix (rows = true bird / drone / clutter):\n", confusion_matrix(ev["y"], pred))
""")

code(r"""
te = json.loads((M / "test_evaluation.json").read_text())
assert abs(te["models"]["ResNet50 fine-tuned"]["macro_f1"]
           - classification_report(ev["y"], pred, output_dict=True)["macro avg"]["f1-score"]) < 1e-9
pd.DataFrame({n: {"accuracy": r["accuracy"], "macro precision": r["macro_precision"], "macro recall": r["macro_recall"],
                  "macro-F1": r["macro_f1"], "(validation macro-F1)": r["val_macro_f1"],
                  **{f"F1 {c}": r["per_class"][c]["f1-score"] for c in CLASSES},
                  "worst shifted-drone F1 (±4, ±8 m/s)": r["worst_shift_drone_f1"],
                  "worst shifted macro-F1": r["worst_shift_macro_f1"]} for n, r in te["models"].items()}).T
""")

code(r"""show("fig18_test_confusion_matrices.png"); show("fig19_test_roc_pr.png")""")

md(r"""
**Generalisation.** Test scores match validation (ResNet50 0.882 vs 0.877; baseline 0.849 vs 0.841), so the validation-based choices did not overfit. Fine-tuned ResNet50 is best overall (+3.3 macro-F1 points over the baseline, one-vs-rest ROC-AUC ≥ 0.980 for every class). The baseline keeps a slightly higher **drone** F1 (0.907 vs 0.889): ResNet50 calls 24 corner-reflector samples "drone", which lowers its drone precision.

### 7.1 Sub-labels: flocks, pigeons and an unseen species
""")

code(r"""
pd.read_csv(M / "test_sublabels.csv")
""")

code(r"""show("fig22_test_sublabels_shift.png")""")

md(r"""
* The **real mixed flock** (seagull + black-headed gull) is recognised 15/15 by all models; **ravens**, a species absent from training, reach 0.941 with ResNet50.
* **Simulated flocks** are the hardest bird sub-label (0.72): the simulator's flocks smear into broad bands that resemble its wind-blown trash (an overlap between two simulators, not a weakness on real flocks).
* Drone recall stays 0.85–0.89 (F1) when test drones fly at ±4 to ±8 m/s: the hovering shortcut fix holds on unseen recordings.

### 7.2 Error analysis
""")

code(r"""show("fig21_error_analysis.png")""")

md(r"""
Three failure modes: (1) **very strong corner-reflector returns (70 dB SNR) → "drone"**: the scanning beam creates symmetric Doppler sidebands at ±5 and ±10 m/s that mimic rotor flashes; an amplitude/SNR cue or CFAR pre-filtering would separate them. (2) **Simulated flock → "clutter"** (simulator overlap, above). (3) **Weak drones (14 dB SNR) → "bird"**: the rotor flashes are buried in noise.

### 7.3 The complete airport pipeline: classification + unknown-object gate

ResNet50 classifies; the kNN gate (S3 features, threshold fixed on validation) overrides the decision with **"unknown"** when a target is far from every training example. Evaluated on the 1,081 test targets **plus the 720 unseen human recordings**:
""")

code(r"""
ts = te["two_stage_pipeline"]
pd.Series({"unknown (humans) detected": ts["unknown_detection_rate"], "  walking": ts["unknown_detection_by_label"]["human_walk"],
           "  running": ts["unknown_detection_by_label"]["human_run"],
           "known test targets wrongly flagged unknown": ts["false_unknown_rate_test_known"],
           "known-class accuracy, classifier alone": ts["known_accuracy_classifier_only"],
           "known-class accuracy, after the gate": ts["known_accuracy_after_gate"],
           "4-way accuracy (bird/drone/clutter/unknown)": ts["four_way_accuracy"],
           "4-way macro-F1": ts["four_way_macro_f1"]}, name="value").to_frame()
""")

code(r"""show("fig20_two_stage_pipeline.png")""")

md(r"""
**Interpretation.** Without the gate, the classifier would call every person a bird (48%), clutter (42%) or drone (10%). The gate catches **41%** of the unknowns (50% of runners) but also flags **8.7%** of known test targets (more than the 5% calibrated on validation, mostly clutter at 18%), lowering known-class accuracy from 0.887 to 0.820. Two caveats: (a) the 720 humans also served to *choose* the detector in Phase 3 (autoencoder vs kNN, S3 vs ResNet50 features), so these numbers are slightly optimistic; (b) unknown detection remains the weakest part of the system.

### 7.4 Airport deterrent actions

| Pipeline output | Airport action |
|---|---|
| bird (single or flock) | trigger bio-acoustic / laser deterrent at the perimeter sector, log for wildlife-hazard management |
| drone | alert airport security / counter-UAS team with sector and time |
| clutter | no action (suppress alarm) |
| unknown | ask a human operator to check the camera feed |
""")

# =====================================================================================
md(r"""
## 8. Conclusions, Challenges and Reproducibility

**Final model performance (held-out test set):** fine-tuned ResNet50 reaches **accuracy 0.887 and macro-F1 0.882** (bird 0.903, drone 0.889, clutter 0.854), up from 0.849 for the step-by-step custom CNN; hyperparameter tuning did not improve the custom CNN further (0.835).

**Challenges and how they were solved**

| Challenge | Solution |
|---|---|
| 1.55 GB dataset over a 4G connection | HTTP range requests: only 143 MB downloaded, the pickle never executed |
| Rare pigeons, flocks, no wind-blown trash | physics-based micro-Doppler simulator calibrated on real data |
| Leakage in the original split | split by recording, verified in §3.1 |
| Simulated samples with a give-away artefact (hard time edges) | measured beam envelope instead of a Gaussian |
| Hovering-drone shortcut (drone recall 0.905 → 0.704 when moving) | Doppler-shift augmentation on moving targets only |
| Autoencoder cannot detect unknowns (AUROC 0.574) | kNN distance in CNN feature space (AUROC 0.873) |
| 4 GB GPU, slow CPU augmentation | mixed precision, 2 DataLoader workers (17 → 10 s/epoch), `channels_last` disabled (9× slower here) |
| Noisy validation scores | early stopping, robust selection metrics, full-budget retrain of the tuned model |

**Limitations and next steps:** one radar and one site; a 15 ms dwell shows only a slice of a wing beat (multi-scan tracking could add the full wing-beat rhythm); strong static reflectors can look like drones (add an amplitude/SNR feature); the unknown-object gate catches only 41% of people at 9% false alarms (train with more diverse "known" clutter, or add an explicit person class if people are expected at the perimeter).

**Reproduce** (from the project folder, Python 3.12 venv with CUDA PyTorch):
```
python scripts/download_data.py            # 143 MB subset of Zenodo 5845259
python scripts/explore_and_preprocess.py   # dataset, figures 1-11
python -m src.train --exp all              # step-by-step CNNs (~52 GPU-min)
python -m src.train_autoencoder            # unknown-object detectors
python -m src.tune                         # hyperparameter search (~17 GPU-min)
python -m src.transfer                     # ResNet50 stages A/B (~8 GPU-min)
python -m src.compare_models; python -m src.evaluate
```

**References.** A. Karlsson, M. Jansson, M. Hämäläinen, "Model-Aided Drone Classification Using Convolutional Neural Networks," IEEE Radar Conference, 2022 (dataset: Zenodo 5845259). K. He et al., "Deep Residual Learning for Image Recognition," CVPR 2016. MIAI 504 lecture notes 01–07.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3 (.venv)", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
out = ROOT / "MIAI504_Radar_Project.ipynb"
nbf.write(nb, out)
print(f"wrote {out} with {len(cells)} cells "
      f"({sum(c.cell_type == 'code' for c in cells)} code, {sum(c.cell_type == 'markdown' for c in cells)} markdown)")
