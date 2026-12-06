# Airport Perimeter Radar Micro-Doppler Classification
### Birds vs. Drones vs. Clutter, with Anomaly Detection for Unknown Debris

**MIAI 504: Neural Networks & Deep Learning** · Dr. Zein Al Abidin Ibrahim · 2026/2027
**Repository:** https://github.com/kh0s3/airport_radar_bird_detection

> This README is the living technical log of the project and the blueprint for the final presentation. Each phase adds its section; the status of every task is tracked in [TASK.md](TASK.md).

---

## 1. Problem Statement

Airports sit next to landfills, waste-transfer stations and uncovered trash bins. Food waste attracts large flocks of **seagulls** and **pigeons**, which then cross runways and approach paths. Bird strikes damage engines and windshields, and the risk is highest at low altitude during take-off and landing. At the same time, small **commercial drones** are a growing perimeter threat, and **wind-blown trash** (plastic bags, sheets) produces false alarms.

A perimeter radar sees all of these as small moving targets with similar size and speed. What separates them is their **micro-Doppler signature**: the extra Doppler modulation produced by parts that move relative to the body.

| Target | Moving parts | Micro-Doppler signature |
|---|---|---|
| **Seagull** | Large, slow flapping wings | Periodic wing-beat at about **3–5 Hz**, wide frequency excursions |
| **Pigeon** | Smaller, fast flapping wings | Periodic wing-beat at about **7–10 Hz** |
| **Drone** | Rigid rotor blades spinning at thousands of RPM | Fast, regular **blade flashes** and symmetric spectral lines, far above wing-beat rates |
| **Wind-blown trash / clutter** | No propulsion, tumbling | Irregular, non-periodic, mostly low-frequency energy |
| **Unknown debris** | Anything not seen in training | Must be flagged as an **anomaly**, not forced into a class |

**Goal:** convert radar returns into time-frequency spectrogram images and train deep networks that (1) classify **bird / drone / clutter**, (2) recognize **two or more overlapping birds** (flocks), and (3) flag **unseen objects as anomalies**, then turn the prediction into an **airport deterrent action** (e.g., trigger bird-scaring devices for birds, alert security for drones).

---

## 2. Radar Background and Formulas

### 2.1 Doppler shift
A target moving with radial velocity $v_r$ toward a radar of wavelength $\lambda = c / f_c$ shifts the returned frequency by

$$f_D = \frac{2 v_r}{\lambda}$$

| Radar carrier $f_c$ | Wavelength $\lambda$ | Doppler for $v_r = 10$ m/s |
|---|---|---|
| 24 GHz | 1.25 cm | 1.6 kHz |
| 94 GHz | 3.19 mm | 6.3 kHz |

A flapping wing or spinning blade adds a time-varying velocity on top of the body's motion, so the Doppler frequency oscillates around the body line. This oscillation is the **micro-Doppler** signature.

### 2.2 Short-Time Fourier Transform (STFT)
Raw radar returns are complex IQ samples $x[n]$. A single Fourier transform loses the timing of the micro-motion, so the signal is cut into overlapping windowed frames:

$$X[m, k] = \sum_{n=0}^{N-1} x[n + mH]\, w[n]\, e^{-j 2\pi k n / N_{fft}}$$

- $w[n]$: Hann window of length $N$, $H$: hop between frames, $m$: frame (time) index, $k$: Doppler bin.
- **Spectrogram (power):** $P[m,k] = |X[m,k]|^2$, displayed in dB as $10 \log_{10}(P + \varepsilon)$.
- **Trade-off:** a long window gives fine frequency resolution $\Delta f = f_s / N$ but blurs fast blade flashes in time; a short window does the opposite.
- **Non-coherent range integration:** each of the 5 range cells gets its own STFT and the powers are summed, so a target straddling two range cells is not lost.

| STFT parameter (this project) | Value | Consequence |
|---|---|---|
| Sampling rate $f_s$ (= PRF) | 17 kHz | unambiguous Doppler $\pm 8.5$ kHz $\Rightarrow$ radial velocity $\pm 16.5$ m/s |
| Window $N$ (Hann) | 64 samples (3.8 ms) | $\Delta f = 266$ Hz $\Rightarrow \Delta v = \lambda \Delta f / 2 = 0.52$ m/s |
| Hop $H$ | 4 samples | 49 time frames over the 15 ms dwell |
| FFT size $N_{fft}$ (zero-padded) | 128 | 128 Doppler bins (0.26 m/s spacing) |
| Output image | **128 × 49** | rows = radial velocity (+16.3 m/s top, −16.5 m/s bottom), columns = time |

The hand-written STFT ([src/dataset_loader.py](src/dataset_loader.py), `stft_power`) matches `scipy.signal.stft` to a relative error of $3 \times 10^{-16}$, and a synthetic 2 kHz tone lands in the bin at 1.99 kHz (3.88 m/s).

The spectrogram is a 2D image (time × Doppler), which is why the project uses **CNNs**, the architecture the course applies to images (Lecture 06).

**What the 15 ms dwell can and cannot show.** The scanning antenna illuminates a target for 256 sweeps = 15 ms, while one seagull wing beat (3–5 Hz) lasts 200–330 ms. A single spectrogram therefore shows a 5–15% slice of the wing cycle, not the full periodic pattern. The wing beat appears as the **wing-tip velocity spread** around the body line, $v_{tip} = 2\pi f_{flap}\,\theta_0\,L$ ($\theta_0$: flap amplitude, $L$: semi-span), and as its curvature during the dwell. Seagull: $2\pi \cdot 4 \cdot 0.6 \cdot 0.65 \approx 9.8$ m/s; pigeon: $2\pi \cdot 8.5 \cdot 0.75 \cdot 0.32 \approx 12.8$ m/s. This is why the domain-adaptation augmentation scales the **frequency axis** (§4.5).

---

## 3. Dataset

### 3.1 Dataset card

| Item | Value |
|---|---|
| **Name** | Radar measurements on drones, birds and humans with a 77 GHz FMCW sensor |
| **Source** | Zenodo record [5845259](https://zenodo.org/records/5845259) (v2.0, `.npy`), **CC-BY-4.0** |
| **Reference** | A. Karlsson, M. Jansson, M. Hämäläinen, "Model-Aided Drone Classification Using Convolutional Neural Networks", IEEE Radar Conference 2022 |
| **Sensor** | SAAB SIRS 1600 FMCW radar, **77 GHz** ($\lambda$ = 3.89 mm), 160 MHz bandwidth (≈ 1 m range resolution), PRF 17 kHz, mechanically scanning antenna (18° in 70 ms, 10 Hz scan rate) |
| **Sample format** | one **scan segment** = 5 range cells × 256 azimuth sweeps (15 ms) of complex IQ, centred on the target |
| **Full dataset** | 130 measurements, **75,868 segments**, 1.55 GB |
| **Downloaded subset** | **6,976 segments (142.9 MB)**, see §3.2 |
| **Features** | complex IQ (1280 values per segment) → 128 × 49 spectrogram image |
| **Target variable** | class $\in$ {bird, drone, clutter}; humans kept as an unseen **anomaly** set |
| **Metadata per segment** | label, range (m), time (s), original split, edge-truncation flag |

**Original labels → project classes**

| Project class | Original labels | Real measurements | Spectrograms (after cleaning) |
|---|---|---|---|
| **bird** | seagull (1,079), black-headed gull (920), heron (386), pigeon (28), raven (17), **seagull + black-headed gull flock** (440) | 56 | 2,870 real + 600 simulated |
| **drone** | D1 DJI Matrice 200 V2 (333), D2 DJI Mavic 2 Pro (400), D3 DJI Phantom 3 (340), D4 custom FPV (340), D5 custom Tarot 680 Pro (360), D6 Syma X23W (440) | 44 | 2,213 |
| **clutter** | CR: trihedral corner reflector, a static, very strong return (1,060) | 19 | 1,060 real + 600 simulated trash |
| **anomaly (unseen)** | human_walk (380), human_run (340) | 11 | 720 (never used for training) |

The dataset already contains **real multi-bird recordings** ("seagull and black-headed gull"), which are used as genuine flock samples next to the synthetic dual-bird merges.

### 3.2 Smart partial download
The file is one pickled numpy object array (130 × 6: label, IQ matrix, range, time, split, edge). [scripts/download_data.py](scripts/download_data.py) avoids downloading all 1.55 GB:
1. It walks the pickle byte stream with **HTTP range requests**, reading only the small headers and skipping the big IQ blocks. The file is **never unpickled**, so no code from the download can run.
2. The IQ matrices are stored column-major, so every segment is a contiguous 20 KB block. Only selected blocks are downloaded (≤ 300–800 segments per label, all segments of rare labels).
3. Requests are paced (~1 per second) and honour `Retry-After`, because Zenodo rate-limits anonymous clients (HTTP 429).

Mapping the file cost 0.1 MB; the subset cost 142.9 MB instead of 1,555 MB (**−91%**).

### 3.3 Physics-based supplements
Some cases are rare or missing in the real data: pigeon (1 recording, 28 segments), wind-blown trash (none) and flocks (4 recordings). [src/radar_sim.py](src/radar_sim.py) simulates IQ segments **in exactly the real format** (77 GHz, 17 kHz, 5 × 256), so they pass through the same STFT. Each target is a set of point scatterers:

$$x[n] = \sum_k a_k\, e^{\,j 4\pi r_k(t_n)/\lambda}, \qquad t_n = n / PRF$$

| Simulated case | Model | Count |
|---|---|---|
| **Pigeon** | body + 2 wings × 8 scatterers; flap angle $\theta(t) = \theta_0 \sin(2\pi f_{flap} t + \varphi)$, $f_{flap}$ = 7–10 Hz, semi-span 0.28–0.36 m | 300 |
| **Flock** | 2–4 birds (seagull 3–5 Hz / pigeon 7–10 Hz) with a common flock speed ± 1 m/s | 300 |
| **Wind-blown trash** (clutter) | 20–40 surface patches, wind drift $\mathcal{N}(0, 3)$ m/s, fast irregular flutter 15–60 Hz, tumbling, Rayleigh fading; no periodic wing beat | 600 |
| Ground clutter (augmentation only) | zero-Doppler return with small vegetation sway | pool of 40 |

The simulator is **calibrated on the real data**: measured beam envelope (half-power width 62 sweeps, with its heavy tails), range-cell spread, noise level and SNR range (10th–90th percentile 19.7–43.9 dB). A first version with a Gaussian beam produced spectrograms with hard time edges that real data never shows. A CNN could have used that as a "simulated" shortcut, so it was replaced by the measured envelope.

### 3.4 Exploration findings

| Figure | Finding |
|---|---|
| [fig01](outputs/figures/fig01_class_distribution.png) | Moderate class imbalance in training (bird 2,429 / drone 1,555 / clutter 1,180) → class-weighted loss in Phase 3 |
| [fig02](outputs/figures/fig02_sample_grid.png) | Birds: one narrow body line at their flight speed. Drones: body line near 0 m/s plus **rotor blade flashes** spread over ±15 m/s. Corner reflector: strong 0 m/s line. Humans: limb swing ±5 m/s |
| [fig09](outputs/figures/fig09_mean_doppler_profile.png) | Drones and clutter both peak at 0 m/s (hovering drones, static reflector); drones differ by their wide rotor shoulders. Birds spread over many body speeds |
| [fig10](outputs/figures/fig10_snr_distribution.png) | SNR: clutter ≫ drones > birds (median 61 / 30–38 / 21–27 dB); herons are the weakest targets |

**Risk noted for evaluation:** in this dataset drones mostly hover, so body speed alone separates many drones from birds. A fast-flying drone could look bird-like. The random **Doppler-shift augmentation** (frequency-axis translation, §4.2) is there to stop the CNN relying on body speed alone.

---

## 4. Data Preprocessing and Computer-Vision Pipeline

### 4.1 Cleaning: missing values, duplicates and outliers

| Step | Rule | Removed |
|---|---|---|
| Duplicates | identical (measurement, segment) pairs from overlapping download blocks | 83 |
| Missing values | segments containing NaN / ±inf | 0 |
| Edge-truncated segments | dataset flag: target at the field-of-view edge, missing sweeps **filled with noise** | 21 |
| Low-SNR outliers | peak-to-noise ratio < 12 dB (target indistinguishable from noise); noise floor = **median** pixel (robust statistic, Lecture 04) | 9 |
| Impulsive pixel outliers | clipped at the 99.9th percentile inside each image | per pixel |
| **Kept** | **6,863 real + 1,200 simulated = 8,063 spectrograms** | |

### 4.2 Train / validation / test split (no leakage)
The dataset's own split assigns segments of the **same measurement** to train, val *and* test. Consecutive scans of one bird are 100 ms apart and almost identical, so that split leaks near-duplicates into the test set. Here **every measurement goes entirely to one split**: largest measurements first, each to the split furthest below its 70 / 15 / 15 target, per class.

| Split | bird | drone | clutter | total |
|---|---|---|---|---|
| train | 2,429 | 1,555 | 1,180 | **5,164** |
| val | 520 | 338 | 240 | **1,098** |
| test | 521 | 320 | 240 | **1,081** |
| anomaly (humans, never trained) | | | | **720** |

### 4.3 Image enhancement ([src/cv_preprocessing.py](src/cv_preprocessing.py), `enhance_spectrogram`)

| # | Operation | Formula |
|---|---|---|
| 1 | Outlier clipping | $P \leftarrow \min(P,\ P_{99.9\%})$ |
| 2 | Noise-floor normalisation (robust) | $r = P / \operatorname{median}(P)$, so the noise floor ≈ 1 |
| 3 | **Logarithmic transform** | $s = c \log(1 + r)$, $\ c = 1/\log(1 + r_{max})$ $\Rightarrow s \in [0,1]$ |
| 4 | Noise suppression | $s' = \max\!\big(0,\ \frac{s - t}{1 - t}\big)$, $\ t = c \log(1 + 3)$: pixels below 3 × noise floor (≈ 4.8 dB) → 0 |
| 5 | **Gamma correction** | $s'' = (s')^{\gamma}$, $\ \gamma = 0.6 < 1$: lifts faint wing-tip / blade echoes |
| 6 | **Alpha blending** | $I = \alpha\, s'' + (1-\alpha)\, \operatorname{minmax}(10\log_{10} P)$, $\ \alpha = 0.7$ |

Min-max scaling $x' = \frac{x - x_{min}}{x_{max} - x_{min}}$ and the log transform $x' = \log(x+1)$ are the Lecture 04 normalisation formulas; step 6 keeps 30% of the plain dB texture so the enhancement does not erase weak structure. See [fig04](outputs/figures/fig04_enhancement_steps.png).

**Histogram evidence** ([hist_aggregate_by_class.png](outputs/histograms/hist_aggregate_by_class.png), per class in `outputs/histograms/`, numbers in [histogram_stats.json](outputs/metrics/histogram_stats.json), 200 spectrograms per class):

| Class | Noise-floor mean: raw dB → enhanced | Target − noise contrast: raw dB → enhanced |
|---|---|---|
| bird | 0.312 → **0.094** (−70%) | 0.331 → **0.414** (+25%) |
| drone | 0.293 → **0.088** (−70%) | 0.291 → **0.359** (+23%) |
| clutter | 0.220 → **0.066** (−70%) | 0.338 → **0.421** (+25%) |

In raw dB, the noise floor is a broad hump at 0.2–0.4 overlapping the target pixels; after enhancement it collapses into a narrow peak near 0.05–0.15 while target pixels spread over a flat tail up to 1.0. Raw *linear* power is useless as an image: 95% of its pixels sit below 0.05.

### 4.4 Image sampling and the single 3 × 3 affine matrix
**Resizing** 128 × 49 → **224 × 224 × 3** (ResNet input): **bicubic** interpolation for upsampling (cubic on 4 × 4 neighbours), area averaging when downsampling (anti-aliasing). The grey image is repeated over the 3 channels. Comparison of nearest / bilinear / bicubic: [fig05](outputs/figures/fig05_interpolation.png).

**Affine transform in one calculation.** Scaling, shear, rotation and translation are composed into **one** homogeneous matrix about the body-line centre $c$:

$$M = T(t)\; T(c)\; R(\theta)\; Sh(k)\; S(s_x, s_y)\; T(-c)$$

$$S = \begin{bmatrix} s_x & 0 & 0\\ 0 & s_y & 0\\ 0&0&1\end{bmatrix},\;
Sh = \begin{bmatrix} 1 & k & 0\\ 0 & 1 & 0\\ 0&0&1\end{bmatrix},\;
R = \begin{bmatrix} \cos\theta & -\sin\theta & 0\\ \sin\theta & \cos\theta & 0\\ 0&0&1\end{bmatrix},\;
T(t) = \begin{bmatrix} 1 & 0 & t_x\\ 0 & 1 & t_y\\ 0&0&1\end{bmatrix}$$

All pixel coordinates are stacked into a $3 \times (H \cdot W)$ matrix $P$ and mapped in **one product** $P_{src} = M^{-1} P$ (inverse mapping), then sampled bilinearly. Out-of-image pixels are mirror-reflected so no flat patch appears. The implementation matches `cv2.warpAffine` to $3 \times 10^{-6}$.

**Physical constraints** (the axes must stay time and Doppler): rotation ±2°, shear ±0.04, scale 0.9–1.1, time shift ±8%, Doppler shift ±6% of the band. A **translation along the frequency axis is a Doppler shift** (different radial speed); along the time axis it is a **time offset**. Example matrix (scale (1.1, 0.9), shear 0.04, rotation 2°, translation (3, −8)): see [fig06](outputs/figures/fig06_affine_transform.png).

### 4.5 Overlapping birds and airport domain adaptation

**Synthetic dual-bird merger** (`merge_two_birds`): bird 2 is translated by a Doppler shift (±3–10% of the band, a slightly different speed) and a time offset (±5–25% of the dwell, a different wing phase), then

$$I_{merged} = \alpha\, I_1 + (1 - \alpha)\, I_2^{shifted}, \qquad \alpha \sim \mathcal{U}(0.4, 0.6)$$

and rescaled to [0, 1]. Training uses three kinds of multi-bird data: **real flocks** (440), **physics-simulated flocks** (300), and on-the-fly merges (25% of bird training samples). See [fig07](outputs/figures/fig07_dual_bird_merge.png).

**Wing-beat frequency scaling** (`wingbeat_scale`): one affine matrix scales the Doppler axis around the body line by $s_f \in [0.75, 1.35]$ (pigeon ≈ 1.3 × seagull wing-tip speed) and the time axis by $s_t \in [0.9, 1.1]$.

**Perimeter clutter injection** (`inject_clutter`): $I = (1 - \beta) I + \beta\, C$, $\beta \sim \mathcal{U}(0.1, 0.3)$, with $C$ a simulated ground-clutter or wind-blown-trash spectrogram. See [fig08](outputs/figures/fig08_domain_adaptation.png).

### 4.6 Training-time augmentation and tensors
`RadarSpectrogramDataset` ([src/dataset_loader.py](src/dataset_loader.py)) returns `(3 × 224 × 224 float32 tensor, class index)`. Training samples get, independently: random affine (p = 0.5), dual-bird merge (birds, p = 0.25), wing-beat scaling (birds, p = 0.3), clutter injection (p = 0.3). Validation, test and anomaly samples are only enhanced and resized. Normalisation: ImageNet mean/std for ResNet50, or z-score $x' = (x - \mu)/\sigma$ with training-set statistics for the custom CNN. Example batch: [fig11](outputs/figures/fig11_augmented_training_batch.png).

### 4.7 Reproduce
```bash
.venv\Scripts\python scripts\download_data.py            # ~143 MB, about 10 min on 4G
.venv\Scripts\python scripts\explore_and_preprocess.py   # builds data/processed, all figures (~25 s)
```
Add `--rebuild` to regenerate `data/processed/spectrograms.npz`.

---

## 5. Pipeline Overview


```
raw IQ / MAT / CSV  ->  STFT spectrogram  ->  CV preprocessing  ->  augmentation  ->  models  ->  evaluation  ->  live demo
                         (dB, 2D image)      resize 224x224x3     dual-bird merge    custom CNN    confusion matrix  Streamlit
                                             3x3 affine           Doppler shift      ResNet50 TL   P / R / F1        deterrent alert
                                             log / gamma          clutter injection  autoencoder   ROC / PR
```

| Phase | Content | Rubric |
|---|---|---|
| 1 | Environment, Git, scaffolding | — |
| 2 | Dataset, STFT, CV preprocessing, augmentation, histograms | Dataset 10%, Preprocessing 20% |
| 3 | Baseline CNN step by step, anomaly autoencoder | Model creation 20%, Course integration 10% |
| 4 | Hyperparameter search, ResNet50 transfer learning | Tuning 20%, Transfer 15% |
| 5 | Evaluation, Jupyter notebook | Evaluation 5% |
| 6 | Streamlit classroom demo | Presentation |

---

## 6. Environment and Hardware

| Item | Value |
|---|---|
| OS | Windows 11 |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU, **4 GB VRAM** |
| Python | 3.12 (`.venv`) |
| Deep-learning framework | PyTorch **2.6.0+cu124** (CUDA 12.4), torchvision 0.21.0, torchaudio 2.6.0 |
| cuDNN | 9.1.0 |
| Main libraries | NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2, OpenCV 5.1.0, scikit-learn 1.9.1, Matplotlib 3.11.2, Seaborn 0.13.2, Streamlit 1.68.0, Jupyter |
| GPU check | `torch.cuda.is_available() = True`, fp32 + mixed-precision (fp16) matrix products verified on the GPU |

**4 GB VRAM constraint:** batch sizes stay around 16–32 at 224×224, and ResNet50 fine-tuning uses **mixed precision (AMP)** to halve activation memory.

### Setup
```bash
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python scripts/verify_env.py
```

---

## 7. Project Structure

```
airport_radar_bird_detection/
├── data/
│   ├── raw/karlsson_77ghz/   # index.json, subset.npz (6,976 IQ segments) (git-ignored)
│   ├── processed/            # spectrograms.npz (8,063 x 128 x 49), build_report.json (git-ignored)
│   └── synthetic/            # reserved for exported synthetic samples (git-ignored)
├── src/
│   ├── config.py             # paths, classes, seed, device
│   ├── radar_sim.py          # physics-based micro-Doppler simulator (birds, flocks, trash, clutter)
│   ├── dataset_loader.py     # STFT, cleaning, split, PyTorch Dataset + augmentation
│   ├── cv_preprocessing.py   # resize, 3x3 affine, log/gamma/alpha, dual-bird merge, histograms
│   ├── plot_style.py         # shared colours and spectrogram colormap
│   ├── models.py, train.py   (Phase 3)
│   ├── tune.py, transfer.py  (Phase 4)
│   └── evaluate.py           (Phase 5)
├── scripts/
│   ├── verify_env.py               # GPU / library check
│   ├── download_data.py            # partial range-request download from Zenodo
│   └── explore_and_preprocess.py   # build dataset, dataset card, all Phase 2 figures
├── outputs/
│   ├── figures/        # fig01-fig11 (exploration + preprocessing)
│   ├── histograms/     # before/after pixel histograms
│   └── metrics/        # dataset_card.json, histogram_stats.json
├── saved_models/       # .pth checkpoints (git-ignored)
├── MIAI504_Radar_Project.ipynb   (Phase 5)
├── app_demo.py                   (Phase 6)
├── TASK.md, README.md, requirements.txt
```

---

## 8. Results Log

*Filled in from Phase 3 onward (baseline metrics, tuning table, transfer-learning comparison, confusion matrices, key figures in `outputs/`).*
