# Airport Perimeter Radar Micro-Doppler Classification
### Birds vs. Drones vs. Clutter, with Anomaly Detection for Unknown Debris

**MIAI 504: Neural Networks & Deep Learning** · Dr. Zein Al Abidin Ibrahim · 2026/2027
**Repository:** https://github.com/kh0s3/airport_radar_bird_detection

> This README is the living technical log of the project and the blueprint for the final presentation. Each phase adds its section; the status of every task is tracked in [TASK.md](TASK.md).

---

## Results at a Glance

| | |
|---|---|
| **Task** | classify airport-perimeter radar targets from 77 GHz micro-Doppler spectrograms: **bird / drone / clutter**, and flag **unknown objects** |
| **Data** | Zenodo 5845259 (real 77 GHz FMCW IQ): 6,863 real + 1,200 physics-simulated spectrograms, split **by recording** (no leakage); 720 human recordings kept as unseen unknowns |
| **Best classifier** | **ResNet50 (ImageNet), fine-tuned `layer3` + `layer4`**: held-out **test accuracy 0.887, macro-F1 0.882** (custom CNN: 0.852 / 0.849) |
| **Robustness** | drones shifted to ±4 / ±8 m/s: worst-case test drone F1 0.850, macro-F1 0.862 (hovering-drone shortcut found and fixed) |
| **Flocks / unseen species** | real mixed flock 15/15 correct; ravens (never seen in training) 94% correct |
| **Unknown objects** | kNN distance on CNN features: AUROC 0.873 (validation); flags 41% of unseen people at ~9% false alarms on test; a convolutional autoencoder failed (AUROC 0.574) |
| **Hardware** | laptop RTX 3050 (4 GB), mixed precision, peak VRAM ≤ 846 MB; ≈ 76 GPU-minutes of training in total |
| **Deliverables** | [MIAI504_Radar_Project.ipynb](MIAI504_Radar_Project.ipynb) (executed end to end in 17 s); `submission/`: 13-slide deck `MIAI504_Presentation.pptx` + `submission_package_light.zip` (103.5 MB) / `submission_package_full.zip` (286.5 MB) |
| **Live demo** | `.venv\Scripts\python -m streamlit run demo\app_demo.py` → http://127.0.0.1:8501 (offline, local only): 10 unseen scenarios, radial-velocity slider, live flock merger |

| Model (test split, 1,081 spectrograms) | Accuracy | Macro-P | Macro-R | **Macro-F1** |
|---|---|---|---|---|
| Baseline custom CNN (S5_movers, built step by step) | 0.852 | 0.844 | 0.858 | 0.849 |
| Tuned custom CNN (successive-halving search) | 0.846 | 0.842 | 0.831 | 0.835 |
| **ResNet50 fine-tuned (transfer learning)** | **0.887** | **0.875** | **0.890** | **0.882** |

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

## 7. Model Development: Step-by-Step CNN, Unknown Objects, Tuning and Transfer Learning (Phases 3–4)

All models train on the RTX 3050 (4 GB) with **mixed precision** (`torch.autocast` fp16 + `GradScaler`), batch size **32** at **224 × 224 × 3**, peak VRAM **≤ 846 MB**. Every decision uses the **validation** split; the test split stays untouched until Phase 5. Code: [src/models.py](src/models.py), [src/train.py](src/train.py), [src/train_autoencoder.py](src/train_autoencoder.py).

### 7.1 Training set-up (course concepts)

| Choice | Value | Course justification |
|---|---|---|
| Loss | class-weighted cross-entropy $J(\theta) = -\frac{1}{n}\sum_i w_{y_i} \log \hat{y}_{i,y_i}$, $\ w_c = \frac{N}{K N_c}$ (bird 0.71, drone 1.11, clutter 1.46) | Lecture 04 cross-entropy; weights correct the class imbalance |
| Output | Softmax $\hat{y}_c = e^{z_c} / \sum_j e^{z_j}$ (inside the loss) | Lecture 04 |
| Optimiser | **Adam**, lr $10^{-3}$, mini-batch 32 | Lecture 04 (Adam, mini-batch GD) |
| LR schedule | ×0.5 when validation macro-F1 stalls 2 epochs | Lecture 02 learning-rate types |
| Stopping | early stopping: 6 epochs without validation macro-F1 gain, max 20 (30 with augmentation); best epoch kept | Lecture 04 stopping criteria |
| Input normalisation | z-score $x' = (x - \mu)/\sigma$, $\mu = 0.149$, $\sigma = 0.174$ from training images | Lecture 04 |
| Model selection metric | **macro-F1** (mean of per-class F1), robust to imbalance | |
| Speed | 10–18 s per epoch; data pipeline 1.2 ms per augmented sample | `channels_last` memory format was 9× slower on this GPU, so it is disabled |

### 7.2 Architectures

**S1 / S2: baseline, 2 conv blocks** (output size $o = \lfloor (i - k + 2p)/s \rfloor + 1$, Lecture 06)

| Layer | Output | Parameters $(k_h k_w d_{in} + 1)\, d_{out}$ |
|---|---|---|
| Input | 224 × 224 × 3 | |
| Conv 3×3, p = 1 → ReLU → MaxPool 2×2 | 112 × 112 × 16 | $(3\cdot3\cdot3+1)\cdot16 = 448$ |
| Conv 3×3, p = 1 → ReLU → MaxPool 2×2 | 56 × 56 × 32 | $(3\cdot3\cdot16+1)\cdot32 = 4{,}640$ |
| Flatten → FC | 3 | $100{,}352 \cdot 3 + 3 = $ **301,059** |
| **Total** | | **306,147**, of which **98% in the single FC layer** |

**S3–S5: deep CNN, 4 conv blocks + global average pooling**

| Block | Layers | Output |
|---|---|---|
| 1 | Conv 3×3 (32) → BatchNorm → activation → MaxPool | 112 × 112 × 32 |
| 2 | Conv 3×3 (64) → BatchNorm → activation → MaxPool | 56 × 56 × 64 |
| 3 | Conv 3×3 (128) → BatchNorm → activation → MaxPool | 28 × 28 × 128 |
| 4 | Conv 3×3 (256) → BatchNorm → activation → MaxPool | 14 × 14 × 256 |
| Head | AdaptiveAvgPool2d(1) → Flatten → Dropout → FC 256 → 3 | 3 |
| **Total** | 4 blocks with more filters but **389,667** parameters; the classifier is only 771 | |

- **He (Kaiming) initialisation** $w \sim \mathcal{N}(0, \sqrt{2/n_{in}})$ keeps activations from vanishing or exploding (Lecture 04).
- **BatchNorm2d** normalises each channel over the mini-batch, $\hat{x} = \frac{x - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}$, then $y = \gamma \hat{x} + \beta$. It makes the conv bias redundant, so it is removed. *(BatchNorm is beyond the lecture notes; it applies the Lecture 04 z-score idea inside the network.)*
- **Global average pooling** replaces Flatten: each of the 256 feature maps becomes one number, removing the 301k-parameter FC layer.
- **Dropout** $p = 0.3$ before the classifier, and **L2 weight decay** $\alpha = 10^{-4}$ (Lecture 04).

### 7.3 Step-by-step results (validation split, 1,098 spectrograms)

| Step | Change (one idea per step) | Params | Epochs (best) | Val acc | **Val macro-F1** | Recall bird / drone / clutter | GPU time | Peak VRAM |
|---|---|---|---|---|---|---|---|---|
| S1 | 2 conv blocks + FC, ReLU, default init | 306,147 | 15 (9) | 0.880 | 0.860 | 0.935 / 0.876 / 0.767 | 2.5 min | 717 MB |
| S2 | + He init + BatchNorm | 306,195 | 17 (11) | 0.872 | 0.855 | 0.912 / 0.893 / 0.758 | 3.0 min | 316 MB |
| S3 | 4 conv blocks + GAP, ReLU | 389,667 | 20 (17) | **0.893** | **0.877** | 0.917 / 0.905 / 0.821 | 5.2 min | 772 MB |
| S4 | S3 with **LeakyReLU** | 389,667 | 14 (8) | 0.878 | 0.860 | 0.927 / 0.876 / 0.775 | 3.6 min | 662 MB |
| S4 | S3 with **ELU** | 389,667 | 19 (13) | 0.883 | 0.868 | 0.919 / 0.867 / 0.829 | 4.9 min | 662 MB |
| S4 | S3 with **GELU** | 389,667 | 14 (8) | 0.880 | 0.863 | 0.915 / 0.882 / 0.800 | 3.6 min | 846 MB |
| S5a | ReLU + Dropout 0.3 + L2 $10^{-4}$ | 389,667 | 20 (17) | 0.887 | 0.870 | 0.954 / 0.858 / 0.783 | 5.2 min | 662 MB |
| S5 | S5a + full augmentation, Doppler shift on **all** classes | 389,667 | 22 (16) | 0.827 | 0.813 | 0.867 / 0.781 / 0.804 | 6.5 min | 662 MB |
| **S5_movers** | S5a + full augmentation, Doppler shift on **bird + drone only** | 389,667 | 30 (27) | 0.854 | 0.841 | 0.877 / 0.840 / 0.825 | 8.8 min | 773 MB |
| S5_noshift | ablation: S5 without Doppler shift | 389,667 | 30 (25) | 0.871 | 0.856 | 0.902 / 0.858 / 0.821 | 8.7 min | 663 MB |

Total CNN training: **51.9 GPU-minutes** for 10 runs. Learning curves: [fig12](outputs/figures/fig12_phase3_learning_curves.png).

**What each step showed**
- **S1 overfits immediately:** training accuracy reaches 99.7% at epoch 6 (100% from epoch 8) while validation loss rises from 0.61 to 1.66. With $W \approx 306$k parameters and only $N = 5{,}164$ training images, Lecture 04's rule $N = O(W/\varepsilon)$ (≈ 3 million examples for 10% error) is far from met.
- **S2 (He + BatchNorm) gives no gain on a 2-layer net** and is *over-confident* from the start: validation loss stays at 3.5–6.3 (S1: 0.6–1.7) while accuracy holds at 0.81–0.87, i.e. its wrong answers are given with near-certain probabilities. BN and He initialisation help *deep* networks against vanishing gradients, so their value appears in S3.
- **S3 (depth + GAP) is the best plain model** (+1.7 macro-F1 points over S1) with only 27% more parameters; the parameters moved from one huge FC layer into convolution filters (weight sharing, Lecture 06).
- **Activation study (S4): ReLU wins** (0.877) over ELU (0.868), GELU (0.863) and LeakyReLU (0.860), matching Lecture 06's choice. The spread (1.7 points) is within run-to-run noise, so the honest conclusion is that ReLU is at least as good and is the cheapest to compute.
- **Dropout + L2 (S5a)** changes little on validation (0.870 vs 0.877) but raises bird recall to 0.954.
- **Validation curves are jumpy** for every model because each split contains whole recordings: one difficult recording moves several percentage points at once.

### 7.4 Task 3.0: the hovering-drone shortcut (Doppler-shift diagnostic)

The dataset's drones mostly hover, so their body line sits at 0 m/s. To test whether a model recognises the **rotor micro-Doppler** or only "energy at 0 m/s", the validation drones are shifted by a fixed radial speed (exact circular Doppler roll, 0.258 m/s per bin) and drone recall is measured ([fig13](outputs/figures/fig13_doppler_shift_diagnostic.png)):

| Drone recall when drones move at | −8 | −4 | −2 | **0** | +2 | +4 | +8 m/s | worst | **robust macro-F1** |
|---|---|---|---|---|---|---|---|---|---|
| S3 (no augmentation) | 0.737 | 0.740 | 0.754 | **0.905** | 0.781 | 0.704 | 0.746 | 0.704 | 0.835 |
| S5a (dropout + L2) | 0.731 | 0.719 | 0.743 | 0.858 | 0.754 | 0.678 | 0.728 | 0.678 | 0.830 |
| S5 (shift all classes) | 0.778 | 0.781 | 0.781 | 0.781 | 0.778 | 0.781 | 0.781 | 0.778 | 0.820 |
| S5_noshift | 0.793 | 0.805 | 0.790 | 0.858 | 0.799 | 0.778 | 0.790 | 0.778 | 0.835 |
| **S5_movers (final)** | **0.820** | **0.817** | **0.834** | 0.840 | **0.817** | **0.817** | **0.817** | **0.817** | **0.836** |

*Robust macro-F1 = validation macro-F1 averaged over all nine shifts (−8 … +8 m/s) with every class shifted.*

**Findings**
1. **The shortcut is real.** S3's drone recall is 0.905 for hovering drones but drops to 0.704 once they move: about 20 points of its best score came from body speed, not from the rotors.
2. **Doppler-shift augmentation removes it.** S5's recall is flat (0.78 ± 0.002) at every speed.
3. **Shifting the static clutter class is physically wrong.** A corner reflector is stationary by definition; shifted, it looks like a bird's single narrow body line, so S5 lost bird and drone recall. Shifting **only targets that can move** (S5_movers) keeps the invariance (worst-case drone recall **0.817**, a drop of only 2 points from hovering) without that confusion.
4. **Final baseline = S5_movers** ([saved_models/baseline_cnn.pth](saved_models/)), chosen by robust macro-F1 (0.836) and worst-case drone recall. Its unshifted validation macro-F1 (0.841) is lower than S3's 0.877, but part of S3's advantage is the shortcut, which would fail on a drone that flies.

### 7.5 Task 3.3: unknown-object ("Else") detection

**Protocol.** Detectors learn only from known classes (training split). Each threshold $\tau$ = **95th percentile** of the score on validation known-class samples (1,098), so 5% of known targets are flagged by design. The **720 human recordings** (380 walking, 340 running) were never used to train or tune anything, including $k$, which was fixed a priori.

**Convolutional autoencoder** ([saved_models/anomaly_ae.pth](saved_models/)): input 1 × 128 × 48 (native resolution: upsampling adds no information), encoder 3 strided convs 16-32-64 + 1×1 bottleneck to 8 × 16 × 6 = 768 values (8× compression), mirrored transposed-conv decoder, Sigmoid output, **MSE loss**, Adam $10^{-3}$, 60 epochs, Doppler-roll augmentation, **65,817 parameters, 29 s on the GPU, 242 MB VRAM**. Anomaly score $e(x) = \frac{1}{HW}\sum_{ij}(x_{ij} - \hat{x}_{ij})^2$, $\tau = 0.00103$.

| Anomaly score (higher = more unfamiliar) | **AUROC** | Humans detected at $\tau$ (walk / run) | False alarms bird / drone / clutter |
|---|---|---|---|
| Autoencoder reconstruction MSE | 0.574 | **0.1%** (0.3% / 0.0%) | 5.8% / 0.0% / 10.4% |
| Final CNN softmax, $1 - \max_c p_c$ | 0.711 | 14.3% (10.3% / 18.8%) | 7.3% / 4.4% / 0.8% |
| Feature Mahalanobis distance (S3 features) | 0.765 | 17.9% (14.2% / 22.1%) | 7.7% / 0.3% / 5.8% |
| **Feature kNN distance (S3 features, k = 10)** | **0.873** | **40.8%** (32.6% / 50.0%) | 10.4% / 0.0% / 0.4% |

ROC curves and score histograms: [fig15](outputs/figures/fig15_anomaly_scores.png); reconstructions: [fig14](outputs/figures/fig14_ae_reconstructions.png).

**Why the autoencoder fails, and what works instead**
- **Reconstruction error measures image complexity, not novelty.** Humans are recorded at high SNR (median 59 dB) and give smooth, clean spectrograms that are *easy* to rebuild, while many known samples are low-SNR birds whose grainy noise is hard to rebuild. The AE therefore rebuilds unknown people as well as known targets (fig14). Smaller latent sizes (2 channels) and dense bottlenecks (16–32 values) were also tested: all scored AUROC 0.36–0.47 (unknowns reconstructed *better*), and scoring only the 2–5% worst pixels did not help (≤ 0.57).
- **The CNN classifier is over-confident on unknowns:** it labels 61% of humans as *bird*, 32% as *clutter*, 7% as *drone*, often with high probability, so softmax confidence alone catches only 14%.
- **Distances in the learned feature space work best.** The 256-d global-average-pooled features of the CNN encode *what* the target is. A person's limb-swing pattern lands far from every known training example: **kNN cosine distance** $s(x) = 1 - \cos\big(f(x), f_{(10)}\big)$ to the 10th nearest training feature reaches **AUROC 0.873** and flags **41% of humans (50% of runners)** at a 5% false-alarm rate. This is the **operational unknown-object detector** ([saved_models/anomaly_knn.pt](saved_models/): S3 backbone + 5,164 normalised training features + $\tau = 0.01575$).
- **The S3 features are used, not the final classifier's:** S5_movers was trained to be *invariant* to speed shifts and clutter overlays, so its features discard some of the detail that separates a person (feature kNN AUROC 0.766 with S5_movers vs 0.873 with S3).
- **Limitation:** at a 5% false-alarm budget more than half of the unknowns still pass, and birds cause most false alarms (10.4%). Phase 4's ImageNet-pretrained ResNet50 features are a candidate to improve this.

### 7.6 Saved artefacts

| File | Content |
|---|---|
| `saved_models/baseline_cnn.pth` | final Phase 3 classifier = S5_movers (weights, config, z-score stats, classes) |
| `saved_models/anomaly_ae.pth` | convolutional autoencoder + MSE threshold |
| `saved_models/anomaly_knn.pt` | kNN unknown-object detector: backbone `phase3/S3.pth`, feature bank, k, threshold |
| `saved_models/phase3/*.pth` | every step's best checkpoint |
| `outputs/metrics/phase3/` | per-run histories (`S*.json`), `summary.json`, `doppler_diagnostic.json`, `final_choice.json`, `anomaly.json`, training logs |

```bash
.venv\Scripts\python -m src.train --exp all        # all CNN steps + diagnostic (~52 GPU-min)
.venv\Scripts\python -m src.train_autoencoder      # autoencoder + anomaly scores (~2 min)
```

---

### 7.7 Phase 4 set-up: one engine, same rules

Phase 4 code: [src/engine.py](src/engine.py) (training loop that can resume, worst-case shift evaluation), [src/tune.py](src/tune.py), [src/transfer.py](src/transfer.py), [src/compare_models.py](src/compare_models.py).
- **Every run keeps the moving-targets-only Doppler shift** (bird and drone, never static clutter), so no model can re-learn the hovering-drone shortcut.
- **Mixed precision** (fp16 autocast + GradScaler), batch 16 / 32, early stopping on validation macro-F1.
- **Worst-case shifted scores:** validation drones are shifted to −8, −4, +4, +8 m/s; the *minimum* drone F1 and macro-F1 over the four shifts are reported.
- **Speed:** augmentation now runs in 2 persistent DataLoader worker processes, each with its own random seed, overlapping the GPU step: 17 s → **10 s per CNN epoch**. Workers receive a lean copy of the dataset (enhanced images + labels only) to fit in the 4 GB of free RAM.

| Phase 4 GPU budget | Minutes |
|---|---|
| Hyperparameter search (8 trials, successive halving) | 13.0 |
| Final retrain of the winning configuration | 3.7 |
| ResNet50 Stage A (frozen) | 1.8 |
| ResNet50 Stage B (fine-tuned) | 4.9 |
| **Total training** | **23.4** (+ ≈ 2 min of evaluation) |

Peak VRAM in Phase 4: **≤ 773 MB** of 4 GB.

### 7.8 Task 4.1: hyperparameter tuning (successive halving)

**Search space** (Lecture 04): learning rate $\eta \in \{10^{-3}, 3\cdot10^{-4}, 10^{-4}\}$, dropout $\in \{0.2, 0.4\}$, optimiser $\in$ {Adam with L2 penalty $\alpha = 10^{-4}$, AdamW with decoupled weight decay $10^{-2}$}, batch size $\in \{16, 32\}$.

- **Adam vs AdamW.** Adam adds the L2 gradient $\alpha w$ *before* dividing by its adaptive denominator $\sqrt{\hat v_t}$, so weights with large gradient history are barely regularised. AdamW applies the Lecture 04 shrink factor $w \leftarrow (1 - \eta\alpha)\,w$ separately from the gradient step ("decoupled weight decay"), so every weight decays equally.
- **Design.** The 8 trials are a **full 2 × 2 × 2 factorial** over (dropout, optimiser, batch size), with the learning rate balanced across them (3 / 3 / 2 trials), so each factor's average effect can be measured.
- **Budget = successive halving** (random/grid search with early stopping): round 1 trains all 8 trials for 6 epochs; the best 3 **resume** (same weights, optimiser and scheduler state) up to epoch 20 with patience 4.
- **Selection score** $= \frac{1}{2}\big(\text{val macro-F1} + \text{worst shifted-drone F1}\big)$: a trial cannot win by being accurate only on hovering drones.

| Trial | lr | Dropout | Optimiser | Batch | Round-1 val F1 | Round-1 worst shifted-drone F1 | Round-1 score | Final (after round 2) val F1 / worst drone F1 / score |
|---|---|---|---|---|---|---|---|---|
| **T1** | 1e-3 | 0.2 | Adam | 32 | 0.709 | 0.801 | 0.755 | **0.811 / 0.794 / 0.803** (best epoch 12 of 16) |
| T2 | 3e-4 | 0.2 | Adam | 16 | 0.755 | 0.747 | 0.751 | early-stopped in round 1 (best epoch 2) |
| T3 | 1e-4 | 0.2 | AdamW | 32 | 0.700 | 0.765 | 0.732 | |
| T4 | 3e-4 | 0.2 | AdamW | 16 | 0.752 | 0.769 | **0.761** | 0.805 / 0.798 / 0.802 (best epoch 13 of 17) |
| T5 | 3e-4 | 0.4 | Adam | 32 | 0.702 | 0.772 | 0.737 | |
| T6 | 1e-4 | 0.4 | Adam | 16 | 0.696 | 0.777 | 0.737 | |
| T7 | 1e-3 | 0.4 | AdamW | 32 | 0.656 | 0.790 | 0.723 | |
| T8 | 1e-3 | 0.4 | AdamW | 16 | 0.754 | 0.744 | 0.749 | |

**Main effects** (mean round-1 score per level, [fig17](outputs/figures/fig17_tuning.png)): lr 3e-4 **0.749** > 1e-3 0.742 > 1e-4 0.734 · dropout 0.2 **0.750** > 0.4 0.736 · batch 16 **0.749** > 32 0.737 · Adam 0.745 ≈ AdamW 0.741.
- $\eta = 10^{-4}$ is too slow for a 6-epoch budget; lighter dropout (0.2) and smaller batches (more, noisier updates, Lecture 04 mini-batch trade-off) help slightly.
- **All effects are 1–1.5 points**, smaller than the epoch-to-epoch noise of validation F1 (T1 jumps from 0.53 to 0.77 between epochs 7 and 8), so they are tendencies, not proofs.

**Final retrain.** The winner T1 (Adam, lr $10^{-3}$, dropout 0.2, batch 32) was retrained from scratch with the **same full budget as the Phase 3 baseline** (30 epochs, patience 6): validation macro-F1 **0.831** (best epoch 16 of 22), worst shifted-drone F1 0.808, 3.7 min → [saved_models/tuned_cnn.pth](saved_models/). All 8 trials are logged in [tuning_results.csv](outputs/metrics/tuning_results.csv) / `.json`.

**Honest conclusion:** tuning did **not** beat the Phase 3 baseline (0.841). T1 is almost the baseline's own configuration (dropout 0.2 vs 0.3), which shows the baseline already sits in the best region of this search space; the remaining gap is within validation noise. A bigger architecture-independent gain came from transfer learning (below).

### 7.9 Tasks 4.2–4.3: transfer learning with ResNet50 (Lecture 05)

**Do the Lecture 05 conditions hold?** (1) Same input format: yes, after resizing to 224 × 224 and replicating the grey spectrogram to 3 channels with ImageNet normalisation. (2) Far more data for Task A: yes, 1.28 M ImageNet photos vs 5,164 spectrograms. (3) Useful low-level features: uncertain. Lecture 05 warns that photo-trained models can transfer poorly to spectrograms (negative transfer), so this is tested, not assumed.

**Model** ([src/models.py](src/models.py), `ResNet50Classifier`): torchvision ResNet50 with `IMAGENET1K_V2` weights; the 1000-class layer is replaced by **Dropout 0.3 → Linear 2048 → 3**.

| Stage | Lecture 05 strategy | Trainable / total parameters | Learning rate | Epochs (best) | Val acc | **Val macro-F1** | Recall bird / drone / clutter | GPU time | Peak VRAM |
|---|---|---|---|---|---|---|---|---|---|
| **A** | Feature extraction: freeze the whole backbone (incl. BatchNorm statistics), train the new head only | **6,147** / 23,514,179 (= 2048 × 3 + 3) | head $10^{-3}$ | 8 (5) | 0.816 | 0.805 | 0.808 / 0.828 / 0.817 | 1.8 min (13.7 s/epoch) | 606 MB |
| **B** | Fine-tuning: start from the best Stage-A weights, **unfreeze `layer3` + `layer4`** | **22,069,251** / 23,514,179 | head $10^{-4}$, layer3/4 $10^{-5}$ | 14 (11) | **0.884** | **0.877** | 0.888 / 0.896 / 0.858 | 4.9 min (20.9 s/epoch) | 766 MB |

- **Discriminative learning rates:** the unfrozen pretrained blocks learn 10× slower than the head ($10^{-5}$ vs $10^{-4}$), so the ImageNet filters are adjusted gently instead of being overwritten by the first noisy gradients. The frozen stem (`conv1` … `layer2`) keeps its ImageNet BatchNorm statistics; `layer3`/`layer4` re-estimate theirs on radar data.
- **Why layer3 *and* layer4:** VRAM was no constraint (benchmark: 706 MB at batch 32), and Lecture 05's hierarchy says the later layers hold the most task-specific (photo-specific) features, the ones least useful for spectrograms.
- **Stage A shows transfer works:** a linear layer on frozen photo features already reaches 0.805 after 5 epochs. Its validation loss is far calmer (0.47–0.58) than the custom CNNs'.
- **Stage B is the best model of the project so far:** macro-F1 **0.877**, with smooth curves (validation loss falls steadily from 0.59 to 0.40), still improving slowly when the 14-epoch cap was reached.

### 7.10 Task 4.4: model comparison (validation split)

| Model | Trainable / total params | **Val macro-F1** | **Worst-case macro-F1** (drones shifted) | **Worst-case drone F1** (drones shifted) | Val acc | Recall bird / drone / clutter | Train time | Peak VRAM | Inference |
|---|---|---|---|---|---|---|---|---|---|
| Baseline CNN (S5_movers) | 0.39 M / 0.39 M | 0.841 | 0.834 | 0.828 | 0.854 | 0.877 / 0.840 / 0.825 | 8.8 min | 773 MB | 1.6 ms/img |
| Tuned custom CNN (T1) | 0.39 M / 0.39 M | 0.831 | 0.830 | 0.808 | 0.847 | 0.910 / 0.822 / 0.746 | 3.7 min | 773 MB | 1.6 ms/img |
| ResNet50 frozen (Stage A) | 0.006 M / 23.5 M | 0.805 | 0.791 | 0.806 | 0.816 | 0.808 / 0.828 / 0.817 | 1.8 min | 606 MB | 3.0 ms/img |
| **ResNet50 fine-tuned (Stage B)** | 22.1 M / 23.5 M | **0.877** | **0.864** | **0.839** | **0.884** | 0.888 / 0.896 / 0.858 | 6.7 min (A + B) | 766 MB | 3.0 ms/img |

Figure: [fig16_model_comparison.png](outputs/figures/fig16_model_comparison.png). Data: [model_comparison.csv](outputs/metrics/model_comparison.csv) / `.json`.

- **Fine-tuned ResNet50 is best on every metric**: +3.6 points validation macro-F1 and +3.0 points worst-case macro-F1 over the baseline, the highest drone recall (0.896), and it keeps **0.839** drone F1 even when every validation drone flies at ±8 m/s.
- Its confusion matrix (rows = true bird / drone / clutter) `[[462, 34, 24], [21, 303, 14], [9, 25, 206]]` vs the baseline's `[[456, 13, 51], [37, 284, 17], [2, 40, 198]]`: far fewer birds called clutter (24 vs 51) and drones called birds (21 vs 37).
- **Cost:** 60× more parameters and about 2× slower inference (3.0 vs 1.6 ms per spectrogram), still ≈ 330 spectrograms per second on a laptop GPU, far faster than the radar's 10 Hz scan rate.
- Selected for Phase 5 / the demo: **`saved_models/resnet50_finetuned.pth`** (classification), with the S3-feature kNN detector kept for unknown objects (§7.11).

### 7.11 Does ResNet50 improve unknown-object detection?

Same protocol as §7.5 (kNN, $k = 10$, threshold = 95th percentile of validation known-class scores, 720 unseen humans):

| Features used for the kNN distance | Dim | **AUROC** | Humans detected @ 5% false alarms (walk / run) |
|---|---|---|---|
| **S3 custom CNN (Phase 3)** | 256 | **0.873** | **40.8%** (32.6% / 50.0%) |
| Tuned custom CNN | 256 | 0.803 | 20.3% (11.3% / 30.3%) |
| ResNet50 ImageNet features (frozen) | 2048 | 0.728 | 15.1% (19.5% / 10.3%) |
| ResNet50 fine-tuned features | 2048 | 0.688 | 19.2% (5.3% / 34.7%) |

**No: S3 stays the best unknown-object detector.** The better a model is trained to be invariant (Doppler shifts, clutter overlays, merges), the more it maps *any* moving target into the known clusters, people included: tuned CNN 0.803 → fine-tuned ResNet50 0.688. Plain ImageNet features (0.728) describe photo textures, not radar motion. This is a genuine trade-off: **invariance helps classification but hurts novelty detection**, so the system uses two models: ResNet50 to classify, S3 features to flag unknowns.

### 7.12 Saved artefacts (Phase 4)

| File | Content |
|---|---|
| `saved_models/tuned_cnn.pth` | tuned custom CNN (T1, full-budget retrain) |
| `saved_models/resnet50_frozen.pth` | ResNet50 Stage A (feature extraction) |
| `saved_models/resnet50_finetuned.pth` | **ResNet50 Stage B (best classifier)** |
| `outputs/metrics/tuning_results.{csv,json}` | all 8 trials, round-1 and final scores, main effects, final retrain |
| `outputs/metrics/transfer_results.json` | both stages: histories, recall, shifted scores, kNN anomaly results |
| `outputs/metrics/model_comparison.{csv,json}` | four-model comparison incl. confusion matrices |

```bash
.venv\Scripts\python -m src.tune               # search + final retrain (~17 GPU-min)
.venv\Scripts\python -m src.transfer           # ResNet50 Stage A + B + kNN test (~8 min)
.venv\Scripts\python -m src.compare_models     # comparison table + fig16 (~2 min)
```

---

## 8. Final Test-Set Evaluation and Deployment Pipeline (Phase 5)

The **test split** (1,081 spectrograms from 34 recordings: 27 real + 7 simulated groups, none in train or validation) was evaluated **once**, after every choice had been fixed on validation, by [src/evaluate.py](src/evaluate.py). Evaluation uses deterministic cuDNN kernels, so the numbers reproduce bit for bit (script = notebook = [scripts/verify_phase5.py](scripts/verify_phase5.py)).

**Test composition.** bird 521 (seagull 199, black-headed gull 80, raven 17, real mixed flock 15, simulated flock 150, simulated pigeon 60), drone 320 (D1 80, D2 60, D3 60, D6 120), clutter 240 (corner reflector). Two notes: no real pigeon or wind-blown-trash recording landed in test (the single real pigeon recording is in validation), and **ravens appear only in test**, an unseen bird species.

### 8.1 Overall test results

| Model | Accuracy | Macro-precision | Macro-recall | **Macro-F1** | (Val macro-F1) | F1 bird | F1 drone | F1 clutter | Worst shifted-drone F1 | Worst shifted macro-F1 |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline CNN (S5_movers) | 0.852 | 0.844 | 0.858 | 0.849 | 0.841 | 0.851 | **0.907** | 0.788 | **0.858** | 0.825 |
| Tuned custom CNN | 0.846 | 0.842 | 0.831 | 0.835 | 0.831 | 0.874 | 0.841 | 0.790 | 0.803 | 0.817 |
| **ResNet50 fine-tuned** | **0.887** | **0.875** | **0.890** | **0.882** | 0.877 | **0.903** | 0.889 | **0.854** | 0.850 | **0.862** |

One-vs-rest test ROC-AUC (ResNet50): bird 0.981, drone 0.987, clutter 0.980; average precision 0.978 / 0.974 / 0.949. Confusion matrices: [fig18](outputs/figures/fig18_test_confusion_matrices.png); ROC and PR curves: [fig19](outputs/figures/fig19_test_roc_pr.png). Tables: [test_summary.csv](outputs/metrics/test_summary.csv), [test_evaluation.json](outputs/metrics/test_evaluation.json).

ResNet50 confusion matrix (rows = true bird / drone / clutter; columns = predicted): `[[455, 20, 46], [29, 291, 0], [3, 24, 213]]`.

- **No overfitting to validation:** test ≈ validation for every model (ResNet50 0.882 vs 0.877; baseline 0.849 vs 0.841).
- **Transfer learning gives the best classifier:** +3.3 macro-F1 points over the step-by-step CNN, best bird and clutter F1, and the best worst-case macro-F1 with shifted drones.
- **The baseline keeps the best drone F1** (0.907 vs 0.889) and shifted-drone F1 (0.858 vs 0.850): ResNet50 labels 24 corner-reflector samples "drone", lowering its drone precision (0.869 vs 0.928).
- **The hovering-shortcut fix holds on unseen recordings:** test drone F1 stays 0.85–0.89 when every test drone flies at ±4 to ±8 m/s ([fig22](outputs/figures/fig22_test_sublabels_shift.png)).

### 8.2 Sub-labels: flocks, pigeons, an unseen species

| Test sub-label | n | Baseline | Tuned | **ResNet50** | Note |
|---|---|---|---|---|---|
| seagull | 199 | 0.985 | 0.975 | 0.935 | |
| black-headed gull | 80 | 0.988 | 0.988 | 0.963 | |
| **seagull + black-headed gull** | 15 | 1.000 | 1.000 | **1.000** | real mixed flock |
| raven | 17 | 0.824 | 0.824 | **0.941** | species never seen in training |
| simulated flock | 150 | 0.533 | 0.680 | 0.720 | physics-simulated |
| simulated pigeon | 60 | 0.783 | 0.900 | 0.883 | no real pigeon in test |
| D1 DJI Matrice 200 V2 | 80 | 1.000 | 1.000 | 1.000 | |
| D2 DJI Mavic 2 Pro | 60 | 0.750 | 0.667 | 0.733 | |
| D3 DJI Phantom 3 | 60 | 0.683 | 0.650 | **0.833** | |
| D6 Syma X23W | 120 | 0.983 | 0.992 | 0.975 | |
| corner reflector (clutter) | 240 | 0.858 | 0.746 | **0.888** | |

Recall = fraction assigned to the correct class ([test_sublabels.csv](outputs/metrics/test_sublabels.csv)).

### 8.3 Error analysis ([fig21](outputs/figures/fig21_error_analysis.png))

ResNet50 makes 122 errors on 1,081 test spectrograms. The most confident ones fall into three groups:
1. **Strong corner-reflector returns (≈ 70 dB SNR) → "drone"** (7 of the 12 most confident errors). The scanning beam modulates a very strong static target and creates symmetric Doppler sidebands at ±5 and ±10 m/s that look like rotor flashes. Remedy: an amplitude/SNR feature or CFAR pre-filtering; real airport clutter is far weaker than a 100 m² reflector.
2. **Simulated flock → "clutter"** (4 of 12). Dense simulated flocks smear into broad bands resembling the simulated wind-blown trash, an overlap between two simulators. Real flocks are classified perfectly (15/15).
3. **Weak drones (≈ 14 dB SNR) → "bird"**: the rotor flashes are buried in noise.

### 8.4 The complete two-stage airport pipeline

ResNet50 classifies each spectrogram; the **kNN unknown-object gate** (S3 CNN features, k = 10, threshold 0.0158 fixed on validation) overrides the decision with **"unknown"** when a target is far from every training example. Evaluated on the 1,081 test targets **and the 720 unseen human recordings** ([fig20](outputs/figures/fig20_two_stage_pipeline.png)):

| Metric | Value |
|---|---|
| Unknown objects (humans) flagged | **40.7%** (walking 32.4%, running 50.0%) |
| Known test targets wrongly flagged "unknown" | 8.7% (bird 9.8%, drone 0.0%, clutter 17.9%) |
| Known-class accuracy: classifier alone → with the gate | 0.887 → 0.820 |
| 4-way accuracy / macro-F1 (bird, drone, clutter, unknown) | 0.655 / 0.669 |
| Gate AUROC (test known vs humans) | 0.833 |
| Humans *without* the gate would be called | bird 48%, clutter 42%, drone 10% |

**Interpretation.** Without a gate, every person at the fence would be reported as a bird, clutter or a drone. The gate catches 41% of them but costs 6.7 points of known-class accuracy, and its false-alarm rate on test (8.7%) is above the 5% calibrated on validation. **Caveat:** the same 720 humans were used in Phase 3 to *choose* the detector (autoencoder vs kNN, S3 vs ResNet50 features), so these unknown-detection numbers are slightly optimistic.

| Pipeline output | Airport action |
|---|---|
| bird (single or flock) | trigger the perimeter bird deterrent in that sector; log for wildlife-hazard management |
| drone | alert security / counter-UAS team with sector and time |
| clutter | suppress the alarm |
| unknown | operator checks the camera feed |

### 8.5 The submission notebook

[MIAI504_Radar_Project.ipynb](MIAI504_Radar_Project.ipynb) is built by [scripts/build_notebook.py](scripts/build_notebook.py) (67 cells: 28 markdown, 39 code, 23 embedded figures) and executed end to end in **17 s** from the saved checkpoints. Its sections follow the specification's steps and grading criteria:

| Notebook section | Content | Criterion |
|---|---|---|
| 1. Problem statement | airport perimeter context, Doppler / micro-Doppler physics | |
| 2. Dataset selection & exploration | dataset card, smart download, class/split tables, sample grid, Doppler profiles, SNR | 10% |
| 3. Preprocessing & CV pipeline | cleaning, leakage check (asserted), STFT (verified vs SciPy), simulator, log/gamma/alpha enhancement + histograms, 3×3 affine (verified vs OpenCV), flock merger, domain adaptation, z-score | 20% |
| 4. Step-by-step model creation & course integration | architectures + parameter counts, S1→S5 table, learning curves, activation study, hovering-drone shortcut, autoencoder vs kNN | 20% + 10% |
| 5. Hyperparameter tuning | 8-trial successive-halving table, main effects, final retrain, honest comparison | 20% |
| 6. Transfer learning | Lecture 05 conditions, Stage A vs B, trainable parameters, curves, four-model comparison | 15% |
| 7. Test evaluation & interpretation | **live** classification report from the checkpoint (asserted equal to the logged JSON), confusion matrices, ROC/PR, sub-labels, error analysis, two-stage pipeline, airport actions | 5% |
| 8. Conclusions | challenges & solutions table, limitations, reproduction commands, references | |

**Running the notebook on this laptop.** Windows Application Control blocks the unsigned `jupyter.exe` launchers inside `.venv` (`WinError 4551`), so use the module form:
```bash
.venv\Scripts\python scripts\build_notebook.py
.venv\Scripts\python -m nbconvert --to notebook --execute --inplace MIAI504_Radar_Project.ipynb
```
VS Code's notebook editor (with the `.venv` kernel) also works.

**Submission package.** The specification asks for "any additional resources or datasets used in a separate folder". The notebook needs `data/processed/` (spectrograms, 177 MB), `saved_models/` (checkpoints) and `outputs/`, which are git-ignored because of their size; they must be shipped alongside the notebook (or regenerated with the reproduce commands in the notebook's section 8).

---

## 9. Live Classroom Demo, Presentation and Submission (Phase 6)

### 9.1 The demo ([demo/](demo/), guide: [demo/README_DEMO.md](demo/README_DEMO.md))

A Streamlit app that runs the whole pipeline live on unseen radar samples: raw STFT power → CV enhancement → fine-tuned ResNet50 → kNN unknown-object gate → airport action.

```bash
.venv\Scripts\python -m streamlit run demo\app_demo.py      # from the project root
demo\run_demo.bat                                            # or double-click (opens the browser)
```
Then open **http://127.0.0.1:8501**. Streamlit is started as a Python module because Windows Application Control blocks the `.exe` launchers inside `.venv`. `.streamlit/config.toml` (root and `demo/`) keeps the demo **offline and local**: bound to `127.0.0.1` only (no network URL), no usage statistics, headless (no first-run e-mail prompt), file watcher off (it crashes on PyTorch modules).

| Screen element | Content |
|---|---|
| Action banner | **BIRD / FLOCK DETECTED** → acoustic bird cannons + runway strobes · **DRONE INCURSION DETECTED** → perimeter security + counter-UAS · **STATIC / TRASH CLUTTER** → suppress the false alarm · **UNKNOWN ANOMALY FLAGGED** → camera inspection. Also shows which stage decided and what the classifier alone said |
| 1 · CV preprocessing | raw dB vs. log / gamma / alpha-enhanced spectrogram + pixel histograms |
| 2 · Prediction and gate | ResNet50 probabilities, kNN score vs τ = 0.01575, baseline and S3 probabilities |
| 3 · Moving-target test | P(drone) of ResNet50, baseline and S3 for the input shifted from −8 to +8 m/s |
| Controls | **two modes only** (no external uploads): 10 curated scenarios · **live dual-bird merger** (choose two birds, Doppler offset, time offset, α); **radial-velocity slider** (exact Doppler roll) in both |

**Curated unseen samples** ([demo/samples/](demo/samples/), 233 KB, raw 128 × 49 power + metadata, chosen by explicit rules in [demo/export_samples.py](demo/export_samples.py)): seagull, pigeon, black-headed gull, real mixed flock, hovering drone (DJI Mavic 2 Pro), second drone (DJI Matrice 200 V2), corner reflector, wind-blown trash, running person (flagged unknown), walking person (missed: honest limitation).

**What the hovering drone shows live:** at 0 m/s all three models say *drone*; shifted to any speed between −8 and +8 m/s the fine-tuned ResNet50 stays at P(drone) ≥ 0.90, the baseline at 0.55–0.92, while the S3 CNN (no Doppler augmentation) falls to 0.04–0.40 at most speeds.

**Finding from the live merger:** the classifier labels every synthetic two-bird overlay *bird* (98–100%), but the unknown gate often fires on them: its feature space comes from S3, which was trained without the merge augmentation. Real recorded flocks and two birds at clearly different speeds pass. The app explains this on screen. It is the invariance-vs-novelty trade-off of §7.11 made visible; the default merger setting (seagull + gull, +3 m/s) passes the full pipeline.

**Verification** ([demo/test_demo.py](demo/test_demo.py)): Streamlit `AppTest` drives the app headlessly from the repo root **and** from `demo/` through all 10 scenarios (each decision checked), the velocity slider (drone stays DRONE at ±4 and ±8 m/s) and the merger, and checks that exactly two modes and no uploader exist; two real servers (`python -m streamlit run`, from both directories) must answer the `/_stcore/health` check and listen on 127.0.0.1 only.

### 9.2 Classroom presentation ([scripts/build_presentation.py](scripts/build_presentation.py))

A 13-slide 16:9 deck generated with **python-pptx**: `submission/MIAI504_Presentation.pptx` (1.4 MB), timed for **≈ 11 minutes of slides + a 4-minute live demo = 15 minutes**, with speaker notes on every slide (timings and the exact switch to the demo on slide 12).

```bash
.venv\Scripts\python scripts\build_presentation.py        # build the deck
.venv\Scripts\python scripts\build_presentation.py --qa   # + render with PowerPoint and check layout
```

| # | Slide | Visual |
|---|---|---|
| 1 | Title (MIAI 504, Dr. Zein Al Abidin Ibrahim, [Student Name]) | three unseen enhanced spectrograms |
| 2 | The airport perimeter problem | micro-Doppler physics table, Doppler formula |
| 3 | End-to-end system architecture | native flow diagram: radar IQ → STFT → CV enhancement → two-model decision → airport action |
| 4 | Dataset and a leak-free split | fig01, fig02 |
| 5 | STFT and CV enhancement (−70% noise floor, +25% contrast) | fig04, aggregate histograms |
| 6 | Geometric CV and domain adaptation | fig06, fig07 |
| 7 | Step-by-step models and course concepts | native diagram S1 → S3 → S5_movers → ResNet50 A → B + S3 kNN gate, fig12 |
| 8 | Discovery 1: the hovering-drone shortcut (0.905 → 0.704) | fig13 |
| 9 | Discovery 2: unknown objects (autoencoder 0.574 vs kNN 0.873) | fig15 |
| 10 | Hyperparameter tuning and ResNet50 transfer learning | fig17, fig16 |
| 11 | Final held-out test results (0.887 acc, 0.882 macro-F1) + honest limits | fig18 |
| 12 | Live demo transition: the four airport actions + launch command | colour-coded action cards |
| 13 | Conclusions and questions | takeaway cards |

**Design:** navy-dominant palette of `src/plot_style.py`; dark title, demo and closing slides; Cambria titles and Calibri text (≥ 14 pt in diagrams, 16–22 pt body, 32 pt titles); rounded tinted cards with number badges as the motif; at most 4–5 short bullets per slide.

**QA** (`--qa`): (1) python-side geometry check: every shape inside the slide margins, and any overlap must be full containment in its card; (2) the deck is opened in **PowerPoint via COM**, every text frame's rendered text height is measured against its box, real table heights are read back, the overlap check is re-run on that rendered geometry, and every slide is exported to PNG for visual inspection; (3) `validate.py` schema / relationship check. Final result: **no text overflow, no overlaps, all validations passed**, speaker notes on all 13 slides.

### 9.3 Teams submission folder ([scripts/package_submission.py](scripts/package_submission.py))

The specification asks for the notebook plus "any additional resources or datasets used in a separate folder". Everything to upload is built inside `submission/` (git-ignored):

```bash
.venv\Scripts\python scripts\build_presentation.py     # submission/MIAI504_Presentation.pptx
.venv\Scripts\python scripts\package_submission.py     # both zips (--light-only / --full-only)
```

| File | Size | Content |
|---|---|---|
| `submission/MIAI504_Presentation.pptx` | 1.4 MB | the classroom deck |
| `submission/submission_package_light.zip` | **103.5 MB** | notebook + `resources/` (code, figures, demo, checkpoints), no dataset |
| `submission/submission_package_full.zip` | **286.5 MB** | identical + `resources/data/processed/spectrograms.npz` (self-contained) |

```
submission_package_*.zip
├── MIAI504_Radar_Project.ipynb   # executed notebook (all outputs embedded), at the zip root
├── PACKAGE_README.md             # what is where, how to re-run
└── resources/
    ├── src/ scripts/ demo/ outputs/ .streamlit/
    ├── README.md TASK.md requirements.txt
    ├── saved_models/   resnet50_finetuned.pth, baseline_cnn.pth, tuned_cnn.pth, anomaly_knn.pt, phase3/S3.pth
    └── data/processed/ build_report.json (+ spectrograms.npz in the full package)
```

Tested: the **full zip, extracted to a fresh folder**, re-executes the notebook with 0 errors (39 code cells, `src` imported from the package's own `resources/src`), and the demo core runs from `resources/demo`. The ResNet50 checkpoint is 94 of the 103.5 MB; the processed dataset adds 177 MB (it is already compressed, so zipping barely shrinks it).

---

## 10. Project Structure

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
│   ├── models.py             # BaselineCNN (S1/S2), DeepCNN (S3-S5), ConvAutoencoder, He init
│   ├── train.py              # step-by-step CNN runs, AMP, early stopping, Doppler diagnostic
│   ├── train_autoencoder.py  # autoencoder + softmax / Mahalanobis / kNN unknown-object scores
│   ├── engine.py             # Phase 4 training loop (resumable), worker loaders, shifted evaluation
│   ├── tune.py               # successive-halving hyperparameter search + final retrain
│   ├── transfer.py           # ResNet50 Stage A (frozen) / Stage B (fine-tuned) + kNN test
│   ├── compare_models.py     # four-model comparison table and fig16
│   └── evaluate.py           # Phase 5 held-out test evaluation, two-stage pipeline, fig18-fig22
├── scripts/
│   ├── verify_env.py               # GPU / library check
│   ├── verify_phase3.py / verify_phase4.py / verify_phase5.py   # recompute saved models' metrics
│   ├── build_notebook.py           # generates MIAI504_Radar_Project.ipynb
│   ├── build_presentation.py       # 13-slide deck (python-pptx) + PowerPoint-rendered QA
│   ├── package_submission.py       # submission/ light + full zips
│   ├── download_data.py            # partial range-request download from Zenodo
│   └── explore_and_preprocess.py   # build dataset, dataset card, all Phase 2 figures
├── demo/                         # classroom live demo (tracked in Git)
│   ├── app_demo.py               # Streamlit app
│   ├── demo_core.py              # model loading, preprocessing, decision logic
│   ├── samples/                  # 10 curated unseen samples (.npz) + manifest.json
│   ├── export_samples.py, test_demo.py, run_demo.bat, README_DEMO.md
│   └── .streamlit/config.toml
├── .streamlit/config.toml        # headless Streamlit, file watcher off
├── outputs/
│   ├── figures/        # fig01-fig11 (exploration + preprocessing), fig12-fig15 (Phase 3), fig16-fig17 (Phase 4), fig18-fig22 (Phase 5 test)
│   ├── histograms/     # before/after pixel histograms
│   └── metrics/        # dataset_card.json, histogram_stats.json, phase3/ (run histories, diagnostic, anomaly), tuning_results, transfer_results, model_comparison, test_evaluation, test_summary, test_sublabels
├── saved_models/       # baseline_cnn, tuned_cnn, resnet50_{frozen,finetuned}.pth, anomaly_ae.pth, anomaly_knn.pt, phase3/ (git-ignored)
├── MIAI504_Radar_Project.ipynb   # executed submission notebook
├── submission/                  # Teams upload: deck + light/full zips (git-ignored)
├── TASK.md, README.md, requirements.txt
```

---

## 11. Results Log

| Phase | Model | Result (validation split unless marked TEST) | Notes |
|---|---|---|---|
| 3 | Custom CNN S3 (best plain) | acc 0.893, macro-F1 0.877 | relies partly on the hovering-drone shortcut (drone recall 0.905 → 0.704 when shifted) |
| 3 | **Custom CNN S5_movers (final baseline)** | acc 0.854, macro-F1 0.841, robust macro-F1 0.836 | worst-case drone recall 0.817 over ±8 m/s |
| 3 | Unknown-object detector (feature kNN, S3) | AUROC 0.873, 41% humans detected at 5% false alarms | autoencoder AUROC only 0.574 |
| 4 | Tuned custom CNN (T1: Adam, lr 1e-3, dropout 0.2, batch 32) | acc 0.847, macro-F1 0.831, worst shifted macro-F1 0.830 | no gain over the baseline (within noise) |
| 4 | ResNet50 frozen (Stage A, 6,147 trainable) | acc 0.816, macro-F1 0.805, worst shifted macro-F1 0.791 | transfer works even with a linear head |
| 4 | **ResNet50 fine-tuned (Stage B, layer3 + layer4)** | **acc 0.884, macro-F1 0.877, worst shifted macro-F1 0.864** | **best classifier**; worst shifted-drone F1 0.839 |
| 4 | kNN unknown-object detector on ResNet50 features | AUROC 0.688 (fine-tuned) / 0.728 (ImageNet) | S3 features stay best (0.873) |
| 5 | **TEST: ResNet50 fine-tuned** | **acc 0.887, macro-P 0.875, macro-R 0.890, macro-F1 0.882** | held-out recordings; worst shifted-drone F1 0.850 |
| 5 | TEST: baseline CNN / tuned CNN | macro-F1 0.849 / 0.835 | test ≈ validation for every model |
| 5 | TEST: two-stage pipeline (ResNet50 + kNN gate) | 40.7% unknowns flagged, 8.7% false unknowns, 4-way acc 0.655 | known accuracy 0.887 → 0.820 |
| 6 | Live demo (10 unseen scenarios) | every scenario decided as expected; hovering drone stays DRONE at ±8 m/s (ResNet50 P ≥ 0.90, S3 0.04–0.40) | `demo/test_demo.py`: all checks pass |
