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
Raw radar returns are complex IQ samples $x[n]$. A single Fourier transform loses the timing of the wing beats, so the signal is cut into overlapping windowed frames:

$$X[m, k] = \sum_{n=0}^{N-1} x[n + mH]\, w[n]\, e^{-j 2\pi k n / N}$$

- $w[n]$: window of length $N$ (e.g., Hann), $H$: hop size between frames, $m$: frame (time) index, $k$: frequency bin.
- **Spectrogram (power, dB):** $S[m,k] = 10 \log_{10}\big(|X[m,k]|^2 + \varepsilon\big)$
- **Trade-off:** a long window gives fine frequency resolution $\Delta f = f_s / N$ but blurs fast blade flashes in time; a short window does the opposite.

The spectrogram is a 2D image (time × Doppler frequency), which is why the project uses **CNNs**, the architecture the course applies to images.

*(Preprocessing formulas: affine matrix, log and gamma transforms, alpha blending, are added in Phase 2.)*

---

## 3. Dataset

*Selected and documented in Phase 2.* Candidates to evaluate, in order of preference:

1. **University of St Andrews FMCW radar recordings of birds and drones** (24 GHz / 94 GHz).
2. **Public radar micro-Doppler collections on Kaggle / IEEE DataPort** that include drones and birds.
3. **Fallback:** a physics-based micro-Doppler simulator (flapping-wing bird model and rotating-blade drone model) generating IQ signals, then the same STFT pipeline. This guarantees every class exists if no open dataset covers all of them.

The dataset card (source, size, sample rate, classes, balance) will go here.

---

## 4. Planned Pipeline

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

## 5. Environment and Hardware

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

## 6. Project Structure

```
airport_radar_bird_detection/
├── data/
│   ├── raw/            # downloaded radar recordings (git-ignored)
│   ├── processed/      # spectrogram images / tensors (git-ignored)
│   └── synthetic/      # dual-bird merges, augmented samples (git-ignored)
├── src/
│   ├── config.py       # paths, classes, seed, device
│   ├── dataset_loader.py      (Phase 2)
│   ├── cv_preprocessing.py    (Phase 2)
│   ├── models.py, train.py    (Phase 3)
│   ├── tune.py, transfer.py   (Phase 4)
│   └── evaluate.py            (Phase 5)
├── scripts/verify_env.py
├── outputs/{figures, histograms, metrics}/
├── saved_models/       # .pth checkpoints (git-ignored)
├── MIAI504_Radar_Project.ipynb   (Phase 5)
├── app_demo.py                   (Phase 6)
├── TASK.md, README.md, requirements.txt
```

---

## 7. Results Log

*Filled in from Phase 3 onward (baseline metrics, tuning table, transfer-learning comparison, confusion matrices, key figures in `outputs/`).*
