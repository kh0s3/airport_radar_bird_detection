# TASK.md: Session Tracker

**Project:** Airport Perimeter Radar Micro-Doppler Classification (Birds vs. Drones vs. Clutter/Anomalies)
**Course:** MIAI 504, Neural Networks & Deep Learning (Dr. Zein Al Abidin Ibrahim)
**Repo:** https://github.com/kh0s3/airport_radar_bird_detection.git

**Resume rule:** read this file and `README.md`, then continue from the first `TODO` / `IN_PROGRESS` row. Do not redo `DONE` rows.

**Current status:** Phases 1-2 complete. Next: Phase 3, task 3.1 (baseline CNN). Notes for Phase 3: use class weights (train bird 2,429 / drone 1,555 / clutter 1,180), z-score inputs from train statistics, AMP on the 4 GB GPU, `num_workers=0` on Windows first (augmentation is in NumPy).

**Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU, **4 GB VRAM**. Keep batch sizes small (16–32 at 224×224) and use mixed precision (AMP) for ResNet50.

## Rubric (from `project requirements.docx`)

| Criterion | Weight | Where it is covered |
|---|---|---|
| Dataset Selection & Exploration | 10% | Phase 2 (dataset card, class balance, sample spectrograms) |
| Data Preprocessing | 20% | Phase 2 (`cv_preprocessing.py`, STFT, normalization, outliers, split) |
| Step-by-Step Model Creation | 20% | Phase 3 (baseline CNN built layer by layer, activation/architecture experiments) |
| Hyperparameter Tuning | 20% | Phase 4 (grid/random search: LR, batch size, dropout, epochs) |
| Transfer Learning | 15% | Phase 4 (ResNet50 frozen → partially unfrozen, lower LR) |
| Integration of Course Topics | 10% | Phases 3–5 (activations, losses, optimizers, regularization, BatchNorm, autoencoder) |
| Evaluation & Interpretation | 5% | Phase 5 (confusion matrices, precision/recall/F1, ROC/PR, challenges) |

## Task Table

| Phase | Task ID | Task Description | Status (TODO / IN_PROGRESS / DONE) | Key Files Created/Modified | Notes & Verification Results |
|---|---|---|---|---|---|
| 1 | 1.1 | Read project spec, map rubric to phases | DONE | `TASK.md` | Spec has 8 steps + 7 graded criteria; mapping above |
| 1 | 1.2 | Folder structure scaffold | DONE | `data/{raw,processed,synthetic}`, `src/`, `outputs/{figures,histograms,metrics}`, `saved_models/`, `scripts/` | `.gitkeep` placeholders so empty folders are tracked |
| 1 | 1.3 | Git init + remote `origin` + `.gitignore` | DONE | `.gitignore` | Branch `main`; remote verified with `git remote -v`; remote repo is empty. Nothing committed or pushed yet |
| 1 | 1.4 | Python 3.12 `.venv` + CUDA PyTorch (cu124) + CV/Streamlit/Jupyter libs | DONE | `.venv/`, `requirements.txt` | Python 3.12.10. First `pip install` stalled on a slow network (server reset, no retry) and was stopped; torch wheel (2.53 GB) then fetched with resumable `curl` over a 4G hotspot, size and zip CRCs verified, installed from the local file. torch 2.6.0+cu124, torchvision 0.21.0+cu124, torchaudio 2.6.0+cu124; `requirements.txt` libs installed (numpy 2.5.5, OpenCV 5.1.0, scikit-learn 1.9.1, Streamlit 1.68.0, Jupyter) |
| 1 | 1.5 | Verify RTX 3050 detected by `torch.cuda.is_available()` | DONE | `scripts/verify_env.py` | `CUDA ready: True`, GPU = NVIDIA GeForce RTX 3050 Laptop GPU, 4.0 GB VRAM, cuDNN 9.1.0; fp32 and AMP fp16 matmul OK. Very first `import torch` was slow (antivirus scanning new DLLs); later runs import in ~25 s, whole check 22 s |
| 1 | 1.6 | Shared config (paths, classes, seed, device) | DONE | `src/config.py`, `src/__init__.py` | Classes: `bird`, `drone`, `clutter`; unseen debris → anomaly autoencoder |
| 1 | 1.7 | Initialize `TASK.md` and `README.md` | DONE | `TASK.md`, `README.md` | |
| 2 | 2.1 | Choose and download open radar micro-Doppler dataset into `data/raw/` | DONE | `scripts/download_data.py`, `data/raw/karlsson_77ghz/{index.json, elements.json, subset.npz}` | Chosen: Karlsson et al. 77 GHz FMCW (Zenodo 5845259, CC-BY-4.0): birds incl. seagull/pigeon + real flock label, 6 drones, corner reflector, humans. St Andrews set rejected: one 5.7 GB `.7z` (no partial extraction). Pickle walked with HTTP range requests (never unpickled); 130 measurements / 75,868 segments indexed for 0.1 MB; **6,976 segments downloaded (142.9 MB vs 1,555 MB)**. Zenodo rate limit (429) handled with pacing + `Retry-After`. Block planner fixed to non-overlapping runs (old plan duplicated 83 segments) |
| 2 | 2.2 | STFT conversion of raw IQ to spectrograms | DONE | `src/dataset_loader.py` (`stft_power`, `segment_to_spectrogram`) | Hann N=64, hop 4, nfft 128 -> 128x49 image, +/-16.5 m/s, 0.52 m/s resolution; per-range-cell STFT summed over 5 cells. Matches `scipy.signal.stft` to 3e-16; 2 kHz test tone lands at 1.99 kHz |
| 2 | 2.3 | `dataset_loader.py` (cleaning, split, PyTorch Dataset) | DONE | `src/dataset_loader.py`, `data/processed/{spectrograms.npz, build_report.json}` | Removed 83 duplicates, 0 NaN/inf, 21 edge-truncated, 9 low-SNR (<12 dB) -> **6,863 real + 1,200 sim = 8,063**. Dataset's own split leaks (every measurement spans train/val/test) -> **group split by measurement** 70/15/15: train 5,164 / val 1,098 / test 1,081; humans = 720 anomaly-only. Dataset returns 3x224x224 float32 tensors (verified) |
| 2 | 2.4 | `cv_preprocessing.py`: resize, single 3x3 affine, log, gamma, alpha blending | DONE | `src/cv_preprocessing.py` | Affine = T(t)T(c)R Sh S T(-c), applied as ONE product M^-1 . P over all pixels; matches `cv2.warpAffine` to 3e-6; reflect border (constant fill created a flat-patch shortcut, fixed). Enhancement: clip 99.9% -> r=P/median -> c log(1+r) -> noise suppression -> gamma 0.6 -> alpha 0.7 blend with dB |
| 2 | 2.5 | Dual-bird / flock merger + existing multi-bird samples | DONE | `src/cv_preprocessing.py` (`merge_two_birds`), `src/radar_sim.py` (`simulate_flock`) | Doppler shift 3-10% band + time offset 5-25% + alpha U(0.4,0.6); multi-bird data = 440 real flock + 300 simulated flock + on-the-fly merges (p=0.25) |
| 2 | 2.6 | Domain adaptation: wing-beat scaling + clutter injection | DONE | `src/cv_preprocessing.py` (`wingbeat_scale`, `inject_clutter`), `src/radar_sim.py` | Frequency scale 0.75-1.35 about body line (v_tip = 2 pi f theta0 L), clutter beta 0.1-0.3. Simulator calibrated on real data (measured beam envelope FWHM 62 sweeps, SNR 19.7-43.9 dB); Gaussian beam first version gave hard time edges (shortcut risk) -> replaced. 300 sim pigeons, 300 sim flocks, 600 sim wind-blown trash |
| 2 | 2.7 | Exploration, before/after histograms, sample figures | DONE | `scripts/explore_and_preprocess.py`, `src/plot_style.py`, `outputs/figures/fig01-fig11`, `outputs/histograms/*`, `outputs/metrics/{dataset_card.json, histogram_stats.json}` | All figures inspected. Noise-floor mean raw dB -> enhanced: 0.31 -> 0.09 (-70%), contrast +23-25% for all classes. Finding: drones hover (0 m/s) -> Doppler-shift augmentation needed; class imbalance -> class-weighted loss in Phase 3 |
| 3 | 3.1 | Baseline custom 2D CNN, built step by step | TODO | `src/models.py`, `src/train.py` | |
| 3 | 3.2 | Activation / architecture experiments | TODO | `outputs/metrics/` | |
| 3 | 3.3 | Convolutional autoencoder for anomaly ("else") detection | TODO | `src/models.py`, `src/train_autoencoder.py` | |
| 3 | 3.4 | Train on GPU, save checkpoints and baseline metrics | TODO | `saved_models/`, `outputs/metrics/` | |
| 4 | 4.1 | Hyperparameter search (LR, batch size, dropout, epochs) | TODO | `src/tune.py` | |
| 4 | 4.2 | ResNet50 transfer learning: frozen base | TODO | `src/transfer.py` | |
| 4 | 4.3 | ResNet50: unfreeze top blocks with lower LR | TODO | `src/transfer.py` | |
| 4 | 4.4 | Compare baseline vs tuned vs transfer on validation set | TODO | `outputs/metrics/` | |
| 5 | 5.1 | `evaluate.py`: confusion matrices, precision/recall/F1, ROC/PR, anomaly results | TODO | `src/evaluate.py` | |
| 5 | 5.2 | Build and execute `MIAI504_Radar_Project.ipynb` | TODO | `MIAI504_Radar_Project.ipynb` | |
| 6 | 6.1 | `app_demo.py` Streamlit demo with 4 curated scenarios + upload | TODO | `app_demo.py`, `demo_samples/` | |
| 6 | 6.2 | Test demo end to end | TODO | | |
