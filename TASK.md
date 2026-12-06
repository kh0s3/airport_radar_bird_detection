# TASK.md: Session Tracker

**Project:** Airport Perimeter Radar Micro-Doppler Classification (Birds vs. Drones vs. Clutter/Anomalies)
**Course:** MIAI 504, Neural Networks & Deep Learning (Dr. Zein Al Abidin Ibrahim)
**Repo:** https://github.com/kh0s3/airport_radar_bird_detection.git

**Resume rule:** read this file and `README.md`, then continue from the first `TODO` / `IN_PROGRESS` row. Do not redo `DONE` rows.

**Current status:** Phases 1-3 complete. Next: Phase 4, task 4.1 (hyperparameter search). Notes for Phase 4: tune around S5_movers (`src/train.py` EXPERIMENTS); keep Doppler shift on bird+drone only and select by robust macro-F1 + worst shifted drone recall, not plain val F1; ResNet50 with AMP at batch 16-32 (~25.6M params); also test whether ResNet50 features beat S3 for the kNN unknown-object detector (current AUROC 0.873).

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
| 3 | 3.0 | Mitigate hovering-drone shortcut (Doppler-shift augmentation + diagnostic) | DONE | `src/cv_preprocessing.py` (`doppler_roll`), `src/dataset_loader.py` (`p_doppler`, `doppler_classes`, `eval_shift_rows`), `src/train.py` (`doppler_diagnostic`), `outputs/figures/fig13_doppler_shift_diagnostic.png`, `outputs/metrics/phase3/doppler_diagnostic.json` | Exact Doppler shift = circular roll of the frequency axis (0.258 m/s per bin), up to +/-30% of the band. Diagnostic shifts val drones by -8..+8 m/s: S3 drone recall 0.905 at 0 m/s -> 0.704 worst (shortcut confirmed); shift on ALL classes (S5) flat 0.78 but hurts (static clutter shifted looks like a bird); shift on bird+drone only (S5_movers) worst-case 0.817 (-2 pts), robust macro-F1 0.836 = best -> chosen |
| 3 | 3.1 | Step-by-step CNN: S1 baseline (2 conv) -> S2 (+He, BN) -> S3 (4 conv + GAP) | DONE | `src/models.py`, `src/train.py`, `outputs/metrics/phase3/S1-S3.json` | Val macro-F1: S1 0.860 (306,147 params, 98% in FC; overfits: train acc 1.0, val loss 0.61 -> 1.66), S2 0.855 (over-confident, val loss 3.5-6.3), S3 **0.877** (389,667 params). AMP, batch 32, 224x224x3; 10-16 s/epoch; peak VRAM <= 772 MB |
| 3 | 3.2 | Activation study + regularisation, log curves, save best baseline | DONE | `outputs/metrics/phase3/{S4_*,S5*,summary,final_choice}.json`, `outputs/figures/fig12_phase3_learning_curves.png`, `saved_models/baseline_cnn.pth`, `saved_models/phase3/*.pth` | ReLU 0.877 > ELU 0.868 > GELU 0.863 > LeakyReLU 0.860 (within ~2 pts). S5a (dropout 0.3 + L2 1e-4) 0.870. Final = **S5_movers**: val acc 0.854, macro-F1 0.841, robust macro-F1 0.836, worst shifted drone recall 0.817, 8.8 min, 773 MB. All 10 CNN runs: 51.9 GPU-min, peak VRAM max 846 MB |
| 3 | 3.3 | Convolutional autoencoder + unknown-object detection on 720 unseen humans | DONE | `src/train_autoencoder.py`, `saved_models/anomaly_ae.pth`, `saved_models/anomaly_knn.pt`, `outputs/metrics/phase3/anomaly.json`, `outputs/figures/fig14_ae_reconstructions.png`, `fig15_anomaly_scores.png` | AE (65,817 params, 1x128x48, MSE, 60 epochs, 29 s, 242 MB): tau = 95th pct val = 0.00103, **AUROC 0.574, detection 0.1%** (fails: error tracks SNR/complexity; latent/dense/top-k variants AUROC 0.36-0.57). CNN softmax AUROC 0.711 (14.3%). **Feature kNN on S3 features (k=10 fixed a priori): AUROC 0.873, 40.8% humans detected (run 50%, walk 33%) at 5% false alarms** -> operational detector. Mahalanobis 0.765 |
| 3 | 3.4 | Update TASK.md / README.md (Section 7) | DONE | `TASK.md`, `README.md` | README section 7 (set-up, architecture tables, step results, shortcut diagnostic, anomaly results), section 9 results log |
| 4 | 4.1 | Hyperparameter search (LR, batch size, dropout, epochs) | TODO | `src/tune.py` | |
| 4 | 4.2 | ResNet50 transfer learning: frozen base | TODO | `src/transfer.py` | |
| 4 | 4.3 | ResNet50: unfreeze top blocks with lower LR | TODO | `src/transfer.py` | |
| 4 | 4.4 | Compare baseline vs tuned vs transfer on validation set | TODO | `outputs/metrics/` | |
| 5 | 5.1 | `evaluate.py`: confusion matrices, precision/recall/F1, ROC/PR, anomaly results | TODO | `src/evaluate.py` | |
| 5 | 5.2 | Build and execute `MIAI504_Radar_Project.ipynb` | TODO | `MIAI504_Radar_Project.ipynb` | |
| 6 | 6.1 | `app_demo.py` Streamlit demo with 4 curated scenarios + upload | TODO | `app_demo.py`, `demo_samples/` | |
| 6 | 6.2 | Test demo end to end | TODO | | |
