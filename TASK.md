# TASK.md: Session Tracker

**Project:** Airport Perimeter Radar Micro-Doppler Classification (Birds vs. Drones vs. Clutter/Anomalies)
**Course:** MIAI 504, Neural Networks & Deep Learning (Dr. Zein Al Abidin Ibrahim)
**Repo:** https://github.com/kh0s3/airport_radar_bird_detection.git

**Resume rule:** read this file and `README.md`, then continue from the first `TODO` / `IN_PROGRESS` row. Do not redo `DONE` rows.

**Current status:** Phase 1 complete. Next: Phase 2, task 2.1 (dataset selection and download).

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
| 2 | 2.1 | Choose and download open radar micro-Doppler dataset into `data/raw/` | TODO | `scripts/download_data.py` | Candidates in README §3; fallback = physics-based micro-Doppler simulator |
| 2 | 2.2 | STFT conversion of raw IQ/MAT/CSV signals to spectrograms | TODO | `src/dataset_loader.py` | |
| 2 | 2.3 | `dataset_loader.py` (PyTorch Dataset, stratified train/val/test split) | TODO | `src/dataset_loader.py` | |
| 2 | 2.4 | `cv_preprocessing.py`: resize (interpolation), single 3×3 affine matrix, log, gamma, alpha blending | TODO | `src/cv_preprocessing.py` | |
| 2 | 2.5 | Dual-bird / flock merger (Doppler shift + time offset + alpha blend) | TODO | `src/cv_preprocessing.py` | |
| 2 | 2.6 | Domain adaptation (frequency scaling for seagull 3–5 Hz / pigeon 7–10 Hz, clutter injection) | TODO | `src/cv_preprocessing.py` | |
| 2 | 2.7 | Data exploration + before/after histograms + sample figures | TODO | `outputs/histograms/`, `outputs/figures/` | |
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
