"""Radar IQ -> STFT spectrograms -> cleaned, split, augmented PyTorch dataset.

Pipeline
    data/raw/karlsson_77ghz/subset.npz   real 77 GHz IQ segments (scripts/download_data.py)
  + src/radar_sim.py                      physics-based samples for sparse cases
  -> stft_power()                         2D time-frequency image per segment
  -> clean()                              missing values, edge-truncated and low-SNR outliers
  -> split                                train / val / test by MEASUREMENT (no leakage)
  -> data/processed/spectrograms.npz      cached
  -> RadarSpectrogramDataset              enhancement + augmentation + 224x224x3 tensors
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from src import cv_preprocessing as cv
from src import radar_sim as sim
from src.config import CLASSES, DATA_PROCESSED, DATA_RAW, IMG_SIZE, SEED

RAW = DATA_RAW / "karlsson_77ghz" / "subset.npz"
PROCESSED = DATA_PROCESSED / "spectrograms.npz"

# ---------------------------------------------------------------------------------------
# Label mapping: dataset labels -> project classes
# ---------------------------------------------------------------------------------------
BIRD_LABELS = {"seagull", "black-headed gull", "pigeon", "raven", "heron",
               "seagull and black-headed gull"}
FLOCK_LABELS = {"seagull and black-headed gull"}            # real multi-bird recordings
DRONE_LABELS = {"D1", "D2", "D3", "D4", "D5", "D6"}
CLUTTER_LABELS = {"CR"}                                     # corner reflector: static return
ANOMALY_LABELS = {"human_walk", "human_run"}                # never trained on: "unknown" set

DRONE_NAMES = {"D1": "DJI Matrice 200 V2", "D2": "DJI Mavic 2 Pro", "D3": "DJI Phantom 3",
               "D4": "Custom FPV drone", "D5": "Custom Tarot 680 Pro", "D6": "Syma X23W"}


def project_class(label: str) -> str:
    if label in BIRD_LABELS:
        return "bird"
    if label in DRONE_LABELS:
        return "drone"
    if label in CLUTTER_LABELS:
        return "clutter"
    if label in ANOMALY_LABELS:
        return "anomaly"
    raise KeyError(label)


# ---------------------------------------------------------------------------------------
# STFT
# ---------------------------------------------------------------------------------------
STFT_N = 64          # window length N (samples) -> 3.8 ms, Doppler resolution PRF/N = 266 Hz
STFT_HOP = 4         # hop H -> 49 time frames over the 256-sample (15 ms) dwell
STFT_NFFT = 128      # zero-padded FFT size -> 128 Doppler bins over [-PRF/2, +PRF/2)


def stft_power(x: np.ndarray, n: int = STFT_N, hop: int = STFT_HOP, nfft: int = STFT_NFFT) -> np.ndarray:
    """|STFT|^2 of a complex slow-time signal, written out explicitly.

        X[m, k] = sum_{n=0}^{N-1} x[n + mH] w[n] exp(-j 2 pi k n / N_fft)

    Hann window w, hop H. Returns a (nfft, frames) power image with rows ordered from
    +PRF/2 (top) to -PRF/2 (bottom), i.e. approaching targets at the top.
    """
    w = np.hanning(n)
    frames = 1 + (x.shape[-1] - n) // hop
    idx = np.arange(n)[None, :] + hop * np.arange(frames)[:, None]       # (frames, n)
    seg = x[..., idx] * w                                                  # (..., frames, n)
    X = np.fft.fftshift(np.fft.fft(seg, nfft, axis=-1), axes=-1)           # (..., frames, nfft)
    P = np.abs(X) ** 2
    return np.flip(np.swapaxes(P, -1, -2), axis=-2)                        # (..., nfft, frames)


def segment_to_spectrogram(iq_1280: np.ndarray) -> np.ndarray:
    """One dataset segment (5 range cells x 256 sweeps, flattened) -> 128 x 49 power image.

    Each range cell gets its own STFT; powers are summed over the 5 cells (non-coherent
    integration), so a target that straddles two range cells is not lost.
    """
    x = iq_1280.reshape(sim.N_RANGE, sim.N_SLOW).astype(np.complex128)
    return stft_power(x).sum(axis=0).astype(np.float32)


def doppler_axis_hz() -> np.ndarray:
    return np.flip(np.fft.fftshift(np.fft.fftfreq(STFT_NFFT, 1 / sim.PRF)))


def velocity_axis_ms() -> np.ndarray:
    """Radial velocity of each row: v = f_D * lambda / 2."""
    return doppler_axis_hz() * sim.LAMBDA / 2


def time_axis_ms() -> np.ndarray:
    frames = 1 + (sim.N_SLOW - STFT_N) // STFT_HOP
    return (np.arange(frames) * STFT_HOP + STFT_N / 2) / sim.PRF * 1e3


def snr_db(power: np.ndarray) -> float:
    """Peak-to-noise-floor ratio; the median pixel estimates the noise floor."""
    return float(10 * np.log10(power.max() / (np.median(power) + 1e-12)))


# ---------------------------------------------------------------------------------------
# Simulator calibration (match synthetic noise/beam/SNR to the real radar)
# ---------------------------------------------------------------------------------------
def calibrate_simulator(iq: np.ndarray, snrs: np.ndarray) -> dict:
    """Measure the real radar's range spread, beam envelope, noise level and SNR range."""
    x = iq.reshape(len(iq), sim.N_RANGE, sim.N_SLOW)
    p = np.abs(x) ** 2
    cell_energy = p.sum(axis=2)
    prof = np.sort(cell_energy, axis=1)[:, ::-1].mean(axis=0)         # strongest-first profile
    prof = prof / prof[0]
    profile = [prof[3], prof[1], prof[0], prof[2], prof[4]]            # symmetric around centre
    strongest = p[np.arange(len(p)), cell_energy.argmax(axis=1)]      # (n, 256) power, best cell
    env = strongest.mean(axis=0)
    env = 0.5 * (env + env[::-1])                                     # symmetrise
    env = np.sqrt(env / env.max())                                    # power -> amplitude
    noise = float(np.sqrt(np.median(p)))
    calib = {"envelope": [float(v) for v in env],
             "envelope_fwhm_samples": int((env ** 2 > 0.5).sum()),
             "range_profile": [float(v) for v in profile], "noise_std": noise,
             "snr_db": (float(np.percentile(snrs, 10)), float(np.percentile(snrs, 90)))}
    sim.PARAMS.update(calib)
    return calib


# ---------------------------------------------------------------------------------------
# Build the processed dataset (real + physics-based synthetic)
# ---------------------------------------------------------------------------------------
N_SIM = {"pigeon": 300, "flock": 300, "trash": 600}   # supplements for sparse cases
MIN_SNR_DB = 12.0                                      # below this the target is not visible


@dataclass
class Report:
    raw_segments: int = 0
    duplicates: int = 0
    nan_or_inf: int = 0
    edge_truncated: int = 0
    low_snr: int = 0
    kept_real: int = 0
    simulated: int = 0


def build_processed_dataset(force: bool = False) -> dict:
    """Create data/processed/spectrograms.npz and return it as a dict of arrays."""
    if PROCESSED.exists() and not force:
        return load_processed()
    raw = np.load(RAW, allow_pickle=False)
    rep = Report(raw_segments=len(raw["iq"]))

    # --- cleaning: missing values and outliers ------------------------------------------
    iq = raw["iq"]
    key = raw["row"].astype(np.int64) * 1_000_000 + raw["seg"]     # (measurement, segment) id
    unique = np.zeros(len(key), bool)
    unique[np.unique(key, return_index=True)[1]] = True             # drop repeated segments
    rep.duplicates = int((~unique).sum())
    finite = np.isfinite(iq.real).all(axis=1) & np.isfinite(iq.imag).all(axis=1)
    rep.nan_or_inf = int((~finite).sum())
    edge = raw["edge"].astype(bool)                     # noise-filled (truncated) segments
    rep.edge_truncated = int((edge & finite & unique).sum())
    keep = unique & finite & ~edge
    power = np.zeros((len(iq), STFT_NFFT, 1 + (sim.N_SLOW - STFT_N) // STFT_HOP), np.float32)
    for i in np.flatnonzero(keep):
        power[i] = segment_to_spectrogram(iq[i])
    snrs = np.array([snr_db(p) if k else -np.inf for p, k in zip(power, keep)])
    low = keep & (snrs < MIN_SNR_DB)
    rep.low_snr = int(low.sum())
    keep &= ~low
    rep.kept_real = int(keep.sum())

    labels = raw["label"][keep]
    out = {
        "power": power[keep],
        "label": labels.astype(str),
        "cls": np.array([project_class(l) for l in labels]),
        "source": np.array(["real"] * int(keep.sum())),
        "group": np.array([f"real_{r}" for r in raw["row"][keep]]),
        "orig_split": raw["split"][keep].astype(int),
        "snr_db": snrs[keep].astype(np.float32),
        "range_m": raw["range_m"][keep].astype(np.float32),
        "is_flock": np.isin(labels, list(FLOCK_LABELS)),
    }

    # --- physics-based supplements -------------------------------------------------------
    calib = calibrate_simulator(iq[keep][out["cls"] != "clutter"], out["snr_db"][out["cls"] != "clutter"])
    rng = np.random.default_rng(SEED)
    sims = []
    for i in range(N_SIM["pigeon"]):
        x, info = sim.simulate_bird(rng, "pigeon")
        sims.append((x, "sim_pigeon", "bird", False, i))
    for i in range(N_SIM["flock"]):
        x, info = sim.simulate_flock(rng)
        sims.append((x, "sim_flock", "bird", True, i))
    for i in range(N_SIM["trash"]):
        x, info = sim.simulate_trash(rng)
        sims.append((x, "sim_trash", "clutter", False, i))
    rep.simulated = len(sims)
    sp = np.stack([segment_to_spectrogram(x.ravel()) for x, *_ in sims])
    n_groups = 10                                           # pseudo-"recordings" for splitting
    out["power"] = np.concatenate([out["power"], sp])
    out["label"] = np.concatenate([out["label"], [s[1] for s in sims]])
    out["cls"] = np.concatenate([out["cls"], [s[2] for s in sims]])
    out["source"] = np.concatenate([out["source"], ["sim"] * len(sims)])
    out["group"] = np.concatenate([out["group"], [f"{s[1]}_{s[4] % n_groups}" for s in sims]])
    out["orig_split"] = np.concatenate([out["orig_split"], np.zeros(len(sims), int)])
    out["snr_db"] = np.concatenate([out["snr_db"], [snr_db(p) for p in sp]]).astype(np.float32)
    out["range_m"] = np.concatenate([out["range_m"], np.zeros(len(sims), np.float32)])
    out["is_flock"] = np.concatenate([out["is_flock"], [s[3] for s in sims]])

    out["split"] = assign_splits(out["group"], out["cls"])
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PROCESSED, **out)
    meta = {"cleaning": rep.__dict__, "calibration": calib, "min_snr_db": MIN_SNR_DB,
            "stft": {"window": "hann", "N": STFT_N, "hop": STFT_HOP, "nfft": STFT_NFFT}}
    (DATA_PROCESSED / "build_report.json").write_text(json.dumps(meta, indent=2))
    return load_processed()


def assign_splits(groups: np.ndarray, cls: np.ndarray, frac=(0.70, 0.15, 0.15)) -> np.ndarray:
    """Group-aware split: every segment of one measurement goes to the same split.

    Consecutive scans of the same bird / drone are ~100 ms apart and almost identical, so a
    random per-segment split would leak test data into training. Measurements are assigned
    per class so that train / val / test each contain every class. Anomaly measurements are
    all put in 'anomaly' (never used for training).
    """
    rng = np.random.default_rng(SEED)
    names = ("train", "val", "test")
    split = np.empty(len(groups), dtype=object)
    for c in np.unique(cls):
        if c == "anomaly":
            split[cls == c] = "anomaly"
            continue
        gs = rng.permutation(np.unique(groups[cls == c]))
        sizes = {g: int((groups == g).sum()) for g in gs}
        target = np.asarray(frac) * sum(sizes.values())
        count = np.zeros(3)
        # largest measurements first; each goes to the split furthest below its target
        for g in sorted(gs, key=lambda g: -sizes[g]):
            k = int(np.argmax(target - count))
            split[groups == g] = names[k]
            count[k] += sizes[g]
        # if val or test got nothing, move the smallest training measurement there
        for k in (1, 2):
            train_gs = [g for g in gs if split[groups == g][0] == "train"]
            if count[k] == 0 and len(train_gs) > 1:
                g = min(train_gs, key=lambda g: sizes[g])
                split[groups == g] = names[k]
                count[0] -= sizes[g]
                count[k] += sizes[g]
    return split.astype(str)


def load_processed() -> dict:
    """Load the cached dataset and re-apply the simulator calibration stored with it."""
    rep = DATA_PROCESSED / "build_report.json"
    if rep.exists():
        sim.PARAMS.update(json.loads(rep.read_text())["calibration"])
    d = np.load(PROCESSED, allow_pickle=False)
    return {k: d[k] for k in d.files}


# ---------------------------------------------------------------------------------------
# PyTorch dataset
# ---------------------------------------------------------------------------------------
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


_ENH_CACHE: dict[int, np.ndarray] = {}


def enhance_all(data: dict) -> np.ndarray:
    """Enhance every spectrogram once (shared by all datasets built from the same dict)."""
    key = id(data["power"])
    if key not in _ENH_CACHE:
        _ENH_CACHE[key] = np.stack([cv.enhance_spectrogram(p) for p in data["power"]]).astype(np.float32)
    return _ENH_CACHE[key]


def zscore_stats(data: dict) -> tuple:
    """Mean / std of the enhanced TRAINING images (Lecture 04 z-score), same for 3 channels."""
    enh = enhance_all(data)[data["split"] == "train"]
    m, s = float(enh.mean()), float(enh.std())
    return (m, m, m), (s, s, s)


class RadarSpectrogramDataset:
    """Spectrogram dataset returning (3 x 224 x 224 tensor, class index).

    train=True turns on the augmentations (each with its own probability):
      * Doppler shift (circular roll of the frequency axis, up to +/- doppler_max_frac of
        the band) for all classes or only `doppler_classes`: stops the CNN from using
        "energy at 0 m/s" as a drone shortcut, since the dataset's drones mostly hover
      * random physically-constrained affine (single 3x3 matrix)
      * dual-bird merge for bird samples (synthetic close pairs / flocks)
      * wing-beat frequency scaling (seagull <-> pigeon domain adaptation)
      * perimeter clutter injection (simulated ground clutter / trash, alpha blended)
    eval_shift_rows / eval_shift_classes apply a FIXED Doppler shift at evaluation time
    (diagnostic: are shifted drones still recognised?).
    normalize='imagenet' uses ImageNet statistics (for ResNet50); a (mean, std) tuple uses
    z-score statistics computed on the training set.
    """

    def __init__(self, data: dict, split: str, train: bool = False, normalize="imagenet",
                 p_doppler=0.5, doppler_max_frac=0.3, p_affine=0.5, p_merge=0.25, p_wingbeat=0.3,
                 p_clutter=0.3, seed: int = SEED, classes=CLASSES, eval_shift_rows: int = 0,
                 eval_shift_classes=None, doppler_classes=None):
        import torch  # noqa: F401  (imported lazily so the module works without torch)
        self.classes = list(classes)
        idx = np.flatnonzero(data["split"] == split)
        if split != "anomaly":
            idx = idx[np.isin(data["cls"][idx], self.classes)]
        self.idx = idx
        self.data = data
        self.enh = enhance_all(data)
        self.train = train
        self.p = dict(doppler=p_doppler, affine=p_affine, merge=p_merge, wingbeat=p_wingbeat, clutter=p_clutter)
        self.doppler_max_rows = int(doppler_max_frac * data["power"].shape[1])
        self.doppler_classes = set(doppler_classes) if doppler_classes else None   # None = all
        self.eval_shift_rows = int(eval_shift_rows)
        self.eval_shift_classes = set(eval_shift_classes) if eval_shift_classes else None
        self.rng = np.random.default_rng(seed)
        self.normalize = normalize
        self.bird_pool = idx[data["cls"][idx] == "bird"] if train else np.array([], int)
        if train:
            crng = np.random.default_rng(seed + 1)
            pool = [sim.simulate_ground_clutter(crng)[0] for _ in range(40)] + \
                   [sim.simulate_trash(crng)[0] for _ in range(40)]
            self.clutter_pool = [cv.enhance_spectrogram(segment_to_spectrogram(x.ravel())) for x in pool]

    def __len__(self) -> int:
        return len(self.idx)

    def __getstate__(self):
        """Lean pickling for DataLoader worker processes (Windows spawns them): workers only
        need the enhanced images and the class labels, not the raw power array."""
        state = self.__dict__.copy()
        state["data"] = {"cls": self.data["cls"]}
        return state

    def enhanced(self, i: int) -> np.ndarray:
        return self.enh[i]

    def label_index(self, i: int) -> int:
        c = self.data["cls"][i]
        return self.classes.index(c) if c in self.classes else -1

    def augment(self, img: np.ndarray, i: int) -> np.ndarray:
        r, p = self.rng, self.p
        if self.data["cls"][i] == "bird":
            if r.random() < p["merge"] and len(self.bird_pool) > 1:
                j = int(r.choice(self.bird_pool))
                img, _ = cv.merge_two_birds(img, self.enhanced(j), r)
            if r.random() < p["wingbeat"]:
                img = cv.wingbeat_scale(img, freq_factor=r.uniform(0.75, 1.35),
                                        time_factor=r.uniform(0.9, 1.1))
        if (r.random() < p["doppler"] and self.doppler_max_rows > 0
                and (self.doppler_classes is None or self.data["cls"][i] in self.doppler_classes)):
            img = cv.doppler_roll(img, int(r.integers(-self.doppler_max_rows, self.doppler_max_rows + 1)))
        if r.random() < p["affine"]:
            img = cv.apply_affine(img, cv.random_physical_affine(img, r))
        if r.random() < p["clutter"]:
            c = self.clutter_pool[int(r.integers(len(self.clutter_pool)))]
            img = cv.inject_clutter(img, c, beta=r.uniform(0.1, 0.3))
        return np.clip(img, 0, 1)

    def image(self, k: int, augment: bool | None = None) -> np.ndarray:
        """224 x 224 x 3 float image in [0, 1] for item k (before normalization)."""
        i = int(self.idx[k])
        img = self.enhanced(i)
        if self.eval_shift_rows and (self.eval_shift_classes is None
                                     or self.data["cls"][i] in self.eval_shift_classes):
            img = cv.doppler_roll(img, self.eval_shift_rows)
        if self.train if augment is None else augment:
            img = self.augment(img, i)
        return cv.to_three_channels(cv.resize_image(img, IMG_SIZE))

    def __getitem__(self, k: int):
        import torch
        img = self.image(k)
        x = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))
        mean, std = (IMAGENET_MEAN, IMAGENET_STD) if self.normalize == "imagenet" else self.normalize
        x = (x - torch.tensor(mean).view(3, 1, 1)) / torch.tensor(std).view(3, 1, 1)
        return x.float(), self.label_index(int(self.idx[k]))
