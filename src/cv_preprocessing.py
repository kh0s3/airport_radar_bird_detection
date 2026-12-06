"""Computer-vision preprocessing for radar micro-Doppler spectrograms.

Image convention used everywhere in this module:
    rows    = Doppler frequency (top = +f_max, bottom = -f_max; the middle row is 0 Hz)
    columns = time (left -> right)
    values  = float32; linear power before enhancement, [0, 1] intensities after it.

Techniques (each one is a separate, documented function):
  1. Image sampling       resize_image()                  -> 224 x 224 (x 3) with interpolation
  2. Affine transform     affine_matrix(), apply_affine() -> ONE 3x3 homogeneous matrix
  3. Enhancement          log_transform(), gamma_correction(), alpha_blend(), enhance_spectrogram()
  4. Flock synthesis      merge_two_birds()               -> Doppler shift + time offset + alpha blend
  5. Domain adaptation    wingbeat_scale(), inject_clutter()
  6. Histograms           save_histogram_comparison()
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

# ----------------------------------------------------------------------------------------
# 1. Image sampling (resizing with interpolation)
# ----------------------------------------------------------------------------------------
INTERPOLATIONS = {
    "nearest": cv2.INTER_NEAREST,   # copies the closest pixel: blocky
    "bilinear": cv2.INTER_LINEAR,   # weighted average of the 2x2 neighbours
    "bicubic": cv2.INTER_CUBIC,     # cubic polynomial on 4x4 neighbours: smoothest edges
    "area": cv2.INTER_AREA,         # pixel-area averaging: best for downsampling (anti-aliasing)
}


def resize_image(img: np.ndarray, size: int = 224, method: str | None = None) -> np.ndarray:
    """Resample a spectrogram to size x size.

    Upsampling (our 128 x 49 spectrograms -> 224 x 224) uses bicubic interpolation by default;
    downsampling uses area averaging, which low-pass filters first and avoids aliasing.
    """
    h, w = img.shape[:2]
    if method is None:
        method = "area" if (h > size and w > size) else "bicubic"
    out = cv2.resize(img.astype(np.float32), (size, size), interpolation=INTERPOLATIONS[method])
    return np.clip(out, 0.0, 1.0) if img.max() <= 1.0 else out


def to_three_channels(img: np.ndarray) -> np.ndarray:
    """H x W -> H x W x 3 (the input format expected by ImageNet CNNs such as ResNet50)."""
    return np.repeat(img[..., None], 3, axis=2)


# ----------------------------------------------------------------------------------------
# 2. Single-calculation 2D affine transformation (3 x 3 homogeneous matrix)
# ----------------------------------------------------------------------------------------
def affine_matrix(scale=(1.0, 1.0), shear: float = 0.0, rotation_deg: float = 0.0,
                  translation=(0.0, 0.0), center=(0.0, 0.0)) -> np.ndarray:
    """Compose scaling, shear, rotation and translation into ONE 3 x 3 matrix.

        M = T(t) . T(c) . R(theta) . Sh(k) . S(sx, sy) . T(-c)

    with, in homogeneous coordinates [x, y, 1]^T (x = time column, y = frequency row):

        S  = [[sx, 0, 0], [0, sy, 0], [0, 0, 1]]
        Sh = [[1,  k, 0], [0, 1,  0], [0, 0, 1]]
        R  = [[cos t, -sin t, 0], [sin t, cos t, 0], [0, 0, 1]]
        T(t) = [[1, 0, tx], [0, 1, ty], [0, 0, 1]]

    T(-c) / T(c) move the origin to `center` and back, so scaling and rotation happen around
    the body Doppler line instead of the image corner. The product is computed once; every
    pixel is then mapped with a single matrix multiplication.
    """
    sx, sy = scale
    tx, ty = translation
    cx, cy = center
    t = np.deg2rad(rotation_deg)
    S = np.array([[sx, 0, 0], [0, sy, 0], [0, 0, 1]], dtype=np.float64)
    Sh = np.array([[1, shear, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
    R = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
    Tc = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]], dtype=np.float64)
    Tmc = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], dtype=np.float64)
    Tt = np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], dtype=np.float64)
    return Tt @ Tc @ R @ Sh @ S @ Tmc


def apply_affine(img: np.ndarray, M: np.ndarray, fill: float | None = None) -> np.ndarray:
    """Warp `img` with the 3 x 3 matrix M using inverse mapping.

    All output pixel coordinates are stacked into one 3 x (H*W) matrix P; the source
    coordinates are obtained in a single product  P_src = M^-1 . P  and then sampled with
    bilinear interpolation. Pixels that map outside the image are mirror-reflected from the
    inside (default), so the shifted-in area keeps the radar noise texture instead of a
    flat patch the CNN could learn as an "augmented" cue; pass `fill` for a constant value.
    """
    h, w = img.shape[:2]
    ys, xs = np.mgrid[0:h, 0:w]
    P = np.stack([xs.ravel(), ys.ravel(), np.ones(h * w)]).astype(np.float64)   # 3 x HW
    src = np.linalg.inv(M) @ P                                                  # one calculation
    map_x = (src[0] / src[2]).reshape(h, w).astype(np.float32)
    map_y = (src[1] / src[2]).reshape(h, w).astype(np.float32)
    if fill is None:
        return cv2.remap(img.astype(np.float32), map_x, map_y, interpolation=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REFLECT_101)
    return cv2.remap(img.astype(np.float32), map_x, map_y, interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=float(fill))


def body_line_row(img: np.ndarray) -> int:
    """Row of the strongest average energy = the target's body Doppler line."""
    return int(np.argmax(img.mean(axis=1)))


def random_physical_affine(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random affine matrix kept physically valid for a time-frequency image.

    Large rotations would mix time and frequency, so rotation is limited to +/-2 degrees and
    shear to +/-0.04; scaling stays within 0.9-1.1. Translation along the frequency axis is a
    Doppler shift (different radial speed); along the time axis it is a time offset.
    """
    h, w = img.shape[:2]
    return affine_matrix(scale=(rng.uniform(0.9, 1.1), rng.uniform(0.9, 1.1)),
                         shear=rng.uniform(-0.04, 0.04), rotation_deg=rng.uniform(-2, 2),
                         translation=(rng.uniform(-0.08, 0.08) * w, rng.uniform(-0.06, 0.06) * h),
                         center=(w / 2, body_line_row(img)))


# ----------------------------------------------------------------------------------------
# 3. Image enhancement: log, gamma, alpha blending
# ----------------------------------------------------------------------------------------
def log_transform(r: np.ndarray, c: float | None = None) -> np.ndarray:
    """s = c * log(1 + r).  With c = 1 / log(1 + r_max) the output lies in [0, 1].

    Expands dark values (faint wing-tip echoes) and compresses bright ones (body line).
    """
    r = np.maximum(r, 0.0)
    if c is None:
        c = 1.0 / np.log1p(r.max() + 1e-12)
    return (c * np.log1p(r)).astype(np.float32)


def gamma_correction(s: np.ndarray, gamma: float = 0.6, c: float = 1.0) -> np.ndarray:
    """s_out = c * s^gamma on [0, 1] intensities. gamma < 1 brightens mid/low intensities."""
    return (c * np.power(np.clip(s, 0.0, 1.0), gamma)).astype(np.float32)


def alpha_blend(img1: np.ndarray, img2: np.ndarray, alpha: float) -> np.ndarray:
    """I = alpha * I1 + (1 - alpha) * I2."""
    return (alpha * img1 + (1.0 - alpha) * img2).astype(np.float32)


def minmax(img: np.ndarray) -> np.ndarray:
    """Min-max scaling x' = (x - min) / (max - min) -> [0, 1]  (Lecture 04)."""
    lo, hi = float(img.min()), float(img.max())
    return ((img - lo) / (hi - lo + 1e-12)).astype(np.float32)


def enhance_spectrogram(power: np.ndarray, gamma: float = 0.6, alpha: float = 0.7,
                        noise_k: float = 3.0, clip_pct: float = 99.9, return_steps: bool = False):
    """Full enhancement chain on a linear-power spectrogram.

    1. Outlier clipping: values above the 99.9th percentile are clipped (impulsive spikes).
    2. Noise-floor normalisation (robust, Lecture 04): r = P / median(P); the noise floor -> 1.
    3. Log transform: s = c * log(1 + r), c = 1 / log(1 + r_max).
    4. Noise suppression: s' = max(0, (s - t) / (1 - t)), t = c * log(1 + noise_k), i.e. pixels
       less than noise_k times the noise floor (~4.8 dB) are set to 0.
    5. Gamma correction: s'' = s'^gamma (gamma < 1) to lift faint micro-Doppler harmonics.
    6. Alpha blending with the plain dB image: I = alpha * s'' + (1 - alpha) * minmax(10 log10 P),
       so the enhanced detail is added without losing the original texture.
    """
    P = np.minimum(power, np.percentile(power, clip_pct))
    r = P / (np.median(P) + 1e-12)
    c = 1.0 / np.log1p(r.max())
    s_log = log_transform(r, c)
    t = c * np.log1p(noise_k)
    s_clean = np.clip((s_log - t) / (1 - t), 0.0, 1.0).astype(np.float32)
    s_gamma = gamma_correction(s_clean, gamma)
    db = minmax(10 * np.log10(P + 1e-12))
    out = alpha_blend(s_gamma, db, alpha)
    if return_steps:
        return out, {"raw_linear": minmax(P), "raw_db": db, "log": s_log, "denoised": s_clean,
                     "gamma": s_gamma, "final": out}
    return out


# ----------------------------------------------------------------------------------------
# 4. Synthetic dual-bird / flock merger
# ----------------------------------------------------------------------------------------
def shift_image(img: np.ndarray, d_freq_rows: float, d_time_cols: float) -> np.ndarray:
    """Doppler shift (rows) + time offset (columns) as a pure-translation affine matrix."""
    return apply_affine(img, affine_matrix(translation=(d_time_cols, d_freq_rows)))


def merge_two_birds(img1: np.ndarray, img2: np.ndarray, rng: np.random.Generator,
                    alpha: float | None = None, max_shift_frac: float = 0.10,
                    max_offset_frac: float = 0.25):
    """Create a 'two closely flying birds' sample from two single-bird enhanced spectrograms.

    The second bird gets a slightly different radial speed (Doppler shift of up to +/-10% of
    the band) and a different wing phase (time offset of up to 25% of the window); then
        I_merged = alpha * I1 + (1 - alpha) * I2_shifted,   alpha ~ U(0.4, 0.6)
    and the result is rescaled to [0, 1] so both birds keep visible energy.
    """
    h, w = img1.shape
    df = rng.uniform(0.3, 1.0) * max_shift_frac * h * rng.choice([-1, 1])
    dt = rng.uniform(0.2, 1.0) * max_offset_frac * w * rng.choice([-1, 1])
    alpha = rng.uniform(0.4, 0.6) if alpha is None else alpha
    img2s = shift_image(img2, df, dt)
    merged = alpha_blend(img1, img2s, alpha)
    merged = merged / (merged.max() + 1e-12)
    return merged, {"doppler_shift_rows": float(df), "time_offset_cols": float(dt), "alpha": float(alpha)}


# ----------------------------------------------------------------------------------------
# 5. Domain adaptation: wing-beat scaling and clutter injection
# ----------------------------------------------------------------------------------------
def doppler_roll(img: np.ndarray, rows: int) -> np.ndarray:
    """Exact Doppler shift of a spectrogram: circular shift along the frequency axis.

    The STFT's Doppler axis is periodic in PRF (a velocity beyond +/-PRF/2 aliases to the
    other side), so a circular roll by `rows` bins is the discrete equivalent of changing
    the target's radial speed by rows * (PRF / N_fft) * lambda / 2 (0.26 m/s per row here),
    with no border artefacts. Positive rows = faster approach (moves energy up).
    """
    return np.roll(img, -int(rows), axis=0)


def wingbeat_scale(img: np.ndarray, freq_factor: float, time_factor: float = 1.0) -> np.ndarray:
    """Simulate a different wing-beat around the body Doppler line, with ONE affine matrix.

    Wing-tip speed v_tip = 2*pi * f_flap * theta0 * L, so a faster wing beat spreads the
    micro-Doppler further from the body line: frequency axis scaled by `freq_factor` around
    the body row (seagull -> pigeon ~ 1.3; pigeon -> seagull ~ 0.75). A faster beat also
    completes more of its cycle within the 15 ms dwell, compressing the pattern in time:
    `time_factor`.
    """
    h, w = img.shape
    M = affine_matrix(scale=(time_factor, freq_factor), center=(w / 2, body_line_row(img)))
    return apply_affine(img, M)


def inject_clutter(img: np.ndarray, clutter: np.ndarray, beta: float) -> np.ndarray:
    """Perimeter clutter injection by alpha blending: I = (1 - beta) * I + beta * C."""
    return alpha_blend(clutter, img, beta)


# ----------------------------------------------------------------------------------------
# 6. Histograms
# ----------------------------------------------------------------------------------------
def save_histogram_comparison(before: np.ndarray, after: np.ndarray, path: Path, title: str,
                              labels=("before (min-max linear power)", "after (enhanced)")) -> dict:
    """Plot pixel-intensity histograms of two [0, 1] images and return summary statistics."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def stats(x):
        x = x.ravel()
        return {"mean": float(x.mean()), "std": float(x.std()),
                "frac_below_0.05": float((x < 0.05).mean()),
                "p5": float(np.percentile(x, 5)), "p95": float(np.percentile(x, 95))}

    fig, axes = plt.subplots(2, 2, figsize=(10, 6), gridspec_kw={"height_ratios": [1.3, 1]})
    for col, (img, lab) in enumerate(zip((before, after), labels)):
        axes[0, col].imshow(img, aspect="auto", cmap="jet", vmin=0, vmax=1)
        axes[0, col].set_title(lab)
        axes[0, col].set_xlabel("time")
        axes[0, col].set_ylabel("Doppler")
        axes[1, col].hist(img.ravel(), bins=64, range=(0, 1), color="C0" if col == 0 else "C3")
        axes[1, col].set_yscale("log")
        axes[1, col].set_xlabel("pixel intensity")
        axes[1, col].set_ylabel("count (log)")
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return {"before": stats(before), "after": stats(after)}
