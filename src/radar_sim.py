"""Physics-based micro-Doppler simulator for the 77 GHz FMCW radar used in the dataset.

It generates complex IQ segments in exactly the format of the real data
(5 range cells x 256 slow-time samples, PRF 17 kHz, 15 ms dwell) so that synthetic and
real samples go through the same STFT pipeline. Used to supplement sparse cases:
  * flapping birds with controllable wing-beat frequency (seagull 3-5 Hz, pigeon 7-10 Hz)
  * multi-bird flocks (several flapping birds in the same resolution cell)
  * wind-blown trash (tumbling, fluttering plastic) = perimeter clutter
  * ground / vegetation clutter used for clutter injection

Point-scatterer model: every scatterer k at radial distance r_k(t) contributes
    x[n] = sum_k a_k * exp(j * 4*pi * r_k(t_n) / lambda),   t_n = n / PRF
so its instantaneous Doppler is f_D = 2 * v_r / lambda.
"""
from __future__ import annotations

import numpy as np

C = 299_792_458.0
FC = 77e9                     # carrier frequency (Hz)
LAMBDA = C / FC               # wavelength = 3.89 mm
PRF = 17_000.0                # pulse (FM-sweep) repetition frequency (Hz)
N_SLOW = 256                  # slow-time samples per segment (15 ms)
N_RANGE = 5                   # range cells per segment
T = np.arange(N_SLOW) / PRF   # slow-time axis (s)

# Calibrated from the real data in dataset_loader.calibrate_simulator(); defaults are
# overwritten at runtime when calibration values are available.
PARAMS = {
    "beam_sigma": 35.0,                 # Gaussian azimuth beam envelope (samples)
    "envelope": None,                   # measured beam envelope (256 values), set by calibration
    "range_profile": [0.08, 0.35, 1.0, 0.35, 0.08],   # energy spread over range cells
    "noise_std": 1.0,                   # complex noise std per sample
    "snr_db": (15.0, 35.0),             # peak target SNR range
}

SPECIES = {
    #             semi-span L (m)  wing-beat f (Hz)  flap amplitude theta0 (rad)
    "seagull": {"L": (0.55, 0.75), "f": (3.0, 5.0), "theta0": (0.45, 0.70)},
    "pigeon":  {"L": (0.28, 0.36), "f": (7.0, 10.0), "theta0": (0.60, 0.90)},
}


def _envelope() -> np.ndarray:
    """Antenna beam amplitude as the beam scans across the target (centered at sample 128).

    After calibration this is the MEASURED mean envelope of the real radar (main lobe plus
    its heavy tails); before calibration a Gaussian approximation is used.
    """
    if PARAMS.get("envelope") is not None:
        return np.asarray(PARAMS["envelope"], dtype=float)
    n = np.arange(N_SLOW) - N_SLOW / 2
    return np.exp(-0.5 * (n / PARAMS["beam_sigma"]) ** 2)


def _finish(signal: np.ndarray, rng: np.random.Generator, snr_db: float | None = None) -> np.ndarray:
    """Spread one slow-time signal over the 5 range cells, scale to an SNR, add noise.

    Returns a (5, 256) complex64 array, the same layout as one real segment.
    """
    if snr_db is None:
        snr_db = rng.uniform(*PARAMS["snr_db"])
    sig = signal * _envelope()
    peak = np.max(np.abs(sig)) + 1e-12
    sig = sig / peak * PARAMS["noise_std"] * 10 ** (snr_db / 20)
    prof = np.asarray(PARAMS["range_profile"], dtype=float)
    prof = np.roll(prof, rng.integers(-1, 2))           # target not always in the centre cell
    out = prof[:, None] * sig[None, :] * np.exp(1j * rng.uniform(0, 2 * np.pi, (N_RANGE, 1)))
    noise = PARAMS["noise_std"] / np.sqrt(2) * (rng.standard_normal((N_RANGE, N_SLOW))
                                                 + 1j * rng.standard_normal((N_RANGE, N_SLOW)))
    return (out + noise).astype(np.complex64)


def _scatterers_to_signal(ranges: np.ndarray, amps: np.ndarray) -> np.ndarray:
    """ranges: (K, N_SLOW) radial distance of each scatterer; amps: (K,) or (K, N_SLOW)."""
    phase = 4 * np.pi * ranges / LAMBDA
    return np.sum(amps * np.exp(1j * phase), axis=0)


def _bird_ranges(rng, species: str, v_body: float, f_flap: float | None = None):
    """Body + two flapping wings, each wing = 8 point scatterers along the span."""
    sp = SPECIES[species]
    L = rng.uniform(*sp["L"])
    f = f_flap if f_flap is not None else rng.uniform(*sp["f"])
    th0 = rng.uniform(*sp["theta0"])
    phi = rng.uniform(0, 2 * np.pi)
    # aspect: unit radar line of sight in the bird's frame (x = flight dir, y = span, z = up)
    el = rng.uniform(-0.5, 0.5)
    az = rng.uniform(-np.pi, np.pi)
    u = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    theta = th0 * np.sin(2 * np.pi * f * T + phi)                    # flap angle
    rho = np.linspace(L / 8, L, 8)[:, None]                          # span positions
    rs, amps = [v_body * T], [1.0]                                   # body
    for side in (+1, -1):
        y = side * rho * np.cos(theta)
        z = rho * np.sin(theta)
        r = v_body * T + u[1] * y + u[2] * z
        rs.extend(r)
        amps.extend([0.20 * (1 - 0.5 * k / 8) for k in range(8)])   # weak vs body (as in real 77 GHz data)
    ranges = np.vstack(rs)
    return ranges, np.asarray(amps)[:, None], {"L": L, "f_flap": f, "theta0": th0,
                                               "v_tip": float(2 * np.pi * f * th0 * L)}


def simulate_bird(rng: np.random.Generator, species: str = "seagull", f_flap: float | None = None,
                  snr_db: float | None = None):
    """One flapping bird. Returns (iq (5,256), info dict)."""
    v_body = rng.uniform(4.0, 14.0) * rng.choice([-1, 1])
    ranges, amps, info = _bird_ranges(rng, species, v_body, f_flap)
    amps = amps * np.exp(1j * rng.uniform(0, 2 * np.pi, (len(amps), 1)))
    info.update(species=species, v_body=v_body)
    return _finish(_scatterers_to_signal(ranges, amps), rng, snr_db), info


def simulate_flock(rng: np.random.Generator, n_birds: int | None = None, snr_db: float | None = None):
    """Several birds (mixed seagulls / pigeons) inside the same range-azimuth cell."""
    n_birds = n_birds or int(rng.integers(2, 5))
    sig = np.zeros(N_SLOW, complex)
    v0 = rng.uniform(4.0, 14.0) * rng.choice([-1, 1])     # flocks fly together ...
    species = []
    for _ in range(n_birds):
        sp = str(rng.choice(list(SPECIES)))
        v = v0 + rng.normal(0, 1.0)                          # ... with small speed differences
        ranges, amps, _ = _bird_ranges(rng, sp, v)
        amps = amps * rng.uniform(0.4, 1.0) * np.exp(1j * rng.uniform(0, 2 * np.pi, (len(amps), 1)))
        sig += _scatterers_to_signal(ranges, amps)
        species.append(sp)
    return _finish(sig, rng, snr_db), {"species": "flock", "n_birds": n_birds, "members": species}


def simulate_trash(rng: np.random.Generator, snr_db: float | None = None):
    """Wind-blown trash (plastic bag / sheet): wind drift + fast irregular flutter + tumbling.

    Unlike a bird there is no single periodic wing beat: 20-40 surface patches each flap
    at their own random frequency (15-60 Hz, the fast edge flutter of thin plastic) with
    random speed amplitude, and their echoes fade randomly (Rayleigh). The result is a
    smeared, irregular spectrum around the wind drift velocity.
    """
    v_wind = rng.normal(0, 3.0)                                       # radial wind drift (m/s)
    k = int(rng.integers(20, 41))
    f_k = rng.uniform(15.0, 60.0, (k, 1))                             # flutter frequency (Hz)
    v_amp = rng.uniform(0.3, 2.5, (k, 1))                             # flutter speed amplitude (m/s)
    ph = rng.uniform(0, 2 * np.pi, (k, 1))
    tumble_f, tumble_r = rng.uniform(0.5, 3.0), rng.uniform(0.05, 0.2)
    ranges = (v_wind * T + v_amp / (2 * np.pi * f_k) * np.sin(2 * np.pi * f_k * T + ph)
              + tumble_r * np.sin(2 * np.pi * tumble_f * T + rng.uniform(0, 2 * np.pi, (k, 1))))
    fade = np.abs(rng.standard_normal((k, 1)) + 1j * rng.standard_normal((k, 1)))
    amps = fade * (1 + 0.5 * np.sin(2 * np.pi * rng.uniform(5, 40, (k, 1)) * T + ph))
    amps = amps * np.exp(1j * rng.uniform(0, 2 * np.pi, (k, 1)))
    snr = snr_db if snr_db is not None else rng.uniform(PARAMS["snr_db"][0] - 5, PARAMS["snr_db"][1] - 10)
    return _finish(_scatterers_to_signal(ranges, amps), rng, snr), {"species": "trash", "v_wind": v_wind}


def simulate_ground_clutter(rng: np.random.Generator, snr_db: float | None = None):
    """Static ground / fence / grass return: strong zero-Doppler line with small sway spread."""
    k = 20
    sway = rng.uniform(0.0, 0.3)
    ranges = rng.normal(0, 0.002, (k, 1)) + sway * 0.01 * np.sin(
        2 * np.pi * rng.uniform(0.5, 4, (k, 1)) * T + rng.uniform(0, 2 * np.pi, (k, 1)))
    amps = np.exp(1j * rng.uniform(0, 2 * np.pi, (k, 1))) * rng.uniform(0.2, 1.0, (k, 1))
    return _finish(_scatterers_to_signal(ranges, amps), rng, snr_db), {"species": "ground_clutter"}
