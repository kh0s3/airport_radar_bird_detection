"""Airport perimeter radar: live classroom demo (Streamlit).

Launch (Windows Application Control blocks the .exe launchers in .venv, so use python -m):
    from the project root:  .venv\\Scripts\\python -m streamlit run demo\\app_demo.py
    or double-click:        demo\\run_demo.bat
Then open http://127.0.0.1:8501 (bound to 127.0.0.1 only: the demo is offline and local).
Two modes only: curated unseen radar samples and the live dual-bird merger (no external uploads).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import streamlit as st

DEMO = Path(__file__).resolve().parent
if str(DEMO) not in sys.path:
    sys.path.insert(0, str(DEMO))
import demo_core as dc  # noqa: E402  (also puts the project root on sys.path)
from src.plot_style import CLASS_COLORS, INK_2, SPEC_CMAP, apply_style, plt  # noqa: E402

apply_style()
st.set_page_config(page_title="Airport Radar Micro-Doppler Demo", layout="wide")
CLASSES = dc.CLASSES
VELOCITIES = list(range(-8, 9))


@st.cache_resource(show_spinner="Loading ResNet50, baseline CNN, S3 CNN and the kNN detector ...")
def bundle():
    return dc.load_models()


@st.cache_data
def manifest():
    return dc.list_samples()


@st.cache_data
def sample(file):
    return dc.load_sample(file)


@st.cache_data(show_spinner=False)
def sweep(key, _img):
    """Drone probability of each model across radial speeds (cached per input)."""
    return dc.shift_sweep(bundle(), _img, VELOCITIES)


# ------------------------------------------------------------------------------------ sidebar
B = bundle()
st.sidebar.title("Perimeter radar input")
mode = st.sidebar.radio("Mode", ["Curated airport scenarios", "Live dual-bird merger"])
items = manifest()
titles = {s["title"]: s["file"] for s in items}
birds = {s["title"]: s["file"] for s in items if s["class"] == "bird" and s["key"] != "flock"}

raw, img, meta, key = None, None, None, ""
if mode == "Curated airport scenarios":
    choice = st.sidebar.selectbox("Scenario", list(titles), index=0)
    meta = sample(titles[choice])
    raw = meta["power"]
    img = dc.enhance(raw)
    key = titles[choice]
else:                                   # "Live dual-bird merger"
    a = st.sidebar.selectbox("Bird 1", list(birds), index=0)
    b = st.sidebar.selectbox("Bird 2", list(birds), index=len(birds) - 1)
    d_v = st.sidebar.slider("Bird 2 Doppler offset (m/s)", -4.0, 4.0, 3.0, 0.25,
                            help="Different radial speed of the second bird")
    d_t = st.sidebar.slider("Bird 2 time offset (ms)", -3.0, 3.0, 0.0, 0.25, help="Different wing phase")
    alpha = st.sidebar.slider("Alpha blending  I = a I1 + (1 - a) I2", 0.3, 0.7, 0.5, 0.05)
    s1, s2 = sample(birds[a]), sample(birds[b])
    i1, i2 = dc.enhance(s1["power"]), dc.enhance(s2["power"])
    img = dc.merge(i1, i2, d_v, d_t, alpha)
    meta = {"title": f"Synthetic pair: {a} + {b}", "class": "bird", "label": "dual-bird merge",
            "split": f"{s1['split']} + {s2['split']}", "story": "Two unseen single-bird recordings merged live with the "
            "project's alpha-blending flock synthesiser (Doppler shift + time offset + alpha blend)."}
    key = f"merge|{a}|{b}|{d_v}|{d_t}|{alpha}"

velocity = st.sidebar.slider("Add radial velocity / Doppler shift (m/s)", -8.0, 8.0, 0.0, 0.5,
                             help="Exact Doppler shift of the whole target. Try it on the hovering drone.")
st.sidebar.caption(f"Device: {B['device'].type.upper()} | unknown-object threshold tau = {B['knn']['threshold']:.5f}")

# ------------------------------------------------------------------------------------ header
st.title("Airport Perimeter Radar: Birds vs. Drones vs. Clutter")
st.caption("77 GHz FMCW micro-Doppler · ResNet50 fine-tuned (test macro-F1 0.882) + kNN unknown-object gate "
           "(S3 features) · MIAI 504 project")

if velocity:
    img = dc.shift(img, velocity)
    if raw is not None:                 # the enhancement is pixel-wise and its median / max / percentile
        raw = dc.shift(raw, velocity)   # do not change under a row roll, so shifting raw power is exact too
    key += f"|v{velocity}"
res = dc.decide(B, img)
title, action, bg, fg = res["action"]
src = "kNN unknown-object gate" if res["decision"] == "unknown" else "ResNet50 classifier"
top_cls = max(res["probs"], key=res["probs"].get)
clf_alone = f"classifier alone: {top_cls} ({res['probs'][top_cls]:.0%})"
st.markdown(
    f"<div style='background:{bg};color:{fg};padding:18px 24px;border-radius:10px;margin:6px 0 14px 0'>"
    f"<div style='font-size:28px;font-weight:700;letter-spacing:.5px'>{title}</div>"
    f"<div style='font-size:19px;margin-top:4px'>Action: {action}</div>"
    f"<div style='font-size:13px;opacity:.85;margin-top:6px'>Decision by the {src} · {clf_alone} · "
    f"kNN score {res['knn_score']:.4f} vs tau {res['threshold']:.4f}</div></div>", unsafe_allow_html=True)
if mode == "Live dual-bird merger" and res["decision"] == "unknown":
    st.warning(f"The classifier recognises this pair as **{top_cls}** ({res['probs'][top_cls]:.0%}), but the unknown-object "
               "gate fires: its feature space comes from the S3 CNN, which was trained **without** the merge "
               "augmentation, so this synthetic overlay looks unfamiliar. Real recorded flocks pass the gate (see the "
               "'Real mixed bird flock' scenario), as do two birds at clearly different speeds (e.g. +3 m/s). This is "
               "the invariance-vs-novelty trade-off of the two-model design.")

truth = meta.get("label", "?")
st.markdown(f"**Input:** {meta['title']} &nbsp;·&nbsp; ground truth: `{truth}` ({meta.get('class', '?')}) "
            f"&nbsp;·&nbsp; split: {meta.get('split', '?')}"
            + (f" &nbsp;·&nbsp; SNR {meta['snr_db']} dB" if "snr_db" in meta else "")
            + (f" &nbsp;·&nbsp; shifted by {velocity:+.1f} m/s" if velocity else ""))
st.caption(meta.get("story", ""))

# ------------------------------------------------------------------------------------ panel 1: CV view
c1, c2 = st.columns([1.35, 1])
with c1:
    st.subheader("1 · Computer-vision preprocessing")
    n = 3 if raw is not None else 2
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 3.4), gridspec_kw={"width_ratios": [1] * (n - 1) + [1.1]})
    k = 0
    if raw is not None:
        before = dc.raw_db(raw)
        axes[0].imshow(before, aspect="auto", cmap=SPEC_CMAP, vmin=0, vmax=1, extent=dc.EXTENT)
        axes[0].set_title("raw STFT power, dB (min-max)", fontsize=9)
        axes[0].set_xlabel("time (ms)")
        axes[0].set_ylabel("radial velocity (m/s)")
        k = 1
    axes[k].imshow(img, aspect="auto", cmap=SPEC_CMAP, vmin=0, vmax=1, extent=dc.EXTENT)
    axes[k].set_title("enhanced: log + gamma 0.6 + alpha 0.7", fontsize=9)
    axes[k].set_xlabel("time (ms)")
    if k == 0:
        axes[k].set_ylabel("radial velocity (m/s)")
    ax = axes[-1]
    if raw is not None:
        ax.hist(before.ravel(), bins=40, range=(0, 1), histtype="step", lw=2, color="#9dc8f7", label="raw dB")
    ax.hist(img.ravel(), bins=40, range=(0, 1), histtype="step", lw=2, color="#0e3d7e", label="enhanced")
    ax.set_yscale("log")
    ax.set_xlabel("pixel intensity")
    ax.set_title("pixel histogram", fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)
    st.caption("Noise floor normalised by the median, log transform s = c log(1 + r), noise below 3x the floor "
               "suppressed, gamma 0.6 lifts faint wing-tip / blade echoes, alpha-blended with the dB view. "
               "The network then sees a 224 x 224 x 3 bicubic resample.")

# ------------------------------------------------------------------------------------ panel 2: prediction + gate
with c2:
    st.subheader("2 · Prediction and unknown-object gate")
    p = res["probs"]
    fig, axes = plt.subplots(2, 1, figsize=(5.4, 3.9), gridspec_kw={"height_ratios": [2.2, 1]})
    ax = axes[0]
    bars = ax.barh(CLASSES[::-1], [p[c] for c in CLASSES[::-1]], color=[CLASS_COLORS[c] for c in CLASSES[::-1]],
                   height=0.6)
    for b_, c in zip(bars, CLASSES[::-1]):
        inside = b_.get_width() > 0.85
        ax.text(b_.get_width() - 0.02 if inside else b_.get_width() + 0.02, b_.get_y() + b_.get_height() / 2,
                f"{p[c]:.1%}", va="center", ha="right" if inside else "left", fontsize=9,
                color="white" if inside else INK_2, fontweight="bold" if inside else "normal")
    ax.set_xlim(0, 1)
    ax.set_title("ResNet50 fine-tuned: class probabilities", fontsize=9)
    ax = axes[1]
    tau, s = res["threshold"], res["knn_score"]
    top = max(3 * tau, s * 1.15)
    ax.barh([0], [top], color="#efefef", height=0.5)
    ax.barh([0], [s], color="#6a4ce2" if s > tau else "#8a8a8a", height=0.5)
    ax.axvline(tau, color="#191919", lw=1.5, ls="--")
    ax.text(tau, -0.12, " tau", fontsize=8, color="#191919", va="center")
    ax.set_xlim(0, top)
    ax.set_yticks([])
    ax.set_title(f"kNN unknown-object score {s:.4f} ({'ABOVE' if s > tau else 'below'} tau)", fontsize=9)
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)
    rows = {name: dc.predict(B, [img], name)[0] for name in dc.MODEL_FILES}
    st.dataframe({"model": list(rows), **{c: [f"{rows[m][i]:.1%}" for m in rows] for i, c in enumerate(CLASSES)}},
                 hide_index=True, width="stretch")

# ------------------------------------------------------------------------------------ panel 3: shortcut test
st.subheader("3 · Moving-target test: drone probability vs. radial speed")
base_img = img if not velocity else dc.shift(img, -velocity)
sw = sweep(key.split("|v")[0], base_img)
fig, ax = plt.subplots(figsize=(11, 3.2))
styles = {"ResNet50 fine-tuned": ("#0e3d7e", "-"), "Baseline CNN (S5_movers)": ("#8a8a8a", "--"),
          "S3 CNN (no Doppler augmentation)": ("#f47230", ":")}
for name, probs in sw.items():
    col, ls = styles[name]
    ax.plot(VELOCITIES, probs, color=col, ls=ls, lw=2.2, marker="o", ms=5, label=name)
ax.axvline(velocity, color=INK_2, lw=1)
ax.axhline(0.5, color="#c2c2c2", lw=1)
ax.set_xlabel("radial velocity added to this input (m/s)")
ax.set_ylabel("P(drone)")
ax.set_ylim(-0.02, 1.02)
ax.grid(axis="y")
ax.legend(fontsize=8, loc="center right")
fig.tight_layout()
st.pyplot(fig, clear_figure=True)
plt.close(fig)
st.caption("The dataset's drones mostly hover (0 m/s). S3 was trained without Doppler-shift augmentation and "
           "partly learned 'energy at 0 m/s = drone'; the fine-tuned ResNet50 was trained with the shift on "
           "moving targets and keeps recognising the rotor micro-Doppler at any speed.")

with st.expander("How the system decides"):
    st.markdown(
        "1. **STFT** of the raw 77 GHz IQ (Hann 64, hop 4, 128 bins) → 128 × 49 power image\n"
        "2. **CV enhancement** (log, noise suppression, gamma, alpha blend) → **bicubic 224 × 224 × 3**\n"
        "3. **ResNet50** (ImageNet weights, layer3 + layer4 fine-tuned at 10× lower LR) → bird / drone / clutter\n"
        "4. **Unknown-object gate:** cosine distance to the 10th nearest training feature of the S3 CNN; above "
        f"τ = {B['knn']['threshold']:.5f} (95th percentile on validation) the decision becomes **unknown**\n"
        "5. **Airport action** from the final decision")
