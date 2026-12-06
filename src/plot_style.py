"""Shared figure style: one palette and one spectrogram colormap for every project figure.

Class colours follow a fixed categorical order (bird, drone, clutter), validated for
colour-vision deficiency; the anomaly/unknown set is neutral grey and always labelled.
Spectrograms use a single-hue sequential ramp (light = low power, dark = high power).
"""
import sys

import matplotlib

if "ipykernel" not in sys.modules:      # scripts: render to files only; notebooks keep inline plots
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

CLASS_COLORS = {"bird": "#257de0", "drone": "#f47230", "clutter": "#00b894", "anomaly": "#8a8a8a"}
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

SPEC_CMAP = LinearSegmentedColormap.from_list(
    "radar_blue", ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
        "font.size": 10,
        "text.color": INK, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
        "axes.edgecolor": AXIS, "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 130,
        "savefig.bbox": "tight", "figure.facecolor": "white",
    })
