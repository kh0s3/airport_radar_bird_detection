"""Build the 15-minute classroom deck MIAI504_Presentation.pptx (16:9, 13 slides) with python-pptx.

    .venv\\Scripts\\python scripts\\build_presentation.py              # writes submission/MIAI504_Presentation.pptx
    .venv\\Scripts\\python scripts\\build_presentation.py --qa         # + PowerPoint-rendered QA (PNG previews,
                                                                       #   text-overflow and overlap report)
Design: navy-dominant palette of src/plot_style.py, dark title / demo / closing slides and light
content slides, Cambria titles + Calibri text (Office fonts), rounded tinted cards with navy
number badges as the visual motif, native block diagrams (shapes + arrow connectors), the
project's own figures, and timed speaker notes (~11 min of slides + 4 min live demo).
QA: (1) python-side geometry check: inside the slide with margins, and any overlap must be full
containment inside a card; (2) --qa opens the deck in PowerPoint (COM), measures every rendered
text frame against its box and real table heights, re-runs the overlap check on those
geometries, and exports each slide to PNG.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "outputs" / "figures"
HIST = ROOT / "outputs" / "histograms"
OUT = ROOT / "submission" / "MIAI504_Presentation.pptx"

W, H = 13.333, 7.5
MX, TOP, BOTTOM = 0.6, 1.35, 6.85          # side margin, content top, content bottom (inches)
HEAD, BODY = "Cambria", "Calibri"
NAVY, NAVY_2, ICE = "0E3D7E", "1757AC", "CADCFC"
INK, SLATE, MUTED, CARD, LINE, WHITE = "191919", "334155", "5B6472", "EEF3FA", "C2C2C2", "FFFFFF"
BIRD, DRONE, CLUTTER, ANOM = "257DE0", "F47230", "00B894", "8A8A8A"
ACT = {"bird": ("F2A600", INK), "drone": ("DC3C3D", WHITE), "clutter": ("0AAC23", WHITE), "unknown": ("6A4CE2", WHITE)}


def rgb(h):
    return RGBColor.from_string(h)


# =========================================================================================
# drawing helpers
# =========================================================================================
class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(W), Inches(H)
        self.blank = self.prs.slide_layouts[6]
        self.n = 0

    def slide(self, title, dark=False, subtitle=None):
        s = self.prs.slides.add_slide(self.blank)
        self.n += 1
        s.background.fill.solid()
        s.background.fill.fore_color.rgb = rgb(NAVY if dark else WHITE)
        s._dark = dark
        if title:
            text(s, MX, 0.28, W - 2 * MX, 0.64, [[(title, {})]], size=32, color=WHITE if dark else NAVY, bold=True,
                 font=HEAD, name="title", anchor=MSO_ANCHOR.MIDDLE, margin=0.02)
        if subtitle:
            text(s, MX, 0.93, W - 2 * MX, 0.36, [[(subtitle, {})]], size=16, color=ICE if dark else MUTED,
                 name="subtitle", margin=0.02)
        if not dark:
            text(s, MX, 7.02, 7.5, 0.3, [[("MIAI 504 · Airport Perimeter Radar Micro-Doppler Classification", {})]],
                 size=10, color=MUTED, name="footer")
            text(s, W - MX - 0.8, 7.02, 0.8, 0.3, [[(str(self.n), {})]], size=10, color=MUTED, name="pageno",
                 align=PP_ALIGN.RIGHT)
        return s

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.prs.save(path)


_RUN = re.compile(r"(\{_[^}]*\}|\{\^[^}]*\})")


def _runs(p, txt, opt, size, color, bold, font):
    """Add runs to a paragraph; '{_x}' = subscript, '{^x}' = superscript."""
    for part in _RUN.split(txt):
        if not part:
            continue
        base = 0
        if part.startswith("{_"):
            part, base = part[2:-1], -25000
        elif part.startswith("{^"):
            part, base = part[2:-1], 30000
        r = p.add_run()
        r.text = part
        f = r.font
        f.name = opt.get("font", font)
        f.size = Pt(opt.get("size", size))
        f.bold = opt.get("bold", bold)
        f.italic = opt.get("italic", False)
        f.color.rgb = rgb(opt.get("color", color))
        if base:
            r._r.get_or_add_rPr().set("baseline", str(base))


def _bullet(p, level=0, char="•", color=NAVY):
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(int(Inches(0.28 + 0.3 * level))))
    pPr.set("indent", str(int(-Inches(0.24))))
    for tag in ("a:buClr", "a:buFont", "a:buChar", "a:buNone"):
        for e in pPr.findall(qn(tag)):
            pPr.remove(e)
    clr = etree.SubElement(pPr, qn("a:buClr"))
    etree.SubElement(clr, qn("a:srgbClr")).set("val", color)
    etree.SubElement(pPr, qn("a:buFont")).set("typeface", "Arial")
    etree.SubElement(pPr, qn("a:buChar")).set("char", char)


def text(s, x, y, w, h, paras, size=18, color=INK, bold=False, font=BODY, name="text", align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, bullets=False, space_after=6, margin=0.05, line=1.0):
    """paras: list of paragraphs; a paragraph is a list of (text, options) runs or a dict
    {"runs": [...], "bullet": bool, "level": int, "align": ...}."""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.auto_size = None
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, Inches(margin))
    tf.vertical_anchor = anchor
    for i, para in enumerate(paras):
        spec = para if isinstance(para, dict) else {"runs": para}
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = spec.get("align", align)
        p.space_after = Pt(spec.get("space_after", space_after))
        p.line_spacing = line
        for t, opt in spec["runs"]:
            _runs(p, t, opt, size, color, bold, font)
        if spec.get("bullet", bullets):
            _bullet(p, spec.get("level", 0), color=spec.get("bullet_color", NAVY if not s._dark else ICE))
    return tb


def bullets(s, x, y, w, h, items, size=18, color=INK, name="bullets", space_after=8):
    """items: list of strings or (string, level); '**x**' marks bold."""
    paras = []
    for it in items:
        t, lvl = (it, 0) if isinstance(it, str) else it
        runs = [(seg, {"bold": True} if k % 2 else {}) for k, seg in enumerate(t.split("**")) if seg]
        paras.append({"runs": runs, "bullet": True, "level": lvl})
    return text(s, x, y, w, h, paras, size=size, color=color, name=name, space_after=space_after)


def card(s, x, y, w, h, fill=CARD, name="card", line=None, radius=0.08):
    sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.name = name if name.startswith("card") else "card_" + name
    sh.adjustments[0] = radius
    sh.fill.solid()
    sh.fill.fore_color.rgb = rgb(fill)
    if line:
        sh.line.color.rgb = rgb(line)
        sh.line.width = Pt(1)
    else:
        sh.line.fill.background()
    sh.shadow.inherit = False
    sh.text_frame.text = ""
    return sh


def badge(s, x, y, label, fill=NAVY, fg=WHITE, d=0.42, size=15):
    sh = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    sh.name = "badge"
    sh.fill.solid()
    sh.fill.fore_color.rgb = rgb(fill)
    sh.line.fill.background()
    sh.shadow.inherit = False
    tf = sh.text_frame
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, 0)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    _runs(p, label, {}, size, fg, True, BODY)
    return sh


def image(s, path, x, y, w, h, name="img", align="center"):
    """Fit the image inside the (x, y, w, h) box keeping its aspect ratio."""
    iw, ih = Image.open(path).size
    scale = min(w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    px = x + (w - pw) / 2 if align == "center" else x
    py = y + (h - ph) / 2
    pic = s.shapes.add_picture(str(path), Inches(px), Inches(py), Inches(pw), Inches(ph))
    pic.name = name
    return px, py, pw, ph


def arrow(s, x1, y1, x2, y2, color=NAVY, width=2.25, name="arrow"):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.name = name
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(width)
    ln = c.line._get_or_add_ln()
    tail = etree.SubElement(ln, qn("a:tailEnd"))
    tail.set("type", "triangle")
    tail.set("w", "med")
    tail.set("len", "med")
    return c


def stat(s, x, y, w, h, big, label, color=NAVY, fill=CARD, big_size=36, label_size=15, name="stat"):
    card(s, x, y, w, h, fill=fill, name=f"card_{name}")
    fg = WHITE if fill in (NAVY, NAVY_2) else color
    big_h = big_size / 72 * 1.2 + 0.06
    text(s, x + 0.15, y + 0.08, w - 0.3, big_h, [[(big, {})]], size=big_size, color=fg, bold=True, font=HEAD,
         name=f"{name}_big", anchor=MSO_ANCHOR.BOTTOM, margin=0.02)
    text(s, x + 0.15, y + 0.1 + big_h, w - 0.3, h - big_h - 0.18, [[(label, {})]], size=label_size,
         color=WHITE if fill in (NAVY, NAVY_2) else SLATE, name=f"{name}_label", margin=0.02)


def table(s, x, y, w, col_w, rows, size=15, name="table", header_fill=NAVY, row_h=0.42):
    nr, nc = len(rows), len(rows[0])
    gt = s.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr))
    gt.name = name
    tbl = gt.table
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.margin_top = cell.margin_bottom = Inches(0.04)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.text = ""
            hdr = i == 0
            _runs(p, val, {}, size, WHITE if hdr else INK, hdr or j == 0, BODY)
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(header_fill if hdr else (CARD if i % 2 else WHITE))
    return gt


def notes(s, txt):
    s.notes_slide.notes_text_frame.text = txt.strip()


# =========================================================================================
# hero image for the title slide (three real unseen spectrograms)
# =========================================================================================
def hero_image() -> Path:
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "demo"))
    import demo_core as dc  # noqa: E402
    from src.plot_style import SPEC_CMAP, apply_style, plt  # noqa: E402
    apply_style()
    out = FIG / "presentation_hero.png"
    picks = [("01_seagull.npz", "seagull"), ("05_drone_hover.npz", "drone"), ("07_clutter_reflector.npz", "static clutter")]
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.6))
    for ax, (f, lab) in zip(axes, picks):
        img = dc.enhance(dc.load_sample(f)["power"])
        ax.imshow(img, aspect="auto", cmap=SPEC_CMAP, vmin=0, vmax=1, extent=dc.EXTENT)
        ax.set_title(lab, fontsize=15, color="#0e3d7e", fontweight="bold")
        ax.set_xlabel("time (ms)", fontsize=11)
        ax.tick_params(labelsize=10)
    axes[0].set_ylabel("radial velocity (m/s)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)
    return out


# =========================================================================================
# slides
# =========================================================================================
def build() -> Presentation:
    d = Deck()
    hero = hero_image()

    # 1 ------------------------------------------------------------------- title
    s = d.slide(None, dark=True)
    text(s, MX, 0.85, 6.2, 0.4, [[("MIAI 504 · NEURAL NETWORKS & DEEP LEARNING", {})]], size=14, color=ICE, bold=True,
         name="kicker")
    text(s, MX, 1.4, 6.3, 2.5, [[("Airport Perimeter Radar", {})],
                                 [("Classifying birds, drones and clutter from 77 GHz micro-Doppler with deep learning",
                                   {"size": 22, "bold": False, "font": BODY, "color": ICE})]],
         size=40, color=WHITE, bold=True, font=HEAD, name="maintitle", space_after=14)
    text(s, MX, 4.55, 6.2, 1.5, [[("[Student Name]", {"bold": True, "color": WHITE})],
                                  [("Instructor: Dr. Zein Al Abidin Ibrahim", {})],
                                  [("Academic year 2026/2027", {})]],
         size=18, color=ICE, name="authors", space_after=4)
    card(s, 7.25, 1.75, 5.5, 3.25, fill=WHITE, name="card_hero", radius=0.05)
    image(s, hero, 7.4, 1.9, 5.2, 2.2, name="img_hero")
    text(s, 7.45, 4.25, 5.1, 0.55, [[("Unseen radar returns after the project's enhancement pipeline", {})]],
         size=13, color=SLATE, name="hero_caption", align=PP_ALIGN.CENTER)
    notes(s, """
[0:00-0:30 | 30 s]
Good morning. My project asks a very practical question: can a perimeter radar at an airport tell a bird from a drone from a piece of blowing trash, using deep learning on its micro-Doppler signature?
On the right are three real radar returns from recordings the models never saw: a seagull, a hovering drone and a static reflector. By the end you will see the whole system decide on such returns live.""")

    # 2 ------------------------------------------------------------------- problem
    s = d.slide("The Airport Perimeter Problem", subtitle="Landfills attract gulls and pigeons; drones and blowing trash share the same airspace")
    card(s, MX, TOP + 0.15, 4.9, 5.25, name="card_problem")
    badge(s, MX + 0.25, TOP + 0.4, "1")
    text(s, MX + 0.8, TOP + 0.35, 3.9, 0.5, [[("Why it matters", {})]], size=20, bold=True, color=NAVY, font=HEAD,
         name="problem_head")
    bullets(s, MX + 0.25, TOP + 1.0, 4.45, 2.55, [
        "**Bird strikes** at take-off and landing: flocks feeding at landfills cross runways",
        "**Drones** are a growing perimeter threat",
        "**Wind-blown trash** triggers false alarms",
        "All look like small targets at similar speeds"], size=17, name="problem_bullets")
    card(s, MX + 0.25, TOP + 3.75, 4.4, 1.45, fill=WHITE, name="card_formula")
    text(s, MX + 0.4, TOP + 3.8, 4.1, 1.35,
         [[("Doppler shift", {"bold": True, "color": NAVY})],
          [("f{_D} = 2 v{_r} / λ,   λ = 3.89 mm at 77 GHz", {"size": 19})],
          [("Wings and rotors add micro-Doppler around the body line", {"size": 15, "color": SLATE})]],
         size=17, name="formula_text", space_after=3)
    table(s, 5.85, TOP + 0.15, 6.88, [1.7, 2.45, 2.73], [
        ["Target", "Moving parts", "Micro-Doppler signature"],
        ["Seagull", "large wings, 3–5 Hz beat", "body line + wing-tip spread"],
        ["Pigeon", "small wings, 7–10 Hz beat", "wider wing-tip speed"],
        ["Drone", "rotors, 1000s of RPM", "blade flashes over ±15 m/s"],
        ["Trash", "tumbling, no beat", "irregular smear"],
        ["Unknown", "e.g. a person's limbs", "must be flagged, not forced"]],
        size=16, name="table_physics", row_h=0.62)
    text(s, 5.85, TOP + 4.6, 6.88, 0.75, [[("Goal: classify bird / drone / clutter, survive flocks and moving drones, "
                                            "flag the unknown, and trigger the right airport action", {})]],
         size=17, color=NAVY, bold=True, name="goal")
    notes(s, """
[0:30-1:30 | 60 s]
Airports sit next to landfills. Food waste attracts seagulls and pigeons, and those flocks cross runways: bird strikes are most dangerous at take-off and landing. At the same time, drones are a new perimeter threat, and plastic bags blowing in the wind create false alarms.
A radar sees all of them as small targets at similar speeds. What separates them is micro-Doppler: the Doppler shift is 2 v over lambda, so the body gives one line, and moving parts add extra modulation: flapping wings spread energy around the body line, rotor blades create fast flashes over plus or minus 15 meters per second.
So the goal: classify bird, drone or clutter; cope with flocks and with drones that move; flag anything unknown; and turn that into an airport action.""")

    # 3 ------------------------------------------------------------------- pipeline schema
    s = d.slide("End-to-End System Architecture", subtitle="From raw radar samples to an airport action in about 3 ms per spectrogram")
    boxes = [("77 GHz radar", "FMCW IQ: 5 range cells × 256 sweeps (15 ms)"),
             ("STFT", "Hann 64, hop 4 → 128 × 49 Doppler-time image"),
             ("CV enhancement", "log · gamma · alpha blend → 224 × 224 × 3"),
             ("Two-model decision", "ResNet50 classifier + S3-feature kNN unknown gate"),
             ("Airport action", "deter · alert · suppress · inspect")]
    bw, gap, by, bh = 2.03, 0.495, TOP + 0.2, 2.35
    for i, (hd, sub) in enumerate(boxes):
        bx = MX + i * (bw + gap)
        hot = i == 3
        card(s, bx, by, bw, bh, fill=NAVY if hot else CARD, name=f"card_step{i}")
        badge(s, bx + 0.15, by + 0.15, str(i + 1), fill=WHITE if hot else NAVY, fg=NAVY if hot else WHITE, d=0.38, size=14)
        text(s, bx + 0.12, by + 0.58, bw - 0.24, 0.72, [[(hd, {})]], size=17, bold=True, color=WHITE if hot else NAVY,
             font=HEAD, name=f"step{i}_head", anchor=MSO_ANCHOR.BOTTOM)
        text(s, bx + 0.12, by + 1.33, bw - 0.24, 0.95, [[(sub, {})]], size=14, color=WHITE if hot else SLATE,
             name=f"step{i}_text")
        if i < 4:
            arrow(s, bx + bw + 0.06, by + bh / 2, bx + bw + gap - 0.06, by + bh / 2, name=f"arrow_{i}")
    labels = [("bird", "BIRD / FLOCK", "bird cannons + runway strobes"), ("drone", "DRONE", "security + counter-UAS"),
              ("clutter", "CLUTTER", "suppress false alarm"), ("unknown", "UNKNOWN", "camera inspection")]
    cw = (W - 2 * MX - 3 * 0.3) / 4
    for i, (k, hd, sub) in enumerate(labels):
        fill, fg = ACT[k]
        cx = MX + i * (cw + 0.3)
        card(s, cx, TOP + 2.85, cw, 1.05, fill=fill, name=f"card_act{i}")
        text(s, cx + 0.15, TOP + 2.9, cw - 0.3, 0.95, [[(hd, {"bold": True, "size": 18})], [(sub, {})]], size=15,
             color=fg, name=f"act{i}_text", anchor=MSO_ANCHOR.MIDDLE, space_after=2)
    sw = (W - 2 * MX - 2 * 0.3) / 3
    for i, (big, lab) in enumerate([("8,063", "spectrograms: 6,863 real + 1,200 physics-simulated"),
                                    ("0.882", "macro-F1 on held-out test recordings (ResNet50)"),
                                    ("≤ 846 MB", "peak GPU memory on a 4 GB laptop RTX 3050")]):
        stat(s, MX + i * (sw + 0.3), TOP + 4.15, sw, 1.35, big, lab, name=f"stat{i}", big_size=30)
    notes(s, """
[1:30-2:00 | 30 s]
Here is the whole system in one picture. The radar gives complex IQ samples: 5 range cells by 256 sweeps, 15 milliseconds. A Short-Time Fourier Transform turns them into a Doppler-versus-time image. Computer-vision enhancement makes faint wing and blade echoes visible, and resizes to 224 by 224 by 3.
Then two models decide together: a fine-tuned ResNet50 classifies, and a nearest-neighbour gate on a second CNN's features flags unknown objects. The final decision maps to one of four airport actions.""")

    # 4 ------------------------------------------------------------------- dataset
    s = d.slide("Dataset and a Leak-Free Split", subtitle="Real 77 GHz FMCW recordings: SAAB SIRS radar, Zenodo 5845259 (CC-BY-4.0)")
    bullets(s, MX, TOP + 0.1, 5.75, 3.2, [
        "**Real raw IQ**: seagulls, gulls, pigeon, heron, raven, a **real mixed flock**, 6 drones, a static reflector, people",
        "**Smart download:** HTTP range requests fetch **143 MB of 1.55 GB**; the pickle is never executed",
        "**Physics simulator** (calibrated on real beam, noise, SNR) adds pigeons, flocks and blowing trash",
        "**Split by recording**: train 5,164 · val 1,098 · test 1,081 · 720 unseen people"], size=17,
        name="data_bullets", space_after=9)
    image(s, FIG / "fig01_class_distribution.png", MX, TOP + 3.45, 5.75, 2.05, name="img_fig01")
    image(s, FIG / "fig02_sample_grid.png", 6.65, TOP + 0.05, 6.08, 5.45, name="img_fig02")
    notes(s, """
[2:00-3:00 | 60 s]
The data are real raw radar recordings from a 77 GHz SAAB radar, published on Zenodo. They include exactly our airport species: seagulls and pigeons, plus a real recording of a mixed flock, six drone types, a static corner reflector, and people.
The file is 1.55 gigabytes over my 4G connection, so I wrote a downloader that reads only the byte ranges I need: 143 megabytes, and it never unpickles anything.
Rare cases, pigeons, flocks and blowing trash, come from a physics simulator I calibrated on the real radar.
One important catch: the dataset's own split puts scans of the same recording in train and test. Scans 100 ms apart are near-duplicates, so that would leak. I split by recording instead, and kept 720 recordings of people completely unseen, to test unknown-object detection.""")

    # 5 ------------------------------------------------------------------- STFT + enhancement
    s = d.slide("STFT and Computer-Vision Enhancement", subtitle="Making faint wing-tip and blade echoes visible above the radar noise floor")
    card(s, MX, TOP + 0.1, 4.55, 3.55, name="card_formulas")
    badge(s, MX + 0.2, TOP + 0.3, "2")
    text(s, MX + 0.75, TOP + 0.25, 3.6, 0.5, [[("The pipeline", {})]], size=20, bold=True, color=NAVY, font=HEAD,
         name="formula_head")
    text(s, MX + 0.25, TOP + 0.85, 4.1, 2.7, [
        [("STFT  X[m,k] = Σ x[n+mH] w[n] e{^−j2πkn/N}", {})],
        [("Robust floor  r = P / median(P)", {})],
        [("Log transform  s = c · log(1 + r)", {})],
        [("Gamma  s{^γ}, γ = 0.6", {})],
        [("Alpha blend  I = α s{^γ} + (1 − α) dB, α = 0.7", {})]], size=16, color=INK, name="formula_list",
        space_after=8)
    stat(s, MX, TOP + 3.9, 2.15, 1.6, "−70%", "noise-floor intensity", color=NAVY, name="stat_noise", big_size=34)
    stat(s, MX + 2.4, TOP + 3.9, 2.15, 1.6, "+25%", "target-to-noise contrast", color=NAVY, name="stat_contrast",
         big_size=34)
    image(s, FIG / "fig04_enhancement_steps.png", 5.45, TOP + 0.1, 7.28, 1.75, name="img_fig04")
    image(s, HIST / "hist_aggregate_by_class.png", 5.45, TOP + 2.1, 7.28, 2.2, name="img_hist")
    text(s, 5.45, TOP + 4.5, 7.28, 1.0, [[("Raw dB: the noise floor is a broad hump that hides targets. After "
                                           "enhancement it collapses near 0 while target pixels spread up to 1.", {})]],
         size=16, color=SLATE, name="enh_caption")
    notes(s, """
[3:00-4:00 | 60 s]
First the signal processing. The STFT, a windowed Fourier transform, gives Doppler against time. Then the computer-vision steps: I normalise by the median, a robust noise-floor estimate, apply the log transform s equals c log of 1 plus r, a gamma of 0.6 to lift faint echoes, and alpha-blend with the plain dB image so no texture is lost.
The histograms are the evidence: in raw dB the noise floor is a broad hump that overlaps the targets; after enhancement it collapses near zero. Measured over 600 images: the noise floor drops by 70 percent and target contrast rises by 25 percent, for every class.""")

    # 6 ------------------------------------------------------------------- geometric CV
    s = d.slide("Geometric CV and Airport Domain Adaptation", subtitle="One 3 × 3 matrix, physically constrained, plus synthetic flocks")
    card(s, MX, TOP + 0.1, 4.55, 5.4, name="card_affine")
    badge(s, MX + 0.2, TOP + 0.3, "3")
    text(s, MX + 0.75, TOP + 0.25, 3.6, 0.5, [[("One homogeneous matrix", {})]], size=20, bold=True, color=NAVY,
         font=HEAD, name="affine_head")
    card(s, MX + 0.2, TOP + 0.9, 4.15, 0.9, fill=WHITE, name="card_matrix")
    text(s, MX + 0.3, TOP + 0.95, 3.95, 0.8, [[("M = T(t) T(c) R(θ) Sh(k) S(s) T(−c)", {})]], size=17, bold=True,
         color=NAVY, name="matrix_text", anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.CENTER)
    bullets(s, MX + 0.2, TOP + 2.0, 4.2, 3.4, [
        "**One product** for all pixels: P{_src} = M{^−1}P",
        "Rotation ±2°, shear ±0.04: axes stay time and Doppler",
        "Frequency shift = **Doppler shift**",
        "**Flock synthesis:** I = α I{_1} + (1 − α) I{_2}",
        "**Wing-beat scaling** 0.75–1.35 (pigeon vs gull)"], size=16, name="affine_bullets", space_after=7)
    image(s, FIG / "fig06_affine_transform.png", 5.45, TOP + 0.1, 7.28, 2.0, name="img_fig06")
    image(s, FIG / "fig07_dual_bird_merge.png", 5.45, TOP + 2.35, 7.28, 1.75, name="img_fig07")
    text(s, 5.45, TOP + 4.35, 7.28, 1.15, [[("Overlapping birds: a second bird gets a small Doppler shift and time "
                                             "offset, then is alpha-blended. Real flocks (440) and simulated flocks "
                                             "(300) complete the training data.", {})]], size=16, color=SLATE,
         name="flock_caption")
    notes(s, """
[4:00-4:30 | 30 s]
Geometric augmentation: scaling, shear, rotation and translation are composed into one 3 by 3 homogeneous matrix and applied in a single matrix product; it matches OpenCV to 3 in a million. Because the axes are time and Doppler, rotation and shear are kept tiny, and a shift along frequency is physically a Doppler shift.
For flocks I merge two single birds with a small speed and phase difference and alpha blending, and I scale the wing-tip spread to mimic pigeons versus seagulls.""")

    # 7 ------------------------------------------------------------------- step-by-step + architecture schema
    s = d.slide("Step-by-Step Models and Course Concepts", subtitle="Each step changes one idea; validation macro-F1 shown")
    steps = [("S1", "2 conv + FC", "98% of 306k weights in one FC", "0.860", CARD),
             ("S3", "4 conv + BN + GAP", "He init; ReLU won", "0.877", CARD),
             ("S5_movers", "+ regularisation", "dropout, L2, Doppler shift", "0.841", CARD),
             ("ResNet50 A", "frozen ImageNet", "6,147 weights trained", "0.805", CARD),
             ("ResNet50 B", "fine-tune layer3+4", "pretrained lr 10× lower", "0.877", NAVY)]
    bw, gap, by, bh = 2.03, 0.495, TOP + 0.1, 1.95
    for i, (tag, hd, sub, f1, fill) in enumerate(steps):
        bx = MX + i * (bw + gap)
        hot = fill == NAVY
        fg, fg2 = (WHITE, ICE) if hot else (NAVY, SLATE)
        card(s, bx, by, bw, bh, fill=fill, name=f"card_m{i}")
        text(s, bx + 0.12, by + 0.08, bw - 0.24, 0.42, [[(tag, {})]], size=17, bold=True, color=fg, font=HEAD,
             name=f"m{i}_tag")
        text(s, bx + 0.12, by + 0.5, bw - 0.24, 0.38, [[(hd, {})]], size=15, bold=True, color=fg, name=f"m{i}_head")
        text(s, bx + 0.12, by + 0.88, bw - 0.24, 0.6, [[(sub, {})]], size=14, color=fg2, name=f"m{i}_text")
        text(s, bx + 0.12, by + 1.5, bw - 0.24, 0.38, [[("F1 " + f1, {})]], size=17, bold=True, color=fg,
             name=f"m{i}_f1")
        if i < 4:
            arrow(s, bx + bw + 0.06, by + bh / 2, bx + bw + gap - 0.06, by + bh / 2, name=f"arrow_m{i}")
    gx = MX + 1 * (bw + gap)
    gy = by + bh + 0.4
    arrow(s, gx + bw / 2, by + bh + 0.04, gx + bw / 2, gy - 0.04, color=DRONE, name="arrow_gate")
    card(s, gx - 0.4, gy, bw + 0.8, 0.85, fill="FDEBDD", name="card_gate")
    text(s, gx - 0.3, gy + 0.03, bw + 0.6, 0.8, [[("S3 features → kNN gate", {"bold": True})],
                                                  [("unknowns: AUROC 0.873", {})]], size=15, color=INK,
         name="gate_text", anchor=MSO_ANCHOR.MIDDLE, space_after=1)
    chips = ["Weighted cross-entropy", "Adam + LR schedule", "He init", "BatchNorm", "Dropout + L2", "Early stopping"]
    cx0 = MX + 2 * (bw + gap)
    chip_w = (W - MX - cx0 - 2 * 0.15) / 3
    for i, c in enumerate(chips):
        r, k = divmod(i, 3)
        x = cx0 + k * (chip_w + 0.15)
        y = gy + r * 0.47
        card(s, x, y, chip_w, 0.38, fill=WHITE, line=LINE, name=f"card_chip{i}", radius=0.3)
        text(s, x + 0.05, y, chip_w - 0.1, 0.38, [[(c, {})]], size=14, color=NAVY, bold=True, name=f"chip{i}",
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, margin=0.02)
    fy = gy + 1.05
    image(s, FIG / "fig12_phase3_learning_curves.png", MX, fy, W - 2 * MX, BOTTOM - fy, name="img_fig12")
    notes(s, """
[4:30-5:45 | 75 s]
I built the classifier step by step, changing one idea at a time, as the course recommends.
S1: two convolutions and a fully connected layer. 98 percent of its weights sit in that one layer, and it overfits immediately: 100 percent training accuracy, rising validation loss, exactly the N equals O of W over epsilon problem from Lecture 4.
S3: four convolution blocks with He initialisation, BatchNorm and global average pooling: better, 0.877, with the weights moved into shared filters. I compared ReLU, LeakyReLU, ELU and GELU; ReLU was at least as good.
S5_movers adds dropout, L2 and augmentation; you will see in a moment why its score is lower but it is more honest.
Then transfer learning: ResNet50 frozen, then fine-tuned. And S3's features become the unknown-object gate.""")

    # 8 ------------------------------------------------------------------- discovery 1
    s = d.slide("Discovery 1: The Hovering-Drone Shortcut", subtitle="Shift validation drones to a new radial speed and measure recall")
    image(s, FIG / "fig13_doppler_shift_diagnostic.png", MX, TOP + 0.15, 7.3, 4.6, name="img_fig13")
    stat(s, 8.25, TOP + 0.15, 2.15, 1.75, "0.905", "S3 drone recall, hovering", color=DRONE, name="stat_hover",
         big_size=36)
    stat(s, 10.58, TOP + 0.15, 2.15, 1.75, "0.704", "same drones, moving (±8 m/s)", color=DRONE,
         name="stat_moving", big_size=36)
    card(s, 8.25, TOP + 2.15, 4.48, 3.35, name="card_fix")
    badge(s, 8.45, TOP + 2.35, "!", fill=DRONE)
    text(s, 9.0, TOP + 2.3, 3.6, 0.5, [[("Cause and fix", {})]], size=20, bold=True, color=NAVY, font=HEAD,
         name="fix_head")
    bullets(s, 8.4, TOP + 2.9, 4.25, 2.55, [
        "Dataset drones hover: **0 m/s = drone** was a shortcut",
        "Fix: random **Doppler shift on birds and drones only**",
        "Shifting static clutter is physically wrong",
        "Worst case now **0.817**, only −2 points"], size=16, name="fix_bullets", space_after=7)
    text(s, MX, TOP + 4.9, 7.3, 0.6, [[("The S3 curve peaks at 0 m/s; the final model's curve is flat.", {})]],
         size=16, color=SLATE, name="shortcut_caption")
    notes(s, """
[5:45-6:45 | 60 s]
My first engineering discovery. In this dataset, the drones mostly hover, so their body line sits at zero meters per second. I suspected a shortcut, so I shifted the validation drones to other speeds.
S3 recognised 90.5 percent of hovering drones but only 70.4 percent of the same drones once they move: about 20 points of its score came from body speed, not from the rotors.
The fix is augmentation with a random Doppler shift. But shifting everything is physically wrong: a static reflector shifted to flight speed looks exactly like a bird. Shifting only targets that can move gives a flat curve: worst case 0.817, only 2 points below hovering. That is why S5_movers became the baseline.""")

    # 9 ------------------------------------------------------------------- discovery 2
    s = d.slide("Discovery 2: Detecting Unknown Objects", subtitle="720 recordings of people, never seen in training, against known targets")
    image(s, FIG / "fig15_anomaly_scores.png", MX, TOP + 0.1, W - 2 * MX, 2.95, name="img_fig15")
    half = (W - 2 * MX - 0.3) / 2
    card(s, MX, TOP + 3.3, half, 2.2, fill="F1F1F1", name="card_ae")
    text(s, MX + 0.25, TOP + 3.4, 2.0, 1.0, [[("0.574", {})]], size=40, bold=True, color=ANOM, font=HEAD,
         name="ae_big", anchor=MSO_ANCHOR.MIDDLE)
    text(s, MX + 2.3, TOP + 3.45, half - 2.5, 0.9, [[("Convolutional autoencoder (AUROC)", {"bold": True})],
                                                    [("trained on known classes, MSE loss", {})]], size=16, color=INK,
         name="ae_head", space_after=2)
    text(s, MX + 0.25, TOP + 4.45, half - 0.5, 0.95, [[("Reconstruction error measures image complexity (SNR), not "
                                                        "novelty: clean recordings of people rebuild easily.", {})]],
         size=16, color=SLATE, name="ae_text")
    x2 = MX + half + 0.3
    card(s, x2, TOP + 3.3, half, 2.2, fill=NAVY, name="card_knn")
    text(s, x2 + 0.25, TOP + 3.4, 2.0, 1.0, [[("0.873", {})]], size=40, bold=True, color=WHITE, font=HEAD,
         name="knn_big", anchor=MSO_ANCHOR.MIDDLE)
    text(s, x2 + 2.3, TOP + 3.45, half - 2.5, 0.9, [[("kNN in CNN feature space (AUROC)", {"bold": True})],
                                                    [("cosine distance to 10th neighbour", {})]], size=16, color=WHITE,
         name="knn_head", space_after=2)
    text(s, x2 + 0.25, TOP + 4.45, half - 0.5, 0.95, [[("Learned features encode what the target is: 41% of people "
                                                        "flagged at a 5% false-alarm rate.", {})]],
         size=16, color=ICE, name="knn_text")
    notes(s, """
[6:45-7:45 | 60 s]
Second discovery: unknown objects. The classic approach is an autoencoder trained only on known classes: high reconstruction error should mean unknown. It failed, AUROC 0.574, barely above chance.
The reason is instructive: reconstruction error measures how complex an image is, not how unfamiliar. People are recorded at high signal-to-noise and give smooth spectrograms that are easy to rebuild, easier than grainy low-SNR birds.
What works is distance in the learned feature space of a CNN: the cosine distance to the 10th nearest training example gives AUROC 0.873 and flags 41 percent of people at a 5 percent false-alarm rate. Not perfect, but it is the system's unknown gate.""")

    # 10 ------------------------------------------------------------------ tuning + transfer
    s = d.slide("Hyperparameter Tuning and ResNet50 Transfer Learning", subtitle="Successive halving on the custom CNN, then ImageNet features fine-tuned")
    image(s, FIG / "fig17_tuning.png", MX, TOP + 0.1, 6.0, 2.3, name="img_fig17")
    image(s, FIG / "fig16_model_comparison.png", 6.88, TOP + 0.1, 5.85, 2.3, name="img_fig16")
    cw3 = (W - 2 * MX - 2 * 0.3) / 3
    items = [("8 trials · 13 GPU-min", "lr, dropout, Adam vs AdamW, batch size. Tuned 0.831 ≈ baseline 0.841: "
              "the baseline was already in the best region", CARD, NAVY),
             ("Frozen: 0.805", "Stage A trains only 6,147 weights on frozen ImageNet features: transfer works on "
              "radar images", CARD, NAVY),
             ("Fine-tuned: 0.877", "Stage B unfreezes layer3 + layer4 at 10× lower learning rate: best model, "
              "robust to moving drones", NAVY, WHITE)]
    for i, (hd, body, fill, fg) in enumerate(items):
        x = MX + i * (cw3 + 0.3)
        card(s, x, TOP + 2.65, cw3, 2.0, fill=fill, name=f"card_t{i}")
        text(s, x + 0.2, TOP + 2.75, cw3 - 0.4, 0.55, [[(hd, {})]], size=22, bold=True, color=fg, font=HEAD,
             name=f"t{i}_head")
        text(s, x + 0.2, TOP + 3.32, cw3 - 0.4, 1.25, [[(body, {})]], size=15, color=ICE if fill == NAVY else SLATE,
             name=f"t{i}_text")
    text(s, MX, TOP + 4.85, W - 2 * MX, 0.65, [[("Trade-off: ", {"bold": True, "color": NAVY}),
                                                 ("the more invariant a model is trained to be, the better it classifies "
                                                  "but the worse its features spot novelty, hence two models.", {})]],
         size=17, color=INK, name="tradeoff")
    notes(s, """
[7:45-8:45 | 60 s]
For hyperparameter tuning I used successive halving: eight configurations in a factorial design over learning rate, dropout, Adam versus AdamW and batch size, six epochs each; the best three resumed to twenty. Thirteen GPU minutes. Honest result: the tuned model, 0.831, did not beat the baseline; the winner was almost the baseline's own setting.
The big gain came from transfer learning. Lecture 5 warns that photo models may transfer poorly to spectrograms, so I tested it: even frozen, ResNet50 with a new linear head reaches 0.805. Fine-tuning layer3 and layer4 at a ten times lower learning rate gives 0.877, the best model.
One trade-off: its invariant features are worse at spotting novelty, so S3 keeps the unknown gate.""")

    # 11 ------------------------------------------------------------------ test results
    s = d.slide("Final Held-Out Test Results", subtitle="1,081 spectrograms from 34 recordings never used for any decision")
    sw5 = (W - 2 * MX - 4 * 0.25) / 5
    for i, (big, lab, col) in enumerate([("0.887", "test accuracy", NAVY), ("0.882", "test macro-F1", NAVY),
                                         ("15 / 15", "real mixed flock", BIRD), ("94%", "ravens: unseen species", BIRD),
                                         ("≥ 0.85", "drone F1 at ±8 m/s", DRONE)]):
        stat(s, MX + i * (sw5 + 0.25), TOP + 0.1, sw5, 1.35, big, lab, color=col, name=f"stat_t{i}", big_size=30,
             label_size=15)
    image(s, FIG / "fig18_test_confusion_matrices.png", MX, TOP + 1.7, 7.9, 3.8, name="img_fig18")
    card(s, 8.75, TOP + 1.7, 3.98, 3.8, name="card_limits")
    badge(s, 8.95, TOP + 1.9, "4")
    text(s, 9.5, TOP + 1.85, 3.1, 0.5, [[("Honest limits", {})]], size=20, bold=True, color=NAVY, font=HEAD,
         name="limits_head")
    bullets(s, 8.9, TOP + 2.45, 3.7, 3.0, [
        "Unknown gate: **41%** of people at **8.7%** false alarms",
        "Very strong reflectors → drone (beam sidebands)",
        "Weak drones (14 dB SNR) → bird",
        "Test ≈ validation: no overfitting"], size=15, name="limits_bullets", space_after=7)
    notes(s, """
[8:45-10:00 | 75 s]
The final test: 1,081 spectrograms from 34 recordings that no decision ever touched, evaluated once.
The fine-tuned ResNet50 reaches 0.887 accuracy and 0.882 macro-F1, against 0.849 for my step-by-step CNN. Test and validation agree, so there was no overfitting to validation.
The real mixed flock: 15 out of 15. Ravens, a species that appears only in the test set: 94 percent. And drones stay above 0.85 F1 even when every test drone flies at plus or minus 8 meters per second.
Honest limits: the unknown gate catches 41 percent of people at 8.7 percent false alarms; very strong static reflectors produce sidebands that look like rotor flashes; and very weak drones get called birds.""")

    # 12 ------------------------------------------------------------------ demo transition
    s = d.slide("Live Demo: The System at the Fence", dark=True,
                subtitle="Unseen radar returns, processed live on this laptop (offline, 127.0.0.1)")
    acts = [("bird", "BIRD / FLOCK DETECTED", "Trigger acoustic bird cannons and runway strobe deterrents"),
            ("drone", "DRONE INCURSION DETECTED", "Alert airport perimeter security and the counter-UAS team"),
            ("clutter", "STATIC / TRASH CLUTTER", "Suppress the false alarm: no deterrent action"),
            ("unknown", "UNKNOWN ANOMALY FLAGGED", "Dispatch a visual / camera inspection")]
    aw = (W - 2 * MX - 0.3) / 2
    for i, (k, hd, sub) in enumerate(acts):
        fill, fg = ACT[k]
        r, c = divmod(i, 2)
        x, y = MX + c * (aw + 0.3), TOP + 0.35 + r * 1.55
        card(s, x, y, aw, 1.3, fill=fill, name=f"card_d{i}")
        text(s, x + 0.25, y + 0.1, aw - 0.5, 1.1, [[(hd, {"bold": True, "size": 21, "font": HEAD})], [(sub, {})]],
             size=16, color=fg, name=f"d{i}_text", anchor=MSO_ANCHOR.MIDDLE, space_after=3)
    card(s, MX, TOP + 3.65, W - 2 * MX, 1.75, fill=NAVY_2, name="card_cue")
    text(s, MX + 0.3, TOP + 3.75, W - 2 * MX - 0.6, 1.55, [
        [("Demo order: ", {"bold": True}), ("seagull → real flock → live two-bird merger → hovering drone with the "
                                            "speed slider → reflector and trash → running person", {})],
        [(".venv\\Scripts\\python -m streamlit run demo\\app_demo.py   →   http://127.0.0.1:8501",
          {"font": "Courier New", "size": 15, "color": ICE})]], size=18, color=WHITE, name="cue_text",
        anchor=MSO_ANCHOR.MIDDLE, space_after=10)
    notes(s, """
[10:00-10:15 | 15 s, then DEMO 10:15-14:15 | 4 min]
Now let me show you the system live. Each decision ends in one of these four airport actions.
>>> SWITCH TO THE BROWSER (demo already running: demo\\run_demo.bat started before the talk, page open at http://127.0.0.1:8501).
Demo script, about 30 s each:
1. Single seagull: one body line; point at the before/after histogram. BIRD.
2. Real mixed bird flock: overlapping lines. BIRD / FLOCK.
3. Mode "Live dual-bird merger": move the Doppler offset and alpha sliders; classifier stays "bird".
4. Back to scenarios, "Commercial drone (hovering)": slide "Add radial velocity" to +4 and -8 m/s. Panel 3: S3 (orange) collapses, ResNet50 (navy) stays above 90%. DRONE every time.
5. Static reflector and wind-blown trash: CLUTTER, no action.
6. Running person: kNN score far above tau, UNKNOWN, camera inspection.
7. (If time) walking person: honest miss, the gate catches 41% of people.
>>> SWITCH BACK to the slides for the conclusion.""")

    # 13 ------------------------------------------------------------------ conclusion
    s = d.slide("Conclusions", dark=True, subtitle="What worked, what I learned, and what comes next")
    tk = [("Transfer learning wins", "fine-tuned ResNet50: 0.882 test macro-F1, robust to moving drones"),
          ("Check for shortcuts", "a Doppler-shift test exposed a 20-point shortcut from hovering drones"),
          ("Pick the right novelty score", "feature-space kNN, not reconstruction error, finds unknowns"),
          ("Next steps", "multi-scan tracking for full wing beats, amplitude cues for strong reflectors")]
    for i, (hd, sub) in enumerate(tk):
        r, c = divmod(i, 2)
        x, y = MX + c * (aw + 0.3), TOP + 0.35 + r * 1.75
        card(s, x, y, aw, 1.5, fill=NAVY_2, name=f"card_c{i}")
        badge(s, x + 0.25, y + 0.25, str(i + 1), fill=WHITE, fg=NAVY)
        text(s, x + 0.85, y + 0.15, aw - 1.05, 1.25, [[(hd, {"bold": True, "size": 21, "font": HEAD})], [(sub, {})]],
             size=16, color=WHITE, name=f"c{i}_text", anchor=MSO_ANCHOR.MIDDLE, space_after=3)
    text(s, MX, TOP + 4.05, W - 2 * MX, 1.0, [[("Thank you. Questions?", {})]], size=36, bold=True, color=WHITE,
         font=HEAD, name="thanks", align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    notes(s, """
[14:15-15:00 | 45 s]
To conclude: transfer learning gave the best and most robust classifier, 0.882 macro-F1 on unseen recordings. Testing for shortcuts mattered: a simple Doppler-shift test exposed a 20-point shortcut I would otherwise have reported as accuracy. And for unknown objects, distance in a learned feature space beat reconstruction error.
Next steps would be tracking a target over several scans to see full wing beats, and an amplitude cue for very strong reflectors. Thank you; I am happy to take questions.""")
    return d


# =========================================================================================
# QA
# =========================================================================================
def _boxes_overlap(a, b, tol=0.02):
    return a[0] < b[0] + b[2] - tol and b[0] < a[0] + a[2] - tol and a[1] < b[1] + b[3] - tol and b[1] < a[1] + a[3] - tol


def _inside(a, b, tol=0.02):
    return a[0] >= b[0] - tol and a[1] >= b[1] - tol and a[0] + a[2] <= b[0] + b[2] + tol and a[1] + a[3] <= b[1] + b[3] + tol


def geometry_issues(slides) -> list[str]:
    """slides: list of lists of (name, x, y, w, h) in inches. Items may only overlap by full containment in a card."""
    issues = []
    for n, shapes in enumerate(slides, start=1):
        items = [s for s in shapes if not s[0].startswith("arrow")]
        for nm, x, y, w, h in items:
            if x < 0.25 or y < 0.2 or x + w > W - 0.25 or y + h > H - 0.1:
                issues.append(f"slide {n}: {nm} too close to / outside the slide edge ({x:.2f},{y:.2f},{w:.2f},{h:.2f})")
        for i, a in enumerate(items):
            for b in items[i + 1:]:
                A, B = a[1:], b[1:]
                if not _boxes_overlap(A, B):
                    continue
                if b[0].startswith("card") and _inside(A, B) or a[0].startswith("card") and _inside(B, A):
                    continue
                if a[0].startswith("card") and b[0].startswith("card"):
                    issues.append(f"slide {n}: cards {a[0]} and {b[0]} overlap")
                elif not (a[0].startswith("card") or b[0].startswith("card")) and (a[0] == "badge" or b[0] == "badge"):
                    issues.append(f"slide {n}: badge overlaps {b[0] if a[0] == 'badge' else a[0]}")
                else:
                    issues.append(f"slide {n}: {a[0]} overlaps {b[0]}")
    return issues


def python_geometry(prs) -> list[list]:
    emu = 914400
    return [[(sh.name, sh.left / emu, sh.top / emu, sh.width / emu, sh.height / emu) for sh in sl.shapes]
            for sl in prs.slides]


PS_QA = r"""
$ErrorActionPreference = 'Stop'
$pp = New-Object -ComObject PowerPoint.Application
$pres = $pp.Presentations.Open('__DECK__', $true, $false, $false)
$out = @()
foreach ($sl in $pres.Slides) {
  $sl.Export("__DIR__\slide_" + $sl.SlideIndex.ToString('00') + ".png", 'PNG', 1600, 900)
  foreach ($sh in $sl.Shapes) {
    $o = [ordered]@{ slide = $sl.SlideIndex; name = $sh.Name; x = $sh.Left / 72; y = $sh.Top / 72; w = $sh.Width / 72; h = $sh.Height / 72; bw = 0; bh = 0; hasText = $false }
    if ($sh.HasTextFrame -and $sh.TextFrame2.HasText) {
      $tf = $sh.TextFrame2
      $o.hasText = $true
      $o.bw = $tf.TextRange.BoundWidth / 72
      $o.bh = ($tf.TextRange.BoundHeight + $tf.MarginTop + $tf.MarginBottom) / 72
    }
    $out += New-Object PSObject -Property $o
  }
}
$notes = @(); foreach ($sl in $pres.Slides) { $notes += $sl.NotesPage.Shapes.Placeholders(2).TextFrame.TextRange.Text.Length }
$pres.Close(); $pp.Quit()
@{ shapes = $out; notes = $notes } | ConvertTo-Json -Depth 4 | Out-File -Encoding utf8 '__DIR__\qa.json'
"""


def powerpoint_qa(deck: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in out_dir.glob("slide_*.png"):
        f.unlink()
    script = PS_QA.replace("__DECK__", str(deck)).replace("__DIR__", str(out_dir))
    import base64
    enc = base64.b64encode(script.encode("utf-16-le")).decode()          # full script, no execution-policy change
    r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", enc], text=True,
                       capture_output=True, timeout=600)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-2000:])
    data = json.loads((out_dir / "qa.json").read_text(encoding="utf-8-sig"))
    shapes = data["shapes"]
    n_slides = max(s["slide"] for s in shapes)
    overflow = [f"slide {s['slide']}: {s['name']} text needs {s['bh']:.2f} in, box is {s['h']:.2f} in"
                for s in shapes if s["hasText"] and not s["name"].startswith(("card", "badge"))
                and s["bh"] > s["h"] + 0.03]
    geo = [[(s["name"], s["x"], s["y"], s["w"], s["h"]) for s in shapes if s["slide"] == k] for k in range(1, n_slides + 1)]
    return {"slides": n_slides, "overflow": overflow, "overlap": geometry_issues(geo), "notes_chars": data["notes"],
            "png": sorted(str(p) for p in out_dir.glob("slide_*.png"))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--qa", action="store_true", help="render with PowerPoint and check overflow / overlaps")
    ap.add_argument("--preview-dir", default=str(Path(tempfile.gettempdir()) / "miai504_deck_preview"))
    args = ap.parse_args()
    d = build()
    out = Path(args.out)
    d.save(out)
    issues = geometry_issues(python_geometry(d.prs))
    print(f"Saved {out} ({out.stat().st_size / 1e6:.1f} MB, {len(d.prs.slides)} slides)")
    print("python geometry check:", "OK" if not issues else "\n  " + "\n  ".join(issues))
    if args.qa:
        r = powerpoint_qa(out.resolve(), Path(args.preview_dir))
        print(f"PowerPoint QA: {r['slides']} slides rendered to {args.preview_dir}")
        print("  text overflow:", "none" if not r["overflow"] else "\n    " + "\n    ".join(r["overflow"]))
        print("  overlaps (rendered geometry):", "none" if not r["overlap"] else "\n    " + "\n    ".join(r["overlap"]))
        print("  speaker-note characters per slide:", r["notes_chars"])
        if r["overflow"] or r["overlap"] or issues or min(r["notes_chars"]) == 0:
            sys.exit(1)


if __name__ == "__main__":
    main()
