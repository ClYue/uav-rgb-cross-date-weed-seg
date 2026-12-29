"""Unified Publication Figure Suite for Ecological Informatics (ALL 8 Figures + Graphical Abstract).

Enforces ONE global semantic palette (Okabe-Ito / paper-figure-kit contract), ONE typography
hierarchy, ONE spine/grid/tick aesthetic, and grayscale-safe secondary encodings across all figures.

Semantic Color Contract (invariant across entire manuscript):
  OURS   = #0072B2 (Deep Blue)   -> PM-CC + Geo-TTA (our proposed method) & WeedsGalore when 2-crop contrast
  GAIN   = #009E73 (Teal Green)  -> Positive variant / ConvNeXt PM-CC / Crop foliage / Safe zone
  RIVAL  = #D55E00 (Vermilion)   -> TTA collapse / AdaBN / Weed target / Swin-T overflow & PhenoBench in 2-crop contrast
  ACCENT = #E69F00 (Amber Gold)  -> 5-band MS reference / MS5+ZCP ceiling / threshold reference
  REF    = #56B4E9 (Sky Blue)    -> Intermediate ablation (Photo / Naive Full) / FP16 reference
  RIVAL2 = #CC79A7 (Mauve)       -> Secondary contrast (only when 6th distinct series needed)
  BASE   = #6B6B6B (Neutral Gray)-> Unprotected RGB Base / Frozen BN baseline
"""
import json
import gzip
import os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.environ.get("Q1_DATA_DIR", os.path.join(ROOT, "results", "q1_pmcc"))
OUT_DIR = os.environ.get("FIG_OUT_DIR", os.path.join(ROOT, "figures"))
FIG_UPLOAD = OUT_DIR
os.makedirs(OUT_DIR, exist_ok=True)

def load_json_any(stem):
    for cand in (os.path.join(DATA_DIR, stem), os.path.join(DATA_DIR, stem + ".gz")):
        if os.path.exists(cand):
            if cand.endswith(".gz"):
                with gzip.open(cand, "rt", encoding="utf-8") as fh:
                    return json.load(fh)
            return json.load(open(cand, "r", encoding="utf-8"))
    raise FileNotFoundError(cand)

M = json.load(open(os.path.join(DATA_DIR, "q1_master_verified.json"), "r", encoding="utf-8"))

# =====================================================================
# SINGLE UNIFIED SEMANTIC PALETTE & TINTS (Okabe-Ito / paper-figure-kit)
# =====================================================================
PAL = {
    "ours":   "#0072B2", "ours_lt":   "#EBF4FA", "ours_bd":   "#80B9D9",
    "gain":   "#009E73", "gain_lt":   "#ECF7F3", "gain_bd":   "#80CFB9",
    "rival":  "#D55E00", "rival_lt":  "#FCF1EA", "rival_bd":  "#EAA87A",
    "accent": "#E69F00", "accent_lt": "#FDF6E6", "accent_bd": "#F2CE80",
    "ref":    "#56B4E9", "ref_lt":    "#EEF7FC", "ref_bd":    "#A8D9F4",
    "rival2": "#CC79A7", "rival2_lt": "#F8EEF4",
    "base":   "#6B6B6B", "base_lt":   "#EAEAEA", "base_bd":   "#B5B5B5",
    "ink":    "#222222", "muted":     "#555555", "grid":      "#CCCCCC",
}

# Unified typography scale (Elsevier double-column 185-190 mm = 7.4 in)
# Using 1.25x canvas (~9.2-9.5 in) so 100% crisp at \textwidth (162 mm in preprint 12pt)
FS = {"tiny": 6.8, "note": 7.3, "small": 7.8, "normal": 8.6, "title": 9.4, "banner": 10.4}

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
    "font.size": FS["normal"],
    "axes.titlesize": FS["title"],
    "axes.titleweight": "bold",
    "axes.titlepad": 7,
    "axes.labelsize": FS["normal"],
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.75,
    "axes.facecolor": "white",
    "figure.facecolor": "white",
    "xtick.labelsize": FS["small"],
    "ytick.labelsize": FS["small"],
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "legend.fontsize": FS["small"],
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "hatch.linewidth": 0.55,
    "savefig.facecolor": "white",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})


def save_fig(fig, stem, has_photo=False):
    dpi = 300 if has_photo else 600
    for d in (OUT_DIR, FIG_UPLOAD):
        fig.savefig(os.path.join(d, f"{stem}.pdf"))
        fig.savefig(os.path.join(d, f"{stem}.png"), dpi=dpi)
    plt.close(fig)
    print(f"SAVED {stem}.pdf/.png (dpi={dpi})")


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#444444")
    ax.spines["bottom"].set_color("#444444")
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", linewidth=0.5, alpha=0.28, color="#888888")
        ax.set_axisbelow(True)


def callout_box(ax, x, y, text, tone="ours", ha="left", va="top", transform=None, fontsize=None):
    kw = dict(ha=ha, va=va, fontsize=fontsize or FS["note"], color=PAL["ink"],
              bbox=dict(boxstyle="round,pad=0.30", fc=PAL[f"{tone}_lt"], ec=PAL[tone], lw=0.8))
    if transform is not None:
        kw["transform"] = transform
    ax.text(x, y, text, **kw)


# =====================================================================
# FIG 1: Dataset Imagery & Phenological Cover Trajectories
# =====================================================================
def make_fig1_dataset_phenology():
    fig = plt.figure(figsize=(9.6, 5.8))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.15], hspace=0.40, wspace=0.22)

    assets = os.path.join(ROOT, "assets", "fig1_assets")
    # Unified border semantics: early source = base/ours, closure shift = rival, 2nd crop = gain
    imgs = [
        ("wg_early_rgb.png", "(a) WeedsGalore Early Emergence\n25–30 May 2023 (2.5 mm GSD, 1.52% plant)", PAL["ours"]),
        ("wg_late_rgb.png",  "(b) WeedsGalore Canopy Closure\n15 Jun 2023 (42.18% plant + WB cast)", PAL["rival"]),
        ("pb_early_rgb.png", "(c) PhenoBench Early Sugar Beet\n15 May 2020 (1.0 mm GSD, 0.17% weed)", PAL["gain"]),
    ]
    for col, (fn, title, ec) in enumerate(imgs):
        ax = fig.add_subplot(gs[0, col])
        ax.imshow(Image.open(os.path.join(assets, fn)))
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(ec); sp.set_linewidth(1.5)
        ax.set_title(title, fontsize=FS["small"] + 0.5, pad=5, color=PAL["ink"])

    # Bottom row: unified Crop = teal (gain), Weed = vermilion (rival) on BOTH panels!
    gs_bot = gs[1, :].subgridspec(1, 2, wspace=0.26)

    ax1 = fig.add_subplot(gs_bot[0, 0])
    wg_dates = ["25 May\n(n=48)", "30 May\n(n=48)", "6 Jun\n(n=48)", "15 Jun\n(n=12)"]
    wg_crop = np.array([0.67, 1.16, 3.36, 10.91])
    wg_weed = np.array([0.24, 0.95, 5.53, 31.26])
    wg_lbls = ["0.92%", "2.11%", "8.88%", "42.18%"]
    x = np.arange(len(wg_dates))
    ax1.bar(x, wg_crop, width=0.52, color=PAL["gain"], edgecolor="white", lw=0.6, label="Crop pixels (%)")
    ax1.bar(x, wg_weed, width=0.52, bottom=wg_crop, color=PAL["rival"], edgecolor="white", lw=0.6, hatch="///", label="Weed pixels (%)")
    ax1.axvline(1.5, color=PAL["ink"], ls="--", lw=1.0)
    ax1.axvspan(-0.5, 1.5, color=PAL["ours_lt"], alpha=0.70, zorder=0)
    ax1.axvspan(1.5, 3.5, color=PAL["rival_lt"], alpha=0.55, zorder=0)
    ax1.text(0.5, 54.0, "Train / Val\n(Early: 1.52% plant)", ha="center", va="top", fontsize=FS["note"], color=PAL["ours"], fontweight="bold")
    ax1.text(2.5, 54.0, "Strictly Unseen Test\n(Zero Date Leakage)", ha="center", va="top", fontsize=FS["note"], color=PAL["rival"], fontweight="bold")
    for i, (t, lb) in enumerate(zip(wg_crop + wg_weed, wg_lbls)):
        ax1.text(i, t + 1.0, lb, ha="center", va="bottom", fontsize=FS["note"], fontweight="bold", color=PAL["ink"])
    ax1.annotate("27.8× plant surge\n(52× weed surge)", xy=(3, 42.2), xytext=(1.60, 31.5),
                 arrowprops=dict(arrowstyle="->", color=PAL["rival"], lw=1.0),
                 fontsize=FS["note"], fontweight="bold", color=PAL["rival"],
                 bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=PAL["rival"], lw=0.8))
    ax1.set_xticks(x); ax1.set_xticklabels(wg_dates)
    ax1.set_xlim(-0.5, 3.5); ax1.set_ylim(0, 56.5)
    ax1.set_ylabel("Foreground Vegetation Fraction (%)")
    ax1.set_title("(d) WeedsGalore Maize (2023) — 4 Flight Dates")
    ax1.legend(loc="upper left", bbox_to_anchor=(0.01, 0.80), frameon=True, facecolor="white", edgecolor="none", framealpha=0.85)
    style_ax(ax1)

    ax2 = fig.add_subplot(gs_bot[0, 1])
    pb_dates = ["15 May\n(n=1,012)", "26 May\n(n=566)", "5 Jun\n(n=601)"]
    pb_crop = np.array([3.03, 10.99, 24.46])
    pb_weed = np.array([0.17, 0.36, 1.22])
    pb_lbls = ["3.20%", "11.35%", "25.69%"]
    x2 = np.arange(len(pb_dates))
    ax2.bar(x2, pb_crop, width=0.48, color=PAL["gain"], edgecolor="white", lw=0.6, label="Crop pixels (%)")
    ax2.bar(x2, pb_weed, width=0.48, bottom=pb_crop, color=PAL["rival"], edgecolor="white", lw=0.6, hatch="///", label="Weed pixels (%)")
    ax2.axvline(0.5, color=PAL["ink"], ls="--", lw=1.0)
    ax2.axvspan(-0.5, 0.5, color=PAL["ours_lt"], alpha=0.70, zorder=0)
    ax2.axvspan(0.5, 2.5, color=PAL["rival_lt"], alpha=0.55, zorder=0)
    ax2.text(0.0, 40.0, "Train / Val\n(810 / 202)", ha="center", va="top", fontsize=FS["note"], color=PAL["ours"], fontweight="bold")
    ax2.text(1.5, 40.0, "Strictly Unseen Test (1,167 Tiles)\n50× larger closure subset", ha="center", va="top", fontsize=FS["note"], color=PAL["rival"], fontweight="bold")
    for i, (t, wd, lb) in enumerate(zip(pb_crop + pb_weed, pb_weed, pb_lbls)):
        ax2.text(i, t + 0.65, f"{lb}\n(weed {wd:.2f}%)", ha="center", va="bottom", fontsize=FS["note"], fontweight="bold", color=PAL["ink"])
    ax2.annotate("8.0× plant surge;\n0.17% early weeds\n→ Mode 2 & zoom risk",
                 xy=(1.82, 24.8), xytext=(0.98, 22.8), ha="center", va="center",
                 arrowprops=dict(arrowstyle="->", color=PAL["rival"], lw=1.0),
                 fontsize=FS["tiny"], fontweight="bold", color=PAL["ink"],
                 bbox=dict(boxstyle="round,pad=0.24", fc="white", ec=PAL["rival"], lw=0.8))
    ax2.set_xticks(x2); ax2.set_xticklabels(pb_dates)
    ax2.set_xlim(-0.5, 2.5); ax2.set_ylim(0, 41.8)
    ax2.set_ylabel("Foreground Vegetation Fraction (%)")
    ax2.set_title("(e) PhenoBench Sugar Beet (2020) — 3 Flight Dates")
    ax2.legend(loc="upper left", bbox_to_anchor=(0.01, 0.83), frameon=True, facecolor="white", edgecolor="none", framealpha=0.85)
    style_ax(ax2)

    save_fig(fig, "fig1_dataset_phenology", has_photo=True)


# =====================================================================
# FIG 2 (fig1_pmcc_framework) & Graphical Abstract — Unified 3-Tone Palette
# =====================================================================
def make_framework_and_ga():
    def _draw(is_ga=False):
        figsize = (11.2, 4.7) if is_ga else (11.4, 5.1)
        fig, ax = plt.subplots(figsize=figsize)
        ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.axis("off")

        def box(x, y, w, h, fc, ec, lw=1.1, rad=0.8, zorder=2):
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.25,rounding_size={rad}",
                                        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder))

        def arrow(x1, y1, x2, y2, color=PAL["ink"], lw=1.4):
            ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12,
                                         linewidth=lw, color=color, zorder=5))

        title_txt = (
            "Prior-Matched Canopy Compositing (PM-CC) & Frozen-BN Geo-TTA for Cross-Growth-Stage UAV Weed Mapping"
            if is_ga else
            "Mechanistic Shift Decomposition, PM-CC Alignment, and Edge-Ready Cross-Growth-Stage UAV Weed Mapping"
        )
        ax.text(50, 44.3, title_txt, ha="center", va="center", fontsize=FS["banner"], fontweight="bold", color=PAL["ink"])

        # COL 1: Problem & Failure (RIVAL vermilion family)
        box(1.0, 2.0, 28.5, 39.5, PAL["rival_lt"], PAL["rival"], lw=1.2)
        ax.text(15.25, 39.6, "1. Phenological Shift & Dual TTA Collapse", ha="center", va="center",
                fontsize=FS["normal"] - 0.1, fontweight="bold", color=PAL["rival"])

        assets = os.path.join(ROOT, "assets", "fig1_assets")
        im1 = Image.open(os.path.join(assets, "wg_early_rgb.png")).resize((150, 150))
        im2 = Image.open(os.path.join(assets, "wg_late_rgb.png")).resize((150, 150))
        ax.add_artist(AnnotationBbox(OffsetImage(im1, zoom=0.33), (7.6, 31.3), frameon=True,
                                     bboxprops=dict(edgecolor=PAL["ours"], lw=1.1)))
        ax.add_artist(AnnotationBbox(OffsetImage(im2, zoom=0.33), (22.9, 31.3), frameon=True,
                                     bboxprops=dict(edgecolor=PAL["rival"], lw=1.1)))
        arrow(12.2, 31.3, 18.3, 31.3, color=PAL["rival"], lw=1.4)
        ax.text(15.25, 34.3, "8×–28×\nsurge", ha="center", va="center", fontsize=FS["note"], fontweight="bold", color=PAL["rival"])
        ax.text(7.6, 24.4, "Early Emergence\n($\\pi_{\\mathrm{src}}$: 1.52% / 3.20%)", ha="center", va="center", fontsize=FS["note"], color=PAL["ink"])
        ax.text(22.9, 24.4, "Canopy Closure\n($\\pi_{\\mathrm{tgt}}$: 42.18% / 25.69%)", ha="center", va="center", fontsize=FS["note"], color=PAL["ink"])

        box(2.3, 12.2, 25.9, 9.2, "white", PAL["rival_bd"], lw=0.85, rad=0.6)
        ax.text(3.2, 19.6, "Mode 1 — BN Spatial Prior Shift", ha="left", va="center", fontsize=FS["small"], fontweight="bold", color=PAL["rival"])
        ax.text(3.2, 15.6, "• Target BN moments dominated by foliage\n• AdaBN: −8.7 (WG) / −24.4 mIoU (PB)\n• Shallow-16 BN: −33.9 mIoU (p < 1e−5)",
                ha="left", va="center", fontsize=FS["note"], color=PAL["ink"], linespacing=1.35)

        box(2.3, 3.2, 25.9, 7.8, "white", PAL["rival_bd"], lw=0.85, rad=0.6)
        ax.text(3.2, 9.4, "Mode 2 — Entropy Minority Collapse", ha="left", va="center", fontsize=FS["small"], fontweight="bold", color=PAL["rival"])
        ax.text(3.2, 5.8, "• Persists even in zero-BN LayerNorm\n• ConvNeXt Tent-LN on 0.17% PB weeds:\n  Weed IoU −12.16 pts (p = 0.0042)",
                ha="left", va="center", fontsize=FS["note"], color=PAL["ink"], linespacing=1.32)

        # COL 2: Proposed Method (OURS deep blue family — matches code-exact v3 parameters!)
        box(32.5, 2.0, 35.0, 39.5, PAL["ours_lt"], PAL["ours"], lw=1.3)
        ax.text(50.0, 39.6, "2. Source-Side PM-CC + Frozen-BN Geo-TTA", ha="center", va="center",
                fontsize=FS["normal"] - 0.1, fontweight="bold", color=PAL["ours"])

        box(34.1, 30.8, 31.8, 6.7, "white", PAL["ours_bd"], lw=0.9, rad=0.6)
        ax.text(35.1, 35.8, "(A) Photometric & Shadow Perturbation", ha="left", va="center", fontsize=FS["small"], fontweight="bold", color=PAL["ours"])
        ax.text(35.1, 32.8, "Gain [0.75, 1.25] & gamma [0.80, 1.25] (p = 0.8)\nLinear ramp 0.65–1.0 to 0.95–1.15 (p = 0.4)",
                ha="left", va="center", fontsize=FS["note"], color=PAL["ink"], linespacing=1.3)

        box(34.1, 22.8, 31.8, 6.7, "white", PAL["ours_bd"], lw=0.9, rad=0.6)
        ax.text(35.1, 27.8, "(B) Rare-Weed-Protected Scale Crop (RW-Crop)", ha="left", va="center", fontsize=FS["small"], fontweight="bold", color=PAL["ours"])
        ax.text(35.1, 24.8, "Scale [0.85×, 1.80×], 512×512 crop, up to 6 tries\nKeep min(15, $n_w$) weeds / min(50, $n_{\\mathrm{fg}}$) crop",
                ha="left", va="center", fontsize=FS["note"], color=PAL["ink"], linespacing=1.3)

        box(34.1, 12.6, 31.8, 8.9, "#DCEEF8", PAL["ours"], lw=1.25, rad=0.6)
        ax.text(35.1, 19.7, "(C) Prior-Matched Canopy Compositing (PM-CC)", ha="left", va="center", fontsize=FS["small"], fontweight="bold", color=PAL["ours"])
        ax.text(35.1, 15.6, "1. Draw $\\pi^* \\sim U(\\pi_{\\mathrm{src}}, 0.45)$; paste iff $\\pi_{\\mathrm{cur}} < \\pi^*$\n2. Single donor onto non-weed host pixels (lbl $\\neq$ 2)\n3. Host weeds never overwritten; single pass\n→ Cuts shallow BN $W_2$ drift by 50.1%–65.9%",
                ha="left", va="center", fontsize=FS["note"], color=PAL["ink"], linespacing=1.32)

        box(34.1, 3.2, 31.8, 7.9, "white", PAL["ours_bd"], lw=0.9, rad=0.6)
        ax.text(35.1, 9.4, "(D) Frozen-BN 4-View Geo-TTA (Zero New Params)", ha="left", va="center", fontsize=FS["small"] - 0.1, fontweight="bold", color=PAL["ours"])
        ax.text(35.1, 5.8, "Freeze BN moments; static Conv-BN folding\nAverage 4 views (id, H-flip, V-flip, HV-flip)\n(+1.45 WG / +1.51 PB mIoU, p < 0.0003, n = 5)",
                ha="left", va="center", fontsize=FS["note"], color=PAL["ink"], linespacing=1.3)

        arrow(50.0, 30.6, 50.0, 29.7, color=PAL["ours"], lw=1.1)
        arrow(50.0, 22.6, 50.0, 21.7, color=PAL["ours"], lw=1.1)
        arrow(50.0, 12.4, 50.0, 11.3, color=PAL["ours"], lw=1.1)

        # COL 3: Outcomes & Ecological / Edge Impact (GAIN teal family)
        box(70.5, 2.0, 28.5, 39.5, PAL["gain_lt"], PAL["gain"], lw=1.2)
        ax.text(84.75, 39.6, "3. Ecological & Edge Impact (n = 5 Seeds)", ha="center", va="center",
                fontsize=FS["normal"] - 0.1, fontweight="bold", color=PAL["gain"])

        box(71.8, 28.8, 25.9, 9.0, "white", PAL["gain_bd"], lw=0.85, rad=0.6)
        ax.text(72.7, 36.1, "Pure-RGB Cross-Stage Accuracy", ha="left", va="center", fontsize=FS["small"], fontweight="bold", color=PAL["gain"])
        ax.text(72.7, 31.9, "• Maize (WG): 53.91 → 67.14 ± 0.87%\n  (+13.24, p = 0.0002; beats 5-ch MS +2.98)\n• Sugar Beet (PB): 70.04 → 74.19 ± 1.64%\n  (4.4× tighter SD; ConvNeXt 81.25%)",
                ha="left", va="center", fontsize=FS["note"], color=PAL["ink"], linespacing=1.3)

        box(71.8, 16.4, 25.9, 11.0, "white", PAL["gain_bd"], lw=0.85, rad=0.6)
        ax.text(72.7, 25.7, "0.25 m Variable-Rate Spray Maps", ha="left", va="center", fontsize=FS["small"], fontweight="bold", color=PAL["gain"])
        ax.text(72.7, 20.6, "• WG Omission: 17.10% → 3.63 ± 0.57%\n  (98.45% weed area captured)\n• PB Omission: 35.00% → 17.89–26.50%\n  Only 18.4–18.6% field area sprayed\n  (81.4–81.6% theoretical non-sprayed area)",
                ha="left", va="center", fontsize=FS["note"], color=PAL["ink"], linespacing=1.3)

        box(71.8, 3.2, 25.9, 11.8, "white", PAL["gain_bd"], lw=0.85, rad=0.6)
        ax.text(72.7, 13.3, "RK3576 6-TOPS Edge NPU Closure", ha="left", va="center", fontsize=FS["small"], fontweight="bold", color=PAL["gain"])
        ax.text(72.7, 7.8, "• LRASPP INT8: 6.94 MB (0 warnings)\n  vs ConvNeXt 33.3 MB / Swin-T 423.5 MB\n• 112 ms (1v, 8.9 FPS) / 321 ms (4v, 3.1 FPS)\n• 5-min stress: 895 frames, 2.42% drift\n• Direct INT8 board mIoU: 68.25% / 75.03%",
                ha="left", va="center", fontsize=FS["note"], color=PAL["ink"], linespacing=1.3)

        arrow(29.7, 21.8, 32.3, 21.8, color=PAL["ink"], lw=1.8)
        arrow(67.7, 21.8, 70.3, 21.8, color=PAL["ink"], lw=1.8)

        save_fig(fig, "Graphical_Abstract" if is_ga else "fig1_pmcc_framework", has_photo=True)

    _draw(is_ga=False)
    _draw(is_ga=True)


# =====================================================================
# FIG 3 (fig2_mechanistic_bn_drift): 4-Panel Mechanistic Proof
# Unified 2-crop contrast: WG = ours (#0072B2), PB = rival (#D55E00)
# Base vs PM-CC: Base = gray/rival, PM-CC = ours (#0072B2) / gain (#009E73)
# =====================================================================
def make_fig2():
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.3))
    plt.subplots_adjust(wspace=0.27, hspace=0.35)

    # --- (a) 47-layer BN W2 drift (1-15 / 16-31 / 32-47) ---
    ax = axes[0, 0]
    layers = np.arange(1, 48)
    wg_b = np.array(M["weedsgalore"]["bn_drift"]["base"]["jun15"]["per_layer_mean"])
    wg_p = np.array(M["weedsgalore"]["bn_drift"]["pmcc"]["jun15"]["per_layer_mean"])
    pb_b = np.array(M["phenobench"]["bn_drift"]["base"]["jun05"]["per_layer_mean"])
    pb_bs = np.array(M["phenobench"]["bn_drift"]["base"]["jun05"]["per_layer_sd"])
    pb_p = np.array(M["phenobench"]["bn_drift"]["pmcc"]["jun05"]["per_layer_mean"])
    pb_ps = np.array(M["phenobench"]["bn_drift"]["pmcc"]["jun05"]["per_layer_sd"])

    # Subtle neutral depth-band shading (no rainbow background!)
    ax.axvspan(1, 15.5, color="#F3F4F6", alpha=0.85, zorder=0)
    ax.axvspan(15.5, 31.5, color="#FFFFFF", alpha=1.0, zorder=0)
    ax.axvspan(31.5, 47, color="#F3F4F6", alpha=0.85, zorder=0)
    ax.axvline(15.5, color="#D1D5DB", lw=0.7, ls=":")
    ax.axvline(31.5, color="#D1D5DB", lw=0.7, ls=":")
    ax.text(8.2, 2.13, "Shallow (1–15)", ha="center", fontsize=FS["tiny"], color=PAL["muted"], fontweight="bold")
    ax.text(23.5, 2.13, "Middle (16–31)", ha="center", fontsize=FS["tiny"], color=PAL["muted"], fontweight="bold")
    ax.text(39.2, 2.13, "Deep (32–47)", ha="center", fontsize=FS["tiny"], color=PAL["muted"], fontweight="bold")

    ax.plot(layers, pb_b, color=PAL["rival"], lw=1.6, ls="-", label="PB Jun 5 — Base (sh: 1.011)")
    ax.fill_between(layers, pb_b - pb_bs, pb_b + pb_bs, color=PAL["rival"], alpha=0.14)
    ax.plot(layers, pb_p, color=PAL["gain"], lw=1.6, ls="-", label="PB Jun 5 — PM-CC (sh: 0.504, −50%)")
    ax.fill_between(layers, pb_p - pb_ps, pb_p + pb_ps, color=PAL["gain"], alpha=0.16)
    ax.plot(layers, wg_b, color=PAL["base"], lw=1.35, ls="--", label="WG Jun 15 — Base (sh: 0.791)")
    ax.plot(layers, wg_p, color=PAL["ours"], lw=1.55, ls="--", label="WG Jun 15 — PM-CC (sh: 0.270, −66%)")

    ax.set_xlim(1, 47); ax.set_ylim(0, 2.26)
    ax.set_xlabel("LRASPP-MobileNetV3 BatchNorm Layer Index (l)")
    ax.set_ylabel("Normalized BN $W_2$ Drift (mean ± SD, n = 5)")
    ax.set_title("(a) Layer-Wise BN $W_2$ Drift at Canopy Closure")
    ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.91), fontsize=FS["tiny"] - 0.2, frameon=True, facecolor="white", edgecolor="none", framealpha=0.92)
    style_ax(ax)

    # --- (b) Empirical Linearity R^2(l) (WG = ours blue, PB = rival vermilion) ---
    ax = axes[0, 1]
    groups = ["Shallow\n(L1–15)", "Middle\n(L16–31)", "Deep\n(L32–47)"]
    x = np.arange(len(groups)); w = 0.34
    wg_r2 = M["pibn_diagnostic"]["linearity_r2"]["weedsgalore_156tiles"]["weighted_sh_mid_dp"]
    wg_p90 = M["pibn_diagnostic"]["linearity_r2"]["weedsgalore_156tiles"]["p90_sh_mid_dp"]
    pb_r2 = M["pibn_diagnostic"]["linearity_r2"]["phenobench_600tiles"]["weighted_sh_mid_dp"]
    pb_p90 = M["pibn_diagnostic"]["linearity_r2"]["phenobench_600tiles"]["p90_sh_mid_dp"]

    b1 = ax.bar(x - w/2, wg_r2, width=w, color=PAL["ours"], edgecolor="white", label="WeedsGalore Maize (mean $R^2$)")
    b2 = ax.bar(x + w/2, pb_r2, width=w, color=PAL["rival"], edgecolor="white", hatch="///", label="PhenoBench Beet (mean $R^2$)")
    ax.scatter(x - w/2, wg_p90, color="#004C78", marker="D", s=28, zorder=5, label="WG 90th-pct channel $R^2$")
    ax.scatter(x + w/2, pb_p90, color="#8F3B00", marker="^", s=34, zorder=5, label="PB 90th-pct channel $R^2$")

    for rect, val in zip(b1, wg_r2):
        ax.text(rect.get_x() + rect.get_width()/2, val + 0.018, f"{val:.3f}", ha="center", va="bottom", fontsize=FS["note"], fontweight="bold", color=PAL["ours"])
    for rect, val in zip(b2, pb_r2):
        ax.text(rect.get_x() + rect.get_width()/2, val + 0.018, f"{val:.3f}", ha="center", va="bottom", fontsize=FS["note"], fontweight="bold", color=PAL["rival"])

    ax.annotate("3.0× higher deep coupling\n(rosette leaves fill deep RF)\n→ deep BN-TTA fails on PB",
                xy=(2 + w/2, 0.56), xytext=(1.32, 0.86),
                arrowprops=dict(arrowstyle="->", color=PAL["rival"], lw=1.0),
                fontsize=FS["tiny"], color=PAL["ink"],
                bbox=dict(boxstyle="round,pad=0.25", fc=PAL["rival_lt"], ec=PAL["rival"], lw=0.75))

    ax.set_xticks(x); ax.set_xticklabels(groups); ax.set_ylim(0, 1.15)
    ax.set_ylabel("Per-Tile Linear Fit $R^2$ of $\\mu_l(\\pi_i)$ vs. $\\pi_i$")
    ax.set_title("(b) Empirical Test of Two-Component BN Mixture")
    ax.legend(loc="upper left", fontsize=FS["tiny"], frameon=True, facecolor="white", edgecolor="none", framealpha=0.90)
    style_ax(ax)

    # --- (c) Single-variable pi-sweep causal curve ---
    ax = axes[1, 0]
    sw_wg = M["pibn_diagnostic"]["pi_sweep_5seed"]["weedsgalore"]
    sw_pb = M["pibn_diagnostic"]["pi_sweep_5seed"]["phenobench"]
    pis_wg = np.array(sw_wg["pis"]) * 100
    pis_pb = np.array(sw_pb["pis"]) * 100

    ax.plot(pis_wg, sw_wg["unseen_miou"], "-o", color=PAL["ours"], lw=1.8, ms=5.0, label="WG Unseen mIoU (60 tiles)")
    ax.plot(pis_wg, sw_wg["hard_d15_miou"], "--s", color=PAL["ref"], lw=1.35, ms=4.2, label="WG Closure Date (Jun 15)")
    ax.plot(pis_pb, sw_pb["unseen_miou"], "-^", color=PAL["rival"], lw=1.8, ms=5.2, label="PB Unseen mIoU (1,167 tiles)")
    ax.plot(pis_pb, sw_pb["hard_d05_miou"], "--D", color=PAL["accent"], lw=1.35, ms=4.0, label="PB Closure Date (Jun 5)")

    ax.axvline(1.52, color=PAL["base"], ls=":", lw=1.0, alpha=0.8)
    ax.axvline(42.18, color=PAL["ours"], ls=":", lw=1.0, alpha=0.8)
    ax.axvline(25.69, color=PAL["rival"], ls=":", lw=1.0, alpha=0.8)
    ax.text(4.0, 57.5, "$\\pi_{\\mathrm{src}}$\n(1.5–3.2%)", fontsize=FS["tiny"], color=PAL["ink"])
    ax.text(26.4, 62.5, "PB Jun 5\n(25.7%)", fontsize=FS["tiny"], color=PAL["rival"], fontweight="bold")
    ax.text(42.8, 53.0, "WG Jun 15\n(42.2%)", fontsize=FS["tiny"], color=PAL["ours"], fontweight="bold")

    ax.set_xlim(-1.5, 52); ax.set_ylim(18, 75)
    ax.set_xlabel("Injected Vegetation Prior $\\pi$ in BN Statistics (%)")
    ax.set_ylabel("Unseen Test mIoU (%, 5-seed mean)")
    ax.set_title("(c) Single-Variable $\\pi$-Sweep Causal Intervention")
    ax.legend(loc="lower left", bbox_to_anchor=(0.01, 0.01), fontsize=FS["tiny"] - 0.3, frameon=True, facecolor="white", edgecolor="none", framealpha=0.92)
    style_ax(ax)

    # --- (d) Depth-selective BN & Oracle PI-BN Ceiling ---
    ax = axes[1, 1]
    labels = [
        "Shallow-only BN (first 16)",
        "AdaBN (all 47 layers)",
        "Frozen BN (Base 1v)",
        "GT-Oracle PI-BN (1v)",
        "Deep-only BN (last 8)",
        "Deep-only BN (last 16)",
    ]
    wg_u = [
        M["weedsgalore"]["tta_5seed"]["shallow_first16"]["miou"]["mean"],
        M["weedsgalore"]["tta_5seed"]["alpha_1.0"]["miou"]["mean"],
        M["weedsgalore"]["ablation"]["lraspp_rgb_base"]["1v"]["miou"]["mean"],
        M["pibn_diagnostic"]["pi_sweep_5seed"]["weedsgalore"]["oracle_unseen"],
        M["weedsgalore"]["tta_5seed"]["deep_last8"]["miou"]["mean"],
        M["weedsgalore"]["tta_5seed"]["deep_last16"]["miou"]["mean"],
    ]
    pb_u = [
        M["phenobench"]["tta_5seed"]["shallow_first16"]["miou"]["mean"],
        M["phenobench"]["tta_5seed"]["alpha_1.0"]["miou"]["mean"],
        M["phenobench"]["ablation"]["pb_rgb_base"]["1v"]["miou"]["mean"],
        M["pibn_diagnostic"]["pi_sweep_5seed"]["phenobench"]["oracle_unseen"],
        M["phenobench"]["tta_5seed"]["deep_last8"]["miou"]["mean"],
        M["phenobench"]["tta_5seed"]["deep_last16"]["miou"]["mean"],
    ]
    y = np.arange(len(labels)); h = 0.36
    ax.barh(y + h/2, wg_u, height=h, color=PAL["ours"], edgecolor="white", label="WeedsGalore (60 tiles)")
    ax.barh(y - h/2, pb_u, height=h, color=PAL["rival"], edgecolor="white", hatch="///", label="PhenoBench (1,167 tiles)")
    ax.axvline(wg_u[2], color=PAL["ours"], ls="--", lw=0.9, alpha=0.65)
    ax.axvline(pb_u[2], color=PAL["rival"], ls="--", lw=0.9, alpha=0.65)

    for yi, (vu, vp) in enumerate(zip(wg_u, pb_u)):
        ax.text(vu + 0.6, yi + h/2, f"{vu:.2f}", va="center", ha="left", fontsize=FS["tiny"], color=PAL["ours"], fontweight="bold")
        ax.text(vp + 0.6, yi - h/2, f"{vp:.2f}", va="center", ha="left", fontsize=FS["tiny"], color=PAL["rival"], fontweight="bold")

    ax.set_xlim(25, 81); ax.set_yticks(y); ax.set_yticklabels(labels)
    ax.set_xlabel("Unseen Test mIoU (%, 5-seed mean)")
    ax.set_title("(d) Depth-Selective BN & Oracle PI-BN Ceiling")
    ax.legend(loc="lower right", fontsize=FS["tiny"] - 0.2, frameon=True, facecolor="white", edgecolor="none", framealpha=0.92)
    callout_box(ax, 0.98, 0.16, "Confirmatory PI-BN (ExG, closure):\nWG Jun 15: −11.38 (p=0.017)\nPB Jun 5: +2.02 (p=0.277, ns)",
                tone="rival", ha="right", va="bottom", transform=ax.transAxes, fontsize=FS["tiny"] - 0.35)
    style_ax(ax, grid_axis="x")

    save_fig(fig, "fig2_mechanistic_bn_drift")


# =====================================================================
# FIG 4 (fig3_tta_and_layernorm): 11-Method TTA & BN vs LayerNorm
# =====================================================================
def make_fig3():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.7), gridspec_kw={"width_ratios": [1.32, 1.0]})
    plt.subplots_adjust(wspace=0.26)

    items = [
        ("AdaBN (α=1.0)",      "alpha_1.0"),
        ("Tent-BN",            "tent_bn"),
        ("SAR-BN",             "sar_bn"),
        ("α-BN / TTN (0.5)",   "alpha_0.5"),
        ("NOTE / IABN (k=1)",  "note_iabn_k1"),
        ("Tent (Frozen BN)",   "tent_frozenbn"),
        ("NOTE / IABN (k=4)",  "note_iabn_k4"),
        ("α-BN / TTN (0.05)",  "alpha_0.05"),
        ("SAR (Frozen BN)",    "sar_frozenbn"),
        ("LAME (Frozen BN)",   "lame_frozenbn"),
        ("Frozen BN (Base)",   "__base__"),
        ("PM-CC + Geo-TTA",    "__pmcc__"),
    ]
    wg_m, wg_s, pb_m, pb_s = [], [], [], []
    for _, key in items:
        if key == "__base__":
            wg_m.append(M["weedsgalore"]["ablation"]["lraspp_rgb_base"]["1v"]["miou"]["mean"])
            wg_s.append(M["weedsgalore"]["ablation"]["lraspp_rgb_base"]["1v"]["miou"]["sd"])
            pb_m.append(M["phenobench"]["ablation"]["pb_rgb_base"]["1v"]["miou"]["mean"])
            pb_s.append(M["phenobench"]["ablation"]["pb_rgb_base"]["1v"]["miou"]["sd"])
        elif key == "__pmcc__":
            wg_m.append(M["weedsgalore"]["ablation"]["lraspp_rgb_pmcc"]["4v"]["miou"]["mean"])
            wg_s.append(M["weedsgalore"]["ablation"]["lraspp_rgb_pmcc"]["4v"]["miou"]["sd"])
            pb_m.append(M["phenobench"]["ablation"]["pb_rgb_pmcc"]["4v"]["miou"]["mean"])
            pb_s.append(M["phenobench"]["ablation"]["pb_rgb_pmcc"]["4v"]["miou"]["sd"])
        else:
            wg_m.append(M["weedsgalore"]["tta_5seed"][key]["miou"]["mean"])
            wg_s.append(M["weedsgalore"]["tta_5seed"][key]["miou"]["sd"])
            pb_m.append(M["phenobench"]["tta_5seed"][key]["miou"]["mean"])
            pb_s.append(M["phenobench"]["tta_5seed"][key]["miou"]["sd"])

    y = np.arange(len(items)); h = 0.36
    # Base/TTA rows: WG = ref sky blue, PB = rival vermilion; OURS PM-CC row = OURS deep blue + GAIN teal!
    wg_cols = [PAL["ref"]] * (len(items) - 2) + [PAL["base"], PAL["ours"]]
    pb_cols = [PAL["rival"]] * (len(items) - 2) + ["#999999", PAL["gain"]]

    ax1.barh(y + h/2, wg_m, xerr=wg_s, height=h, color=wg_cols, edgecolor="white",
             error_kw=dict(ecolor=PAL["ink"], lw=0.75, capsize=1.8))
    ax1.barh(y - h/2, pb_m, xerr=pb_s, height=h, color=pb_cols, edgecolor="white", hatch="///",
             error_kw=dict(ecolor=PAL["ink"], lw=0.75, capsize=1.8))
    ax1.axhline(10.5, color=PAL["base"], ls=":", lw=0.9)
    ax1.axvline(wg_m[-2], color=PAL["base"], ls="--", lw=0.85, alpha=0.65)
    ax1.axvline(pb_m[-2], color=PAL["rival"], ls="--", lw=0.85, alpha=0.55)

    for i in (0, 5, 10, 11):
        ax1.text(wg_m[i] + wg_s[i] + 0.6, i + h/2, f"{wg_m[i]:.1f}", va="center", fontsize=FS["tiny"],
                 color=PAL["ours"] if i == 11 else PAL["ink"], fontweight="bold" if i == 11 else "normal",
                 bbox=dict(fc="white", ec="none", pad=0.35, alpha=0.85))
        ax1.text(pb_m[i] + pb_s[i] + 0.6, i - h/2, f"{pb_m[i]:.1f}", va="center", fontsize=FS["tiny"],
                 color=PAL["gain"] if i == 11 else PAL["rival"], fontweight="bold" if i == 11 else "normal",
                 bbox=dict(fc="white", ec="none", pad=0.35, alpha=0.85))

    ax1.set_yticks(y); ax1.set_yticklabels([it[0] for it in items])
    ax1.get_yticklabels()[-1].set_fontweight("bold"); ax1.get_yticklabels()[-1].set_color(PAL["ours"])
    ax1.set_xlim(35, 83)
    ax1.set_xlabel("Unseen Cross-Date mIoU (%, mean ± SD, n = 5)")
    ax1.set_title("(a) 11-Method Modern TTA Benchmark (LRASPP-MNv3)")
    handles1 = [
        mpatches.Patch(facecolor=PAL["ours"], label="PM-CC (Ours) — WG"),
        mpatches.Patch(facecolor=PAL["gain"], hatch="///", edgecolor="white", label="PM-CC (Ours) — PB"),
        mpatches.Patch(facecolor=PAL["ref"], label="TTA baselines — WG"),
        mpatches.Patch(facecolor=PAL["rival"], hatch="///", edgecolor="white", label="TTA baselines — PB"),
    ]
    ax1.legend(handles=handles1, loc="lower right", fontsize=FS["tiny"], frameon=True, facecolor="white", edgecolor="none", framealpha=0.92)
    style_ax(ax1, grid_axis="x")

    # --- (b) Dual Failure Mode Separation (BN vs LayerNorm) ---
    cats = ["WG\nLRASPP (BN)\nTent-BN", "WG\nSwin-T (LN)\nTent-LN", "WG\nConvNeXt\nTent-LN",
            "PB\nLRASPP\nTent-FrzBN", "PB\nConvNeXt\nTent-LN"]
    wg_lra = M["weedsgalore"]["architectures"]["lraspp_mnv3"]["base_1v"]
    wg_sw  = M["weedsgalore"]["architectures"]["swin_t_fpn"]
    wg_cn  = M["weedsgalore"]["architectures"]["convnext_tiny_fpn"]
    pb_lra = M["phenobench"]["ablation"]["pb_rgb_base"]["1v"]
    pb_cn  = M["phenobench"]["ablation"]["pb_cn_base"]["1v"]
    pb_cnt = M["phenobench"]["cn_tent_ln_5seed"]

    d_miou = [
        M["weedsgalore"]["tta_5seed"]["tent_bn"]["miou"]["mean"] - wg_lra["miou"]["mean"],
        wg_sw["tent_ln_1v"]["miou"]["mean"] - wg_sw["base_1v"]["miou"]["mean"],
        wg_cn["tent_ln_1v"]["miou"]["mean"] - wg_cn["base_1v"]["miou"]["mean"],
        M["phenobench"]["tta_5seed"]["tent_frozenbn"]["miou"]["mean"] - pb_lra["miou"]["mean"],
        pb_cnt["miou"]["mean"] - pb_cn["miou"]["mean"],
    ]
    d_weed = [
        M["weedsgalore"]["tta_5seed"]["tent_bn"]["weed_iou"]["mean"] - wg_lra["weed_iou"]["mean"],
        wg_sw["tent_ln_1v"]["weed_iou"]["mean"] - wg_sw["base_1v"]["weed_iou"]["mean"],
        wg_cn["tent_ln_1v"]["weed_iou"]["mean"] - wg_cn["base_1v"]["weed_iou"]["mean"],
        M["phenobench"]["tta_5seed"]["tent_frozenbn"]["weed_iou"]["mean"] - pb_lra["weed_iou"]["mean"],
        pb_cnt["weed_iou"]["mean"] - pb_cn["weed_iou"]["mean"],
    ]
    x = np.arange(len(cats)); w = 0.35
    ax2.axhline(0, color=PAL["ink"], lw=0.9)
    ax2.axvline(2.5, color=PAL["base"], ls="--", lw=0.9)
    # Unified: positive gain = ours/gain (#0072B2 / #009E73), collapse/drop = accent/rival (#E69F00 / #D55E00)
    r1 = ax2.bar(x - w/2, d_miou, w, color=[PAL["ours"] if v >= 0 else PAL["accent"] for v in d_miou], edgecolor="white")
    r2 = ax2.bar(x + w/2, d_weed, w, color=[PAL["gain"] if v >= 0 else PAL["rival"] for v in d_weed], edgecolor="white", hatch="///")

    for rect, v in zip(r1, d_miou):
        ax2.text(rect.get_x() + rect.get_width()/2, v + (0.45 if v >= 0 else -0.55), f"{v:+.1f}",
                 ha="center", va="bottom" if v >= 0 else "top", fontsize=FS["tiny"], fontweight="bold", color=PAL["ink"])
    for rect, v in zip(r2, d_weed):
        ax2.text(rect.get_x() + rect.get_width()/2, v + (0.45 if v >= 0 else -0.55), f"{v:+.1f}",
                 ha="center", va="bottom" if v >= 0 else "top", fontsize=FS["tiny"], fontweight="bold",
                 color=PAL["rival"] if v < -5 else PAL["gain"])

    callout_box(ax2, 1.45, 5.8, "Mode 1 absent on LN\n(p = 0.004 / 0.022)", tone="gain", ha="center", va="top", fontsize=FS["tiny"])
    callout_box(ax2, 3.55, 5.8, "Mode 2 collapses 0.17% weeds\neven with ZERO BN (p = 0.004)", tone="rival", ha="center", va="top", fontsize=FS["tiny"])

    ax2.set_xticks(x); ax2.set_xticklabels(cats, fontsize=FS["tiny"] - 0.2)
    ax2.set_ylim(-17.5, 7.6)
    ax2.set_ylabel("Change vs. Source-Trained Base 1v (IoU points)")
    ax2.set_title("(b) Dual TTA Failure Separation: BN vs. LayerNorm")
    handles2 = [
        mpatches.Patch(facecolor=PAL["ours"], label="Δ mIoU (gain)"),
        mpatches.Patch(facecolor=PAL["accent"], label="Δ mIoU (drop)"),
        mpatches.Patch(facecolor=PAL["gain"], hatch="///", edgecolor="white", label="Δ Weed IoU (gain)"),
        mpatches.Patch(facecolor=PAL["rival"], hatch="///", edgecolor="white", label="Δ Weed IoU (drop)"),
    ]
    ax2.legend(handles=handles2, loc="lower left", fontsize=FS["tiny"], ncol=2, frameon=True, facecolor="white", edgecolor="none", framealpha=0.90)
    style_ax(ax2)

    save_fig(fig, "fig3_tta_and_layernorm")


# =====================================================================
# FIG 5 (fig4_cross_arch_and_pmcc): Cross-Arch, PB Rescue, Closure
# Unified Method Colors:
#   Base = base (#6B6B6B), MS5 Ref = accent (#E69F00), Naive/Photo = ref (#56B4E9),
#   Ph+Zoom (collapse risk) = rival (#D55E00), PM-CC (Ours) = ours (#0072B2), ConvNeXt PM-CC = gain (#009E73)
# =====================================================================
def make_fig4():
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.8, 4.1), gridspec_kw={"width_ratios": [1.18, 1.25, 0.95]})
    plt.subplots_adjust(wspace=0.27)

    # --- (a) WG 4-Arch ---
    archs = ["lraspp_mnv3", "deeplabv3_mnv3", "convnext_tiny_fpn", "swin_t_fpn"]
    alabs = ["LRASPP\nMNv3\n(3.2M BN)", "DeepLabV3\nMNv3\n(11.0M BN)", "ConvNeXt\nTiny\n(28.1M LN)", "Swin-T\n\n(27.8M LN)"]
    x = np.arange(len(archs)); w = 0.21
    base_m = [M["weedsgalore"]["architectures"][a]["base_1v"]["miou"]["mean"] for a in archs]
    base_s = [M["weedsgalore"]["architectures"][a]["base_1v"]["miou"]["sd"] for a in archs]
    ms_m   = [M["weedsgalore"]["architectures"][a]["ms5_4v"]["miou"]["mean"] for a in archs]
    ms_s   = [M["weedsgalore"]["architectures"][a]["ms5_4v"]["miou"]["sd"] for a in archs]
    nv_m   = [M["weedsgalore"]["architectures"][a]["naive_4v"]["miou"]["mean"] for a in archs]
    nv_s   = [M["weedsgalore"]["architectures"][a]["naive_4v"]["miou"]["sd"] for a in archs]
    pm_m   = [M["weedsgalore"]["architectures"][a]["pmcc_4v"]["miou"]["mean"] for a in archs]
    pm_s   = [M["weedsgalore"]["architectures"][a]["pmcc_4v"]["miou"]["sd"] for a in archs]

    ax1.bar(x - 1.5*w, base_m, w, yerr=base_s, color=PAL["base"],   edgecolor="white", error_kw=dict(lw=0.7, capsize=1.8), label="RGB Base (1v)")
    ax1.bar(x - 0.5*w, ms_m,   w, yerr=ms_s,   color=PAL["accent"], edgecolor="white", hatch="...", error_kw=dict(lw=0.7, capsize=1.8), label="5-ch MS Ref (4v)")
    ax1.bar(x + 0.5*w, nv_m,   w, yerr=nv_s,   color=PAL["ref"],    edgecolor="white", hatch="///", error_kw=dict(lw=0.7, capsize=1.8), label="Naive Full (4v)")
    ax1.bar(x + 1.5*w, pm_m,   w, yerr=pm_s,   color=PAL["ours"],   edgecolor="white", error_kw=dict(lw=0.7, capsize=1.8), label="PM-CC + Geo-TTA (Ours)")

    ms_ceil = M["weedsgalore"]["ablation"]["lraspp_ms5_zoom_cp"]["4v"]["miou"]["mean"]
    ax1.axhline(ms_ceil, color=PAL["accent"], ls="--", lw=1.25, label=f"MS5+ZCP Ceiling ({ms_ceil:.2f}%)")

    for i, s in enumerate(["*", "**", "ns", "*"]):
        y_top = max(pm_m[i] + pm_s[i] + 0.5, ms_ceil + 0.5 if i in (0, 2, 3) else 0)
        ax1.text(x[i] + 1.5*w, y_top, f"{pm_m[i]:.1f}\n({s})", ha="center", va="bottom",
                 fontsize=FS["tiny"], fontweight="bold", color=PAL["ours"])

    ax1.set_xticks(x); ax1.set_xticklabels(alabs, fontsize=FS["tiny"])
    ax1.set_ylim(40, 77.5)
    ax1.set_ylabel("Unseen Maize mIoU (%, mean ± SD, n = 5)")
    ax1.set_title("(a) WeedsGalore 4-Architecture Transfer")
    ax1.legend(loc="lower right", fontsize=FS["tiny"] - 0.2, frameon=True, facecolor="white", edgecolor="none", framealpha=0.92)
    style_ax(ax1)

    # --- (b) PhenoBench Collapse Rescue (strictly using 4 semantic colors — NO rainbow!) ---
    pb_keys = ["pb_rgb_base", "pb_rgb_photo", "pb_rgb_ph_zoom", "pb_rgb_full", "pb_rgb_pmcc", "pb_cn_base", "pb_cn_pmcc"]
    pb_labs = ["LR\nBase", "LR\nPhoto", "LR\nPh+Zm", "LR\nNaive", "LR\nPM-CC", "CN\nBase", "CN\nPM-CC"]
    pb_cols = [PAL["base"], PAL["ref"], PAL["rival"], PAL["accent"], PAL["ours"], PAL["base"], PAL["gain"]]
    pb_hat  = ["", "", "///", "...", "", "///", ""]
    xb = np.arange(len(pb_keys))
    means = [M["phenobench"]["ablation"][k]["1v" if k.endswith("base") else "4v"]["miou"]["mean"] for k in pb_keys]
    sds   = [M["phenobench"]["ablation"][k]["1v" if k.endswith("base") else "4v"]["miou"]["sd"] for k in pb_keys]

    for i in range(len(pb_keys)):
        ax2.bar(xb[i], means[i], width=0.58, yerr=sds[i], color=pb_cols[i], hatch=pb_hat[i], alpha=0.88,
                edgecolor="white", error_kw=dict(ecolor=PAL["ink"], lw=0.85, capsize=2.0))
    ax2.axvline(4.5, color=PAL["base"], ls=":", lw=0.9)

    rng = np.random.default_rng(42)
    for i, k in enumerate(pb_keys):
        vals = M["phenobench"]["ablation"][k]["1v" if k.endswith("base") else "4v"]["miou"]["vals"]
        ax2.scatter(np.full(len(vals), i) + rng.uniform(-0.13, 0.13, len(vals)), vals, color=PAL["ink"], s=14, zorder=5, alpha=0.82)
        ax2.text(i, means[i] + sds[i] + 0.9, f"{means[i]:.1f}", ha="center", va="bottom",
                 fontsize=FS["tiny"], fontweight="bold" if "pmcc" in k else "normal",
                 color=PAL["ours"] if k == "pb_rgb_pmcc" else (PAL["gain"] if k == "pb_cn_pmcc" else PAL["ink"]))

    ax2.annotate("Naive seed collapses\n(s=2026: 52.0%, s=99: 56.0%)",
                 xy=(2.05, 52.0), xytext=(0.05, 46.8),
                 arrowprops=dict(arrowstyle="->", color=PAL["rival"], lw=1.0),
                 fontsize=FS["tiny"], color=PAL["rival"], fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.22", fc=PAL["rival_lt"], ec=PAL["rival"], lw=0.75))
    ax2.annotate("", xy=(2.95, 56.0), xytext=(2.48, 49.6), arrowprops=dict(arrowstyle="->", color=PAL["rival"], lw=1.0))
    ax2.annotate("4.4× lower SD\n(min seed 71.6%)",
                 xy=(4.0, 71.61), xytext=(2.35, 85.4),
                 arrowprops=dict(arrowstyle="->", color=PAL["ours"], lw=1.0),
                 fontsize=FS["tiny"], color=PAL["ours"], fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.22", fc=PAL["ours_lt"], ec=PAL["ours"], lw=0.75))

    ax2.set_xticks(xb); ax2.set_xticklabels(pb_labs, fontsize=FS["tiny"])
    ax2.set_ylim(44.5, 91.5)
    ax2.set_ylabel("Unseen Sugar-Beet mIoU (%, 5 seeds + dots)")
    ax2.set_title("(b) PhenoBench Collapse Rescue (1,167 Tiles)")
    style_ax(ax2)

    # --- (c) Hard Canopy-Closure Retention (Base = gray, PM-CC = ours blue!) ---
    cl_labs = ["WG 6/15\nLRASPP", "WG 6/15\nConvNeXt", "WG 6/15\nSwin-T", "PB 6/5\nLRASPP", "PB 6/5\nConvNeXt"]
    cl_base = [
        M["weedsgalore"]["architectures"]["lraspp_mnv3"]["base_d15_4v"]["mean"],
        M["weedsgalore"]["architectures"]["convnext_tiny_fpn"]["base_d15_4v"]["mean"],
        M["weedsgalore"]["architectures"]["swin_t_fpn"]["base_d15_4v"]["mean"],
        M["phenobench"]["ablation"]["pb_rgb_base"]["d05_4v"]["mean"],
        M["phenobench"]["ablation"]["pb_cn_base"]["d05_4v"]["mean"],
    ]
    cl_pmcc = [
        M["weedsgalore"]["architectures"]["lraspp_mnv3"]["pmcc_d15_4v"]["mean"],
        M["weedsgalore"]["architectures"]["convnext_tiny_fpn"]["pmcc_d15_4v"]["mean"],
        M["weedsgalore"]["architectures"]["swin_t_fpn"]["pmcc_d15_4v"]["mean"],
        M["phenobench"]["ablation"]["pb_rgb_pmcc"]["d05_4v"]["mean"],
        M["phenobench"]["ablation"]["pb_cn_pmcc"]["d05_4v"]["mean"],
    ]
    xc = np.arange(len(cl_labs)); wc = 0.35
    ax3.bar(xc - wc/2, cl_base, wc, color=PAL["base"], edgecolor="white", label="RGB Base (4v)")
    ax3.bar(xc + wc/2, cl_pmcc, wc, color=PAL["ours"], edgecolor="white", label="PM-CC (Ours 4v)")
    ax3.axvline(2.5, color=PAL["base"], ls=":", lw=0.9)
    for i, (vb, vp) in enumerate(zip(cl_base, cl_pmcc)):
        ax3.text(i + wc/2, vp + 0.9, f"{vp:.1f}\n({vp-vb:+.1f})", ha="center", va="bottom",
                 fontsize=FS["tiny"] - 0.1, fontweight="bold", color=PAL["ours"])

    ax3.set_xticks(xc); ax3.set_xticklabels(cl_labs, fontsize=FS["tiny"] - 0.2)
    ax3.set_ylim(35, 91.5)
    ax3.set_ylabel("Dense Canopy-Closure mIoU (%)")
    ax3.set_title("(c) Closure-Date Retention")
    ax3.legend(loc="upper left", fontsize=FS["tiny"], frameon=True, facecolor="white", edgecolor="none", framealpha=0.90)
    style_ax(ax3)

    save_fig(fig, "fig4_cross_arch_and_pmcc")


# =====================================================================
# FIG 6 (fig5_prescription_maps): Agronomic 0.25 m Boom Cells
# Strict unified method colors (AdaBN=rival, Base=base, MS=accent, Naive/Photo=ref,
# LR PM-CC=ours, CN PM-CC=gain)!
# =====================================================================
def make_fig5():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.3))
    plt.subplots_adjust(wspace=0.29)

    wg_items = [
        ("AdaBN\n(Collapse)",   "adabn",         PAL["rival"],  "///"),
        ("RGB Base\n(1v)",      "base_1v",       PAL["base"],   ""),
        ("5-ch MS\nRef (4v)",   "ms5_ref_4v",    PAL["accent"], "..."),
        ("MS5+ZCP\nCeiling",    "ms5_zcp_4v",    PAL["accent"], "xxx"),
        ("Naive Full\n(4v)",    "naive_full_4v", PAL["ref"],    "///"),
        ("PM-CC\n(Ours 4v)",    "pmcc_4v",       PAL["ours"],   ""),
    ]
    pm_wg = M["weedsgalore"]["prescription_map"]
    x = np.arange(len(wg_items))
    omit_m = [pm_wg[k]["weed_omission_rate_pct"]["mean"] for _, k, _, _ in wg_items]
    omit_s = [pm_wg[k]["weed_omission_rate_pct"]["sd"] for _, k, _, _ in wg_items]
    cap_m  = [pm_wg[k]["weed_area_capture_pct"]["mean"] for _, k, _, _ in wg_items]

    for i, (_, _, col, hat) in enumerate(wg_items):
        ax1.bar(x[i], omit_m[i], width=0.56, yerr=omit_s[i], color=col, hatch=hat, edgecolor="white",
                error_kw=dict(ecolor=PAL["ink"], lw=0.8, capsize=2.0),
                label="Missed-Weed Omission (%) ↓" if i == 5 else None)
        ax1.text(i, omit_m[i] + omit_s[i] + 0.9, f"{omit_m[i]:.2f}%", ha="center", va="bottom",
                 fontsize=FS["tiny"], fontweight="bold" if i == 5 else "normal",
                 color=PAL["ours"] if i == 5 else PAL["ink"])

    ax1_r = ax1.twinx()
    ax1_r.plot(x, cap_m, "-D", color=PAL["gain"], lw=1.7, ms=5.0, label="Weed Area Captured (%) ↑")
    for i, cm in enumerate(cap_m):
        if i == 0:
            ax1_r.text(i, cm + 2.8, f"{cm:.1f}%", ha="center", va="bottom", fontsize=FS["tiny"], color="white", fontweight="bold",
                       bbox=dict(boxstyle="round,pad=0.15", fc=PAL["gain"], ec="none"))
        else:
            ax1_r.text(i, cm + 2.2, f"{cm:.1f}%", ha="center", va="bottom", fontsize=FS["tiny"], color=PAL["gain"], fontweight="bold")
    ax1_r.set_ylim(38, 114); ax1_r.set_ylabel("Weed Area Captured (%)", color=PAL["gain"])
    ax1_r.tick_params(axis="y", colors=PAL["gain"]); ax1_r.spines["top"].set_visible(False)

    ax1.set_xticks(x); ax1.set_xticklabels([it[0] for it in wg_items], fontsize=FS["tiny"])
    ax1.set_ylim(0, 46)
    ax1.set_ylabel("Missed-Weed Cell Omission Rate (%, ↓ better)")
    ax1.set_title("(a) WeedsGalore Maize — 0.25 m Boom Cells (n = 5)")
    style_ax(ax1)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="center right", bbox_to_anchor=(0.99, 0.56), fontsize=FS["tiny"],
               frameon=True, facecolor="white", edgecolor="none", framealpha=0.92)

    # --- (b) PhenoBench 0.25 m boom cells ---
    pb_items = [
        ("LR Base\n(1v)",    "lraspp_base_1v",  PAL["base"],   ""),
        ("LR Photo\n(4v)",   "lraspp_photo_4v", PAL["ref"],    ""),
        ("LR Naive\n(4v)",   "lraspp_naive_4v", PAL["accent"], "..."),
        ("LR PM-CC\n(Ours)", "lraspp_pmcc_4v",  PAL["ours"],   ""),
        ("CN Base\n(4v)",    "cn_base_4v",      PAL["base"],   "///"),
        ("CN Naive\n(4v)",   "cn_full_4v",      PAL["ref"],    "///"),
        ("CN PM-CC\n(Ours)", "cn_pmcc_4v",      PAL["gain"],   ""),
    ]
    pm_pb = M["phenobench"]["prescription_map"]
    x2 = np.arange(len(pb_items))
    om2_m = [pm_pb[k]["weed_omission_rate_pct"]["mean"] for _, k, _, _ in pb_items]
    om2_s = [pm_pb[k]["weed_omission_rate_pct"]["sd"] for _, k, _, _ in pb_items]
    sp2_m = [pm_pb[k]["pred_sprayed_area_pct"]["mean"] for _, k, _, _ in pb_items]

    for i, (lbl, _, col, hat) in enumerate(pb_items):
        ax2.bar(x2[i] - 0.18, om2_m[i], width=0.36, yerr=om2_s[i], color=col, hatch=hat, edgecolor="white",
                error_kw=dict(ecolor=PAL["ink"], lw=0.8, capsize=1.8))
        ax2.text(x2[i] - 0.18, om2_m[i] + om2_s[i] + 0.8, f"{om2_m[i]:.1f}", ha="center", va="bottom",
                 fontsize=FS["tiny"] - 0.1, fontweight="bold" if "PM-CC" in lbl else "normal",
                 color=PAL["ours"] if "LR PM-CC" in lbl else (PAL["gain"] if "CN PM-CC" in lbl else PAL["ink"]))
    ax2.bar(x2 + 0.18, sp2_m, width=0.36, color="#E8ECF0", edgecolor="#555555", lw=0.65, hatch="///", label="Predicted Sprayed Area (%)")
    for i, sp in enumerate(sp2_m):
        ax2.text(x2[i] + 0.18, sp + 0.8, f"{sp:.1f}", ha="center", va="bottom", fontsize=FS["tiny"] - 0.3, color=PAL["muted"])

    ax2.axhline(17.38, color=PAL["ink"], ls="--", lw=0.95, label="GT Infested Boom Area (17.38%)")
    ax2.axvline(3.5, color=PAL["base"], ls=":", lw=0.9)
    callout_box(ax2, 0.98, 0.78, "Theoretical Non-Sprayed Area:\nLR PM-CC: 81.4% (false spray 5.79%)\nCN PM-CC: 81.6% (82.2% weed capture)",
                tone="gain", ha="right", va="top", transform=ax2.transAxes, fontsize=FS["tiny"] - 0.2)

    ax2.set_xticks(x2); ax2.set_xticklabels([it[0] for it in pb_items], fontsize=FS["tiny"] - 0.1)
    ax2.set_ylim(0, 68)
    ax2.set_ylabel("Boom-Cell Rate / Field Area (%, 5-seed mean)")
    ax2.set_title("(b) PhenoBench Sugar Beet — 0.25 m Boom Cells (n = 5)")
    h_pb = [
        mpatches.Patch(facecolor=PAL["ours"], label="Omission (%) ↓ — LR PM-CC"),
        mpatches.Patch(facecolor=PAL["gain"], label="Omission (%) ↓ — CN PM-CC"),
        mpatches.Patch(facecolor="#E8ECF0", edgecolor="#555555", hatch="///", label="Predicted Sprayed Area (%)"),
        mpl.lines.Line2D([0], [0], color=PAL["ink"], ls="--", lw=0.95, label="GT Infested Area (17.38%)"),
    ]
    ax2.legend(handles=h_pb, loc="upper center", bbox_to_anchor=(0.50, 0.995), ncol=2, fontsize=FS["tiny"] - 0.3,
               frameon=True, facecolor="white", edgecolor="none", framealpha=0.92, columnspacing=1.0)
    style_ax(ax2)

    save_fig(fig, "fig5_prescription_maps")


# =====================================================================
# FIG 7 (fig7_tile_error_diagnostics): Per-Tile & Seed-Trajectory Audit
# Unified colors: Ours=blue, Gain=teal, Rival=vermilion, Accent=amber, Base=gray
# =====================================================================
def make_fig7():
    wg = load_json_any("q1_wg_5seed.json")
    pm = load_json_any("q1_pmcc_5seed.json")
    pb = load_json_any("q1_pb_5seed.json")

    wg_base_w = np.mean([[x["weed_iou"] for x in r["per_tile_1v"]] for r in wg["configs"]["lraspp_rgb_base"]["runs"]], axis=0)
    wg_pmcc_w = np.mean([[x["weed_iou"] for x in r["per_tile_4v"]] for r in pm["wg_pmcc"]], axis=0)
    pb_base_t  = np.mean([r["tile_mious_1v"] for r in pb["configs"]["pb_rgb_base"]["runs"]], axis=0)
    pb_naive_t = np.mean([r["tile_mious_4v"] for r in pb["configs"]["pb_rgb_full"]["runs"]], axis=0)
    pb_pmcc_t  = np.mean([r["tile_mious_4v"] for r in pm["pb_pmcc"]], axis=0)

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.3))
    plt.subplots_adjust(wspace=0.27, hspace=0.34)

    # (a) WG 60-tile paired Weed IoU
    ax = axes[0, 0]
    is_d15 = np.array([i >= 48 for i in range(len(wg_base_w))])
    ax.plot([0, 85], [0, 85], ls="--", color=PAL["base"], lw=0.9, zorder=1)
    ax.scatter(wg_base_w[~is_d15], wg_pmcc_w[~is_d15], s=26, color=PAL["ours"], alpha=0.82, edgecolor="white", lw=0.35, label="6 June (n = 48 tiles)")
    ax.scatter(wg_base_w[is_d15],  wg_pmcc_w[is_d15],  s=38, color=PAL["rival"], marker="D", alpha=0.90, edgecolor="white", lw=0.35, label="15 June closure (n = 12)")
    wins = int(np.sum(wg_pmcc_w > wg_base_w))
    callout_box(ax, 0.03, 0.96, f"PM-CC wins: {wins}/{len(wg_base_w)} tiles (100.0%)\nMedian ΔWeed IoU: +{np.median(wg_pmcc_w - wg_base_w):.2f} pts\nWilcoxon p = $1.63\\times 10^{{-11}}$",
                tone="ours", ha="left", va="top", transform=ax.transAxes, fontsize=FS["tiny"])
    ax.set_xlim(0, 82); ax.set_ylim(0, 82)
    ax.set_xlabel("RGB Base (1v) Per-Tile Weed IoU (%, 5-seed mean)")
    ax.set_ylabel("PM-CC (4v) Per-Tile Weed IoU (%, 5-seed mean)")
    ax.set_title("(a) WeedsGalore Per-Tile Weed IoU (60 Unseen Tiles)")
    ax.legend(loc="lower right", fontsize=FS["tiny"], frameon=True, facecolor="white", edgecolor="none", framealpha=0.90)
    style_ax(ax, grid_axis="both")

    # (b) PB 1,167-tile paired mIoU
    ax = axes[0, 1]
    ax.plot([25, 100], [25, 100], ls="--", color=PAL["base"], lw=0.9, zorder=1)
    ax.scatter(pb_naive_t[:566], pb_pmcc_t[:566], s=9, color=PAL["ref"], alpha=0.42, edgecolors="none", label="26 May (n = 566 tiles)")
    ax.scatter(pb_naive_t[566:], pb_pmcc_t[566:], s=9, color=PAL["ours"], alpha=0.45, edgecolors="none", label="5 June closure (n = 601)")
    pb_wins = int(np.sum(pb_pmcc_t > pb_naive_t))
    callout_box(ax, 0.03, 0.96, f"PM-CC wins: {pb_wins}/{len(pb_pmcc_t)} tiles ({100*pb_wins/len(pb_pmcc_t):.1f}%)\nMean ΔmIoU: +{np.mean(pb_pmcc_t - pb_naive_t):.2f} pts\nWilcoxon p = $2.74\\times 10^{{-82}}$",
                tone="ours", ha="left", va="top", transform=ax.transAxes, fontsize=FS["tiny"])
    ax.set_xlim(32, 99); ax.set_ylim(32, 99)
    ax.set_xlabel("Naive Full (4v) Per-Tile mIoU (%, 5-seed mean)")
    ax.set_ylabel("PM-CC (4v) Per-Tile mIoU (%, 5-seed mean)")
    ax.set_title("(b) PhenoBench Per-Tile mIoU (1,167 Unseen Tiles)")
    ax.legend(loc="lower right", fontsize=FS["tiny"], markerscale=1.8, frameon=True, facecolor="white", edgecolor="none", framealpha=0.90)
    style_ax(ax, grid_axis="both")

    # (c) Distribution of per-tile gains
    ax = axes[1, 0]
    d_base = pb_pmcc_t - pb_base_t
    d_naive = pb_pmcc_t - pb_naive_t
    bins = np.linspace(-10, 22, 42)
    ax.hist(d_base, bins=bins, color=PAL["ours"], alpha=0.45, edgecolor="white", lw=0.35,
            label=f"PM-CC − Base (med {np.median(d_base):+.2f}, P90 {np.percentile(d_base,90):+.1f})")
    ax.hist(d_naive, bins=bins, color=PAL["gain"], alpha=0.55, edgecolor="white", lw=0.35,
            label=f"PM-CC − Naive (med {np.median(d_naive):+.2f}, P90 {np.percentile(d_naive,90):+.1f})")
    ax.axvline(0, color=PAL["rival"], ls="--", lw=1.1)
    ax.axvline(np.median(d_base), color=PAL["ours"], ls="-", lw=1.2)
    ax.axvline(np.median(d_naive), color=PAL["gain"], ls="-", lw=1.2)
    ax.set_xlim(-10, 22)
    ax.set_xlabel("Per-Tile ΔmIoU Gain on PhenoBench (IoU points)")
    ax.set_ylabel("Number of Unseen Tiles (total = 1,167)")
    ax.set_title("(c) Distribution of Per-Tile Paired Gains (Failure-Tail Rescue)")
    ax.legend(loc="upper right", fontsize=FS["tiny"], frameon=True, facecolor="white", edgecolor="none", framealpha=0.90)
    style_ax(ax)

    # (d) Deterministic 5-seed trajectory (3 normal seeds in soft gray/blue, 2 collapsed seeds in accent/rival!)
    ax = axes[1, 1]
    stages = ["Base\n(1v)", "Photo\n(4v)", "Ph+Zoom\n(4v)", "Naive Full\n(4v)", "PM-CC\n(Ours 4v)"]
    keys = ["pb_rgb_base", "pb_rgb_photo", "pb_rgb_ph_zoom", "pb_rgb_full", "pb_rgb_pmcc"]
    seeds = [42, 123, 2026, 7, 99]
    scols = [PAL["ours"], PAL["ref"], PAL["accent"], PAL["base"], PAL["rival"]]
    smks  = ["o", "s", "^", "D", "X"]
    slss  = ["-", "--", "-", ":", "-"]
    xs = np.arange(len(stages))
    for si, sd in enumerate(seeds):
        ys = [M["phenobench"]["ablation"][k]["1v" if k == "pb_rgb_base" else "4v"]["miou"]["vals"][si] for k in keys]
        lw = 1.9 if sd in (2026, 99) else 1.25
        ax.plot(xs, ys, marker=smks[si], color=scols[si], ls=slss[si], lw=lw, ms=5.2, alpha=0.90, label=f"Seed {sd}")
    ax.axhspan(71.5, 76.5, xmin=0.72, xmax=1.0, color=PAL["ours_lt"], alpha=0.85, zorder=0)
    ax.annotate("Seed 2026 collapse\n(52.00%)", xy=(2, 52.00), xytext=(0.30, 53.0),
                arrowprops=dict(arrowstyle="->", color=PAL["accent"], lw=1.0), fontsize=FS["tiny"], color="#A36E00", fontweight="bold")
    ax.annotate("Seed 99 collapse\n(55.99%)", xy=(3.03, 55.85), xytext=(3.18, 50.8),
                arrowprops=dict(arrowstyle="->", color=PAL["rival"], lw=1.0), fontsize=FS["tiny"], color=PAL["rival"], fontweight="bold")
    ax.annotate("All 5 seeds rescued\n(71.61–76.10%)", xy=(4, 71.61), xytext=(2.60, 79.2),
                arrowprops=dict(arrowstyle="->", color=PAL["ours"], lw=1.0), fontsize=FS["tiny"], color=PAL["ours"], fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.22", fc=PAL["ours_lt"], ec=PAL["ours"], lw=0.75))
    ax.set_xticks(xs); ax.set_xticklabels(stages); ax.set_ylim(49, 85.0)
    ax.set_ylabel("Unseen Sugar-Beet mIoU per Seed (%)")
    ax.set_title("(d) Deterministic Seed-by-Seed Collapse & PM-CC Rescue")
    ax.legend(loc="upper left", ncol=2, fontsize=FS["tiny"], frameon=True, facecolor="white", edgecolor="none", framealpha=0.92)
    style_ax(ax)

    save_fig(fig, "fig7_tile_error_diagnostics")


# =====================================================================
# FIG 8 (fig6_rk3576_edge_pareto): RK3576 Pareto & Real-Board Timing
# Unified colors: LRASPP INT8 = ours (#0072B2), LRASPP FP16 = ref (#56B4E9),
# Sustained INT8 = gain (#009E73), ConvNeXt = accent (#E69F00), Swin-T = rival (#D55E00)
# =====================================================================
def make_fig6():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.3))
    plt.subplots_adjust(wspace=0.27)

    pts = [
        ("LRASPP PM-CC\nINT8 (6.94 MB)\n0 warnings",     6.94,  59.19, PAL["ours"],   "o", 130, (-10, -40)),
        ("LRASPP PM-CC\nFP16 (10.1 MB)",                10.10,  59.19, PAL["ref"],    "s",  90, (14, 14)),
        ("ConvNeXt-T\nINT8 (33.3 MB)\nCPU fallback",    33.26,  53.62, PAL["accent"], "^", 105, (-12, 16)),
        ("ConvNeXt-T\nFP16 (61.5 MB)",                  61.48,  53.62, PAL["base"],   "^",  80, (12, -16)),
        ("Swin-T FP16\n(423.5 MB, 61×)\nREGTASK overflow", 423.46, 54.73, PAL["rival"], "X", 125, (-92, 12)),
    ]
    for lbl, sz, d15, col, mk, ms, ofs in pts:
        ax1.scatter(sz, d15, s=ms, color=col, marker=mk, edgecolor="white", lw=0.9, zorder=5)
        ax1.annotate(lbl, xy=(sz, d15), xytext=ofs, textcoords="offset points",
                     fontsize=FS["tiny"], fontweight="bold" if ("6.94" in lbl or "Swin" in lbl) else "normal",
                     color=PAL["rival"] if "Swin" in lbl else (PAL["ours"] if "6.94" in lbl else PAL["ink"]),
                     arrowprops=dict(arrowstyle="-", color="#888888", lw=0.65))

    ax1.axvspan(4.5, 16, color=PAL["ours_lt"], alpha=0.80, zorder=0)
    ax1.text(8.5, 62.0, "Clean NPU\nStatic Zone", ha="center", fontsize=FS["tiny"], color=PAL["ours"], fontweight="bold")
    ax1.set_xscale("log"); ax1.set_xlim(4.5, 700); ax1.set_ylim(50.5, 63.0)
    ax1.set_xlabel("Compiled RK3576 RKNN Binary Size (MB, log scale)")
    ax1.set_ylabel("Dense Canopy-Closure mIoU — WG Jun 15 (%)")
    ax1.set_title("(a) Edge Pareto: Closure Accuracy vs. RK3576 Size")
    style_ax(ax1, grid_axis="both")

    # (b) Real Kickpi K7 board latency & sustained stress
    fp16 = M["rk3576"]["latency_wg_fp16"]
    int8 = M["rk3576"]["latency_wg_int8"]
    sust = M["rk3576"]["sustained_5min"]

    modes = ["1v\nCore 0", "1v\nDual-Core", "4v Seq.\nCore 0", "4v\nDual-Core", "5-min Sust.\n(895 frm)"]
    fp_ms = [fp16["1v_core0"]["mean_ms"], fp16["1v_core01"]["mean_ms"], fp16["4v_seq_core0"]["mean_ms"], fp16["4v_dualcore"]["mean_ms"]]
    fp_sd = [fp16["1v_core0"]["std_ms"],  fp16["1v_core01"]["std_ms"],  fp16["4v_seq_core0"]["std_ms"],  fp16["4v_dualcore"]["std_ms"]]
    i8_ms = [int8["1v_core0"]["mean_ms"], int8["1v_core01"]["mean_ms"], int8["4v_seq_core0"]["mean_ms"], int8["4v_dualcore"]["mean_ms"]]
    i8_sd = [int8["1v_core0"]["std_ms"],  int8["1v_core01"]["std_ms"],  int8["4v_seq_core0"]["std_ms"],  int8["4v_dualcore"]["std_ms"]]

    x = np.arange(len(modes)); w = 0.36
    ax2.bar(x[:4] - w/2, fp_ms, w, yerr=fp_sd, color=PAL["ref"], edgecolor="white", hatch="///",
            error_kw=dict(ecolor=PAL["ink"], lw=0.75, capsize=1.8), label="RKNN FP16 (10.1 MB)")
    ax2.bar(x[:4] + w/2, i8_ms, w, yerr=i8_sd, color=PAL["ours"], edgecolor="white",
            error_kw=dict(ecolor=PAL["ink"], lw=0.75, capsize=1.8), label="RKNN INT8 (6.94 MB, Ours)")
    ax2.bar(x[4], sust["overall_mean_ms"], w*1.12, yerr=sust["overall_std_ms"], color=PAL["gain"], edgecolor="white",
            error_kw=dict(ecolor=PAL["ink"], lw=0.75, capsize=1.8), label="INT8 5-min Sustained (+2.42% drift)")

    for i in range(4):
        ax2.text(x[i] - w/2, fp_ms[i] + fp_sd[i] + 10, f"{fp_ms[i]:.0f}", ha="center", va="bottom", fontsize=FS["tiny"], color=PAL["muted"])
        ax2.text(x[i] + w/2, i8_ms[i] + i8_sd[i] + 10, f"{i8_ms[i]:.0f}", ha="center", va="bottom", fontsize=FS["tiny"], fontweight="bold", color=PAL["ours"])
    ax2.text(x[4], sust["overall_mean_ms"] + sust["overall_std_ms"] + 10, f"{sust['overall_mean_ms']:.0f}\n(3.0 FPS)",
             ha="center", va="bottom", fontsize=FS["tiny"], fontweight="bold", color=PAL["gain"])

    ax2.axhline(200, color=PAL["base"], ls=":", lw=0.85)
    callout_box(ax2, 0.018, 0.98,
                f"PM-CC s42 Direct Board (FP16→INT8):\n• WG (4v): {M['rk3576']['pmcc_s42_board_accuracy']['wg_fp16']['4v']['miou']:.2f}% → {M['rk3576']['pmcc_s42_board_accuracy']['wg_int8']['4v']['miou']:.2f}% (+{M['rk3576']['pmcc_s42_board_accuracy']['wg_int8']['4v']['miou'] - M['rk3576']['pmcc_s42_board_accuracy']['wg_fp16']['4v']['miou']:.2f})\n• PB (4v): {M['rk3576']['pmcc_s42_board_accuracy']['pb_fp16']['4v']['miou']:.2f}% → {M['rk3576']['pmcc_s42_board_accuracy']['pb_int8']['4v']['miou']:.2f}% (+{M['rk3576']['pmcc_s42_board_accuracy']['pb_int8']['4v']['miou'] - M['rk3576']['pmcc_s42_board_accuracy']['pb_fp16']['4v']['miou']:.2f})\n• RSS: 638→439 MB | Max NPU: 27.8 °C",
                tone="ours", ha="left", va="top", transform=ax2.transAxes, fontsize=FS["tiny"] - 0.4)

    ax2.set_xticks(x); ax2.set_xticklabels(modes, fontsize=FS["tiny"])
    ax2.set_ylim(0, 960)
    ax2.set_ylabel("Per-Tile Inference Latency on RK3576 (ms, 600×600)")
    ax2.set_title("(b) Kickpi K7 Latency, Thermal & INT8 Fidelity")
    ax2.legend(loc="upper right", bbox_to_anchor=(0.995, 0.99), fontsize=FS["tiny"] - 0.35, frameon=True, facecolor="white", edgecolor="none", framealpha=0.92)
    style_ax(ax2)

    save_fig(fig, "fig6_rk3576_edge_pareto")


if __name__ == "__main__":
    make_fig1_dataset_phenology()
    make_framework_and_ga()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig7()
    make_fig6()
    print("ALL 8 FIGURES + GRAPHICAL ABSTRACT UNIFIED SUCCESSFULLY.")
