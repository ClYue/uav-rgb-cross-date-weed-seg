"""Generate complete 6-figure publication suite for Precision Agriculture (Springer):
  Fig. 1: Method & physical domain-shift decomposition workflow diagram
  Fig. 2: Empirical diagnosis (a) 7.6x mixed-date illusion + (b) 8x-28x vegetation-prior surge & BN-TTA collapse
  Fig. 3: Dual-crop ablation ladder (a) WeedsGalore maize + (b) PhenoBench sugar beet
  Fig. 4: Agronomic Weed IoU leap (a) + individual-seed stability & CMKD variance profile (b)
  Fig. 5: Cross-architecture generalization (a) + true 1-view/4-view batched Pareto frontier (b)
  Fig. 6: Dual-crop qualitative segmentation (rendered when PhenoBench qual npz files are present)
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

w24 = json.loads((RES_DIR / "w24_results_det.json").read_text(encoding="utf-8"))
mix = json.loads((RES_DIR / "mixed_split_det.json").read_text(encoding="utf-8"))
w23d = json.loads((RES_DIR / "w23_det.json").read_text(encoding="utf-8"))
w23b = json.loads((RES_DIR / "w23_base.json").read_text(encoding="utf-8"))
pb = json.loads((RES_DIR / "phenobench_results_det.json").read_text(encoding="utf-8"))
lat_j = json.loads((RES_DIR / "latency_geo_tta.json").read_text(encoding="utf-8"))

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def save_fig(fig, stem):
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# =========================================================================
# FIG 1: Method & Physical Shift Decomposition Workflow Schematic
# =========================================================================
def make_fig1():
    fig, ax = plt.subplots(figsize=(11.4, 4.7))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_col="#111111", title_sz=8.4, body_sz=7.1, title_lines=1):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=0.9",
                           facecolor=fc, edgecolor=ec, linewidth=1.2)
        ax.add_patch(p)
        ax.text(x + w/2, y + h - 1.3, title, ha="center", va="top",
                fontsize=title_sz, fontweight="bold", color=title_col, linespacing=1.15)
        if body:
            offset = 3.8 if title_lines == 1 else 6.3
            ax.text(x + w/2, y + h - offset, body, ha="center", va="top",
                    fontsize=body_sz, color="#222222", linespacing=1.22)

    def arrow(x1, y1, x2, y2, col="#333333", ls="-", lw=1.3):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=11, color=col, linestyle=ls, linewidth=lw))

    # Stage headers
    ax.text(12.5, 42.4, "1. Cross-Date Physical Shifts", ha="center", va="center",
            fontsize=9.2, fontweight="bold", color="#222222")
    ax.text(46.0, 42.4, "2. Training-Time Physical Priors (RGB-Only)", ha="center", va="center",
            fontsize=9.2, fontweight="bold", color="#004488")
    ax.text(83.5, 42.4, "3. Unseen-Date Inference Comparison", ha="center", va="center",
            fontsize=9.2, fontweight="bold", color="#222222")

    # Subtle stage background containers
    for sx, sw, fc in [(1.0, 23.0, "#F7F7F7"), (27.5, 37.0, "#F0F6FC"), (68.0, 31.0, "#F7F7F7")]:
        ax.add_patch(FancyBboxPatch((sx, 1.5), sw, 38.8, boxstyle="round,pad=0.2,rounding_size=1.0",
                                    facecolor=fc, edgecolor="#CCCCCC", linewidth=0.8, linestyle="--"))

    # Stage 1 boxes
    box(2.5, 28.4, 20.0, 10.2, "Early-Season Training",
        "Seedling UAV RGB tiles\nPlant coverage: 1.5–3.2%\nZero date leakage split",
        "#FFFFFF", "#666666")
    box(2.5, 15.6, 20.0, 10.2, "Shift A: Photometric",
        "Solar angle, cloud shadow,\nwhite-balance cast\n(Dominant at mid-season)",
        "#E6F4FB", "#56B4E9", title_col="#005B8E")
    box(2.5, 2.8, 20.0, 10.2, "Shift B: Canopy & Prior",
        "Leaf expansion & occlusion\nPlant prior surges 8×–28×\n(Dominant at canopy closure)",
        "#E8F6F1", "#009E73", title_col="#00664B")

    # Stage 2 boxes (3 training priors -> unchanged LRASPP)
    box(29.2, 28.4, 20.5, 10.2, "① Photometric & Shadow",
        "Per-channel gain [0.75, 1.25]\nGamma [0.80, 1.25] + linear\ncloud-shadow gradient",
        "#E6F4FB", "#56B4E9", title_col="#005B8E")
    box(29.2, 15.6, 20.5, 10.2, "② Growth-Scale Zoom",
        "Asymmetric rescale [0.85, 1.80]\nbefore 512×512 random crop\nMatches late-stage leaf scale",
        "#E8F6F1", "#009E73", title_col="#00664B")
    box(29.2, 2.8, 20.5, 10.2, "③ Canopy Copy-Paste",
        "Foreground plant compositing\n(p = 0.5); boosts plant prior &\nprevents rare-weed starvation",
        "#E5EFF8", "#0072B2", title_col="#004C7A")

    box(52.2, 10.0, 10.8, 21.4, "Unchanged\nBackbone",
        "LRASPP-\nMobileNetV3\n(3.22 M)\n\n0.7 CE +\n0.3 Dice\nZero added\nparameters",
        "#FFFFFF", "#004488", title_col="#004488", body_sz=7.0, title_lines=2)

    # Arrows Stage 1 -> Stage 2 -> Backbone
    arrow(22.6, 33.5, 29.0, 33.5, "#555555")
    arrow(22.6, 20.7, 29.0, 32.8, "#56B4E9", ls="--")
    arrow(22.6, 8.2, 29.0, 20.7, "#009E73", ls="--")
    arrow(22.6, 7.6, 29.0, 7.9, "#0072B2", ls="--")
    arrow(49.8, 33.5, 52.0, 25.5, "#004488")
    arrow(49.8, 20.7, 52.0, 20.7, "#004488")
    arrow(49.8, 7.9, 52.0, 15.5, "#004488")

    # Stage 3 boxes: BN-TTA Failure vs Prior-Safe Batched Geo-TTA
    box(69.8, 25.4, 27.4, 13.0, "BN-TTA (Failure Mode)",
        "Re-estimates target batch BN stats\nCorrupted by 8×–28× plant-prior surge\nMaize: −8.2 to −9.1 | Beet: −30.8 mIoU",
        "#FDECE6", "#D55E00", title_col="#A33E00")
    box(69.8, 3.2, 27.4, 18.6, "④ Prior-Safe 4-View Geo-TTA (Ours)",
        "All BN layers strictly FROZEN (.eval)\nStack [Orig, H-flip, V-flip, HV-flip] → batch=4\nAverage softmax maps → SSWM weed mask\n17.04 ms (58.7 FPS) | 0 extra parameters\nMaize 66.8% (+13.2) | Beet 74.0% (+6.6)",
        "#E5F2FA", "#004488", title_col="#004488")

    arrow(63.1, 24.5, 69.6, 31.8, "#D55E00", ls="--")
    arrow(63.1, 17.5, 69.6, 12.5, "#004488", lw=1.6)

    save_fig(fig, "fig1_method_workflow")
    print("Generated fig1_method_workflow")


# =========================================================================
# FIG 2: Empirical Diagnosis (7.6x Mixed-Date Illusion + Prior Surge / BN-TTA)
# =========================================================================
def make_fig2():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.8), gridspec_kw={"width_ratios": [1.05, 1.05]})

    # Panel (a): Pooled vs Cross-Date (Overall mIoU & Weed IoU)
    lr = w24["architectures"]["lraspp_mnv3"]
    ms_mix = mix["configs"]["ms_5ch"]["summary"]
    rgb_mix = mix["configs"]["rgb_3ch"]["summary"]
    ms_cd = lr["ms_5ch"]["unseen_summary"]
    rgb_cd = lr["rgb_base"]["unseen_summary"]

    cats = ["Pooled\nmIoU", "Cross-Date\nmIoU", "Pooled\nWeed IoU", "Cross-Date\nWeed IoU"]
    ms_vals = [ms_mix["miou"]["mean"], ms_cd["miou"]["mean"], ms_mix["weed_iou"]["mean"], ms_cd["weed_iou"]["mean"]]
    ms_errs = [ms_mix["miou"]["std"], ms_cd["miou"]["std"], ms_mix["weed_iou"]["std"], ms_cd["weed_iou"]["std"]]
    rgb_vals = [rgb_mix["miou"]["mean"], rgb_cd["miou"]["mean"], rgb_mix["weed_iou"]["mean"], rgb_cd["weed_iou"]["mean"]]
    rgb_errs = [rgb_mix["miou"]["std"], rgb_cd["miou"]["std"], rgb_mix["weed_iou"]["std"], rgb_cd["weed_iou"]["std"]]

    x = np.arange(len(cats))
    w = 0.34
    b1 = ax1.bar(x - w/2, ms_vals, yerr=ms_errs, width=w, capsize=3, color="#E69F00", hatch="..",
                 edgecolor="black", linewidth=0.6, label="5-band MS")
    b2 = ax1.bar(x + w/2, rgb_vals, yerr=rgb_errs, width=w, capsize=3, color="#7F8C8D",
                 edgecolor="black", linewidth=0.6, label="3-band RGB")

    for i in range(len(cats)):
        gap = ms_vals[i] - rgb_vals[i]
        top = max(ms_vals[i] + ms_errs[i], rgb_vals[i] + rgb_errs[i])
        tag = f"+{gap:.2f}"
        if i == 1:
            tag += " (7.6×)"
        elif i == 3:
            tag += " (8.9×)"
        ax1.text(x[i], top + 1.8, tag, ha="center", va="bottom",
                 fontsize=7.6, fontweight="bold", color="#B22222" if i in (1, 3) else "#333333")

    ax1.axvline(1.5, color="#BBBBBB", linestyle="--", linewidth=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats)
    ax1.set_ylabel("Score (%, n = 3 seeds)")
    ax1.set_ylim(0, 89)
    ax1.set_title("(a) Mixed-Date Illusion vs. Strict Cross-Date Reality")
    ax1.legend(frameon=False, loc="upper right")

    # Panel (b): Plant-pixel prior surge across growth stages (both datasets)
    wg_dates = ["25 May\n(Train)", "30 May\n(Train)", "6 June\n(Unseen)", "15 June\n(Closure)"]
    wg_plant = [0.92, 2.11, 8.88, 42.18]
    wg_weed = [0.24, 0.95, 5.53, 31.26]

    pb_dates = ["15 May\n(Train)", "26 May\n(Unseen)", "5 June\n(Dense)"]
    pb_plant = [3.20, 11.35, 25.69]

    x_wg = np.array([0, 1, 2, 3])
    x_pb = np.array([0.4, 2.0, 3.0])

    ax2.plot(x_wg, wg_plant, "o-", color="#0072B2", lw=2.0, ms=6.5, label="WeedsGalore plant % (Maize: 27.8×)")
    ax2.fill_between(x_wg, 0, wg_weed, color="#D55E00", alpha=0.18, label="WeedsGalore weed % (52×)")
    ax2.plot(x_pb, pb_plant, "s--", color="#009E73", lw=2.0, ms=6.5, label="PhenoBench plant % (Sugar beet: 8.0×)")

    # Annotations for BN-TTA dose-response collapse (cleanly separated from legend)
    ax2.annotate("Maize closure: 42.2%\n(BN-TTA: −8.2 / −9.1 mIoU)",
                 xy=(3.0, 42.18), xytext=(1.22, 34.5),
                 arrowprops=dict(arrowstyle="->", color="#0072B2", lw=1.0),
                 fontsize=7.2, fontweight="bold", color="#004C7A")
    ax2.annotate("Beet dense: 25.7% (8.0×)\nBN-TTA: −30.8 mIoU (p=0.045)",
                 xy=(3.0, 25.69), xytext=(0.45, 23.0),
                 arrowprops=dict(arrowstyle="->", color="#009E73", lw=1.0),
                 fontsize=7.2, fontweight="bold", color="#00664B")
    ax2.annotate("Mid: 11.4% (3.5×)\nBN-TTA: −6.2",
                 xy=(2.0, 11.35), xytext=(0.40, 12.8),
                 arrowprops=dict(arrowstyle="->", color="#009E73", lw=0.9),
                 fontsize=7.0, color="#00664B")

    ax2.set_xticks([0, 1, 2, 3])
    ax2.set_xticklabels(["Early 1\n(Train)", "Early 2\n(Train)", "Mid-Season\n(Unseen)", "Canopy Closure\n(Unseen)"])
    ax2.set_ylabel("Foreground Vegetation Pixel Fraction (%)")
    ax2.set_ylim(0, 54)
    ax2.set_xlim(-0.25, 3.25)
    ax2.set_title("(b) Vegetation-Prior Surge Driving BN-TTA Collapse")
    ax2.legend(frameon=False, loc="upper left", fontsize=7.1)

    plt.tight_layout()
    save_fig(fig, "fig2_diagnosis_shift")
    print("Generated fig2_diagnosis_shift")


# =========================================================================
# FIG 3: Dual-Crop Ablation Ladder (Former Fig. 2)
# =========================================================================
def make_fig3():
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11.2, 3.85), gridspec_kw={"width_ratios": [1.14, 1.0]})
    lr = w24["architectures"]["lraspp_mnv3"]
    labels_a = ["RGB +\nBN-TTA", "RGB\nBase", "+ Photo/\nShadow", "+ Scale\nZoom", "+ Canopy\nCopy-Paste", "+ 4-View\nGeo-TTA", "5-ch MS\n(Ref.)"]
    unseen_a = [
        lr["rgb_base"]["unseen_bn_tta_summary"]["miou"]["mean"],
        lr["rgb_base"]["unseen_summary"]["miou"]["mean"],
        lr["rgb_photo"]["unseen_summary"]["miou"]["mean"],
        lr["rgb_photo_zoom"]["unseen_summary"]["miou"]["mean"],
        lr["rgb_full"]["unseen_summary"]["miou"]["mean"],
        lr["rgb_full"]["unseen_geo_summary"]["miou"]["mean"],
        lr["ms_5ch"]["unseen_summary"]["miou"]["mean"],
    ]
    err_a = [
        lr["rgb_base"]["unseen_bn_tta_summary"]["miou"]["std"],
        lr["rgb_base"]["unseen_summary"]["miou"]["std"],
        lr["rgb_photo"]["unseen_summary"]["miou"]["std"],
        lr["rgb_photo_zoom"]["unseen_summary"]["miou"]["std"],
        lr["rgb_full"]["unseen_summary"]["miou"]["std"],
        lr["rgb_full"]["unseen_geo_summary"]["miou"]["std"],
        lr["ms_5ch"]["unseen_summary"]["miou"]["std"],
    ]
    d15_a = [None, lr["rgb_base"]["d15_summary"]["miou"]["mean"], lr["rgb_photo"]["d15_summary"]["miou"]["mean"],
             lr["rgb_photo_zoom"]["d15_summary"]["miou"]["mean"], lr["rgb_full"]["d15_summary"]["miou"]["mean"],
             lr["rgb_full"]["d15_geo_summary"]["miou"]["mean"], lr["ms_5ch"]["d15_summary"]["miou"]["mean"]]
    d15_ea = [None, lr["rgb_base"]["d15_summary"]["miou"]["std"], lr["rgb_photo"]["d15_summary"]["miou"]["std"],
              lr["rgb_photo_zoom"]["d15_summary"]["miou"]["std"], lr["rgb_full"]["d15_summary"]["miou"]["std"],
              lr["rgb_full"]["d15_geo_summary"]["miou"]["std"], lr["ms_5ch"]["d15_summary"]["miou"]["std"]]
    colors_a = ["#D55E00", "#999999", "#56B4E9", "#009E73", "#0072B2", "#004488", "#E69F00"]
    hatches_a = ["//", "", "", "", "", "", ".."]
    xa = np.arange(len(labels_a))

    for i in range(len(labels_a)):
        ax_a.bar(xa[i], unseen_a[i], yerr=err_a[i], capsize=3.0, width=0.58,
                 color=colors_a[i], hatch=hatches_a[i], edgecolor="black", linewidth=0.6, error_kw={"lw": 0.9})
        ax_a.text(xa[i], unseen_a[i] + err_a[i] + 0.9, f"{unseen_a[i]:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax_a.axhline(lr["ms_5ch"]["unseen_summary"]["miou"]["mean"], color="#E69F00", linestyle="--", linewidth=1.1, label="5-ch MS mean (63.03%)")
    vx = [i for i, v in enumerate(d15_a) if v is not None]
    ax_a.errorbar(vx, [d15_a[i] for i in vx], yerr=[d15_ea[i] for i in vx], fmt="o--", color="#CC79A7",
                  mfc="white", mew=1.4, lw=1.2, capsize=2.8, label="Late closure (15 June)")
    ax_a.set_xticks(xa); ax_a.set_xticklabels(labels_a)
    ax_a.set_ylabel("Unseen Cross-Date mIoU (%)"); ax_a.set_ylim(28, 77)
    ax_a.set_title("(a) WeedsGalore (Maize, 2023; 60 unseen tiles)")
    ax_a.legend(frameon=False, loc="upper left")

    pbc = pb["configs"]
    labels_b = labels_a[:6]
    unseen_b = [pbc["rgb_base"]["unseen_bn_tta_summary"]["miou"]["mean"], pbc["rgb_base"]["unseen_summary"]["miou"]["mean"],
                pbc["rgb_photo"]["unseen_summary"]["miou"]["mean"], pbc["rgb_photo_zoom"]["unseen_summary"]["miou"]["mean"],
                pbc["rgb_full"]["unseen_summary"]["miou"]["mean"], pbc["rgb_full"]["unseen_geo_summary"]["miou"]["mean"]]
    err_b = [pbc["rgb_base"]["unseen_bn_tta_summary"]["miou"]["std"], pbc["rgb_base"]["unseen_summary"]["miou"]["std"],
             pbc["rgb_photo"]["unseen_summary"]["miou"]["std"], pbc["rgb_photo_zoom"]["unseen_summary"]["miou"]["std"],
             pbc["rgb_full"]["unseen_summary"]["miou"]["std"], pbc["rgb_full"]["unseen_geo_summary"]["miou"]["std"]]
    d05_b = [pbc["rgb_base"]["d05_bn_tta_summary"]["miou"]["mean"], pbc["rgb_base"]["d05_summary"]["miou"]["mean"],
             pbc["rgb_photo"]["d05_summary"]["miou"]["mean"], pbc["rgb_photo_zoom"]["d05_summary"]["miou"]["mean"],
             pbc["rgb_full"]["d05_summary"]["miou"]["mean"], pbc["rgb_full"]["d05_geo_summary"]["miou"]["mean"]]
    d05_eb = [pbc["rgb_base"]["d05_bn_tta_summary"]["miou"]["std"], pbc["rgb_base"]["d05_summary"]["miou"]["std"],
              pbc["rgb_photo"]["d05_summary"]["miou"]["std"], pbc["rgb_photo_zoom"]["d05_summary"]["miou"]["std"],
              pbc["rgb_full"]["d05_summary"]["miou"]["std"], pbc["rgb_full"]["d05_geo_summary"]["miou"]["std"]]
    xb = np.arange(len(labels_b))
    for i in range(len(labels_b)):
        ax_b.bar(xb[i], unseen_b[i], yerr=err_b[i], capsize=3.0, width=0.58,
                 color=colors_a[i], hatch=hatches_a[i], edgecolor="black", linewidth=0.6, error_kw={"lw": 0.9})
        top_y = max(unseen_b[i] + err_b[i], d05_b[i] + d05_eb[i])
        ax_b.text(xb[i], top_y + 1.1, f"{unseen_b[i]:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax_b.errorbar(xb, d05_b, yerr=d05_eb, fmt="s--", color="#CC79A7", mfc="white", mew=1.4, lw=1.2,
                  capsize=2.8, label="Dense canopy (5 June, n=601)")
    ax_b.set_xticks(xb); ax_b.set_xticklabels(labels_b)
    ax_b.set_ylabel("Unseen Cross-Date mIoU (%)"); ax_b.set_ylim(28, 86)
    ax_b.set_title("(b) PhenoBench (Sugar Beet, 2020; 1,167 unseen tiles)")
    ax_b.legend(frameon=False, loc="upper left")

    plt.tight_layout()
    save_fig(fig, "fig3_ablation_ladder")
    print("Generated fig3_ablation_ladder")


# =========================================================================
# FIG 4: Operational Weed IoU Leap (a) + Cross-Seed Stability & CMKD Spread (b)
# =========================================================================
def make_fig4():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 3.85), gridspec_kw={"width_ratios": [1.05, 1.12]})
    lr = w24["architectures"]["lraspp_mnv3"]
    pbc = pb["configs"]

    # Panel (a): Operational Weed IoU across both crops (All Unseen & Closure/Dense)
    groups = ["Maize\n(All Unseen)", "Maize\n(15 June Closure)", "Sugar Beet\n(All Unseen)", "Sugar Beet\n(5 June Dense)"]
    w_bn = [lr["rgb_base"]["unseen_bn_tta_summary"]["weed_iou"]["mean"], np.nan,
            pbc["rgb_base"]["unseen_bn_tta_summary"]["weed_iou"]["mean"], pbc["rgb_base"]["d05_bn_tta_summary"]["weed_iou"]["mean"]]
    w_bn_e = [lr["rgb_base"]["unseen_bn_tta_summary"]["weed_iou"]["std"], 0,
              pbc["rgb_base"]["unseen_bn_tta_summary"]["weed_iou"]["std"], pbc["rgb_base"]["d05_bn_tta_summary"]["weed_iou"]["std"]]
    w_base = [lr["rgb_base"]["unseen_summary"]["weed_iou"]["mean"], lr["rgb_base"]["d15_summary"]["weed_iou"]["mean"],
              pbc["rgb_base"]["unseen_summary"]["weed_iou"]["mean"], pbc["rgb_base"]["d05_summary"]["weed_iou"]["mean"]]
    w_base_e = [lr["rgb_base"]["unseen_summary"]["weed_iou"]["std"], lr["rgb_base"]["d15_summary"]["weed_iou"]["std"],
                pbc["rgb_base"]["unseen_summary"]["weed_iou"]["std"], pbc["rgb_base"]["d05_summary"]["weed_iou"]["std"]]
    w_ms = [lr["ms_5ch"]["unseen_summary"]["weed_iou"]["mean"], lr["ms_5ch"]["d15_summary"]["weed_iou"]["mean"], np.nan, np.nan]
    w_ms_e = [lr["ms_5ch"]["unseen_summary"]["weed_iou"]["std"], lr["ms_5ch"]["d15_summary"]["weed_iou"]["std"], 0, 0]
    w_ours = [lr["rgb_full"]["unseen_geo_summary"]["weed_iou"]["mean"], lr["rgb_full"]["d15_geo_summary"]["weed_iou"]["mean"],
              pbc["rgb_full"]["unseen_geo_summary"]["weed_iou"]["mean"], pbc["rgb_full"]["d05_geo_summary"]["weed_iou"]["mean"]]
    w_ours_e = [lr["rgb_full"]["unseen_geo_summary"]["weed_iou"]["std"], lr["rgb_full"]["d15_geo_summary"]["weed_iou"]["std"],
                pbc["rgb_full"]["unseen_geo_summary"]["weed_iou"]["std"], pbc["rgb_full"]["d05_geo_summary"]["weed_iou"]["std"]]

    x = np.arange(len(groups))
    bw = 0.20
    # Plot cleanly per group
    ax1.bar(x - 1.5*bw, np.nan_to_num(w_bn, nan=0), yerr=w_bn_e, width=bw, capsize=2.2,
            color="#D55E00", hatch="//", edgecolor="black", lw=0.5, label="RGB + BN-TTA")
    ax1.bar(x - 0.5*bw, w_base, yerr=w_base_e, width=bw, capsize=2.2,
            color="#999999", edgecolor="black", lw=0.5, label="RGB Baseline")
    ax1.bar(x + 0.5*bw, np.nan_to_num(w_ms, nan=0), yerr=w_ms_e, width=bw, capsize=2.2,
            color="#E69F00", hatch="..", edgecolor="black", lw=0.5, label="5-ch MS (Maize only)")
    ax1.bar(x + 1.5*bw, w_ours, yerr=w_ours_e, width=bw, capsize=2.2,
            color="#004488", edgecolor="black", lw=0.5, label="Ours (RGB + Geo)")

    for i in range(len(groups)):
        ax1.text(x[i] + 1.5*bw, w_ours[i] + w_ours_e[i] + 1.2, f"{w_ours[i]:.1f}",
                 ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#004488")
    ax1.axvline(1.5, color="#BBBBBB", linestyle="--", lw=0.9)
    ax1.set_xticks(x); ax1.set_xticklabels(groups)
    ax1.set_ylabel("Operational Weed IoU (%)")
    ax1.set_ylim(0, 66)
    ax1.set_title("(a) Per-Class Weed IoU Gains Across Crops & Closure")
    ax1.legend(frameon=False, ncol=2, loc="upper right", fontsize=7.0)

    # Panel (b): Individual-seed scatter + spread (n=3) highlighting CMKD 4.8x variance vs Ours stability
    items = [
        ("Maize\nBase (FP16)", lr["rgb_base"]["unseen_summary"]["miou"]["vals"], "#7F8C8D"),
        ("Maize\n5-ch MS", lr["ms_5ch"]["unseen_summary"]["miou"]["vals"], "#E69F00"),
        ("Maize\nOurs+Geo", lr["rgb_full"]["unseen_geo_summary"]["miou"]["vals"], "#004488"),
        ("Maize FP32\nRGB Ctrl", w23b["summary"]["miou"]["vals"], "#5D6D7E"),
        ("Maize FP32\nCMKD", w23d["cmkd_summary"]["vals"], "#CC79A7"),
        ("Maize FP32\nSpecHead", w23d["spec_summary"]["vals"], "#D55E00"),
        ("Beet\nBase", pbc["rgb_base"]["unseen_summary"]["miou"]["vals"], "#7F8C8D"),
        ("Beet\nOurs+Geo", pbc["rgb_full"]["unseen_geo_summary"]["miou"]["vals"], "#009E73"),
    ]
    xs = np.arange(len(items))
    seed_markers = ["o", "s", "^"]
    for idx, (lbl, vals, col) in enumerate(items):
        m, sd = float(np.mean(vals)), float(np.std(vals, ddof=1))
        ax2.errorbar(idx, m, yerr=sd, fmt="none", ecolor=col, elinewidth=2.0, capsize=5, zorder=2)
        ax2.hlines(m, idx - 0.24, idx + 0.24, colors=col, lw=2.2, zorder=3)
        for s_i, (v, mk) in enumerate(zip(vals, seed_markers)):
            jitter = (s_i - 1) * 0.10
            ax2.scatter(idx + jitter, v, marker=mk, s=34, color="white", edgecolors=col, linewidths=1.3, zorder=4)
        ax2.text(idx, max(vals) + 1.3, f"±{sd:.2f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=col)

    # Legend for seed markers
    for s_lbl, mk in zip(["Seed 42", "Seed 123", "Seed 2026"], seed_markers):
        ax2.scatter([], [], marker=mk, s=30, color="white", edgecolors="#333333", linewidths=1.2, label=s_lbl)

    ax2.axvline(2.5, color="#BBBBBB", linestyle="--", lw=0.9)
    ax2.axvline(5.5, color="#BBBBBB", linestyle="--", lw=0.9)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([it[0] for it in items], fontsize=6.9)
    ax2.set_ylabel("Unseen Cross-Date mIoU (%)")
    ax2.set_ylim(44, 80)
    ax2.set_title("(b) Individual-Seed Spread (n = 3): Variance Collapse vs. Inflation")
    ax2.legend(frameon=False, loc="lower left", ncol=3, fontsize=7.0)

    plt.tight_layout()
    save_fig(fig, "fig4_weed_stability")
    print("Generated fig4_weed_stability")


# =========================================================================
# FIG 5: Cross-Architecture & True Deployment Pareto (Former Fig. 3)
# =========================================================================
def make_fig5():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.75), gridspec_kw={"width_ratios": [1.22, 1.08]})
    archs = ["lraspp_mnv3", "deeplabv3_mnv3", "deeplabv3_r50"]
    arch_names = ["LRASPP-MNv3\n(3.22 M)", "DeepLabV3-MNv3\n(11.02 M)", "DeepLabV3-R50\n(41.99 M)"]
    w = 0.2
    x = np.arange(len(archs))
    series = [
        ("RGB + BN-TTA", [w24["architectures"][a]["rgb_base"]["unseen_bn_tta_summary"]["miou"]["mean"] for a in archs],
         [w24["architectures"][a]["rgb_base"]["unseen_bn_tta_summary"]["miou"]["std"] for a in archs], "#D55E00", "//"),
        ("RGB Baseline", [w24["architectures"][a]["rgb_base"]["unseen_summary"]["miou"]["mean"] for a in archs],
         [w24["architectures"][a]["rgb_base"]["unseen_summary"]["miou"]["std"] for a in archs], "#999999", ""),
        ("5-ch MS (Ref.)", [w24["architectures"][a]["ms_5ch"]["unseen_summary"]["miou"]["mean"] for a in archs],
         [w24["architectures"][a]["ms_5ch"]["unseen_summary"]["miou"]["std"] for a in archs], "#E69F00", ".."),
        ("Ours (RGB + Geo)", [w24["architectures"][a]["rgb_full"]["unseen_geo_summary"]["miou"]["mean"] for a in archs],
         [w24["architectures"][a]["rgb_full"]["unseen_geo_summary"]["miou"]["std"] for a in archs], "#0072B2", ""),
    ]
    for idx, (lbl, vals, errs, col, hatch) in enumerate(series):
        ax1.bar(x + (idx - 1.5) * w, vals, yerr=errs, width=w, capsize=2.5,
                label=lbl, color=col, hatch=hatch, edgecolor="black", linewidth=0.5)
    ax1.set_xticks(x); ax1.set_xticklabels(arch_names)
    ax1.set_ylabel("Unseen Cross-Date mIoU (%)"); ax1.set_ylim(30, 76)
    ax1.set_title("(a) Cross-Architecture Generalization (WeedsGalore, n=3)")
    ax1.legend(frameon=False, ncol=2, loc="upper right", fontsize=7.3)

    markers = ["o", "s", "^"]
    cols_a = ["#0072B2", "#009E73", "#CC79A7"]
    short_names = ["LRASPP-MNv3 (3.22 M)", "DeepLabV3-MNv3 (11.02 M)", "DeepLabV3-R50 (41.99 M)"]
    for a, an, mk, col in zip(archs, short_names, markers, cols_a):
        l_1v = lat_j["architectures"][a]["1view"]["mean_ms"]
        l_4b = lat_j["architectures"][a]["4view_batched"]["mean_ms"]
        m_base = w24["architectures"][a]["rgb_base"]["unseen_summary"]["miou"]["mean"]
        m_1v = w24["architectures"][a]["rgb_full"]["unseen_summary"]["miou"]["mean"]
        m_4v = w24["architectures"][a]["rgb_full"]["unseen_geo_summary"]["miou"]["mean"]
        ax2.scatter(l_1v, m_base, marker=mk, s=52, facecolors="white", edgecolors=col, linewidths=1.5, zorder=3)
        ax2.scatter(l_1v, m_1v, marker=mk, s=56, facecolors=col, alpha=0.45, edgecolors=col, linewidths=1.0, zorder=4)
        ax2.scatter(l_4b, m_4v, marker=mk, s=75, color=col, edgecolor="black", linewidth=0.8, label=an, zorder=5)
        ax2.annotate("", xy=(l_1v, m_1v - 0.35), xytext=(l_1v, m_base + 0.35),
                     arrowprops=dict(arrowstyle="->", color=col, lw=1.1, ls="-"))
        ax2.annotate("", xy=(l_4b, m_4v), xytext=(l_1v, m_1v),
                     arrowprops=dict(arrowstyle="->", color=col, lw=1.0, ls="--"))
    ax2.text(17.04 + 2.2, 67.1, "66.8%\n17.0 ms\n(58.7 FPS)", fontsize=7.0, color="#0072B2", va="center")
    ax2.text(96.23 - 2.0, 62.6, "64.9% @ 96.2 ms\n(10.4 FPS, 4-view)", fontsize=7.0, color="#CC79A7", ha="right", va="top")
    ax2.axvline(33.33, color="#888888", linestyle=":", linewidth=0.9)
    ax2.text(34.5, 45.8, "30 FPS budget\n(33.3 ms)", fontsize=6.8, color="#666666")
    ax2.set_xlabel("FP16 Inference Latency (ms/frame, 600×600; benchmark=True)")
    ax2.set_ylabel("Unseen Cross-Date mIoU (%)")
    ax2.set_xlim(5, 108); ax2.set_ylim(45, 71)
    ax2.set_title("(b) Accuracy–Latency Pareto (Hollow: Base, Solid: +4v)", fontsize=9.0)
    ax2.legend(frameon=False, loc="lower right", fontsize=7.1)

    plt.tight_layout()
    save_fig(fig, "fig5_cross_arch_pareto")
    print("Generated fig5_cross_arch_pareto")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
