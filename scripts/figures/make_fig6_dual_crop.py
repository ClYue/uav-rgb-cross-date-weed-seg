"""Render unified 4-row dual-crop qualitative segmentation figure (Fig. 6):
  Rows 1-2: WeedsGalore Maize (6 June, 15 June) -> RGB | GT | RGB Base | 5-ch MS | Ours (Pure RGB)
  Rows 3-4: PhenoBench Sugar Beet (26 May, 5 June) -> RGB | GT | RGB Base | RGB + BN-TTA | Ours (Pure RGB)
"""
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import torch
import torch.nn.functional as F
from torchvision.models.segmentation import lraspp_mobilenet_v3_large

OUT_W24 = Path("/data/runs/uav_cmkd_tta_w24_det")
DATA_WG = Path("/data/datasets/uav_cmkd_tta/weedsgalore-dataset")
PB_QUAL = Path("/data/runs/uav_cmkd_tta_phenobench_det/qualitative")
FIG_OUT = OUT_W24 / "figures"
FIG_OUT.mkdir(parents=True, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def colorize(mask):
    # Colorblind-safe Okabe-Ito palette: Soil=dark grey, Crop=sky blue, Weed=vermilion
    pal = np.array([[40, 40, 40], [86, 180, 233], [213, 94, 0]], dtype=np.uint8)
    return pal[mask]


def load_lraspp(path, bands=3):
    m = lraspp_mobilenet_v3_large(weights=None)
    m.classifier.low_classifier = torch.nn.Conv2d(40, 3, 1)
    m.classifier.high_classifier = torch.nn.Conv2d(128, 3, 1)
    if bands != 3:
        old = m.backbone["0"][0]
        m.backbone["0"][0] = torch.nn.Conv2d(bands, old.out_channels, old.kernel_size,
                                             old.stride, old.padding, bias=(old.bias is not None))
    m.load_state_dict(torch.load(path, map_location=DEV, weights_only=True))
    return m.to(DEV).eval()


def pick_wg_tile(date_str):
    best_sid, best_sc = None, -1
    for f in sorted((DATA_WG / date_str / "semantics").glob("*.png")):
        raw = np.asarray(Image.open(f), dtype=np.int64)
        lbl = np.where(raw > 1, 2, raw)
        sc = min(int((lbl == 1).sum()), int((lbl == 2).sum()))
        if sc > best_sc:
            best_sc, best_sid = sc, f.stem
    return best_sid


def get_wg_rows():
    m_base = load_lraspp(OUT_W24 / "base_lraspp_rgb_s42.pt", 3)
    m_ours = load_lraspp(OUT_W24 / "best_lraspp_rgb_full_s42.pt", 3)
    m_ms5 = load_lraspp(OUT_W24 / "ms5_lraspp_s42.pt", 5)
    rows = []
    with torch.no_grad():
        for d, label in [("2023-06-06", "Maize\n6 June\n(0625)"), ("2023-06-15", "Maize\n15 June\n(0956)")]:
            sid = pick_wg_tile(d)
            base = DATA_WG / d / "images" / sid
            bands = []
            for ch in ("R", "G", "B", "NIR", "RE"):
                arr = np.asarray(Image.open(f"{base}_{ch}.png"), dtype=np.float32)
                arr = arr / (65535.0 if arr.max() > 255.0 else (255.0 if arr.max() > 1.0 else 1.0))
                bands.append(arr)
            x5 = torch.from_numpy(np.stack(bands, axis=0)).unsqueeze(0).to(DEV)
            x3 = x5[:, :3]
            raw = np.asarray(Image.open(DATA_WG / d / "semantics" / f"{sid}.png"), dtype=np.int64)
            gt = np.where(raw > 1, 2, raw)
            p_base = m_base(x3)["out"].argmax(1)[0].cpu().numpy()
            p_ms5 = m_ms5(x5)["out"].argmax(1)[0].cpu().numpy()
            p0 = F.softmax(m_ours(x3)["out"], dim=1)
            p1 = torch.flip(F.softmax(m_ours(torch.flip(x3, [3]))["out"], dim=1), [3])
            p2 = torch.flip(F.softmax(m_ours(torch.flip(x3, [2]))["out"], dim=1), [2])
            p3 = torch.flip(F.softmax(m_ours(torch.flip(x3, [2, 3]))["out"], dim=1), [2, 3])
            p_ours = ((p0 + p1 + p2 + p3) * 0.25).argmax(1)[0].cpu().numpy()
            rgb_vis = np.clip(np.transpose(x3[0].cpu().numpy(), (1, 2, 0)) * 1.4, 0, 1)
            rows.append((label, [rgb_vis, colorize(gt), colorize(p_base), colorize(p_ms5), colorize(p_ours)]))
    return rows


def get_pb_rows():
    rows = []
    for tag, label in [("05-26", "Sugar Beet\n26 May\n(00103)"), ("06-05", "Sugar Beet\n5 June\n(00120)")]:
        z = np.load(PB_QUAL / f"pb_qual_{tag}.npz")
        rows.append((label, [z["rgb"], colorize(z["gt"]), colorize(z["pred_base"]),
                             colorize(z["pred_bn"]), colorize(z["pred_ours"])]))
    return rows


def main():
    wg_rows = get_wg_rows()
    pb_rows = get_pb_rows()

    fig = plt.figure(figsize=(10.2, 8.6))
    # Two clean GridSpec blocks separated by a gap so column 4 title cleanly switches from 5-ch MS to BN-TTA
    gs_top = fig.add_gridspec(2, 5, top=0.955, bottom=0.525, left=0.095, right=0.99, hspace=0.06, wspace=0.05)
    gs_bot = fig.add_gridspec(2, 5, top=0.455, bottom=0.055, left=0.095, right=0.99, hspace=0.06, wspace=0.05)

    top_titles = ["Unseen RGB Input", "Ground Truth", "RGB Baseline", "5-ch MS (Ref.)", "Ours (Pure RGB)"]
    bot_titles = ["Unseen RGB Input", "Ground Truth", "RGB Baseline", "RGB + BN-TTA", "Ours (Pure RGB)"]

    for r_i, (row_lbl, imgs) in enumerate(wg_rows):
        for c_i, im in enumerate(imgs):
            ax = fig.add_subplot(gs_top[r_i, c_i])
            ax.imshow(im)
            ax.set_xticks([]); ax.set_yticks([])
            if r_i == 0:
                ax.set_title(top_titles[c_i], fontsize=8.8, fontweight="bold", pad=4)
            if c_i == 0:
                ax.set_ylabel(row_lbl, fontsize=8.2, fontweight="bold", labelpad=5)

    for r_i, (row_lbl, imgs) in enumerate(pb_rows):
        for c_i, im in enumerate(imgs):
            ax = fig.add_subplot(gs_bot[r_i, c_i])
            ax.imshow(im)
            ax.set_xticks([]); ax.set_yticks([])
            if r_i == 0:
                col = "#A33E00" if c_i == 3 else "#111111"
                ax.set_title(bot_titles[c_i], fontsize=8.8, fontweight="bold", color=col, pad=4)
            if c_i == 0:
                ax.set_ylabel(row_lbl, fontsize=8.2, fontweight="bold", labelpad=5)

    # Panel banners
    fig.text(0.54, 0.985, "(a) WeedsGalore — Maize (2023; 5-band MS reference available)",
             ha="center", va="top", fontsize=9.5, fontweight="bold", color="#004488")
    fig.text(0.54, 0.488, "(b) PhenoBench — Sugar Beet (2020; zero-retuning transfer, illustrating BN-TTA collapse)",
             ha="center", va="top", fontsize=9.5, fontweight="bold", color="#00664B")

    # Shared colorblind-safe legend at bottom
    handles = [
        Patch(facecolor="#282828", edgecolor="black", lw=0.6, label="Background / Soil"),
        Patch(facecolor="#56B4E9", edgecolor="black", lw=0.6, label="Crop (Maize / Sugar Beet)"),
        Patch(facecolor="#D55E00", edgecolor="black", lw=0.6, label="Weed"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.54, 0.005), fontsize=8.6)

    fig.savefig(FIG_OUT / "fig6_qualitative_dual_crop.pdf")
    fig.savefig(FIG_OUT / "fig6_qualitative_dual_crop.png", dpi=300)
    plt.close(fig)
    print("Saved dual-crop Fig. 6 ->", FIG_OUT / "fig6_qualitative_dual_crop.pdf")


if __name__ == "__main__":
    main()
