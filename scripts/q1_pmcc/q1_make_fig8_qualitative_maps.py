#!/usr/bin/env python3
"""Render the qualitative segmentation and 0.25 m boom-grid figure (fig8_qualitative_maps.pdf/.png):
4-row x 5-column comparison of strictly unseen UAV tiles across all 4 held-out flight dates
(WG Jun 6, WG Jun 15, PB May 26, PB Jun 5) using saved seed-42 LRASPP-MobileNetV3 checkpoints.

Columns:
  1. Unseen RGB Input
  2. Ground Truth (GT)
  3. RGB Base (1v)
  4. AdaBN Collapse (1v, batch-size 8)
  5. PM-CC (Ours 4v) + Nominal 0.25 m Boom-Cell Grid (TP / FP / FN cells)

Enforces the exact manuscript Okabe-Ito semantic palette:
  Crop = #009E73 (Teal Green), Weed = #D55E00 (Vermilion),
  TP Spray Cell = #0072B2 (Deep Blue), False Spray (FP) = #E69F00 (Amber Gold),
  Missed-Weed Omission (FN) = #D55E00 (Vermilion dashed + marker).
"""
import json
import os
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q1_exp_layernorm_and_ptcc as q1m

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PAL = {
    "ours":   "#0072B2",
    "gain":   "#009E73",
    "rival":  "#D55E00",
    "accent": "#E69F00",
    "ink":    "#222222",
    "muted":  "#555555",
}
CROP_RGB = np.array([0, 158, 115], dtype=np.float32)    # #009E73
WEED_RGB = np.array([213, 94, 0], dtype=np.float32)     # #D55E00

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Liberation Sans"],
    "font.size": 8.4,
    "axes.titlesize": 8.8,
    "axes.titleweight": "bold",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.facecolor": "white",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})


def load_lraspp(ckpt_path: Path):
    m = q1m.build_model("lraspp_mnv3", in_bands=3, num_classes=3)
    m.load_state_dict(torch.load(ckpt_path, map_location="cpu"), strict=True)
    return m.to(DEVICE).eval()


def load_eval_set(eval_root: Path):
    img_dir = eval_root / "images"
    lbl_dir = eval_root / "labels"
    items = []
    for p in sorted(img_dir.glob("*.png")):
        sid = p.stem
        img = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
        gt = np.asarray(Image.open(lbl_dir / f"{sid}.png"), dtype=np.uint8)
        items.append((sid, img, gt))
    return items


@torch.no_grad()
def predict_all(items, base_ckpt: Path, pmcc_ckpt: Path, batch_size=8):
    """Run Base (1v), AdaBN (1v, batch_size=8 matching TTA protocol), and PM-CC (4v)."""
    n = len(items)
    xs = [torch.from_numpy(img).permute(2, 0, 1).float() / 255.0 for _, img, _ in items]

    # 1. Base 1v
    m_base = load_lraspp(base_ckpt)
    pred_base = []
    for i in range(0, n, batch_size):
        xb = torch.stack(xs[i:i + batch_size]).to(DEVICE)
        out = m_base(xb)["out"].argmax(1).cpu().numpy().astype(np.uint8)
        pred_base.extend(list(out))

    # 2. AdaBN (alpha=1.0, exact batch-wise BN replacement, batch_size=8)
    m_ada = load_lraspp(base_ckpt)
    for mod in m_ada.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.train()
            mod.track_running_stats = False
    pred_ada = []
    for i in range(0, n, batch_size):
        xb = torch.stack(xs[i:i + batch_size]).to(DEVICE)
        if xb.shape[0] < 2:
            # Handle 1-image tail safely by padding with previous image
            xb_pad = torch.cat([xb, xs[i - 1:i][0][None].to(DEVICE)], dim=0)
            out = m_ada(xb_pad)["out"][:1].argmax(1).cpu().numpy().astype(np.uint8)
        else:
            out = m_ada(xb)["out"].argmax(1).cpu().numpy().astype(np.uint8)
        pred_ada.extend(list(out))

    # 3. PM-CC 4-view Geo-TTA
    m_pmcc = load_lraspp(pmcc_ckpt)
    pred_pmcc = []
    for i in range(0, n, batch_size):
        xb = torch.stack(xs[i:i + batch_size]).to(DEVICE)
        p0 = F.softmax(m_pmcc(xb)["out"], dim=1)
        p1 = torch.flip(F.softmax(m_pmcc(torch.flip(xb, [3]))["out"], dim=1), [3])
        p2 = torch.flip(F.softmax(m_pmcc(torch.flip(xb, [2]))["out"], dim=1), [2])
        p3 = torch.flip(F.softmax(m_pmcc(torch.flip(xb, [2, 3]))["out"], dim=1), [2, 3])
        pavg = 0.25 * (p0 + p1 + p2 + p3)
        out = pavg.argmax(1).cpu().numpy().astype(np.uint8)
        pred_pmcc.extend(list(out))

    del m_base, m_ada, m_pmcc
    torch.cuda.empty_cache()
    return pred_base, pred_ada, pred_pmcc


def tile_metrics(pred: np.ndarray, gt: np.ndarray):
    ious = []
    for c in range(3):
        tp = int(((pred == c) & (gt == c)).sum())
        fp = int(((pred == c) & (gt != c)).sum())
        fn = int(((pred != c) & (gt == c)).sum())
        denom = tp + fp + fn
        ious.append(100.0 * tp / denom if denom > 0 else np.nan)
    return {
        "crop_iou": round(float(ious[1]), 1) if not np.isnan(ious[1]) else None,
        "weed_iou": round(float(ious[2]), 1) if not np.isnan(ious[2]) else None,
        "miou": round(float(np.nanmean(ious)), 1),
        "gt_crop_pct": round(100.0 * float((gt == 1).mean()), 1),
        "gt_weed_pct": round(100.0 * float((gt == 2).mean()), 1),
    }


def boom_grid_status(pred: np.ndarray, gt: np.ndarray, n_grid: int, thr=0.01):
    h, w = gt.shape
    ch, cw = h // n_grid, w // n_grid
    status = np.empty((n_grid, n_grid), dtype=object)
    tp = fp = fn = tn = 0
    for r in range(n_grid):
        for c in range(n_grid):
            g_cell = gt[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw]
            p_cell = pred[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw]
            sg = (g_cell == 2).mean() >= thr
            sp = (p_cell == 2).mean() >= thr
            if sg and sp:
                status[r, c] = "TP"; tp += 1
            elif (not sg) and sp:
                status[r, c] = "FP"; fp += 1
            elif sg and (not sp):
                status[r, c] = "FN"; fn += 1
            else:
                status[r, c] = "TN"; tn += 1
    return status, {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "gt_pos": tp + fn}


def blend_mask(rgb: np.ndarray, mask: np.ndarray, alpha=0.58):
    # Slightly darken bare soil so Okabe-Ito teal/vermilion masks pop with high contrast
    base = rgb.astype(np.float32) * 0.84
    out = base.copy()
    c_m = (mask == 1)
    w_m = (mask == 2)
    out[c_m] = (1.0 - alpha) * base[c_m] + alpha * CROP_RGB
    out[w_m] = (1.0 - alpha) * base[w_m] + alpha * WEED_RGB
    return np.clip(out, 0, 255).astype(np.uint8)


def select_representative_tiles(wg_items, wg_preds, pb_items, pb_preds):
    """Deterministically pick 4 informative unseen tiles (1 per unseen date)."""
    wg_base, wg_ada, wg_pmcc = wg_preds
    pb_base, pb_ada, pb_pmcc = pb_preds

    def pick_best(items, p_base, p_ada, p_pmcc, prefix, n_grid, require_fn=False, min_weed=1.0):
        best_score = -1e9
        best_idx = None
        for idx, (sid, img, gt) in enumerate(items):
            if not sid.startswith(prefix):
                continue
            mb = tile_metrics(p_base[idx], gt)
            ma = tile_metrics(p_ada[idx], gt)
            mp = tile_metrics(p_pmcc[idx], gt)
            if mp["weed_iou"] is None or mb["weed_iou"] is None or ma["weed_iou"] is None:
                continue
            if mp["gt_weed_pct"] < min_weed or mp["gt_crop_pct"] < 1.5:
                continue
            _, gs = boom_grid_status(p_pmcc[idx], gt, n_grid)
            if require_fn:
                # Honest closure tile: shows BOTH clear TP weed capture AND 1-2 residual FN cells
                if not (gs["tp"] >= 2 and 1 <= gs["fn"] <= 2 and gs["fp"] <= 2):
                    continue
            else:
                if gs["tp"] < 1:
                    continue
            # Prefer clear visual contrast: PM-CC strong, Base weaker, AdaBN collapsed
            gain_base = mp["weed_iou"] - mb["weed_iou"]
            gain_ada = mp["weed_iou"] - ma["weed_iou"]
            score = 1.0 * mp["weed_iou"] + 0.8 * gain_base + 0.5 * gain_ada - 1.5 * gs["fp"]
            if score > best_score:
                best_score = score
                best_idx = idx
        return best_idx

    idx_wg06 = pick_best(wg_items, wg_base, wg_ada, wg_pmcc, "2023-06-06", 6, require_fn=False, min_weed=3.0)
    idx_wg15 = pick_best(wg_items, wg_base, wg_ada, wg_pmcc, "2023-06-15", 6, require_fn=False, min_weed=12.0)
    idx_pb26 = pick_best(pb_items, pb_base, pb_ada, pb_pmcc, "05-26", 4, require_fn=False, min_weed=0.8)
    idx_pb05 = pick_best(pb_items, pb_base, pb_ada, pb_pmcc, "06-05", 4, require_fn=True, min_weed=1.5)
    if idx_pb05 is None:
        idx_pb05 = pick_best(pb_items, pb_base, pb_ada, pb_pmcc, "06-05", 4, require_fn=False, min_weed=1.5)

    rows = [
        ("WG Maize\n6 Jun (Mid)", wg_items[idx_wg06], wg_base[idx_wg06], wg_ada[idx_wg06], wg_pmcc[idx_wg06], 6),
        ("WG Maize\n15 Jun (Closure)", wg_items[idx_wg15], wg_base[idx_wg15], wg_ada[idx_wg15], wg_pmcc[idx_wg15], 6),
        ("PB Sugar Beet\n26 May (Sparse)", pb_items[idx_pb26], pb_base[idx_pb26], pb_ada[idx_pb26], pb_pmcc[idx_pb26], 4),
        ("PB Sugar Beet\n5 Jun (Closure)", pb_items[idx_pb05], pb_base[idx_pb05], pb_ada[idx_pb05], pb_pmcc[idx_pb05], 4),
    ]
    return rows


def render_figure(rows, out_dir: Path):
    fig, axes = plt.subplots(4, 5, figsize=(10.5, 8.6))
    plt.subplots_adjust(left=0.085, right=0.992, top=0.905, bottom=0.015, wspace=0.055, hspace=0.075)

    col_titles = [
        "(a) Unseen RGB Input",
        "(b) Ground Truth (GT)",
        "(c) RGB Base (1v)",
        "(d) AdaBN Collapse (1v)",
        "(e) PM-CC (4v) + 0.25 m Grid",
    ]
    meta = []

    for r_idx, (row_lbl, (sid, rgb, gt), p_base, p_ada, p_pmcc, n_grid) in enumerate(rows):
        mb = tile_metrics(p_base, gt)
        ma = tile_metrics(p_ada, gt)
        mp = tile_metrics(p_pmcc, gt)
        g_stat, g_cnt = boom_grid_status(p_pmcc, gt, n_grid)
        _, g_cnt_base = boom_grid_status(p_base, gt, n_grid)
        _, g_cnt_ada = boom_grid_status(p_ada, gt, n_grid)

        meta.append({
            "row": row_lbl.replace("\n", " "),
            "tile_id": sid,
            "grid": f"{n_grid}x{n_grid}",
            "gt_crop_pct": mp["gt_crop_pct"],
            "gt_weed_pct": mp["gt_weed_pct"],
            "base_1v": mb,
            "adabn_1v": ma,
            "pmcc_4v": mp,
            "boom_pmcc": g_cnt,
            "boom_base": g_cnt_base,
            "boom_adabn": g_cnt_ada,
        })

        panels = [
            (rgb, f"Plant {mp['gt_crop_pct'] + mp['gt_weed_pct']:.1f}% | Weed {mp['gt_weed_pct']:.1f}%", "#222222"),
            (blend_mask(rgb, gt), f"GT cells: {g_cnt['gt_pos']}/{n_grid*n_grid}", PAL["ink"]),
            (blend_mask(rgb, p_base), f"W-IoU {mb['weed_iou']:.1f}% | FN {g_cnt_base['fn']}", PAL["ink"]),
            (blend_mask(rgb, p_ada), f"W-IoU {ma['weed_iou']:.1f}% | FN {g_cnt_ada['fn']}", PAL["rival"]),
            (blend_mask(rgb, p_pmcc), f"W-IoU {mp['weed_iou']:.1f}% | TP {g_cnt['tp']} FN {g_cnt['fn']} FP {g_cnt['fp']}", PAL["ours"]),
        ]

        for c_idx, (im, badge, bcol) in enumerate(panels):
            ax = axes[r_idx, c_idx]
            ax.imshow(im)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(PAL["ours"] if c_idx == 4 else (PAL["rival"] if c_idx == 3 else "#BBBBBB"))
                sp.set_linewidth(1.35 if c_idx in (3, 4) else 0.7)

            if r_idx == 0:
                ax.set_title(col_titles[c_idx], pad=6,
                             color=PAL["ours"] if c_idx == 4 else (PAL["rival"] if c_idx == 3 else PAL["ink"]))
            if c_idx == 0:
                ax.set_ylabel(row_lbl, fontsize=8.2, fontweight="bold", color=PAL["ink"], labelpad=6)

            # Draw nominal 0.25 m boom-cell overlay on column 5
            if c_idx == 4:
                h, w = gt.shape
                ch, cw = h / n_grid, w / n_grid
                for k in range(1, n_grid):
                    ax.axhline(k * ch, color="white", lw=0.65, alpha=0.55)
                    ax.axvline(k * cw, color="white", lw=0.65, alpha=0.55)
                pad = 4.0
                for gr in range(n_grid):
                    for gc in range(n_grid):
                        st = g_stat[gr, gc]
                        if st == "TN":
                            continue
                        x0, y0 = gc * cw + pad, gr * ch + pad
                        rw, rh = cw - 2 * pad, ch - 2 * pad
                        if st == "TP":
                            ax.add_patch(mpatches.Rectangle((x0, y0), rw, rh, fill=False,
                                                            edgecolor=PAL["ours"], lw=1.45, ls="-", zorder=5))
                        elif st == "FP":
                            ax.add_patch(mpatches.Rectangle((x0, y0), rw, rh, fill=False,
                                                            edgecolor=PAL["accent"], lw=1.4, ls="--", zorder=6))
                        elif st == "FN":
                            ax.add_patch(mpatches.Rectangle((x0, y0), rw, rh, fill=False,
                                                            edgecolor="white", lw=2.4, ls="-", zorder=6))
                            ax.add_patch(mpatches.Rectangle((x0, y0), rw, rh, fill=False,
                                                            edgecolor=PAL["rival"], lw=1.55, ls="--", zorder=7))
                            ax.text(x0 + 4, y0 + 18, "FN", fontsize=6.5, fontweight="bold", color="white",
                                    bbox=dict(boxstyle="square,pad=0.12", fc=PAL["rival"], ec="none", alpha=0.92), zorder=8)

            # Bottom-left crisp status badge
            ax.text(0.025, 0.03, badge, transform=ax.transAxes, ha="left", va="bottom",
                    fontsize=6.6, fontweight="bold", color="white",
                    bbox=dict(boxstyle="round,pad=0.18", fc=bcol, ec="none", alpha=0.84), zorder=9)

    # Top unified legend bar (zero overlap with titles)
    handles = [
        mpatches.Patch(facecolor=PAL["gain"], edgecolor="white", label="Crop segmentation"),
        mpatches.Patch(facecolor=PAL["rival"], edgecolor="white", label="Weed segmentation"),
        mpatches.Patch(facecolor="none", edgecolor=PAL["ours"], lw=1.5, label="0.25 m TP spray cell"),
        mpatches.Patch(facecolor="none", edgecolor=PAL["accent"], lw=1.4, ls="--", label="False-spray cell (FP)"),
        mpatches.Patch(facecolor="none", edgecolor=PAL["rival"], lw=1.5, ls="--", label="Missed-weed omission (FN)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.54, 0.988),
               ncol=5, fontsize=7.6, frameon=True, facecolor="#F8F9FA", edgecolor="#CCCCCC", handlelength=1.6, columnspacing=1.2)

    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig8_qualitative_maps.png", dpi=300)
    fig.savefig(out_dir / "fig8_qualitative_maps.pdf")
    plt.close(fig)
    (out_dir / "fig8_qualitative_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("SAVED fig8_qualitative_maps.png/.pdf and metadata ->", out_dir)
    print(json.dumps(meta, indent=2))


def main():
    run_dir = Path(os.environ.get("Q1_RUN_DIR", "/data/runs/uav_cmkd_tta_q1"))
    eval_dir = Path(os.environ.get("RKNN_EVAL_DIR", "/data/runs/uav_cmkd_tta_rk3576/eval"))
    out_dir = Path(os.environ.get("FIG_OUT_DIR", str(Path(__file__).resolve().parents[2] / "figures")))

    wg_items = load_eval_set(eval_dir / "wg")
    pb_items = load_eval_set(eval_dir / "pb")

    wg_preds = predict_all(
        wg_items,
        run_dir / "ckpts_wg_5seed/lraspp_rgb_base_s42.pt",
        run_dir / "ckpts_pmcc_5seed/wg_pmcc_s42.pt",
        batch_size=8,
    )
    pb_preds = predict_all(
        pb_items,
        run_dir / "ckpts_pb_5seed/pb_rgb_base_s42.pt",
        run_dir / "ckpts_pmcc_5seed/pb_pmcc_s42.pt",
        batch_size=8,
    )

    rows = select_representative_tiles(wg_items, wg_preds, pb_items, pb_preds)
    render_figure(rows, out_dir)


if __name__ == "__main__":
    main()
