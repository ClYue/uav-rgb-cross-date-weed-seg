#!/usr/bin/env python3
"""Full 5-Seed Deterministic Q1 Benchmark on WeedsGalore (Maize, 5-band MS + RGB).

Covers all CAS Q1 Top statistical, mechanistic, cross-paradigm, and agronomic pillars:
  - Seeds: [42, 123, 2026, 7, 99] (n=5, df=4, exact Student-t CI/p-val + 60-tile paired bootstrap & Wilcoxon).
  - Preloaded in-RAM image cache (zero repeated disk I/O across 5 seeds).
  - Group 'lraspp' (LRASPP-MNv3, 3.22M, BN-CNN):
      rgb_base (+ full 11-method modern TTA family + BN W2 drift + prescription-map + per-tile IoU + saved ckpts),
      ms5_ref (+ Geo-TTA + prescription-map + per-tile IoU + saved ckpts),
      ms5_zoom_cp (fair augmented 5-band MS ceiling + Geo-TTA + prescription-map),
      rgb_photo, rgb_photo_zoom (ablation),
      rgb_full (+ Geo-TTA + BN W2 drift of Ours vs Base + deep_last16 + prescription-map + per-tile IoU + saved ckpts).
  - Group 'deeplab' (DeepLabV3-MNv3, 11.0M, BN-CNN): rgb_base (+ AdaBN), ms5_ref, rgb_full (+ Geo-TTA).
  - Group 'swin' (Swin-T-FPN, 27.8M, LayerNorm ViT): rgb_base (+ Tent-LN), ms5_ref, rgb_full (+ Geo-TTA).
  - Group 'convnext' (ConvNeXt-Tiny-FPN, 28.1M, LayerNorm CNN): rgb_base (+ Tent-LN), ms5_ref, rgb_full (+ Geo-TTA).

Supports incremental resume (skips already-completed config+seed pairs in output JSON).
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.models.segmentation import (
    deeplabv3_mobilenet_v3_large, DeepLabV3_MobileNet_V3_Large_Weights,
)

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.use_deterministic_algorithms(True, warn_only=True)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q1_exp_layernorm_and_ptcc as q1m
import q1_probe_tta_and_drift as probe

WG_ROOT = Path(os.environ.get("WG_ROOT", "/data/datasets/uav_cmkd_tta/weedsgalore-dataset"))
OUT_DIR = Path(os.environ.get("Q1_RUN_DIR", "/data/runs/uav_cmkd_tta_q1"))
CKPT_DIR = OUT_DIR / "ckpts_wg_5seed"
SEEDS_5 = [42, 123, 2026, 7, 99]


def build_arch(arch: str, in_bands=3, num_classes=3):
    if arch == "deeplabv3_mnv3":
        m = deeplabv3_mobilenet_v3_large(weights=DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT)
        m.classifier[4] = nn.Conv2d(256, num_classes, 1)
        if m.aux_classifier is not None:
            m.aux_classifier[4] = nn.Conv2d(10, num_classes, 1)
        if in_bands != 3:
            m.backbone["0"][0] = q1m.adapt_first_conv(m.backbone["0"][0], in_bands)
        return m
    return q1m.build_model(arch, in_bands=in_bands, num_classes=num_classes)


def preload_wg_cache(root: Path, all_ids, in_bands=5):
    chs = ("R", "G", "B", "NIR", "RE") if in_bands == 5 else ("R", "G", "B")
    cache = {}
    for sid in all_ids:
        dd = sid[:10]
        base = root / dd / "images" / sid
        bands = []
        for ch in chs:
            arr = np.asarray(Image.open(f"{base}_{ch}.png"), dtype=np.float32)
            arr = arr / (65535.0 if arr.max() > 255.0 else (255.0 if arr.max() > 1.0 else 1.0))
            bands.append(arr)
        img = np.stack(bands, axis=0)
        lbl = np.asarray(Image.open(root / dd / "semantics" / f"{sid}.png"), dtype=np.int64)
        lbl = np.where(lbl > 1, 2, lbl)
        cache[sid] = (img, lbl)
    return cache


class CachedWGDataset(Dataset):
    def __init__(self, cache_dict, sample_ids, in_bands=3, augment=False,
                 strong_photo=False, use_zoom=False, use_copypaste=False, crop_size=512):
        self.items = [(cache_dict[sid][0][:in_bands], cache_dict[sid][1], sid) for sid in sample_ids]
        self.in_bands = in_bands
        self.augment = augment
        self.strong_photo = strong_photo
        self.use_zoom = use_zoom
        self.use_copypaste = use_copypaste
        self.crop_size = crop_size

    def __len__(self):
        return len(self.items)

    def _zoom_crop(self, img, lbl):
        _, H, W = img.shape
        cs = self.crop_size
        if self.use_zoom:
            scale = random.uniform(0.85, 1.80)
            nh, nw = max(cs, int(round(H * scale))), max(cs, int(round(W * scale)))
            t_img = torch.from_numpy(img).unsqueeze(0)
            t_lbl = torch.from_numpy(lbl).unsqueeze(0).unsqueeze(0).float()
            img = F.interpolate(t_img, size=(nh, nw), mode="bilinear", align_corners=False)[0].numpy()
            lbl = F.interpolate(t_lbl, size=(nh, nw), mode="nearest")[0, 0].long().numpy()
            H, W = nh, nw
        y0 = random.randint(0, H - cs)
        x0 = random.randint(0, W - cs)
        return img[:, y0:y0+cs, x0:x0+cs].copy(), lbl[y0:y0+cs, x0:x0+cs].copy()

    def __getitem__(self, idx):
        img, lbl, sid = self.items[idx]
        img, lbl = img.copy(), lbl.copy()
        if self.augment:
            img, lbl = self._zoom_crop(img, lbl)
            if self.use_copypaste and random.random() < 0.5:
                j = random.randint(0, len(self.items) - 1)
                img2, lbl2, _ = self.items[j]
                img2, lbl2 = self._zoom_crop(img2.copy(), lbl2.copy())
                fg = lbl2 > 0
                img[:, fg] = img2[:, fg]
                lbl[fg] = lbl2[fg]
            if random.random() < 0.5:
                img = img[:, :, ::-1].copy(); lbl = lbl[:, :, ::-1].copy() if lbl.ndim == 3 else lbl[:, ::-1].copy()
            if random.random() < 0.5:
                img = img[:, ::-1, :].copy(); lbl = lbl[::-1, :].copy()
            k = random.randint(0, 3)
            if k:
                img = np.rot90(img, k, axes=(1, 2)).copy()
                lbl = np.rot90(lbl, k, axes=(0, 1)).copy()
            if self.strong_photo and self.in_bands == 3:
                img = q1m.apply_strong_photo(img)
            elif random.random() < 0.5:
                img = np.clip(img * random.uniform(0.85, 1.15), 0.0, 1.0)
        return torch.from_numpy(img), torch.from_numpy(lbl), sid


class TwoTupleLoader:
    def __init__(self, ld): self.ld = ld
    def __iter__(self):
        for x, y, _ in self.ld:
            yield x, y
    def __len__(self): return len(self.ld)


@torch.no_grad()
def predict_all(model, loader, device, geo_tta=False):
    model.eval()
    preds, targets, sids = [], [], []
    for x, y, sid in loader:
        x = x.to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            if not geo_tta:
                probs = F.softmax(model(x)["out"], dim=1)
            else:
                p0 = F.softmax(model(x)["out"], dim=1)
                p1 = torch.flip(F.softmax(model(torch.flip(x, dims=[3]))["out"], dim=1), dims=[3])
                p2 = torch.flip(F.softmax(model(torch.flip(x, dims=[2]))["out"], dim=1), dims=[2])
                p3 = torch.flip(F.softmax(model(torch.flip(x, dims=[2, 3]))["out"], dim=1), dims=[2, 3])
                probs = (p0 + p1 + p2 + p3) * 0.25
        p_np = probs.argmax(dim=1).cpu().numpy()
        y_np = y.numpy()
        for i in range(len(sid)):
            preds.append(p_np[i])
            targets.append(y_np[i])
            sids.append(sid[i])
    return preds, targets, sids


def per_tile_ious(preds, targets):
    out = []
    for p, t in zip(preds, targets):
        m = q1m.compute_metrics([p], [t])
        out.append({"miou": m["miou"], "crop_iou": m["crop_iou"], "weed_iou": m["weed_iou"]})
    return out


def eval_prescription_map_wg(preds, targets, grid_rc=6, tau=0.01):
    """0.25 m sprayer boom cells on 1.5m x 1.5m (600x600) WeedsGalore tiles -> 6x6 cells."""
    # Flatten batched (B, H, W) arrays if passed from eval_alpha_bn
    flat_p, flat_t = [], []
    for p, t in zip(preds, targets):
        if t.ndim == 3:
            for pi, ti in zip(p, t):
                flat_p.append(pi); flat_t.append(ti)
        else:
            flat_p.append(p); flat_t.append(t)
    gt_inf = pred_inf = missed = false_spray = total_cells = 0
    gt_weed_px = captured_weed_px = 0
    for p, t in zip(flat_p, flat_t):
        H, W = t.shape
        ch, cw = H // grid_rc, W // grid_rc
        for r in range(grid_rc):
            for c in range(grid_rc):
                ts = t[r*ch:(r+1)*ch, c*cw:(c+1)*cw]
                ps = p[r*ch:(r+1)*ch, c*cw:(c+1)*cw]
                gw = int((ts == 2).sum())
                pw = int((ps == 2).sum())
                g_pos = (gw / ts.size) >= tau
                p_pos = (pw / ps.size) >= tau
                total_cells += 1
                gt_weed_px += gw
                if g_pos: gt_inf += 1
                if p_pos:
                    pred_inf += 1
                    captured_weed_px += gw
                if g_pos and not p_pos: missed += 1
                if p_pos and not g_pos: false_spray += 1
    return {
        "weed_omission_rate_pct": round(100.0 * missed / max(1, gt_inf), 2),
        "weed_area_capture_pct": round(100.0 * captured_weed_px / max(1, gt_weed_px), 2),
        "pred_sprayed_area_pct": round(100.0 * pred_inf / max(1, total_cells), 2),
        "gt_sprayed_area_pct": round(100.0 * gt_inf / max(1, total_cells), 2),
        "false_spray_cells_pct": round(100.0 * false_spray / max(1, total_cells), 2),
    }


def train_and_eval_one(cache5, tr_ids, va_ids, te_06, te_15,
                       arch, in_bands, strong_photo, use_zoom, use_copypaste,
                       epochs, lr, batch_size, seed, device,
                       run_full_tta=False, run_drift=False, run_pm=False,
                       run_adabn_only=False, run_tent_ln=False, save_ckpt_path=None):
    q1m.seed_everything(seed)
    tr_ds = CachedWGDataset(cache5, tr_ids, in_bands=in_bands, augment=True,
                            strong_photo=strong_photo, use_zoom=use_zoom, use_copypaste=use_copypaste)
    va_ds = CachedWGDataset(cache5, va_ids, in_bands=in_bands, augment=False)
    tr_eval_ds = CachedWGDataset(cache5, tr_ids, in_bands=in_bands, augment=False)
    un_ds = CachedWGDataset(cache5, te_06 + te_15, in_bands=in_bands, augment=False)
    d06_ds = CachedWGDataset(cache5, te_06, in_bands=in_bands, augment=False)
    d15_ds = CachedWGDataset(cache5, te_15, in_bands=in_bands, augment=False)

    tr_ld = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
    va_ld = DataLoader(va_ds, batch_size=batch_size, shuffle=False)
    tr_eval_ld = DataLoader(tr_eval_ds, batch_size=batch_size, shuffle=False)
    un_ld = DataLoader(un_ds, batch_size=batch_size, shuffle=False)
    d06_ld = DataLoader(d06_ds, batch_size=batch_size, shuffle=False)
    d15_ld = DataLoader(d15_ds, batch_size=batch_size, shuffle=False)

    model = build_arch(arch, in_bands=in_bands, num_classes=3).to(device)
    ce_w = torch.tensor([0.5, 2.0, 3.0], device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda")

    best_miou, best_state = -1.0, None
    for ep in range(epochs):
        model.train()
        for x, y, _ in tr_ld:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(x)["out"]
                loss = 0.7 * F.cross_entropy(out, y, weight=ce_w) + 0.3 * q1m.dice_loss(out, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()
        if (ep + 1) % 5 == 0 or ep == epochs - 1:
            m = q1m.evaluate(model, va_ld, device)
            if m["miou"] > best_miou:
                best_miou = m["miou"]
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    if save_ckpt_path is not None:
        torch.save(best_state, save_ckpt_path)

    p1v, t1v, sids = predict_all(model, un_ld, device, geo_tta=False)
    p4v, t4v, _ = predict_all(model, un_ld, device, geo_tta=True)
    res = {
        "seed": seed,
        "best_val_miou": best_miou,
        "unseen": q1m.compute_metrics(p1v, t1v),
        "unseen_geo": q1m.compute_metrics(p4v, t4v),
        "d06": q1m.evaluate(model, d06_ld, device),
        "d15": q1m.evaluate(model, d15_ld, device),
        "d06_geo": q1m.evaluate(model, d06_ld, device, geo_tta=True),
        "d15_geo": q1m.evaluate(model, d15_ld, device, geo_tta=True),
        "per_tile_1v": per_tile_ious(p1v, t1v),
        "per_tile_4v": per_tile_ious(p4v, t4v),
    }

    if run_pm:
        res["pm_025m_1pct_1v"] = eval_prescription_map_wg(p1v, t1v, grid_rc=6, tau=0.01)
        res["pm_025m_1pct_4v"] = eval_prescription_map_wg(p4v, t4v, grid_rc=6, tau=0.01)
        res["pm_050m_1pct_4v"] = eval_prescription_map_wg(p4v, t4v, grid_rc=3, tau=0.01)

    un_ld2 = TwoTupleLoader(un_ld)
    if run_drift:
        res["bn_drift"] = probe.measure_layerwise_bn_drift(
            model,
            {"may_tr": TwoTupleLoader(tr_eval_ld), "jun06": TwoTupleLoader(d06_ld), "jun15": TwoTupleLoader(d15_ld)},
            device
        )

    if run_full_tta:
        n_bn = len(probe.get_bn_layers(model))
        tta = {}
        for a in (0.05, 0.1, 0.2, 0.5, 1.0):
            met, p_a, t_a = probe.eval_alpha_bn(model, un_ld2, device, alpha=a)
            tta[f"alpha_{a}"] = met
            if a == 1.0 and run_pm:
                res["pm_025m_1pct_adabn"] = eval_prescription_map_wg(p_a, t_a, grid_rc=6, tau=0.01)
        tta["shallow_first4"] = probe.eval_alpha_bn(model, un_ld2, device, alpha=1.0, layer_slice=range(4))[0]
        tta["shallow_first8"] = probe.eval_alpha_bn(model, un_ld2, device, alpha=1.0, layer_slice=range(8))[0]
        tta["shallow_first16"] = probe.eval_alpha_bn(model, un_ld2, device, alpha=1.0, layer_slice=range(16))[0]
        tta["deep_last8"] = probe.eval_alpha_bn(model, un_ld2, device, alpha=1.0, layer_slice=range(n_bn - 8, n_bn))[0]
        tta["deep_last16"] = probe.eval_alpha_bn(model, un_ld2, device, alpha=1.0, layer_slice=range(n_bn - 16, n_bn))[0]
        tta["tent_bn"] = probe.eval_tent(model, un_ld2, device, lr=1e-4, use_bn_batch_stats=True)
        tta["tent_frozenbn"] = probe.eval_tent(model, un_ld2, device, lr=1e-4, use_bn_batch_stats=False)
        tta["sar_bn"] = probe.eval_sar(model, un_ld2, device, lr=1e-4, use_bn_batch_stats=True)
        tta["sar_frozenbn"] = probe.eval_sar(model, un_ld2, device, lr=1e-4, use_bn_batch_stats=False)
        tta["note_iabn_k4"] = probe.eval_iabn_note(model, un_ld2, device, k_soft=4.0)
        tta["note_iabn_k1"] = probe.eval_iabn_note(model, un_ld2, device, k_soft=1.0)
        tta["lame_frozenbn"] = probe.eval_lame(model, un_ld2, device)
        res["tta_family"] = tta
    elif run_adabn_only:
        res["adabn"] = probe.eval_alpha_bn(model, un_ld2, device, alpha=1.0)[0]
        n_bn = len(probe.get_bn_layers(model))
        res["deep_last16"] = probe.eval_alpha_bn(model, un_ld2, device, alpha=1.0, layer_slice=range(n_bn - 16, n_bn))[0]

    if run_tent_ln:
        res["tent_ln"] = q1m.eval_tent_ln(model, un_ld, device, lr=1e-4)

    return res


def summarize_metric(runs, key):
    out = {}
    for m in ("miou", "crop_iou", "weed_iou", "bg_iou"):
        vals = [r[key][m] for r in runs]
        mean = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        out[m] = {"mean": round(mean, 2), "sd": round(sd, 2), "vals": vals}
    return out


def _ensure_runtime_dirs():
    for _d in (CKPT_DIR,):
        _d.mkdir(parents=True, exist_ok=True)

def main():
    _ensure_runtime_dirs()
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=["lraspp", "deeplab", "swin", "convnext", "all"], default="lraspp")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS_5)
    ap.add_argument("--out", type=str, default="q1_wg_5seed.json")
    args = ap.parse_args()

    t0 = time.time()
    device = "cuda"
    by_date = q1m.list_wg_by_date(WG_ROOT)
    early_all = by_date["2023-05-25"] + by_date["2023-05-30"]
    q1m.seed_everything(42)
    random.shuffle(early_all)
    tr_ids, va_ids = early_all[:80], early_all[80:]
    te_06, te_15 = by_date["2023-06-06"], by_date["2023-06-15"]
    assert set(s[:10] for s in tr_ids + va_ids).isdisjoint(set(s[:10] for s in te_06 + te_15))

    print("Preloading all 160 5-band WeedsGalore tiles into RAM...", flush=True)
    cache5 = preload_wg_cache(WG_ROOT, tr_ids + va_ids + te_06 + te_15, in_bands=5)

    out_path = OUT_DIR / args.out
    if out_path.exists():
        data = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        data = {"dataset": "WeedsGalore", "seeds": args.seeds, "configs": {}}

    # Spec: (group, tag, arch, bands, sp, zm, cp, ep, lr, bs, full_tta, drift, pm, adabn_only, tent_ln, save_ckpt)
    all_specs = [
        # LRASPP-MNv3 (BN-CNN, 3.22M)
        ("lraspp", "lraspp_rgb_base",    "lraspp_mnv3",       3, False, False, False, 70, 1e-3, 8, True,  True,  True,  False, False, True),
        ("lraspp", "lraspp_ms5_ref",     "lraspp_mnv3",       5, False, False, False, 70, 1e-3, 8, False, False, True,  False, False, True),
        ("lraspp", "lraspp_ms5_zoom_cp", "lraspp_mnv3",       5, False, True,  True,  70, 1e-3, 8, False, False, True,  False, False, False),
        ("lraspp", "lraspp_rgb_photo",   "lraspp_mnv3",       3, True,  False, False, 70, 1e-3, 8, False, False, False, False, False, False),
        ("lraspp", "lraspp_rgb_ph_zoom", "lraspp_mnv3",       3, True,  True,  False, 70, 1e-3, 8, False, False, False, False, False, False),
        ("lraspp", "lraspp_rgb_full",    "lraspp_mnv3",       3, True,  True,  True,  70, 1e-3, 8, False, True,  True,  True,  False, True),
        # DeepLabV3-MNv3 (BN-CNN, 11.0M)
        ("deeplab", "deeplab_rgb_base",  "deeplabv3_mnv3",    3, False, False, False, 70, 1e-3, 8, False, False, False, True,  False, False),
        ("deeplab", "deeplab_ms5_ref",   "deeplabv3_mnv3",    5, False, False, False, 70, 1e-3, 8, False, False, False, False, False, False),
        ("deeplab", "deeplab_rgb_full",  "deeplabv3_mnv3",    3, True,  True,  True,  70, 1e-3, 8, False, False, False, False, False, False),
        # Swin-T-FPN (LayerNorm ViT, 27.8M)
        ("swin", "swin_rgb_base",        "swin_t_fpn",        3, False, False, False, 70, 2e-4, 4, False, False, False, False, True,  False),
        ("swin", "swin_ms5_ref",         "swin_t_fpn",        5, False, False, False, 70, 2e-4, 4, False, False, False, False, False, False),
        ("swin", "swin_rgb_full",        "swin_t_fpn",        3, True,  True,  True,  70, 2e-4, 4, False, False, False, False, False, False),
        # ConvNeXt-Tiny-FPN (LayerNorm CNN, 28.1M)
        ("convnext", "convnext_rgb_base","convnext_tiny_fpn", 3, False, False, False, 70, 2e-4, 4, False, False, False, False, True,  False),
        ("convnext", "convnext_ms5_ref", "convnext_tiny_fpn", 5, False, False, False, 70, 2e-4, 4, False, False, False, False, False, False),
        ("convnext", "convnext_rgb_full","convnext_tiny_fpn", 3, True,  True,  True,  70, 2e-4, 4, False, False, False, False, False, False),
    ]

    for grp, tag, arch, bands, sp, zm, cp, ep, lr, bs, ftta, drft, pm, adabn, tln, sckpt in all_specs:
        if args.group != "all" and grp != args.group:
            continue
        existing = {r["seed"]: r for r in data["configs"].get(tag, {}).get("runs", [])}
        runs = []
        for s in args.seeds:
            if s in existing:
                print(f"  [SKIP] {tag} seed={s} already done (1v={existing[s]['unseen']['miou']})", flush=True)
                runs.append(existing[s])
                continue
            ts = time.time()
            ckpt_p = (CKPT_DIR / f"{tag}_s{s}.pt") if sckpt else None
            r = train_and_eval_one(
                cache5, tr_ids, va_ids, te_06, te_15,
                arch=arch, in_bands=bands, strong_photo=sp, use_zoom=zm, use_copypaste=cp,
                epochs=ep, lr=lr, batch_size=bs, seed=s, device=device,
                run_full_tta=ftta, run_drift=drft, run_pm=pm,
                run_adabn_only=adabn, run_tent_ln=tln, save_ckpt_path=ckpt_p,
            )
            runs.append(r)
            extra = ""
            if "bn_drift" in r:
                d15 = r["bn_drift"]["stages"]["jun15"]
                extra += f" | W2_d15(sh/mid/dp)={d15['shallow_mean_w2']:.2f}/{d15['mid_mean_w2']:.2f}/{d15['deep_mean_w2']:.2f}"
            if "tent_ln" in r:
                extra += f" | TentLN={r['tent_ln']['miou']:5.2f}"
            if "adabn" in r:
                extra += f" | AdaBN={r['adabn']['miou']:5.2f} dp16={r['deep_last16']['miou']:5.2f}"
            print(f"  [{tag:20s}] s={s:<4} 1v={r['unseen']['miou']:5.2f} (W={r['unseen']['weed_iou']:5.2f}) | "
                  f"4v={r['unseen_geo']['miou']:5.2f} (W={r['unseen_geo']['weed_iou']:5.2f}) | "
                  f"d15_4v={r['d15_geo']['miou']:5.2f}{extra} ({time.time()-ts:.0f}s)", flush=True)
            # Incremental save after every single seed
            data["configs"][tag] = {
                "runs": runs,
                "unseen": summarize_metric(runs, "unseen"),
                "unseen_geo": summarize_metric(runs, "unseen_geo"),
                "d06_geo": summarize_metric(runs, "d06_geo"),
                "d15_geo": summarize_metric(runs, "d15_geo"),
            }
            out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

        u = data["configs"][tag]["unseen"]["miou"]
        ug = data["configs"][tag]["unseen_geo"]["miou"]
        wg = data["configs"][tag]["unseen_geo"]["weed_iou"]
        print(f"==> SUMMARY {tag:20s} (n={len(runs)}): 1v={u['mean']:.2f}±{u['sd']:.2f} | "
              f"4v={ug['mean']:.2f}±{ug['sd']:.2f} (Weed={wg['mean']:.2f}±{wg['sd']:.2f})\n", flush=True)

    print(f"GROUP '{args.group}' DONE in {time.time()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
