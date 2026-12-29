#!/usr/bin/env python3
"""Full 5-Seed Deterministic Q1 Benchmark on PhenoBench (Sugar Beet, UAV RGB, 2020).

Strict zero-date-leakage protocol identical to run_phenobench_det.py:
  - Train/Val: 2020-05-15 (4-leaf stage, 80/20 split, seed=42 -> 810 train / 202 val)
  - Unseen Test: 2020-05-26 (mid-season, 577 tiles) + 2020-06-05 (closed canopy, 590 tiles) = 1,167 unseen tiles
  - Seeds: [42, 123, 2026, 7, 99] (n=5)
  - Group 'lraspp' (LRASPP-MNv3, 3.22M, BN-CNN):
      pb_rgb_base (+ full 11-method modern TTA suite + BN W2 drift + prescription-map + per-tile IoU + ckpts),
      pb_rgb_photo, pb_rgb_ph_zoom,
      pb_rgb_full (+ Geo-TTA + BN W2 drift of Ours vs Base + AdaBN + deep_last8 + prescription-map + per-tile IoU + ckpts),
      pb_rgb_weedcrop (optional weed-preserving crop test for 0.17% sparse weeds).
  - Group 'convnext' (ConvNeXt-Tiny-FPN, 28.1M, LayerNorm CNN): pb_cn_base (+ Tent-LN), pb_cn_full (+ Geo-TTA).
  - Group 'swin' (Swin-T-FPN, 27.8M, LayerNorm ViT): pb_swin_base (+ Tent-LN), pb_swin_full (+ Geo-TTA).
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import json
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

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.use_deterministic_algorithms(True, warn_only=True)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q1_exp_layernorm_and_ptcc as q1m
import q1_probe_tta_and_drift as probe

PB_ROOT = Path(os.environ.get("PB_ROOT", "/data/datasets/uav_cmkd_tta/phenobench"))
OUT_DIR = Path(os.environ.get("Q1_RUN_DIR", "/data/runs/uav_cmkd_tta_q1"))
CKPT_DIR = OUT_DIR / "ckpts_pb_5seed"
SEEDS_5 = [42, 123, 2026, 7, 99]
TILE_SIZE = 600
CROP_SIZE = 512


def list_pb_by_date(root: Path):
    img_dir = root / "images"
    sem_dir = root / "semantics"
    sem_names = {p.name for p in sem_dir.glob("*.png")}
    by_date = {}
    for p in sorted(img_dir.glob("*.png")):
        if p.name in sem_names:
            d = p.name[:5]
            by_date.setdefault(d, []).append(p.name)
    return by_date


def preload_pb_cache(root: Path, names, tile_size=TILE_SIZE):
    img_dir = root / "images"
    sem_dir = root / "semantics"
    cache = []
    for name in names:
        im = Image.open(img_dir / name).convert("RGB")
        if im.size != (tile_size, tile_size):
            im = im.resize((tile_size, tile_size), Image.BILINEAR)
        arr_im = np.asarray(im, dtype=np.uint8)
        sm = Image.open(sem_dir / name)
        if sm.size != (tile_size, tile_size):
            sm = sm.resize((tile_size, tile_size), Image.NEAREST)
        raw_lbl = np.asarray(sm, dtype=np.uint8)
        lbl = np.zeros_like(raw_lbl, dtype=np.uint8)
        lbl[(raw_lbl == 1) | (raw_lbl == 3)] = 1
        lbl[(raw_lbl == 2) | (raw_lbl == 4)] = 2
        cache.append((arr_im, lbl, name))
    return cache


class CachedPBDataset(Dataset):
    def __init__(self, cache, augment=False, strong_photo=False,
                 use_zoom=False, use_copypaste=False, preserve_weed=False, crop_size=CROP_SIZE):
        self.cache = cache
        self.augment = augment
        self.strong_photo = strong_photo
        self.use_zoom = use_zoom
        self.use_copypaste = use_copypaste
        self.preserve_weed = preserve_weed
        self.crop_size = crop_size

    def __len__(self):
        return len(self.cache)

    def _to_chw_float(self, arr_u8):
        return np.transpose(arr_u8, (2, 0, 1)).astype(np.float32) / 255.0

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
        has_weed = self.preserve_weed and bool((lbl == 2).any())
        tries = 6 if has_weed else 1
        best = None
        for _ in range(tries):
            y0 = random.randint(0, H - cs)
            x0 = random.randint(0, W - cs)
            sub_l = lbl[y0:y0+cs, x0:x0+cs]
            best = (img[:, y0:y0+cs, x0:x0+cs], sub_l)
            if not has_weed or (sub_l == 2).sum() >= 15:
                break
        return best[0].copy(), best[1].copy()

    def __getitem__(self, idx):
        arr_im, arr_lbl, sid = self.cache[idx]
        img = self._to_chw_float(arr_im)
        lbl = arr_lbl.astype(np.int64)
        if self.augment:
            img, lbl = self._zoom_crop(img, lbl)
            if self.use_copypaste and random.random() < 0.5:
                j = random.randint(0, len(self.cache) - 1)
                im2, lbl2, _ = self.cache[j]
                img2, lbl2 = self._zoom_crop(self._to_chw_float(im2), lbl2.astype(np.int64))
                fg = lbl2 > 0
                img[:, fg] = img2[:, fg]
                lbl[fg] = lbl2[fg]
            if random.random() < 0.5:
                img = img[:, :, ::-1].copy(); lbl = lbl[:, ::-1].copy()
            if random.random() < 0.5:
                img = img[:, ::-1, :].copy(); lbl = lbl[::-1, :].copy()
            k = random.randint(0, 3)
            if k:
                img = np.rot90(img, k, axes=(1, 2)).copy()
                lbl = np.rot90(lbl, k, axes=(0, 1)).copy()
            if self.strong_photo:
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
def eval_pb_detailed(model, loader, device, geo_tta=False):
    """Streaming confusion matrix + prescription map + per-tile stats (RAM-safe for 1,167 tiles)."""
    model.eval()
    cm = np.zeros((3, 3), dtype=np.int64)
    tile_mious = []
    # Prescription map accumulators for 0.25m (4x4 on 1m x 1m tile) and 0.50m (2x2)
    pm_acc = {}
    for gname, grc in (("025m", 4), ("050m", 2)):
        for tau in (0.005, 0.01):
            pm_acc[(gname, tau)] = [0, 0, 0, 0, 0, 0, 0]  # gt_inf, pred_inf, missed, false_sp, tot_c, gt_wpx, cap_wpx

    for x, y, _ in loader:
        x_dev = x.to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            if not geo_tta:
                probs = F.softmax(model(x_dev)["out"], dim=1)
            else:
                p0 = F.softmax(model(x_dev)["out"], dim=1)
                p1 = torch.flip(F.softmax(model(torch.flip(x_dev, dims=[3]))["out"], dim=1), dims=[3])
                p2 = torch.flip(F.softmax(model(torch.flip(x_dev, dims=[2]))["out"], dim=1), dims=[2])
                p3 = torch.flip(F.softmax(model(torch.flip(x_dev, dims=[2, 3]))["out"], dim=1), dims=[2, 3])
                probs = (p0 + p1 + p2 + p3) * 0.25
        p_np = probs.argmax(dim=1).cpu().numpy()
        y_np = y.numpy()
        for p, t in zip(p_np, y_np):
            cmat = np.bincount(3 * t.ravel() + p.ravel(), minlength=9).reshape(3, 3)
            cm += cmat
            # per-tile mIoU (over present classes or standard 3-class)
            t_ious = []
            for c in range(3):
                tp = cmat[c, c]
                denom = cmat[:, c].sum() + cmat[c, :].sum() - tp
                t_ious.append(float(tp) / denom if denom > 0 else 1.0)
            tile_mious.append(round(float(np.mean(t_ious)) * 100, 2))
            H, W = t.shape
            for (gname, tau), acc in pm_acc.items():
                grc = 4 if gname == "025m" else 2
                ch, cw = H // grc, W // grc
                for r in range(grc):
                    for c in range(grc):
                        ts = t[r*ch:(r+1)*ch, c*cw:(c+1)*cw]
                        ps = p[r*ch:(r+1)*ch, c*cw:(c+1)*cw]
                        gw = int((ts == 2).sum())
                        pw = int((ps == 2).sum())
                        gp = (gw / ts.size) >= tau
                        pp = (pw / ps.size) >= tau
                        acc[4] += 1; acc[5] += gw
                        if gp: acc[0] += 1
                        if pp: acc[1] += 1; acc[6] += gw
                        if gp and not pp: acc[2] += 1
                        if pp and not gp: acc[3] += 1

    ious = [float(cm[c, c]) / max(1.0, float(cm[:, c].sum() + cm[c, :].sum() - cm[c, c])) for c in range(3)]
    metrics = {
        "miou": round(float(np.mean(ious)) * 100, 2),
        "crop_iou": round(ious[1] * 100, 2),
        "weed_iou": round(ious[2] * 100, 2),
        "bg_iou": round(ious[0] * 100, 2),
    }
    pm = {}
    for (gname, tau), a in pm_acc.items():
        key = f"{gname}_tau{int(tau*1000)}e3"
        pm[key] = {
            "weed_omission_rate_pct": round(100.0 * a[2] / max(1, a[0]), 2),
            "weed_area_capture_pct": round(100.0 * a[6] / max(1, a[5]), 2),
            "pred_sprayed_area_pct": round(100.0 * a[1] / max(1, a[4]), 2),
            "gt_sprayed_area_pct": round(100.0 * a[0] / max(1, a[4]), 2),
            "false_spray_cells_pct": round(100.0 * a[3] / max(1, a[4]), 2),
        }
    return metrics, pm, tile_mious


def train_and_eval_pb_one(tr_cache, va_cache, d26_cache, d05_cache,
                          arch, strong_photo, use_zoom, use_copypaste, preserve_weed,
                          epochs, lr, batch_size, seed, device,
                          run_full_tta=False, run_drift=False, run_adabn_only=False,
                          run_tent_ln=False, save_ckpt_path=None):
    q1m.seed_everything(seed)
    tr_ds = CachedPBDataset(tr_cache, augment=True, strong_photo=strong_photo,
                            use_zoom=use_zoom, use_copypaste=use_copypaste, preserve_weed=preserve_weed)
    va_ds = CachedPBDataset(va_cache, augment=False)
    tr_eval_ds = CachedPBDataset(tr_cache, augment=False)
    un_ds = CachedPBDataset(d26_cache + d05_cache, augment=False)
    d26_ds = CachedPBDataset(d26_cache, augment=False)
    d05_ds = CachedPBDataset(d05_cache, augment=False)

    tr_ld = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
    va_ld = DataLoader(va_ds, batch_size=batch_size, shuffle=False)
    tr_eval_ld = DataLoader(tr_eval_ds, batch_size=batch_size, shuffle=False)
    un_ld = DataLoader(un_ds, batch_size=batch_size, shuffle=False)
    d26_ld = DataLoader(d26_ds, batch_size=batch_size, shuffle=False)
    d05_ld = DataLoader(d05_ds, batch_size=batch_size, shuffle=False)

    model = q1m.build_model(arch, in_bands=3, num_classes=3).to(device)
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

    m1v, pm1v, tiles1v = eval_pb_detailed(model, un_ld, device, geo_tta=False)
    m4v, pm4v, tiles4v = eval_pb_detailed(model, un_ld, device, geo_tta=True)
    res = {
        "seed": seed,
        "best_val_miou": best_miou,
        "unseen": m1v,
        "unseen_geo": m4v,
        "d26": q1m.evaluate(model, d26_ld, device),
        "d05": q1m.evaluate(model, d05_ld, device),
        "d26_geo": q1m.evaluate(model, d26_ld, device, geo_tta=True),
        "d05_geo": q1m.evaluate(model, d05_ld, device, geo_tta=True),
        "pm_1v": pm1v,
        "pm_4v": pm4v,
        "tile_mious_1v": tiles1v,
        "tile_mious_4v": tiles4v,
    }

    un_ld2 = TwoTupleLoader(un_ld)
    if run_drift:
        res["bn_drift"] = probe.measure_layerwise_bn_drift(
            model,
            {"may15_tr": TwoTupleLoader(tr_eval_ld), "may26": TwoTupleLoader(d26_ld), "jun05": TwoTupleLoader(d05_ld)},
            device
        )

    if run_full_tta:
        n_bn = len(probe.get_bn_layers(model))
        tta = {}
        for a in (0.05, 0.1, 0.2, 0.5, 1.0):
            tta[f"alpha_{a}"] = probe.eval_alpha_bn(model, un_ld2, device, alpha=a)[0]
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
        res["deep_last8"] = probe.eval_alpha_bn(model, un_ld2, device, alpha=1.0, layer_slice=range(n_bn - 8, n_bn))[0]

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
    ap.add_argument("--group", choices=["lraspp", "convnext", "swin", "all"], default="lraspp")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS_5)
    ap.add_argument("--out", type=str, default="q1_pb_5seed.json")
    args = ap.parse_args()

    t0 = time.time()
    device = "cuda"
    by_date = list_pb_by_date(PB_ROOT)
    early = list(by_date["05-15"])
    q1m.seed_everything(42)
    random.shuffle(early)
    n_val = int(round(len(early) * 0.2))
    tr_ids, va_ids = early[n_val:], early[:n_val]
    te_26, te_05 = list(by_date["05-26"]), list(by_date["06-05"])

    print(f"Preloading PhenoBench cache: tr={len(tr_ids)} va={len(va_ids)} d26={len(te_26)} d05={len(te_05)}...", flush=True)
    tr_cache = preload_pb_cache(PB_ROOT, tr_ids)
    va_cache = preload_pb_cache(PB_ROOT, va_ids)
    d26_cache = preload_pb_cache(PB_ROOT, te_26)
    d05_cache = preload_pb_cache(PB_ROOT, te_05)

    out_path = OUT_DIR / args.out
    if out_path.exists():
        data = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        data = {"dataset": "PhenoBench", "seeds": args.seeds, "configs": {}}

    # Spec: (group, tag, arch, sp, zm, cp, pweed, ep, lr, bs, full_tta, drift, adabn_only, tent_ln, save_ckpt)
    all_specs = [
        ("lraspp", "pb_rgb_base",      "lraspp_mnv3",       False, False, False, False, 35, 1e-3, 8, True,  True,  False, False, True),
        ("lraspp", "pb_rgb_photo",     "lraspp_mnv3",       True,  False, False, False, 35, 1e-3, 8, False, False, False, False, False),
        ("lraspp", "pb_rgb_ph_zoom",   "lraspp_mnv3",       True,  True,  False, False, 35, 1e-3, 8, False, False, False, False, False),
        ("lraspp", "pb_rgb_full",      "lraspp_mnv3",       True,  True,  True,  False, 35, 1e-3, 8, False, True,  True,  False, True),
        ("convnext", "pb_cn_base",     "convnext_tiny_fpn", False, False, False, False, 35, 2e-4, 4, False, False, False, True,  False),
        ("convnext", "pb_cn_full",     "convnext_tiny_fpn", True,  True,  True,  False, 35, 2e-4, 4, False, False, False, False, False),
        ("swin", "pb_swin_base",       "swin_t_fpn",        False, False, False, False, 35, 2e-4, 4, False, False, False, True,  False),
        ("swin", "pb_swin_full",       "swin_t_fpn",        True,  True,  True,  False, 35, 2e-4, 4, False, False, False, False, False),
    ]

    for grp, tag, arch, sp, zm, cp, pw, ep, lr, bs, ftta, drft, adabn, tln, sckpt in all_specs:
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
            r = train_and_eval_pb_one(
                tr_cache, va_cache, d26_cache, d05_cache,
                arch=arch, strong_photo=sp, use_zoom=zm, use_copypaste=cp, preserve_weed=pw,
                epochs=ep, lr=lr, batch_size=bs, seed=s, device=device,
                run_full_tta=ftta, run_drift=drft, run_adabn_only=adabn,
                run_tent_ln=tln, save_ckpt_path=ckpt_p,
            )
            runs.append(r)
            extra = ""
            if "bn_drift" in r:
                d05 = r["bn_drift"]["stages"]["jun05"]
                extra += f" | W2_d05(sh/mid/dp)={d05['shallow_mean_w2']:.2f}/{d05['mid_mean_w2']:.2f}/{d05['deep_mean_w2']:.2f}"
            if "tent_ln" in r:
                extra += f" | TentLN={r['tent_ln']['miou']:5.2f} (W={r['tent_ln']['weed_iou']:5.2f})"
            if "adabn" in r:
                extra += f" | AdaBN={r['adabn']['miou']:5.2f} dp8={r['deep_last8']['miou']:5.2f}"
            print(f"  [{tag:16s}] s={s:<4} 1v={r['unseen']['miou']:5.2f} (W={r['unseen']['weed_iou']:5.2f}) | "
                  f"4v={r['unseen_geo']['miou']:5.2f} (W={r['unseen_geo']['weed_iou']:5.2f}) | "
                  f"d05_4v={r['d05_geo']['miou']:5.2f}{extra} ({time.time()-ts:.0f}s)", flush=True)
            data["configs"][tag] = {
                "runs": runs,
                "unseen": summarize_metric(runs, "unseen"),
                "unseen_geo": summarize_metric(runs, "unseen_geo"),
                "d26_geo": summarize_metric(runs, "d26_geo"),
                "d05_geo": summarize_metric(runs, "d05_geo"),
            }
            out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

        u = data["configs"][tag]["unseen"]["miou"]
        ug = data["configs"][tag]["unseen_geo"]["miou"]
        wg = data["configs"][tag]["unseen_geo"]["weed_iou"]
        print(f"==> SUMMARY {tag:16s} (n={len(runs)}): 1v={u['mean']:.2f}±{u['sd']:.2f} | "
              f"4v={ug['mean']:.2f}±{ug['sd']:.2f} (Weed={wg['mean']:.2f}±{wg['sd']:.2f})\n", flush=True)

    print(f"GROUP '{args.group}' DONE in {time.time()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
