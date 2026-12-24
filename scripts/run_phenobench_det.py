"""Deterministic cross-growth-stage validation on PhenoBench (sugar beet, UAV, 2020).

Zero-retuning transfer of the exact WeedsGalore physical-shift decomposition pipeline:
  - Strict zero-date-leakage split:
      Train/Val: 2020-05-15 (earliest 4-leaf stage, 80/20 split, seed=42)
      Test (unseen mid-season): 2020-05-26 (+11 days)
      Test (unseen dense canopy): 2020-06-05 (+21 days)
  - Tile size 600x600 (1.71 mm/px GSD), random crop 512x512 — identical to WeedsGalore.
  - 3-class official mapping: 0->0 (soil), {1,3}->1 (crop), {2,4}->2 (weed).
  - Exact same LRASPP-MobileNetV3-Large, AdamW lr=1e-3, 0.7*CE([0.5,2,3]) + 0.3*Dice,
    FP16 AMP, deterministic cuDNN, 3 seeds (42, 123, 2026), zero hyperparameter retuning.

Outputs: /data/runs/uav_cmkd_tta_phenobench_det/phenobench_results_det.json
"""
import argparse
import copy
import json
import math
import os
import random
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.use_deterministic_algorithms(True, warn_only=True)

import run_w24_full as w24

DATA_ROOT = Path("/data/datasets/uav_cmkd_tta/phenobench")
OUT_DIR = Path("/data/runs/uav_cmkd_tta_phenobench_det")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEEDS = [42, 123, 2026]
TILE_SIZE = 600
CROP_SIZE = 512


def list_phenobench_by_date(root: Path):
    img_dir = root / "images"
    sem_dir = root / "semantics"
    sem_names = {p.name for p in sem_dir.glob("*.png")}
    by_date = {}
    for p in sorted(img_dir.glob("*.png")):
        if p.name in sem_names:
            d = p.name[:5]  # '05-15', '05-26', '06-05'
            by_date.setdefault(d, []).append(p.name)
    return by_date


def preload_cache(root: Path, names, tile_size=TILE_SIZE):
    """Preload and resize to 600x600 as compact uint8 arrays in RAM (~1.1 MB/image)."""
    img_dir = root / "images"
    sem_dir = root / "semantics"
    cache = []
    for name in names:
        im = Image.open(img_dir / name).convert("RGB")
        if im.size != (tile_size, tile_size):
            im = im.resize((tile_size, tile_size), Image.BILINEAR)
        arr_im = np.asarray(im, dtype=np.uint8)  # H, W, 3

        sm = Image.open(sem_dir / name)
        if sm.size != (tile_size, tile_size):
            sm = sm.resize((tile_size, tile_size), Image.NEAREST)
        raw_lbl = np.asarray(sm, dtype=np.uint8)
        # Official PhenoBench 3-class mapping: 0=bg, {1,3}=crop, {2,4}=weed
        lbl = np.zeros_like(raw_lbl, dtype=np.uint8)
        lbl[(raw_lbl == 1) | (raw_lbl == 3)] = 1
        lbl[(raw_lbl == 2) | (raw_lbl == 4)] = 2
        cache.append((arr_im, lbl, name))
    return cache


class CachedPBDataset(Dataset):
    def __init__(self, cache, augment=False, strong_photo=False,
                 use_zoom=False, use_copypaste=False, crop_size=CROP_SIZE):
        self.cache = cache
        self.augment = augment
        self.strong_photo = strong_photo
        self.use_zoom = use_zoom
        self.use_copypaste = use_copypaste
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
        y0 = random.randint(0, H - cs)
        x0 = random.randint(0, W - cs)
        return img[:, y0:y0+cs, x0:x0+cs].copy(), lbl[y0:y0+cs, x0:x0+cs].copy()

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
                img = img[:, :, ::-1].copy()
                lbl = lbl[:, ::-1].copy()
            if random.random() < 0.5:
                img = img[:, ::-1, :].copy()
                lbl = lbl[::-1, :].copy()
            k = random.randint(0, 3)
            if k:
                img = np.rot90(img, k, axes=(1, 2)).copy()
                lbl = np.rot90(lbl, k, axes=(0, 1)).copy()
            if self.strong_photo:
                img = w24.apply_strong_photo(img)
            elif random.random() < 0.5:
                img = np.clip(img * random.uniform(0.85, 1.15), 0.0, 1.0)
        return torch.from_numpy(img), torch.from_numpy(lbl), sid


def paired_t(a, b):
    d = np.array(a, dtype=float) - np.array(b, dtype=float)
    m = float(d.mean())
    sd = float(d.std(ddof=1))
    t = m / (sd / math.sqrt(len(d)) + 1e-12)
    p = 1.0 - abs(t) / math.sqrt(2.0 + t * t)
    ci = 4.302652729911275 * sd / math.sqrt(len(d))
    return {
        "diff": round(m, 2), "sd": round(sd, 2), "t": round(t, 2),
        "p": round(p, 4), "ci95": [round(m - ci, 2), round(m + ci, 2)],
        "cohen_d": round(m / (sd + 1e-12), 2),
    }


def train_and_eval_pb(tr_cache, va_cache, d26_cache, d05_cache,
                      strong_photo=False, use_zoom=False, use_copypaste=False,
                      epochs=35, lr=1e-3, seed=42, device="cuda",
                      eval_geo=False, eval_bn_tta=False):
    w24.seed_everything(seed)
    bs = 8
    tr_ds = CachedPBDataset(tr_cache, augment=True, strong_photo=strong_photo,
                            use_zoom=use_zoom, use_copypaste=use_copypaste)
    va_ds = CachedPBDataset(va_cache, augment=False)
    un_ds = CachedPBDataset(d26_cache + d05_cache, augment=False)
    d26_ds = CachedPBDataset(d26_cache, augment=False)
    d05_ds = CachedPBDataset(d05_cache, augment=False)

    tr_ld = DataLoader(tr_ds, batch_size=bs, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
    va_ld = DataLoader(va_ds, batch_size=bs, shuffle=False, num_workers=0, pin_memory=True)
    un_ld = DataLoader(un_ds, batch_size=bs, shuffle=False, num_workers=0, pin_memory=True)
    d26_ld = DataLoader(d26_ds, batch_size=bs, shuffle=False, num_workers=0, pin_memory=True)
    d05_ld = DataLoader(d05_ds, batch_size=bs, shuffle=False, num_workers=0, pin_memory=True)

    model = w24.build_arch("lraspp_mnv3", in_bands=3, num_classes=3).to(device)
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
                loss = 0.7 * F.cross_entropy(out, y, weight=ce_w) + 0.3 * w24.dice_loss(out, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()
        if (ep + 1) % 5 == 0 or ep == epochs - 1:
            m = w24.evaluate(model, va_ld, device)
            if m["miou"] > best_miou:
                best_miou = m["miou"]
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    res = {
        "seed": seed,
        "best_val_miou": round(best_miou, 2),
        "unseen": w24.evaluate(model, un_ld, device),
        "d26": w24.evaluate(model, d26_ld, device),
        "d05": w24.evaluate(model, d05_ld, device),
    }
    if eval_geo:
        res["unseen_geo"] = w24.evaluate(model, un_ld, device, geo_tta=True)
        res["d26_geo"] = w24.evaluate(model, d26_ld, device, geo_tta=True)
        res["d05_geo"] = w24.evaluate(model, d05_ld, device, geo_tta=True)
    if eval_bn_tta:
        res["unseen_bn_tta"] = w24.evaluate(model, un_ld, device, bn_tta=True)
        res["d26_bn_tta"] = w24.evaluate(model, d26_ld, device, bn_tta=True)
        res["d05_bn_tta"] = w24.evaluate(model, d05_ld, device, bn_tta=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=int, default=35)
    args = ap.parse_args()

    t0 = time.time()
    device = "cuda"
    by_date = list_phenobench_by_date(DATA_ROOT)
    print("PhenoBench per-date counts:", {k: len(v) for k, v in sorted(by_date.items())}, flush=True)
    for d in ("05-15", "05-26", "06-05"):
        assert len(by_date.get(d, [])) > 0, f"Missing date {d}"

    early = list(by_date["05-15"])
    w24.seed_everything(42)
    random.shuffle(early)
    n_val = int(round(len(early) * 0.2))
    tr_ids, va_ids = early[n_val:], early[:n_val]
    te_26 = list(by_date["05-26"])
    te_05 = list(by_date["06-05"])

    assert set(s[:5] for s in tr_ids + va_ids) == {"05-15"}
    assert set(s[:5] for s in te_26 + te_05) == {"05-26", "06-05"}
    assert set(tr_ids + va_ids).isdisjoint(set(te_26 + te_05))

    if args.smoke:
        tr_ids, va_ids, te_26, te_05 = tr_ids[:32], va_ids[:16], te_26[:16], te_05[:16]

    print(f"[split] train={len(tr_ids)} (05-15), val={len(va_ids)} (05-15), "
          f"test_05-26={len(te_26)}, test_06-05={len(te_05)} (unseen total={len(te_26)+len(te_05)})", flush=True)

    print("Preloading 600x600 uint8 cache into RAM...", flush=True)
    t_load = time.time()
    tr_cache = preload_cache(DATA_ROOT, tr_ids)
    va_cache = preload_cache(DATA_ROOT, va_ids)
    d26_cache = preload_cache(DATA_ROOT, te_26)
    d05_cache = preload_cache(DATA_ROOT, te_05)
    print(f"Preloaded {len(tr_cache)+len(va_cache)+len(d26_cache)+len(d05_cache)} images in {time.time()-t_load:.1f}s", flush=True)

    # Report per-date plant pixel fractions (quantifies class-prior shift!)
    def plant_frac(cache):
        tot = sum(lbl.size for _, lbl, _ in cache)
        crop = sum(int((lbl == 1).sum()) for _, lbl, _ in cache)
        weed = sum(int((lbl == 2).sum()) for _, lbl, _ in cache)
        return {"crop_pct": round(100 * crop / tot, 2), "weed_pct": round(100 * weed / tot, 2),
                "plant_pct": round(100 * (crop + weed) / tot, 2)}

    priors = {
        "05-15_train": plant_frac(tr_cache),
        "05-26_mid": plant_frac(d26_cache),
        "06-05_late": plant_frac(d05_cache),
    }
    print("Plant pixel fractions:", priors, flush=True)

    epochs = 2 if args.smoke else args.epochs
    seeds = SEEDS[:1] if args.smoke else SEEDS
    specs = [
        ("rgb_base",       False, False, False, False, True),
        ("rgb_photo",      True,  False, False, False, False),
        ("rgb_photo_zoom", True,  True,  False, False, False),
        ("rgb_full",       True,  True,  True,  True,  False),
    ]

    out = {
        "_meta": {
            "dataset": "PhenoBench (UAV, sugar beet, 2020)",
            "arch": "lraspp_mnv3",
            "tile_size": TILE_SIZE,
            "crop_size": CROP_SIZE,
            "epochs": epochs,
            "seeds": seeds,
            "deterministic": True,
            "smoke": args.smoke,
        },
        "splits": {"train_05_15": len(tr_ids), "val_05_15": len(va_ids),
                   "test_05_26": len(te_26), "test_06_05": len(te_05)},
        "class_priors": priors,
        "configs": {},
    }

    for name, photo, zoom, cp, egeo, ebntta in specs:
        runs = []
        for s in seeds:
            ts = time.time()
            r = train_and_eval_pb(
                tr_cache, va_cache, d26_cache, d05_cache,
                strong_photo=photo, use_zoom=zoom, use_copypaste=cp,
                epochs=epochs, lr=1e-3, seed=s, device=device,
                eval_geo=egeo, eval_bn_tta=ebntta,
            )
            runs.append(r)
            print(f"  [{name:<14}] seed={s:<4} unseen={r['unseen']['miou']:5.2f} "
                  f"(weed={r['unseen']['weed_iou']:5.2f}) | d26={r['d26']['miou']:5.2f} "
                  f"| d05={r['d05']['miou']:5.2f}"
                  + (f" | +Geo={r['unseen_geo']['miou']:5.2f}" if egeo else "")
                  + (f" | +BN={r['unseen_bn_tta']['miou']:5.2f}" if ebntta else "")
                  + f" ({time.time()-ts:.0f}s)", flush=True)

        summary = {
            "runs": runs,
            "unseen_summary": w24.summarize_runs(runs, "unseen"),
            "d26_summary": w24.summarize_runs(runs, "d26"),
            "d05_summary": w24.summarize_runs(runs, "d05"),
        }
        if egeo:
            summary["unseen_geo_summary"] = w24.summarize_runs(runs, "unseen_geo")
            summary["d26_geo_summary"] = w24.summarize_runs(runs, "d26_geo")
            summary["d05_geo_summary"] = w24.summarize_runs(runs, "d05_geo")
        if ebntta:
            summary["unseen_bn_tta_summary"] = w24.summarize_runs(runs, "unseen_bn_tta")
            summary["d26_bn_tta_summary"] = w24.summarize_runs(runs, "d26_bn_tta")
            summary["d05_bn_tta_summary"] = w24.summarize_runs(runs, "d05_bn_tta")
        out["configs"][name] = summary
        (OUT_DIR / "phenobench_results_det.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    if len(seeds) == 3:
        base_v = out["configs"]["rgb_base"]["unseen_summary"]["miou"]["vals"]
        full_v = out["configs"]["rgb_full"]["unseen_summary"]["miou"]["vals"]
        geo_v = out["configs"]["rgb_full"]["unseen_geo_summary"]["miou"]["vals"]
        bn_v = out["configs"]["rgb_base"]["unseen_bn_tta_summary"]["miou"]["vals"]
        out["paired_tests"] = {
            "ours_geo_vs_base": paired_t(geo_v, base_v),
            "ours_1view_vs_base": paired_t(full_v, base_v),
            "geo_vs_full": paired_t(geo_v, full_v),
            "bn_tta_vs_base": paired_t(bn_v, base_v),
        }
        print("\n=== PHENOBENCH PAIRED T-TESTS (df=2) ===", flush=True)
        for k, v in out["paired_tests"].items():
            print(f"  {k:20s}: {v}", flush=True)

    out["elapsed_sec"] = round(time.time() - t0, 1)
    (OUT_DIR / "phenobench_results_det.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nDONE in {out['elapsed_sec']}s -> {OUT_DIR / 'phenobench_results_det.json'}", flush=True)


if __name__ == "__main__":
    main()
