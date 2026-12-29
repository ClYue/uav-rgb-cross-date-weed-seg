#!/usr/bin/env python3
"""Cross-Architecture 5-Seed Verification of PM-CC Mainline on WeedsGalore.

Verifies our locked mainline method PM-CC (Foreground- & Rare-Weed-Protected Prior-Matched
Canopy Compositing + 4-view Geo-TTA) across all remaining architectures in the 4-backbone study:
  - DeepLabV3-MNv3 (11.0M, BN-CNN)
  - Swin-T-FPN (27.8M, LayerNorm ViT)
  - ConvNeXt-Tiny-FPN (28.1M, LayerNorm modern CNN)
using the exact unified 5 deterministic seeds [42, 123, 2026, 7, 99] and 70 epochs.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import json
import random
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.use_deterministic_algorithms(True, warn_only=True)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q1_exp_layernorm_and_ptcc as q1m
import q1_exp_wg_5seed as wg5
import q1_exp_pmcc_ab as pmcc

OUT_PATH = Path("/data/runs/uav_cmkd_tta_q1/q1_pmcc_xarch_5seed.json")
SEEDS_5 = [42, 123, 2026, 7, 99]


def train_arch(arch, tr_ds, va_ld, epochs, lr, bs, seed, device="cuda"):
    q1m.seed_everything(seed)
    tr_ld = DataLoader(tr_ds, batch_size=bs, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
    model = wg5.build_arch(arch, in_bands=3, num_classes=3).to(device)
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
    return model, best_miou


def main():
    t0 = time.time()
    device = "cuda"
    by_date = q1m.list_wg_by_date(wg5.WG_ROOT)
    early = by_date["2023-05-25"] + by_date["2023-05-30"]
    q1m.seed_everything(42); random.shuffle(early)
    tr_ids, va_ids = early[:80], early[80:]
    te_06, te_15 = by_date["2023-06-06"], by_date["2023-06-15"]
    cache = wg5.preload_wg_cache(wg5.WG_ROOT, tr_ids + va_ids + te_06 + te_15, in_bands=3)
    pi_wg = sum(int((cache[s][1] > 0).sum()) for s in tr_ids) / sum(cache[s][1].size for s in tr_ids)
    tr_items = [(cache[s][0], cache[s][1], s) for s in tr_ids]

    va_ld = DataLoader(wg5.CachedWGDataset(cache, va_ids, 3, False), batch_size=8, shuffle=False)
    un_ld = DataLoader(wg5.CachedWGDataset(cache, te_06 + te_15, 3, False), batch_size=8, shuffle=False)
    d06_ld = DataLoader(wg5.CachedWGDataset(cache, te_06, 3, False), batch_size=8, shuffle=False)
    d15_ld = DataLoader(wg5.CachedWGDataset(cache, te_15, 3, False), batch_size=8, shuffle=False)

    data = json.loads(OUT_PATH.read_text(encoding="utf-8")) if OUT_PATH.exists() else {"seeds": SEEDS_5, "configs": {}}
    specs = [
        ("deeplab_rgb_pmcc",  "deeplabv3_mnv3",    1e-3, 8),
        ("convnext_rgb_pmcc", "convnext_tiny_fpn", 2e-4, 4),
        ("swin_rgb_pmcc",     "swin_t_fpn",        2e-4, 4),
    ]

    for tag, arch, lr, bs in specs:
        existing = {r["seed"]: r for r in data["configs"].get(tag, {}).get("runs", [])}
        runs = []
        for s in SEEDS_5:
            if s in existing:
                runs.append(existing[s]); continue
            ts = time.time()
            model, bval = train_arch(arch, pmcc.PMCCDataset(tr_items, pi_wg, 512, False), va_ld, 70, lr, bs, s, device)
            p1, t1, _ = wg5.predict_all(model, un_ld, device, geo_tta=False)
            p4, t4, _ = wg5.predict_all(model, un_ld, device, geo_tta=True)
            r = {
                "seed": s, "best_val_miou": bval,
                "unseen": q1m.compute_metrics(p1, t1),
                "unseen_geo": q1m.compute_metrics(p4, t4),
                "d06_geo": q1m.evaluate(model, d06_ld, device, geo_tta=True),
                "d15_geo": q1m.evaluate(model, d15_ld, device, geo_tta=True),
                "per_tile_4v": wg5.per_tile_ious(p4, t4),
            }
            runs.append(r)
            data["configs"][tag] = {
                "runs": runs,
                "unseen": wg5.summarize_metric(runs, "unseen"),
                "unseen_geo": wg5.summarize_metric(runs, "unseen_geo"),
                "d06_geo": wg5.summarize_metric(runs, "d06_geo"),
                "d15_geo": wg5.summarize_metric(runs, "d15_geo"),
            }
            OUT_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
            print(f"  [{tag:18s}] s={s:<4} 1v={r['unseen']['miou']:5.2f} (W={r['unseen']['weed_iou']:5.2f}) | "
                  f"4v={r['unseen_geo']['miou']:5.2f} (W={r['unseen_geo']['weed_iou']:5.2f}) | "
                  f"d15_4v={r['d15_geo']['miou']:5.2f} ({time.time()-ts:.0f}s)", flush=True)
        u = data["configs"][tag]["unseen_geo"]["miou"]
        uw = data["configs"][tag]["unseen_geo"]["weed_iou"]
        print(f"==> SUMMARY {tag:18s} (n=5): 4v={u['mean']:.2f}±{u['sd']:.2f} (Weed={uw['mean']:.2f}±{uw['sd']:.2f})\n", flush=True)

    data["elapsed_sec"] = round(time.time() - t0, 1)
    OUT_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"ALL XARCH PM-CC DONE in {data['elapsed_sec']}s -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
