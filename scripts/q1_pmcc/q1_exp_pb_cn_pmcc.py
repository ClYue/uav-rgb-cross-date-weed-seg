#!/usr/bin/env python3
"""5-Seed PhenoBench ConvNeXt-Tiny-FPN + PM-CC Verification (35 epochs, unified seeds)."""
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
import q1_exp_pb_5seed as pb5
import q1_exp_pmcc_ab as pmcc

OUT_PATH = Path(os.environ.get("Q1_RUN_DIR", "/data/runs/uav_cmkd_tta_q1")) / "q1_pb_cn_pmcc_5seed.json"
SEEDS_5 = [42, 123, 2026, 7, 99]


def main():
    t0 = time.time()
    device = "cuda"
    by_pb = pb5.list_pb_by_date(pb5.PB_ROOT)
    early_pb = list(by_pb["05-15"])
    q1m.seed_everything(42); random.shuffle(early_pb)
    nv = int(round(len(early_pb) * 0.2))
    tr_pb, va_pb = early_pb[nv:], early_pb[:nv]
    tr_c = pb5.preload_pb_cache(pb5.PB_ROOT, tr_pb)
    va_c = pb5.preload_pb_cache(pb5.PB_ROOT, va_pb)
    d26_c = pb5.preload_pb_cache(pb5.PB_ROOT, by_pb["05-26"])
    d05_c = pb5.preload_pb_cache(pb5.PB_ROOT, by_pb["06-05"])
    pi_pb = sum(int((lbl > 0).sum()) for _, lbl, _ in tr_c) / sum(lbl.size for _, lbl, _ in tr_c)

    va_ld = DataLoader(pb5.CachedPBDataset(va_c, False), batch_size=4, shuffle=False)
    un_ld = DataLoader(pb5.CachedPBDataset(d26_c + d05_c, False), batch_size=4, shuffle=False)
    d26_ld = DataLoader(pb5.CachedPBDataset(d26_c, False), batch_size=4, shuffle=False)
    d05_ld = DataLoader(pb5.CachedPBDataset(d05_c, False), batch_size=4, shuffle=False)

    data = json.loads(OUT_PATH.read_text(encoding="utf-8")) if OUT_PATH.exists() else {"seeds": SEEDS_5, "runs": []}
    done = {r["seed"]: r for r in data["runs"]}
    runs = []
    for s in SEEDS_5:
        if s in done:
            runs.append(done[s]); continue
        ts = time.time()
        q1m.seed_everything(s)
        tr_ds = pmcc.PMCCDataset(tr_c, pi_pb, 512, True)
        tr_ld = DataLoader(tr_ds, batch_size=4, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
        model = q1m.build_model("convnext_tiny_fpn", in_bands=3, num_classes=3).to(device)
        ce_w = torch.tensor([0.5, 2.0, 3.0], device=device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=35)
        scaler = torch.amp.GradScaler("cuda")
        best_miou, best_state = -1.0, None
        for ep in range(35):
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
            if (ep + 1) % 5 == 0 or ep == 34:
                m = q1m.evaluate(model, va_ld, device)
                if m["miou"] > best_miou:
                    best_miou = m["miou"]
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_state)
        m1v, pm1v, _ = pb5.eval_pb_detailed(model, un_ld, device, geo_tta=False)
        m4v, pm4v, t4v = pb5.eval_pb_detailed(model, un_ld, device, geo_tta=True)
        r = {
            "seed": s, "best_val_miou": best_miou,
            "unseen": m1v, "unseen_geo": m4v,
            "d26_geo": q1m.evaluate(model, d26_ld, device, geo_tta=True),
            "d05_geo": q1m.evaluate(model, d05_ld, device, geo_tta=True),
            "pm_4v": pm4v, "tile_mious_4v": t4v,
        }
        runs.append(r)
        data["runs"] = runs
        data["unseen"] = pmcc.summarize(runs, "unseen")
        data["unseen_geo"] = pmcc.summarize(runs, "unseen_geo")
        data["d05_geo"] = pmcc.summarize(runs, "d05_geo")
        OUT_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
        om = pm4v["025m_tau10e3"]["weed_omission_rate_pct"]
        print(f"  [pb_cn_pmcc s={s:<4}] 1v={m1v['miou']:5.2f} (W={m1v['weed_iou']:5.2f}) | "
              f"4v={m4v['miou']:5.2f} (W={m4v['weed_iou']:5.2f}) | d05_4v={r['d05_geo']['miou']:5.2f} | "
              f"Om={om:.2f}% ({time.time()-ts:.0f}s)", flush=True)

    u = data["unseen_geo"]["miou"]; uw = data["unseen_geo"]["weed_iou"]
    data["elapsed_sec"] = round(time.time() - t0, 1)
    OUT_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"==> pb_cn_pmcc (n=5): 4v={u['mean']:.2f}±{u['sd']:.2f} (Weed={uw['mean']:.2f}±{uw['sd']:.2f}) in {data['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
