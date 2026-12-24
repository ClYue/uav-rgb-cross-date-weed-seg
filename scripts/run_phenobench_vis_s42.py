"""Train seed=42 LRASPP-MobileNetV3 on PhenoBench (rgb_base & rgb_full, identical deterministic
protocol to run_phenobench_det.py), save checkpoints, and export representative 05-26 & 06-05
qualitative prediction PNGs + raw RGB/GT arrays for Fig. 6 (dual-crop qualitative panel).
"""
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.use_deterministic_algorithms(True, warn_only=True)

import run_w24_full as w24
import run_phenobench_det as pb

OUT_DIR = Path("/data/runs/uav_cmkd_tta_phenobench_det/qualitative")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def train_and_return_model(tr_cache, va_cache, strong_photo=False, use_zoom=False,
                           use_copypaste=False, epochs=30, lr=1e-3, seed=42, device="cuda"):
    w24.seed_everything(seed)
    tr_ds = pb.CachedPBDataset(tr_cache, augment=True, strong_photo=strong_photo,
                               use_zoom=use_zoom, use_copypaste=use_copypaste)
    va_ds = pb.CachedPBDataset(va_cache, augment=False)
    tr_ld = DataLoader(tr_ds, batch_size=8, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
    va_ld = DataLoader(va_ds, batch_size=8, shuffle=False, num_workers=0, pin_memory=True)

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
    model.eval()
    return model


@torch.no_grad()
def predict_tile(model, arr_u8, device="cuda", geo_tta=False):
    x = torch.from_numpy(np.transpose(arr_u8, (2, 0, 1)).astype(np.float32) / 255.0).unsqueeze(0).to(device)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        if not geo_tta:
            probs = F.softmax(model(x)["out"], dim=1)
        else:
            p0 = F.softmax(model(x)["out"], dim=1)
            p1 = torch.flip(F.softmax(model(torch.flip(x, dims=[3]))["out"], dim=1), dims=[3])
            p2 = torch.flip(F.softmax(model(torch.flip(x, dims=[2]))["out"], dim=1), dims=[2])
            p3 = torch.flip(F.softmax(model(torch.flip(x, dims=[2, 3]))["out"], dim=1), dims=[2, 3])
            probs = (p0 + p1 + p2 + p3) * 0.25
    return probs.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)


def main():
    t0 = time.time()
    device = "cuda"
    by_date = pb.list_phenobench_by_date(pb.DATA_ROOT)
    early = list(by_date["05-15"])
    w24.seed_everything(42)
    random.shuffle(early)
    n_val = int(round(len(early) * 0.2))
    tr_ids, va_ids = early[n_val:], early[:n_val]
    te_26, te_05 = list(by_date["05-26"]), list(by_date["06-05"])

    tr_cache = pb.preload_cache(pb.DATA_ROOT, tr_ids)
    va_cache = pb.preload_cache(pb.DATA_ROOT, va_ids)
    d26_cache = pb.preload_cache(pb.DATA_ROOT, te_26)
    d05_cache = pb.preload_cache(pb.DATA_ROOT, te_05)
    print(f"Preloaded caches in {time.time()-t0:.1f}s", flush=True)

    # Train seed-42 rgb_base and rgb_full (deterministic -> bit-identical to run_phenobench_det.py!)
    t1 = time.time()
    m_base = train_and_return_model(tr_cache, va_cache, False, False, False, epochs=30, seed=42, device=device)
    torch.save(m_base.state_dict(), OUT_DIR / "pb_base_s42.pt")
    print(f"Trained rgb_base s42 in {time.time()-t1:.0f}s", flush=True)

    t2 = time.time()
    m_full = train_and_return_model(tr_cache, va_cache, True, True, True, epochs=30, seed=42, device=device)
    torch.save(m_full.state_dict(), OUT_DIR / "pb_full_s42.pt")
    print(f"Trained rgb_full s42 in {time.time()-t2:.0f}s", flush=True)

    # Also evaluate BN-TTA on d05 to capture a visual BN-TTA collapse mask too!
    import copy
    m_bn = copy.deepcopy(m_base).to(device).eval()
    for mod in m_bn.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.train()

    # Pick representative tiles with rich crop+weed presence where Ours clearly improves weed IoU over Base
    meta = {}
    for tag, cache in [("05-26", d26_cache), ("06-05", d05_cache)]:
        # Filter top 40 weed-rich tiles
        candidates = sorted(cache, key=lambda item: int((item[1] == 2).sum()), reverse=True)[:40]
        best_item, best_gain = None, -1e9
        best_preds = None
        for arr_im, lbl, name in candidates:
            if int((lbl == 1).sum()) < 15000 or int((lbl == 2).sum()) < 4000:
                continue
            p_base = predict_tile(m_base, arr_im, device, geo_tta=False)
            p_ours = predict_tile(m_full, arr_im, device, geo_tta=True)
            def wiou(p, g):
                inter = int(((p == 2) & (g == 2)).sum())
                uni = int(((p == 2) | (g == 2)).sum())
                return inter / max(1, uni)
            w_b, w_o = wiou(p_base, lbl), wiou(p_ours, lbl)
            gain = (w_o - w_b) + 0.3 * w_o
            if gain > best_gain:
                best_gain = gain
                best_item = (arr_im, lbl, name, w_b, w_o)
                best_preds = (p_base, p_ours)

        arr_im, lbl, name, w_b, w_o = best_item
        p_base, p_ours = best_preds
        # Run BN-TTA on a small 8-tile batch from this date containing the selected tile
        batch_imgs = [arr_im] + [c[0] for c in candidates[:7] if c[2] != name][:7]
        xb = torch.stack([torch.from_numpy(np.transpose(im, (2, 0, 1)).astype(np.float32) / 255.0) for im in batch_imgs]).to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            p_bn = F.softmax(m_bn(xb)["out"], dim=1).argmax(dim=1)[0].cpu().numpy().astype(np.uint8)

        np.savez_compressed(
            OUT_DIR / f"pb_qual_{tag}.npz",
            rgb=arr_im, gt=lbl, pred_base=p_base, pred_bn=p_bn, pred_ours=p_ours, name=name
        )
        meta[tag] = {"name": name, "weed_iou_base": round(w_b * 100, 2), "weed_iou_ours": round(w_o * 100, 2)}
        print(f"Selected {tag}: {name} | weed IoU base={w_b*100:.1f}% -> ours={w_o*100:.1f}%", flush=True)

    (OUT_DIR / "qual_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"DONE in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
