#!/usr/bin/env python3
"""Unified 5-Seed A/B Verification of Foreground- & Rare-Weed-Protected Prior-Matched
Canopy Compositing (PM-CC) on BOTH WeedsGalore (70 ep) and PhenoBench (35 ep).

Directly motivated by our 5-seed discovery that naive random zoom + overwrite copy-paste
destabilizes BN-CNNs on ultra-sparse (0.17% weed, 95% soil) PhenoBench tiles (s=99: 55.99%).

Two zero-extra-parameter, zero-inference-cost training rules:
  1. Foreground- & Rare-Weed-Safe Scale Crop (RW-Crop): During random scale zoom s ~ U(0.85, 1.80),
     if the input tile contains weeds (n_w > 0), resample up to 6 crops until >= min(15, n_w)
     weed pixels survive; else if it contains crop (n_fg > 0), ensure >= min(50, n_fg) foreground
     pixels survive — preventing empty bare-soil crops and rare-weed starvation without altering
     natural tile-level class prevalence.
  2. Weed-Protected Prior-Matched Compositing (PM-CC): Sample target canopy prior pi* ~ U(pi_src, 0.45);
     if current foreground pi < pi*, paste AT MOST 1 donor foreground onto non-weed pixels
     (fg = (lbl2 > 0) & (lbl != 2)), so pasted crop leaves never erase existing rare weeds.

Saves full 5-seed metrics, layer-wise BN W2 drift, 0.25m prescription-map stats, per-tile IoU,
and checkpoints (for immediate main-table / RK3576 adoption if A/B passes cleanly on BOTH crops).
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
from torch.utils.data import Dataset, DataLoader

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.use_deterministic_algorithms(True, warn_only=True)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q1_exp_layernorm_and_ptcc as q1m
import q1_probe_tta_and_drift as probe
import q1_exp_wg_5seed as wg5
import q1_exp_pb_5seed as pb5

OUT_DIR = Path(os.environ.get("Q1_RUN_DIR", "/data/runs/uav_cmkd_tta_q1"))
CKPT_DIR = OUT_DIR / "ckpts_pmcc_5seed"
SEEDS_5 = [42, 123, 2026, 7, 99]


class PMCCDataset(Dataset):
    def __init__(self, items, pi_src: float, crop_size=512, is_u8_hwc=False):
        self.items = items
        self.pi_src = float(pi_src)
        self.crop_size = crop_size
        self.is_u8_hwc = is_u8_hwc

    def __len__(self):
        return len(self.items)

    def _unpack(self, idx):
        im, lb, sid = self.items[idx]
        if self.is_u8_hwc:
            img = np.transpose(im, (2, 0, 1)).astype(np.float32) / 255.0
            lbl = lb.astype(np.int64)
        else:
            img = im[:3].copy()
            lbl = lb.copy()
        return img, lbl, sid

    def _rw_zoom_crop(self, img, lbl, protect=True):
        _, H, W = img.shape
        cs = self.crop_size
        scale = random.uniform(0.85, 1.80)
        nh, nw = max(cs, int(round(H * scale))), max(cs, int(round(W * scale)))
        t_img = torch.from_numpy(img).unsqueeze(0)
        t_lbl = torch.from_numpy(lbl).unsqueeze(0).unsqueeze(0).float()
        img = F.interpolate(t_img, size=(nh, nw), mode="bilinear", align_corners=False)[0].numpy()
        lbl = F.interpolate(t_lbl, size=(nh, nw), mode="nearest")[0, 0].long().numpy()
        H, W = nh, nw
        n_w = int((lbl == 2).sum())
        n_fg = int((lbl > 0).sum())
        tries = 6 if (protect and n_fg > 0) else 1
        min_w = min(15, n_w)
        min_fg = min(50, n_fg)
        best = None
        for _ in range(tries):
            y0 = random.randint(0, H - cs)
            x0 = random.randint(0, W - cs)
            sub_l = lbl[y0:y0+cs, x0:x0+cs]
            best = (img[:, y0:y0+cs, x0:x0+cs], sub_l)
            if not protect or n_fg == 0:
                break
            if n_w > 0:
                if int((sub_l == 2).sum()) >= min_w:
                    break
            else:
                if int((sub_l > 0).sum()) >= min_fg:
                    break
        return best[0].copy(), best[1].copy()

    def __getitem__(self, idx):
        img, lbl, sid = self._unpack(idx)
        img, lbl = self._rw_zoom_crop(img, lbl, protect=True)

        # Prior-Matched Canopy Compositing (at most 1 donor, only if below pi*, never overwrite weeds)
        pi_cur = float((lbl > 0).mean())
        pi_star = random.uniform(self.pi_src, 0.45)
        if pi_cur < pi_star:
            j = random.randint(0, len(self.items) - 1)
            img2, lbl2, _ = self._unpack(j)
            img2, lbl2 = self._rw_zoom_crop(img2, lbl2, protect=False)
            fg = (lbl2 > 0) & (lbl != 2)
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
        img = q1m.apply_strong_photo(img)
        return torch.from_numpy(img), torch.from_numpy(lbl), sid


def train_model(tr_ds, va_ld, epochs, seed, device="cuda"):
    q1m.seed_everything(seed)
    tr_ld = DataLoader(tr_ds, batch_size=8, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
    model = q1m.build_model("lraspp_mnv3", in_bands=3, num_classes=3).to(device)
    ce_w = torch.tensor([0.5, 2.0, 3.0], device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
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
    return model, best_miou, best_state


def summarize(runs, key):
    out = {}
    for m in ("miou", "crop_iou", "weed_iou", "bg_iou"):
        vs = [r[key][m] for r in runs]
        out[m] = {"mean": round(float(np.mean(vs)), 2),
                  "sd": round(float(np.std(vs, ddof=1)), 2) if len(vs) > 1 else 0.0,
                  "vals": vs}
    return out


def _ensure_runtime_dirs():
    for _d in (CKPT_DIR,):
        _d.mkdir(parents=True, exist_ok=True)

def main():
    _ensure_runtime_dirs()
    t0 = time.time()
    device = "cuda"
    out_path = OUT_DIR / "q1_pmcc_5seed.json"
    out = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {"seeds": SEEDS_5, "wg_pmcc": [], "pb_pmcc": []}

    # --- 1. WeedsGalore PM-CC (5 seeds, 70 ep) ---
    print("=== [1/2] WeedsGalore PM-CC (5 unified seeds, 70 ep) ===", flush=True)
    by_date = q1m.list_wg_by_date(wg5.WG_ROOT)
    early = by_date["2023-05-25"] + by_date["2023-05-30"]
    q1m.seed_everything(42); random.shuffle(early)
    tr_ids, va_ids = early[:80], early[80:]
    te_06, te_15 = by_date["2023-06-06"], by_date["2023-06-15"]
    cache = wg5.preload_wg_cache(wg5.WG_ROOT, tr_ids + va_ids + te_06 + te_15, in_bands=3)
    pi_wg = sum(int((cache[s][1] > 0).sum()) for s in tr_ids) / sum(cache[s][1].size for s in tr_ids)
    tr_items = [(cache[s][0], cache[s][1], s) for s in tr_ids]
    tr_eval_ld = DataLoader(wg5.CachedWGDataset(cache, tr_ids, 3, False), batch_size=8, shuffle=False)
    va_ld = DataLoader(wg5.CachedWGDataset(cache, va_ids, 3, False), batch_size=8, shuffle=False)
    un_ld = DataLoader(wg5.CachedWGDataset(cache, te_06 + te_15, 3, False), batch_size=8, shuffle=False)
    d06_ld = DataLoader(wg5.CachedWGDataset(cache, te_06, 3, False), batch_size=8, shuffle=False)
    d15_ld = DataLoader(wg5.CachedWGDataset(cache, te_15, 3, False), batch_size=8, shuffle=False)

    done_wg = {r["seed"]: r for r in out.get("wg_pmcc", [])}
    wg_runs = []
    for s in SEEDS_5:
        if s in done_wg:
            wg_runs.append(done_wg[s]); continue
        ts = time.time()
        model, bval, bstate = train_model(PMCCDataset(tr_items, pi_wg, 512, False), va_ld, 70, s, device)
        torch.save(bstate, CKPT_DIR / f"wg_pmcc_s{s}.pt")
        p1, t1, _ = wg5.predict_all(model, un_ld, device, geo_tta=False)
        p4, t4, _ = wg5.predict_all(model, un_ld, device, geo_tta=True)
        drift = probe.measure_layerwise_bn_drift(
            model, {"may_tr": wg5.TwoTupleLoader(tr_eval_ld), "jun06": wg5.TwoTupleLoader(d06_ld), "jun15": wg5.TwoTupleLoader(d15_ld)}, device
        )
        r = {
            "seed": s, "best_val_miou": bval,
            "unseen": q1m.compute_metrics(p1, t1),
            "unseen_geo": q1m.compute_metrics(p4, t4),
            "d06_geo": q1m.evaluate(model, d06_ld, device, geo_tta=True),
            "d15_geo": q1m.evaluate(model, d15_ld, device, geo_tta=True),
            "pm_025m_1pct_4v": wg5.eval_prescription_map_wg(p4, t4, grid_rc=6, tau=0.01),
            "per_tile_4v": wg5.per_tile_ious(p4, t4),
            "bn_drift": drift,
        }
        wg_runs.append(r)
        out["wg_pmcc"] = wg_runs
        out["wg_summary"] = {"unseen": summarize(wg_runs, "unseen"), "unseen_geo": summarize(wg_runs, "unseen_geo"), "d15_geo": summarize(wg_runs, "d15_geo")}
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        d15w = drift["stages"]["jun15"]
        print(f"  [WG PM-CC s={s:<4}] 1v={r['unseen']['miou']:5.2f} (W={r['unseen']['weed_iou']:5.2f}) | "
              f"4v={r['unseen_geo']['miou']:5.2f} (W={r['unseen_geo']['weed_iou']:5.2f}) | "
              f"d15_4v={r['d15_geo']['miou']:5.2f} | W2_d15={d15w['shallow_mean_w2']:.2f}/{d15w['mid_mean_w2']:.2f} | "
              f"Om={r['pm_025m_1pct_4v']['weed_omission_rate_pct']:.2f}% ({time.time()-ts:.0f}s)", flush=True)

    u = out["wg_summary"]["unseen_geo"]["miou"]; uw = out["wg_summary"]["unseen_geo"]["weed_iou"]
    print(f"==> WG PM-CC (n=5): 4v={u['mean']:.2f}±{u['sd']:.2f} (Weed={uw['mean']:.2f}±{uw['sd']:.2f})\n", flush=True)

    # --- 2. PhenoBench PM-CC (5 seeds, 35 ep — exact match to pb_rgb_full!) ---
    print("=== [2/2] PhenoBench PM-CC (5 unified seeds, 35 ep) ===", flush=True)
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

    tr_pld = DataLoader(pb5.CachedPBDataset(tr_c, False), batch_size=8, shuffle=False)
    va_pld = DataLoader(pb5.CachedPBDataset(va_c, False), batch_size=8, shuffle=False)
    un_pld = DataLoader(pb5.CachedPBDataset(d26_c + d05_c, False), batch_size=8, shuffle=False)
    d26_pld = DataLoader(pb5.CachedPBDataset(d26_c, False), batch_size=8, shuffle=False)
    d05_pld = DataLoader(pb5.CachedPBDataset(d05_c, False), batch_size=8, shuffle=False)

    done_pb = {r["seed"]: r for r in out.get("pb_pmcc", [])}
    pb_runs = []
    for s in SEEDS_5:
        if s in done_pb:
            pb_runs.append(done_pb[s]); continue
        ts = time.time()
        model, bval, bstate = train_model(PMCCDataset(tr_c, pi_pb, 512, True), va_pld, 35, s, device)
        torch.save(bstate, CKPT_DIR / f"pb_pmcc_s{s}.pt")
        m1v, pm1v, t1v = pb5.eval_pb_detailed(model, un_pld, device, geo_tta=False)
        m4v, pm4v, t4v = pb5.eval_pb_detailed(model, un_pld, device, geo_tta=True)
        drift = probe.measure_layerwise_bn_drift(
            model, {"may15_tr": pb5.TwoTupleLoader(tr_pld), "may26": pb5.TwoTupleLoader(d26_pld), "jun05": pb5.TwoTupleLoader(d05_pld)}, device
        )
        r = {
            "seed": s, "best_val_miou": bval,
            "unseen": m1v, "unseen_geo": m4v,
            "d26_geo": q1m.evaluate(model, d26_pld, device, geo_tta=True),
            "d05_geo": q1m.evaluate(model, d05_pld, device, geo_tta=True),
            "pm_1v": pm1v, "pm_4v": pm4v,
            "tile_mious_4v": t4v,
            "bn_drift": drift,
        }
        pb_runs.append(r)
        out["pb_pmcc"] = pb_runs
        out["pb_summary"] = {"unseen": summarize(pb_runs, "unseen"), "unseen_geo": summarize(pb_runs, "unseen_geo"), "d05_geo": summarize(pb_runs, "d05_geo")}
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        d05w = drift["stages"]["jun05"]
        om = pm4v["025m_tau10e3"]["weed_omission_rate_pct"]
        print(f"  [PB PM-CC s={s:<4}] 1v={m1v['miou']:5.2f} (W={m1v['weed_iou']:5.2f}) | "
              f"4v={m4v['miou']:5.2f} (W={m4v['weed_iou']:5.2f}) | "
              f"d05_4v={r['d05_geo']['miou']:5.2f} | W2_d05={d05w['shallow_mean_w2']:.2f}/{d05w['mid_mean_w2']:.2f} | "
              f"Om={om:.2f}% ({time.time()-ts:.0f}s)", flush=True)

    u = out["pb_summary"]["unseen_geo"]["miou"]; uw = out["pb_summary"]["unseen_geo"]["weed_iou"]
    print(f"==> PB PM-CC (n=5): 4v={u['mean']:.2f}±{u['sd']:.2f} (Weed={uw['mean']:.2f}±{uw['sd']:.2f})\n", flush=True)
    out["elapsed_sec"] = round(time.time() - t0, 1)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"ALL PM-CC 5-SEED DONE in {out['elapsed_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
