#!/usr/bin/env python3
"""Pre-registered CONFIRMATORY test of PI-BN (frozen config, no further selection).

Registered 2026-12-28 (before running), config fixed from exploratory run:
    mask = RGB ExG (model-free), alpha = 0.5, 1-pass online forward-cascading,
    pi_reweight = pi_src computed from training labels (WG 1.52%, PB 3.20%).

PRIMARY criterion (verdict computed offline from the saved per-seed JSON):
    PhenoBench hardest date (06-05), 5 seeds, PI-BN(+Geo-TTA) vs Frozen BN + Geo-TTA:
    paired t-test p < 0.05 AND mean diff >= +1.5 mIoU.
SECONDARY (reported, not used for verdict): pooled unseen, 1-view vs 1-view, WeedsGalore.

Only per-seed metrics are saved (incrementally); no variant selection happens here.
"""
import json
import random
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

import os
sys.path.insert(0, str(Path(__file__).resolve().parent))
import q1_exp_layernorm_and_ptcc as q1m
import q1_exp_wg_5seed as wg5
import q1_exp_pb_5seed as pb5
import q1_exp_pibn as pibn

OUT = Path(os.environ.get("Q1_RUN_DIR", "/data/runs/uav_cmkd_tta_q1")) / "q1_pibn_confirm.json"
SEEDS = [42, 123, 2026, 7, 99]
ALPHA = 0.5
MASK = "exg"


def run_one(ds, ckpt_fn, un_ld, hard_ld, pi_src, device, res):
    res.setdefault(ds, {"pi_src": round(pi_src, 5), "alpha": ALPHA, "mask": MASK, "seeds": {}})
    for s in SEEDS:
        if str(s) in res[ds]["seeds"]:
            continue
        model = q1m.build_model("lraspp_mnv3", in_bands=3, num_classes=3).to(device)
        model.load_state_dict(torch.load(ckpt_fn(s), map_location=device))
        model.eval()
        m_un = pibn.get_fg_masks(model, un_ld, device, mode=MASK)
        m_hd = pibn.get_fg_masks(model, hard_ld, device, mode=MASK)
        r = {}
        for name, ld, masks in (("unseen", un_ld, m_un), ("hard", hard_ld, m_hd)):
            r[f"frozen_1v_{name}"] = q1m.evaluate(model, ld, device)
            r[f"frozen_geo_{name}"] = q1m.evaluate(model, ld, device, geo_tta=True)
            r[f"pibn_1v_{name}"] = pibn.eval_pi_bn(model, ld, masks, pi_src, device, alpha=ALPHA, n_passes=1, geo_tta=False)
            r[f"pibn_geo_{name}"] = pibn.eval_pi_bn(model, ld, masks, pi_src, device, alpha=ALPHA, n_passes=1, geo_tta=True)
        res[ds]["seeds"][str(s)] = r
        OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"  [{ds} s={s:<4}] hard: frozen1v={r['frozen_1v_hard']['miou']:5.2f} frozenGeo={r['frozen_geo_hard']['miou']:5.2f} "
              f"| pibn1v={r['pibn_1v_hard']['miou']:5.2f} pibnGeo={r['pibn_geo_hard']['miou']:5.2f}", flush=True)


def main():
    t0 = time.time()
    device = "cuda"
    res = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}

    # PhenoBench (PRIMARY)
    by_pb = pb5.list_pb_by_date(pb5.PB_ROOT)
    early = list(by_pb["05-15"])
    q1m.seed_everything(42); random.shuffle(early)
    nv = int(round(len(early) * 0.2))
    tr_c = pb5.preload_pb_cache(pb5.PB_ROOT, early[nv:][:200])
    pi_pb = sum(int((l > 0).sum()) for _, l, _ in tr_c) / sum(l.size for _, l, _ in tr_c)
    d26 = pb5.preload_pb_cache(pb5.PB_ROOT, by_pb["05-26"])
    d05 = pb5.preload_pb_cache(pb5.PB_ROOT, by_pb["06-05"])
    un_ld = DataLoader(pb5.CachedPBDataset(d26 + d05, augment=False), batch_size=8, shuffle=False)
    hd_ld = DataLoader(pb5.CachedPBDataset(d05, augment=False), batch_size=8, shuffle=False)
    print(f"PB pi_src={pi_pb:.4f}", flush=True)
    run_one("phenobench", lambda s: pb5.CKPT_DIR / f"pb_rgb_base_s{s}.pt", un_ld, hd_ld, pi_pb, device, res)

    # WeedsGalore (SECONDARY)
    by_wg = q1m.list_wg_by_date(wg5.WG_ROOT)
    early_wg = by_wg["2023-05-25"] + by_wg["2023-05-30"]
    q1m.seed_everything(42); random.shuffle(early_wg)
    tr_ids = early_wg[:80]
    te_06, te_15 = by_wg["2023-06-06"], by_wg["2023-06-15"]
    cache = wg5.preload_wg_cache(wg5.WG_ROOT, tr_ids + te_06 + te_15, in_bands=3)
    pi_wg = sum(int((cache[s][1] > 0).sum()) for s in tr_ids) / sum(cache[s][1].size for s in tr_ids)
    un_w = DataLoader(wg5.CachedWGDataset(cache, te_06 + te_15, 3, False), batch_size=8, shuffle=False)
    hd_w = DataLoader(wg5.CachedWGDataset(cache, te_15, 3, False), batch_size=8, shuffle=False)
    print(f"WG pi_src={pi_wg:.4f}", flush=True)
    run_one("weedsgalore", lambda s: wg5.CKPT_DIR / f"lraspp_rgb_base_s{s}.pt", un_w, hd_w, pi_wg, device, res)

    res["elapsed_sec"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"CONFIRM DONE in {res['elapsed_sec']}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
