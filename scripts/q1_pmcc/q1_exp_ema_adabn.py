#!/usr/bin/env python3
"""Five-seed streaming EMA AdaBN (beta=0.90, 0.99) and Global Pooled AdaBN controls.

Reuses saved deterministic five-seed Base checkpoints (zero retraining) under the exact
zero-date-leakage loaders and non-shuffled batch-size 8 protocol of q1_probe_tta_and_drift.py.
Verifies whether Mode 1 spatial BN prior shift persists under mainstream momentum-smoothed
streaming AdaBN and population-level global AdaBN (eliminating mini-batch volatility).
"""
import copy
import json
import os
import sys
import time
from pathlib import Path

import math
import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
for p in (HERE, Path("/data/runs/uav_cmkd_tta_q1")):
    if (p / "q1_probe_tta_and_drift.py").exists():
        sys.path.insert(0, str(p))
        break

import q1_probe_tta_and_drift as pr

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS = [42, 123, 2026, 7, 99]
RUN_DIR = Path(os.environ.get("Q1_RUN_DIR", "/data/runs/uav_cmkd_tta_q1"))


@torch.no_grad()
def eval_frozen(model, loader):
    m = copy.deepcopy(model).to(DEVICE).eval()
    preds, tgts = [], []
    for x, y in loader:
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = m(x.to(DEVICE))["out"].argmax(1).cpu().numpy()
        preds.extend(list(out))
        tgts.extend(list(y.numpy()))
    return pr.compute_metrics(preds, tgts)


@torch.no_grad()
def eval_ema_adabn(model, loader, beta=0.9):
    """Streaming online EMA AdaBN: mu_t = beta * mu_{t-1} + (1 - beta) * mu_batch_t,
    using updated (mu_t, var_t) to normalize batch t (exact continual BN momentum=1-beta).
    """
    m = copy.deepcopy(model).to(DEVICE).eval()
    bn_list = pr.get_bn_layers(m)
    hooks = []
    for _, mod in bn_list:
        def make_pre(b):
            def pre_hk(module, inp):
                x = inp[0].detach().float()
                b_mean = x.mean(dim=(0, 2, 3))
                b_var = x.var(dim=(0, 2, 3), unbiased=False)
                module.running_mean.mul_(b).add_(b_mean, alpha=1.0 - b)
                module.running_var.mul_(b).add_(b_var, alpha=1.0 - b)
            return pre_hk
        hooks.append(mod.register_forward_pre_hook(make_pre(beta)))

    preds, tgts = [], []
    for x, y in loader:
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = m(x.to(DEVICE))["out"].argmax(1).cpu().numpy()
        preds.extend(list(out))
        tgts.extend(list(y.numpy()))
    for h in hooks:
        h.remove()
    return pr.compute_metrics(preds, tgts)


@torch.no_grad()
def eval_global_adabn(model, loader):
    """Two-pass population-level AdaBN: pass 1 accumulates exact global target feature
    mean/var across the full unseen test stream (zero mini-batch noise); pass 2 evaluates.
    """
    m = copy.deepcopy(model).to(DEVICE).eval()
    bn_list = pr.get_bn_layers(m)
    # Forward-cascading layer-by-layer OR standard single-pass global stat replacement:
    # Use PyTorch standard cumulative moving average (momentum=None in train mode) over 1 pass
    # then freeze in eval mode for pass 2 — exact canonical AdaBN (Li et al., 2017)!
    for _, mod in bn_list:
        mod.reset_running_stats()
        mod.momentum = None
        mod.train()
    for x, _ in loader:
        with torch.amp.autocast("cuda", dtype=torch.float16):
            _ = m(x.to(DEVICE))
    m.eval()
    preds, tgts = [], []
    for x, y in loader:
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = m(x.to(DEVICE))["out"].argmax(1).cpu().numpy()
        preds.extend(list(out))
        tgts.extend(list(y.numpy()))
    return pr.compute_metrics(preds, tgts)


def summarize(runs, key):
    vals = [r[key] for r in runs]
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 2),
        "sd": round(float(arr.std(ddof=1)), 2),
        "vals": [round(float(v), 2) for v in vals],
    }


def paired_vs_base(method_vals, base_vals):
    d = np.asarray(method_vals, dtype=np.float64) - np.asarray(base_vals, dtype=np.float64)
    n = len(d)
    assert n == 5, "Analytical df=4 Student-t expects n=5"
    mean_d = float(d.mean())
    sd = float(d.std(ddof=1))
    dz = mean_d / sd if sd > 0 else 0.0
    se = sd / math.sqrt(n)
    t_abs = abs(mean_d) / se if se > 0 else 0.0
    # Exact analytical CDF for Student-t with df=4: F(t) = 0.5 + 0.5*t/sqrt(t^2+4)*(1 + 2/(t^2+4))
    u = t_abs * t_abs + 4.0
    cdf = 0.5 + 0.5 * (t_abs / math.sqrt(u)) * (1.0 + 2.0 / u)
    p_val = max(0.0, min(1.0, 2.0 * (1.0 - cdf)))
    ci = 2.7764451051977987 * se
    return {
        "diff": round(mean_d, 2),
        "sd_diff": round(sd, 2),
        "p": float(f"{p_val:.4g}"),
        "ci95": [round(mean_d - ci, 2), round(mean_d + ci, 2)],
        "cohen_dz": round(dz, 2),
    }


def run_dataset(name, loader, ckpt_tpl, d_hard_loader=None):
    methods = ["frozen_bn", "ema_adabn_b09", "ema_adabn_b099", "global_adabn"]
    raw = {k: [] for k in methods}
    raw_hard = {k: [] for k in methods} if d_hard_loader is not None else None
    t0 = time.time()
    for sd in SEEDS:
        ckpt = ckpt_tpl.format(sd=sd)
        model = pr.build_lraspp(3, 3)
        model.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=True)
        for mk in methods:
            if mk == "frozen_bn":
                res = eval_frozen(model, loader)
                rh = eval_frozen(model, d_hard_loader) if d_hard_loader else None
            elif mk == "ema_adabn_b09":
                res = eval_ema_adabn(model, loader, beta=0.90)
                rh = eval_ema_adabn(model, d_hard_loader, beta=0.90) if d_hard_loader else None
            elif mk == "ema_adabn_b099":
                res = eval_ema_adabn(model, loader, beta=0.99)
                rh = eval_ema_adabn(model, d_hard_loader, beta=0.99) if d_hard_loader else None
            elif mk == "global_adabn":
                res = eval_global_adabn(model, loader)
                rh = eval_global_adabn(model, d_hard_loader) if d_hard_loader else None
            raw[mk].append(res)
            if rh is not None:
                raw_hard[mk].append(rh)
        print(f"[{name}] seed={sd} done ({time.time()-t0:.1f}s): "
              + " | ".join(f"{mk}={raw[mk][-1]['miou']:.2f} (w={raw[mk][-1]['weed_iou']:.2f})" for mk in methods),
              flush=True)

    out = {"seeds": SEEDS, "methods": {}}
    base_m = [r["miou"] for r in raw["frozen_bn"]]
    base_w = [r["weed_iou"] for r in raw["frozen_bn"]]
    for mk in methods:
        entry = {
            "miou": summarize(raw[mk], "miou"),
            "weed_iou": summarize(raw[mk], "weed_iou"),
            "crop_iou": summarize(raw[mk], "crop_iou"),
        }
        if mk != "frozen_bn":
            entry["vs_frozen_miou"] = paired_vs_base([r["miou"] for r in raw[mk]], base_m)
            entry["vs_frozen_weed"] = paired_vs_base([r["weed_iou"] for r in raw[mk]], base_w)
        if raw_hard is not None:
            entry["closure_date_miou"] = summarize(raw_hard[mk], "miou")
            entry["closure_date_weed"] = summarize(raw_hard[mk], "weed_iou")
        out["methods"][mk] = entry
    return out


def main():
    wg_sp = pr.load_wg_splits()
    wg_xs, wg_ys = pr.load_wg_tensors(wg_sp["unseen"], in_bands=3)
    wg_loader = DataLoader(pr.ListDS(wg_xs, wg_ys), batch_size=8, shuffle=False, num_workers=0)
    wg_d15_xs, wg_d15_ys = pr.load_wg_tensors(wg_sp["d15"], in_bands=3)
    wg_d15_loader = DataLoader(pr.ListDS(wg_d15_xs, wg_d15_ys), batch_size=8, shuffle=False, num_workers=0)

    pb_sp = pr.load_pb_splits()
    pb_xs, pb_ys = pr.load_pb_tensors(pb_sp["unseen"])
    pb_loader = DataLoader(pr.ListDS(pb_xs, pb_ys), batch_size=8, shuffle=False, num_workers=0)
    pb_d05_xs, pb_d05_ys = pr.load_pb_tensors(pb_sp["d05"])
    pb_d05_loader = DataLoader(pr.ListDS(pb_d05_xs, pb_d05_ys), batch_size=8, shuffle=False, num_workers=0)

    res = {
        "env": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        },
        "weedsgalore": run_dataset(
            "WG", wg_loader, str(RUN_DIR / "ckpts_wg_5seed/lraspp_rgb_base_s{sd}.pt"), wg_d15_loader
        ),
        "phenobench": run_dataset(
            "PB", pb_loader, str(RUN_DIR / "ckpts_pb_5seed/pb_rgb_base_s{sd}.pt"), pb_d05_loader
        ),
    }
    out_p = RUN_DIR / "q1_ema_adabn_5seed.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("SAVED ->", out_p)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
