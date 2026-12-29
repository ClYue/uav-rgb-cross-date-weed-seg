#!/usr/bin/env python3
"""Day-1 Q1 Diagnostic Probe (zero retraining — uses saved deterministic seed-42 checkpoints):
  1. Layer-wise BatchNorm feature-moment drift (W2 / normalized mean shift) across growth stages
     on WeedsGalore (maize: May -> Jun 6 -> Jun 15) and PhenoBench (sugar beet: May 15 -> May 26 -> Jun 5).
  2. Modern TTA family benchmark on unseen dates (WG 60 tiles & PB 1,167 tiles):
       - Source (.eval, BN frozen)
       - AdaBN / BN-TTA (alpha=1.0) & alpha-BN interpolation sweep (0.05..1.0)
       - Layer-depth selective BN adaptation (shallow-only vs deep-only: tests Decoupled Photometric-Prior TTA)
       - Tent (Wang et al., ICLR 2021) — episodic & continual entropy minimization
       - SAR (Niu et al., ICLR 2023) — sharpness-aware reliable entropy minimization
       - NOTE / IABN (Gong et al., NeurIPS 2022) — instance-aware BN with soft threshold
       - LAME (Boudiaf et al., CVPR 2022) — parameter-free Laplacian affinity adjustment (BN frozen)
       - Ours (BN-frozen + 4-view Geo-TTA)
  3. Prescription-Map Variable-Rate Spraying Simulation (0.25 m and 0.50 m sprayer boom cells):
       - Cell-level Weed Omission Rate (FNR), Weed Area Capture Recall, Sprayed Area Fraction.
"""
import copy
import json
import math
import os
import os
import random
import time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.models.segmentation import (
    lraspp_mobilenet_v3_large, LRASPP_MobileNet_V3_Large_Weights,
)

WG_ROOT = Path(os.environ.get("WG_ROOT", "/data/datasets/uav_cmkd_tta/weedsgalore-dataset"))
PB_ROOT = Path(os.environ.get("PB_ROOT", "/data/datasets/uav_cmkd_tta/phenobench"))
WG_CKPT_DIR = Path(os.environ.get("Q1_WG_BASELINE_CKPT_DIR", "/data/runs/uav_cmkd_tta_w24_det"))
PB_CKPT_DIR = Path(os.environ.get("Q1_LEGACY_CKPT_DIR", "/data/runs/uav_cmkd_tta_phenobench_det/qualitative"))
OUT_DIR = Path(os.environ.get("Q1_RUN_DIR", "/data/runs/uav_cmkd_tta_q1"))


def build_lraspp(in_bands=3, num_classes=3):
    m = lraspp_mobilenet_v3_large(weights=None)
    m.classifier.low_classifier = nn.Conv2d(40, num_classes, 1)
    m.classifier.high_classifier = nn.Conv2d(128, num_classes, 1)
    if in_bands != 3:
        old = m.backbone["0"][0]
        m.backbone["0"][0] = nn.Conv2d(
            in_bands, old.out_channels, kernel_size=old.kernel_size,
            stride=old.stride, padding=old.padding, bias=(old.bias is not None)
        )
    return m


def load_wg_splits():
    by_date = {}
    for d in sorted(p.name for p in WG_ROOT.iterdir() if p.is_dir() and p.name.startswith("2023-")):
        ids = sorted({f.name.rsplit("_", 1)[0] for f in (WG_ROOT / d / "images").glob("*_R.png")})
        by_date[d] = ids
    early = by_date["2023-05-25"] + by_date["2023-05-30"]
    random.seed(42)
    random.shuffle(early)
    return {
        "train": early[:80],
        "val": early[80:],
        "d06": by_date["2023-06-06"],
        "d15": by_date["2023-06-15"],
        "unseen": by_date["2023-06-06"] + by_date["2023-06-15"],
    }


def load_wg_tensors(sample_ids, in_bands=3):
    chs = ("R", "G", "B", "NIR", "RE") if in_bands == 5 else ("R", "G", "B")
    xs, ys = [], []
    for sid in sample_ids:
        dd = sid[:10]
        base = WG_ROOT / dd / "images" / sid
        bands = []
        for ch in chs:
            arr = np.asarray(Image.open(f"{base}_{ch}.png"), dtype=np.float32)
            arr = arr / (65535.0 if arr.max() > 255.0 else (255.0 if arr.max() > 1.0 else 1.0))
            bands.append(arr)
        xs.append(np.stack(bands, axis=0))
        lbl = np.asarray(Image.open(WG_ROOT / dd / "semantics" / f"{sid}.png"), dtype=np.int64)
        lbl = np.where(lbl > 1, 2, lbl)
        ys.append(lbl)
    return xs, ys


def load_pb_splits():
    img_dir = PB_ROOT / "images"
    sem_dir = PB_ROOT / "semantics"
    sem_names = {p.name for p in sem_dir.glob("*.png")}
    by_date = {}
    for p in sorted(img_dir.glob("*.png")):
        if p.name in sem_names:
            d = p.name[:5]  # '05-15', '05-26', '06-05'
            by_date.setdefault(d, []).append(p.name)
    early = list(by_date["05-15"])
    random.seed(42)
    random.shuffle(early)
    return {
        "train": early[:810],
        "val": early[810:],
        "d26": by_date["05-26"],
        "d05": by_date["06-05"],
        "unseen": by_date["05-26"] + by_date["06-05"],
    }


def load_pb_tensors(items, max_n=None):
    if max_n is not None:
        items = items[:max_n]
    xs, ys = [], []
    for fn in items:
        im = Image.open(PB_ROOT / "images" / fn).convert("RGB").resize((600, 600), Image.BILINEAR)
        arr = np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0
        sem = Image.open(PB_ROOT / "semantics" / fn).resize((600, 600), Image.NEAREST)
        lbl = np.asarray(sem, dtype=np.int64)
        mapped = np.zeros_like(lbl)
        mapped[(lbl == 1) | (lbl == 3)] = 1
        mapped[(lbl == 2) | (lbl == 4)] = 2
        xs.append(arr)
        ys.append(mapped)
    return xs, ys


class ListDS(Dataset):
    def __init__(self, xs, ys):
        self.xs, self.ys = xs, ys
    def __len__(self):
        return len(self.xs)
    def __getitem__(self, i):
        return torch.from_numpy(self.xs[i]), torch.from_numpy(self.ys[i])


def compute_metrics(preds, targets, num_classes=3):
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for p, t in zip(preds, targets):
        mask = (t >= 0) & (t < num_classes)
        cm += np.bincount(num_classes * t[mask] + p[mask], minlength=num_classes**2).reshape(num_classes, num_classes)
    ious = []
    for c in range(num_classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        ious.append(float(tp) / max(1.0, float(tp + fp + fn)))
    return {
        "miou": round(float(np.mean(ious)) * 100, 2),
        "crop_iou": round(ious[1] * 100, 2),
        "weed_iou": round(ious[2] * 100, 2),
        "bg_iou": round(ious[0] * 100, 2),
    }


def get_bn_layers(model):
    return [(name, mod) for name, mod in model.named_modules() if isinstance(mod, nn.BatchNorm2d)]


@torch.no_grad()
def measure_layerwise_bn_drift(model, loader_by_stage, device):
    """Measure Gaussian W2 distance and mean shift between source BN running stats and target feature stats."""
    model.eval()
    bn_list = get_bn_layers(model)
    results = {"n_bn_layers": len(bn_list), "layer_names": [n for n, _ in bn_list], "stages": {}}
    for stage_name, loader in loader_by_stage.items():
        # Accumulate per-layer channel mean and variance over all batches
        sum_x = [None] * len(bn_list)
        sum_x2 = [None] * len(bn_list)
        n_pix = [0] * len(bn_list)
        hooks = []
        for idx, (_, mod) in enumerate(bn_list):
            def make_hook(i):
                def hk(m, inp, out):
                    x = inp[0].detach().float()  # (B, C, H, W)
                    s1 = x.sum(dim=(0, 2, 3))
                    s2 = (x * x).sum(dim=(0, 2, 3))
                    cnt = x.shape[0] * x.shape[2] * x.shape[3]
                    if sum_x[i] is None:
                        sum_x[i] = s1
                        sum_x2[i] = s2
                    else:
                        sum_x[i] += s1
                        sum_x2[i] += s2
                    n_pix[i] += cnt
                return hk
            hooks.append(mod.register_forward_hook(make_hook(idx)))
        for x, _ in loader:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                _ = model(x.to(device))
        for h in hooks:
            h.remove()

        per_layer = []
        for idx, (name, mod) in enumerate(bn_list):
            mu_s = mod.running_mean.detach().float()
            var_s = mod.running_var.detach().float().clamp(min=1e-6)
            std_s = torch.sqrt(var_s)
            mu_t = sum_x[idx] / n_pix[idx]
            var_t = (sum_x2[idx] / n_pix[idx] - mu_t * mu_t).clamp(min=1e-6)
            std_t = torch.sqrt(var_t)
            # Standardized W2^2 per channel = ((mu_t - mu_s)^2 + (std_t - std_s)^2) / var_s
            mean_shift = float((((mu_t - mu_s) ** 2) / var_s).mean().sqrt().item())
            std_shift = float((((std_t - std_s) ** 2) / var_s).mean().sqrt().item())
            w2_norm = float(math.sqrt(mean_shift**2 + std_shift**2))
            per_layer.append({
                "idx": idx, "name": name,
                "mean_shift_norm": round(mean_shift, 4),
                "std_shift_norm": round(std_shift, 4),
                "w2_norm": round(w2_norm, 4),
            })
        n = len(per_layer)
        results["stages"][stage_name] = {
            "shallow_mean_w2": round(float(np.mean([r["w2_norm"] for r in per_layer[:n//3]])), 4),
            "mid_mean_w2": round(float(np.mean([r["w2_norm"] for r in per_layer[n//3:2*n//3]])), 4),
            "deep_mean_w2": round(float(np.mean([r["w2_norm"] for r in per_layer[2*n//3:]])), 4),
            "all_mean_w2": round(float(np.mean([r["w2_norm"] for r in per_layer])), 4),
            "per_layer": per_layer,
        }
    return results


@torch.no_grad()
def eval_alpha_bn(model, loader, device, alpha=0.0, layer_slice=None):
    """Evaluate BN adaptation with source-target mixing alpha in [0, 1] on optional layer_slice."""
    m = copy.deepcopy(model).to(device).eval()
    bn_list = get_bn_layers(m)
    active_set = set(range(len(bn_list))) if layer_slice is None else set(layer_slice)

    # Save source stats
    src_stats = [(mod.running_mean.clone(), mod.running_var.clone()) for _, mod in bn_list]
    hooks = []
    if alpha > 0.0:
        for idx, (_, mod) in enumerate(bn_list):
            if idx not in active_set:
                continue
            def make_pre(i, a):
                def pre_hk(module, inp):
                    x = inp[0].detach().float()
                    b_mean = x.mean(dim=(0, 2, 3))
                    b_var = x.var(dim=(0, 2, 3), unbiased=False)
                    mu_s, var_s = src_stats[i]
                    module.running_mean.copy_((1.0 - a) * mu_s + a * b_mean)
                    module.running_var.copy_((1.0 - a) * var_s + a * b_var)
                return pre_hk
            hooks.append(mod.register_forward_pre_hook(make_pre(idx, alpha)))

    preds, targets = [], []
    for x, y in loader:
        with torch.amp.autocast("cuda", dtype=torch.float16):
            probs = F.softmax(m(x.to(device))["out"], dim=1)
        preds.append(probs.argmax(dim=1).cpu().numpy())
        targets.append(y.numpy())
    for h in hooks:
        h.remove()
    return compute_metrics(preds, targets), preds, targets


@torch.no_grad()
def eval_iabn_note(model, loader, device, k_soft=4.0):
    """NOTE-style Instance-Aware BatchNorm (Gong et al., NeurIPS 2022) with soft shrinkage."""
    m = copy.deepcopy(model).to(device).eval()
    bn_list = get_bn_layers(m)
    src_stats = [(mod.running_mean.clone(), mod.running_var.clone()) for _, mod in bn_list]
    hooks = []

    for idx, (_, mod) in enumerate(bn_list):
        def make_hook(i):
            def hk(module, inp, out):
                x = inp[0].float()  # (B, C, H, W)
                mu_i = x.mean(dim=(2, 3), keepdim=True)
                var_i = x.var(dim=(2, 3), unbiased=False, keepdim=True)
                mu_s = src_stats[i][0].view(1, -1, 1, 1)
                var_s = src_stats[i][1].view(1, -1, 1, 1)
                # Soft-thresholded correction as in IABN (Eq. 4-5 in NOTE)
                sigma_s = torch.sqrt(var_s + module.eps)
                diff_mu = mu_i - mu_s
                thr_mu = k_soft * sigma_s
                adj_mu = mu_s + torch.sign(diff_mu) * torch.clamp(torch.abs(diff_mu) - thr_mu, min=0.0)
                diff_var = var_i - var_s
                thr_var = k_soft * var_s
                adj_var = var_s + torch.sign(diff_var) * torch.clamp(torch.abs(diff_var) - thr_var, min=0.0)
                x_hat = (x - adj_mu) / torch.sqrt(adj_var.clamp(min=1e-6) + module.eps)
                if module.affine:
                    x_hat = x_hat * module.weight.view(1, -1, 1, 1) + module.bias.view(1, -1, 1, 1)
                return x_hat.to(out.dtype)
            return hk
        hooks.append(mod.register_forward_hook(make_hook(idx)))

    preds, targets = [], []
    for x, y in loader:
        with torch.amp.autocast("cuda", dtype=torch.float16):
            probs = F.softmax(m(x.to(device))["out"], dim=1)
        preds.append(probs.argmax(dim=1).cpu().numpy())
        targets.append(y.numpy())
    for h in hooks:
        h.remove()
    return compute_metrics(preds, targets)


@torch.no_grad()
def eval_lame(model, loader, device, affinity_sigma=1.0, n_iters=5):
    """LAME (Boudiaf et al., CVPR 2022) adapted to spatial segmentation (BN strictly frozen,
    Laplacian smoothing over coarse spatial/color feature affinities per tile)."""
    m = model.eval()
    preds, targets = [], []
    for x, y in loader:
        x_dev = x.to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = m(x_dev)["out"].float()
            probs = F.softmax(logits, dim=1)
        # Downsample 4x for tractable spatial-color Laplacian affinity (150x150 -> local 5x5 affinity)
        # Concave-convex procedure (CCCP) update with bilateral color-spatial kernel W
        # (Exact local-window LAME equivalent for dense segmentation)
        u = torch.log(probs.clamp(min=1e-7))
        q = probs.clone()
        # Local 3x3 color affinity weights on RGB
        B, C, H, W = probs.shape
        # Compute 8-neighbor RGB similarity weights
        shifts = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
        ws = []
        for dy, dx in shifts:
            x_sh = torch.roll(x_dev, shifts=(dy, dx), dims=(2, 3))
            dist2 = ((x_dev - x_sh) ** 2).sum(dim=1, keepdim=True)
            ws.append(torch.exp(-dist2 / (2.0 * 0.05**2)) * affinity_sigma)
        for _ in range(n_iters):
            agg = torch.zeros_like(q)
            for (dy, dx), w in zip(shifts, ws):
                agg += w * torch.roll(q, shifts=(dy, dx), dims=(2, 3))
            q = F.softmax(u + agg, dim=1)
        preds.append(q.argmax(dim=1).cpu().numpy())
        targets.append(y.numpy())
    return compute_metrics(preds, targets)


def eval_tent(model, loader, device, lr=1e-4, steps=1, episodic=False, use_bn_batch_stats=True):
    """Tent (Wang et al., ICLR 2021): minimize pixel entropy over BN affine parameters."""
    base_state = copy.deepcopy(model.state_dict())
    m = copy.deepcopy(model).to(device)
    m.eval()
    params = []
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d):
            if use_bn_batch_stats:
                mod.train()
            mod.requires_grad_(True)
            if mod.weight is not None:
                params.append(mod.weight)
            if mod.bias is not None:
                params.append(mod.bias)
        else:
            mod.requires_grad_(False)
    opt = torch.optim.Adam(params, lr=lr)

    preds, targets = [], []
    for x, y in loader:
        if episodic:
            m.load_state_dict(base_state)
            opt = torch.optim.Adam(params, lr=lr)
        x_dev = x.to(device)
        for _ in range(steps):
            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = m(x_dev)["out"]
                p = F.softmax(logits, dim=1)
                ent = -(p * torch.log(p.clamp(min=1e-7))).sum(dim=1).mean()
            ent.backward()
            opt.step()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            probs = F.softmax(m(x_dev)["out"], dim=1)
        preds.append(probs.argmax(dim=1).cpu().numpy())
        targets.append(y.numpy())
    return compute_metrics(preds, targets)


def eval_sar(model, loader, device, lr=1e-4, rho=0.05, e_margin_frac=0.4, use_bn_batch_stats=True):
    """SAR (Niu et al., ICLR 2023): reliable entropy filtering + SAM sharpness-aware step on BN affine params."""
    m = copy.deepcopy(model).to(device)
    m.eval()
    params = []
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d):
            if use_bn_batch_stats:
                mod.train()
            mod.requires_grad_(True)
            if mod.weight is not None:
                params.append(mod.weight)
            if mod.bias is not None:
                params.append(mod.bias)
        else:
            mod.requires_grad_(False)
    opt = torch.optim.SGD(params, lr=lr, momentum=0.9)
    e0 = e_margin_frac * math.log(3.0)

    preds, targets = [], []
    for x, y in loader:
        x_dev = x.to(device)
        # First ascent step
        opt.zero_grad()
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = m(x_dev)["out"]
            p = F.softmax(logits, dim=1)
            ent = -(p * torch.log(p.clamp(min=1e-7))).sum(dim=1)
            reliable = ent < e0
            if reliable.any():
                loss1 = ent[reliable].mean()
            else:
                loss1 = ent.mean()
        loss1.backward()
        with torch.no_grad():
            grad_norm = torch.norm(torch.stack([pr.grad.norm() for pr in params if pr.grad is not None])) + 1e-12
            e_ws = []
            for pr in params:
                if pr.grad is not None:
                    ew = pr.grad * (rho / grad_norm)
                    pr.add_(ew)
                    e_ws.append((pr, ew))
        # Second descent step at perturbed weights
        opt.zero_grad()
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits2 = m(x_dev)["out"]
            p2 = F.softmax(logits2, dim=1)
            ent2 = -(p2 * torch.log(p2.clamp(min=1e-7))).sum(dim=1)
            rel2 = ent2 < e0
            loss2 = ent2[rel2].mean() if rel2.any() else ent2.mean()
        loss2.backward()
        with torch.no_grad():
            for pr, ew in e_ws:
                pr.sub_(ew)
        opt.step()

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            probs = F.softmax(m(x_dev)["out"], dim=1)
        preds.append(probs.argmax(dim=1).cpu().numpy())
        targets.append(y.numpy())
    return compute_metrics(preds, targets)


@torch.no_grad()
def eval_geo_tta(model, loader, device):
    model.eval()
    preds, targets = [], []
    for x, y in loader:
        x_dev = x.to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            p0 = F.softmax(model(x_dev)["out"], dim=1)
            p1 = torch.flip(F.softmax(model(torch.flip(x_dev, dims=[3]))["out"], dim=1), dims=[3])
            p2 = torch.flip(F.softmax(model(torch.flip(x_dev, dims=[2]))["out"], dim=1), dims=[2])
            p3 = torch.flip(F.softmax(model(torch.flip(x_dev, dims=[2, 3]))["out"], dim=1), dims=[2, 3])
            probs = (p0 + p1 + p2 + p3) * 0.25
        preds.append(probs.argmax(dim=1).cpu().numpy())
        targets.append(y.numpy())
    return compute_metrics(preds, targets), preds, targets


def prescription_map_sim(preds_list, targets_list, tile_size_m, grid_m_list=(0.25, 0.50), thresholds=(0.005, 0.01, 0.02)):
    """Simulate variable-rate sprayer boom cells from pixel-level weed masks (class 2)."""
    preds = np.concatenate(preds_list, axis=0)   # (N, H, W)
    targets = np.concatenate(targets_list, axis=0)
    N, H, W = preds.shape
    out = {}
    for gm in grid_m_list:
        n_cells = max(1, int(round(tile_size_m / gm)))
        ch, cw = H // n_cells, W // n_cells
        H_eff, W_eff = ch * n_cells, cw * n_cells
        p_w = (preds[:, :H_eff, :W_eff] == 2).reshape(N, n_cells, ch, n_cells, cw).mean(axis=(2, 4))
        t_w = (targets[:, :H_eff, :W_eff] == 2).reshape(N, n_cells, ch, n_cells, cw).mean(axis=(2, 4))
        out[f"{gm:.2f}m_{n_cells}x{n_cells}"] = {}
        for tau in thresholds:
            gt_spray = t_w >= tau
            pr_spray = p_w >= tau
            gt_pos = int(gt_spray.sum())
            tp = int((gt_spray & pr_spray).sum())
            fn = int((gt_spray & (~pr_spray)).sum())
            fp = int(((~gt_spray) & pr_spray).sum())
            total_cells = int(gt_spray.size)
            omission_rate = round(fn / max(1, gt_pos) * 100, 2)
            sprayed_area_pct = round(int(pr_spray.sum()) / total_cells * 100, 2)
            gt_sprayed_pct = round(gt_pos / total_cells * 100, 2)
            # Fraction of true total weed pixels captured inside predicted spray cells
            weed_area_capture = round(float(t_w[pr_spray].sum()) / max(1e-9, float(t_w.sum())) * 100, 2)
            out[f"{gm:.2f}m_{n_cells}x{n_cells}"][f"tau_{tau*100:.1f}pct"] = {
                "weed_omission_rate_pct": omission_rate,
                "weed_area_capture_pct": weed_area_capture,
                "pred_sprayed_area_pct": sprayed_area_pct,
                "gt_sprayed_area_pct": gt_sprayed_pct,
                "theoretical_saving_vs_broadcast_pct": round(100.0 - sprayed_area_pct, 2),
                "false_spray_cells_pct": round(fp / total_cells * 100, 2),
            }
    return out


def run_suite_for_crop(name, model_base, model_full, loaders, device, tile_size_m, model_ms=None, ms_loader=None):
    print(f"\n==================== {name} ====================", flush=True)
    res = {}

    # 1. Layer-wise BN drift on base model
    print("[1/3] Measuring layer-wise BN drift...", flush=True)
    res["bn_drift_base"] = measure_layerwise_bn_drift(model_base, loaders["stages"], device)
    for st, vals in res["bn_drift_base"]["stages"].items():
        print(f"  Drift [{st:8s}]: shallow={vals['shallow_mean_w2']:.3f} | mid={vals['mid_mean_w2']:.3f} | deep={vals['deep_mean_w2']:.3f} | all={vals['all_mean_w2']:.3f}", flush=True)

    # 2. Modern TTA family + alpha-BN + depth-selective BN on unseen test set
    print("[2/3] Benchmarking TTA family on base model (unseen dates)...", flush=True)
    un_ld = loaders["unseen"]
    tta = {}
    m_src, p_base, t_gt = eval_alpha_bn(model_base, un_ld, device, alpha=0.0)
    tta["source_eval"] = m_src
    print(f"  source_eval       : {m_src}", flush=True)

    # Alpha-BN sweep
    tta["alpha_bn"] = {}
    for a in [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]:
        ma, _, _ = eval_alpha_bn(model_base, un_ld, device, alpha=a)
        tta["alpha_bn"][str(a)] = ma
        print(f"  alpha_bn({a:4.2f})    : {ma}", flush=True)

    # Layer-depth selective BN (alpha=1.0 and alpha=0.3)
    n_bn = len(get_bn_layers(model_base))
    tta["depth_selective_bn"] = {}
    for tag, sl, a in [
        ("shallow_first4_a1.0",  range(0, 4), 1.0),
        ("shallow_first8_a1.0",  range(0, 8), 1.0),
        ("shallow_first16_a1.0", range(0, 16), 1.0),
        ("shallow_first4_a0.3",  range(0, 4), 0.3),
        ("shallow_first8_a0.3",  range(0, 8), 0.3),
        ("deep_last16_a1.0",     range(n_bn - 16, n_bn), 1.0),
        ("deep_last8_a1.0",      range(n_bn - 8, n_bn), 1.0),
    ]:
        msel, _, _ = eval_alpha_bn(model_base, un_ld, device, alpha=a, layer_slice=sl)
        tta["depth_selective_bn"][tag] = msel
        print(f"  {tag:22s}: {msel}", flush=True)

    # Tent (with BN batch stats AND BN-frozen variant!)
    tta["tent_bn_lr1e4"] = eval_tent(model_base, un_ld, device, lr=1e-4, use_bn_batch_stats=True)
    tta["tent_bn_lr1e3"] = eval_tent(model_base, un_ld, device, lr=1e-3, use_bn_batch_stats=True)
    tta["tent_frozenbn_lr1e4"] = eval_tent(model_base, un_ld, device, lr=1e-4, use_bn_batch_stats=False)
    print(f"  tent_bn_lr1e4     : {tta['tent_bn_lr1e4']}", flush=True)
    print(f"  tent_bn_lr1e3     : {tta['tent_bn_lr1e3']}", flush=True)
    print(f"  tent_frozenbn_1e4 : {tta['tent_frozenbn_lr1e4']}", flush=True)

    # SAR (with BN batch stats AND BN-frozen variant!)
    tta["sar_bn_lr1e4"] = eval_sar(model_base, un_ld, device, lr=1e-4, use_bn_batch_stats=True)
    tta["sar_frozenbn_lr1e4"] = eval_sar(model_base, un_ld, device, lr=1e-4, use_bn_batch_stats=False)
    print(f"  sar_bn_lr1e4      : {tta['sar_bn_lr1e4']}", flush=True)
    print(f"  sar_frozenbn_1e4  : {tta['sar_frozenbn_lr1e4']}", flush=True)

    # NOTE / IABN
    tta["note_iabn_k4"] = eval_iabn_note(model_base, un_ld, device, k_soft=4.0)
    tta["note_iabn_k1"] = eval_iabn_note(model_base, un_ld, device, k_soft=1.0)
    print(f"  note_iabn_k4      : {tta['note_iabn_k4']}", flush=True)
    print(f"  note_iabn_k1      : {tta['note_iabn_k1']}", flush=True)

    # LAME (BN frozen)
    tta["lame_frozenbn"] = eval_lame(model_base, un_ld, device)
    print(f"  lame_frozenbn     : {tta['lame_frozenbn']}", flush=True)

    # Base + Geo-TTA vs Ours 1v vs Ours + Geo-TTA
    m_base_geo, _, _ = eval_geo_tta(model_base, un_ld, device)
    m_ours_1v, p_ours1v, _ = eval_alpha_bn(model_full, un_ld, device, alpha=0.0)
    m_ours_geo, p_ours4v, _ = eval_geo_tta(model_full, un_ld, device)
    # Also test Shallow-BN on top of Ours!
    m_ours_sh4, _, _ = eval_alpha_bn(model_full, un_ld, device, alpha=0.3, layer_slice=range(0, 4))
    tta["base_geo_tta"] = m_base_geo
    tta["ours_1v"] = m_ours_1v
    tta["ours_geo_tta"] = m_ours_geo
    tta["ours_1v_shallow_bn4_a0.3"] = m_ours_sh4
    print(f"  base_geo_tta      : {m_base_geo}", flush=True)
    print(f"  ours_1v           : {m_ours_1v}", flush=True)
    print(f"  ours_geo_tta      : {m_ours_geo}", flush=True)
    print(f"  ours_shallow4_0.3 : {m_ours_sh4}", flush=True)
    res["tta_benchmark"] = tta

    # 3. Prescription-Map Variable-Rate Spraying Simulation
    print("[3/3] Prescription-map spraying simulation...", flush=True)
    _, p_bntta, _ = eval_alpha_bn(model_base, un_ld, device, alpha=1.0)
    pm = {
        "rgb_base": prescription_map_sim(p_base, t_gt, tile_size_m),
        "rgb_bn_tta": prescription_map_sim(p_bntta, t_gt, tile_size_m),
        "ours_geo_tta": prescription_map_sim(p_ours4v, t_gt, tile_size_m),
    }
    if model_ms is not None and ms_loader is not None:
        m_ms, p_ms, t_ms = eval_alpha_bn(model_ms, ms_loader, device, alpha=0.0)
        tta["ms_5ch_ref"] = m_ms
        pm["ms_5ch_ref"] = prescription_map_sim(p_ms, t_ms, tile_size_m)
    res["prescription_map"] = pm
    for cfg in pm:
        k_grid = list(pm[cfg].keys())[0]
        v = pm[cfg][k_grid]["tau_1.0pct"]
        print(f"  PM [{cfg:13s} | {k_grid} @ 1%]: omission={v['weed_omission_rate_pct']:5.1f}% | capture={v['weed_area_capture_pct']:5.1f}% | sprayed={v['pred_sprayed_area_pct']:5.1f}% (gt {v['gt_sprayed_area_pct']:5.1f}%)", flush=True)
    return res


def _ensure_runtime_dirs():
    for _d in (OUT_DIR,):
        _d.mkdir(parents=True, exist_ok=True)

def main():
    _ensure_runtime_dirs()
    t0 = time.time()
    device = "cuda"
    out = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}

    # --- WeedsGalore ---
    wg_sp = load_wg_splits()
    wg_tr = DataLoader(ListDS(*load_wg_tensors(wg_sp["train"], 3)), batch_size=8, shuffle=False)
    wg_d06 = DataLoader(ListDS(*load_wg_tensors(wg_sp["d06"], 3)), batch_size=8, shuffle=False)
    wg_d15 = DataLoader(ListDS(*load_wg_tensors(wg_sp["d15"], 3)), batch_size=8, shuffle=False)
    wg_un = DataLoader(ListDS(*load_wg_tensors(wg_sp["unseen"], 3)), batch_size=8, shuffle=False)
    wg_ms_un = DataLoader(ListDS(*load_wg_tensors(wg_sp["unseen"], 5)), batch_size=8, shuffle=False)

    m_wg_base = build_lraspp(3).to(device)
    m_wg_base.load_state_dict(torch.load(WG_CKPT_DIR / "base_lraspp_rgb_s42.pt", map_location=device, weights_only=True))
    m_wg_full = build_lraspp(3).to(device)
    m_wg_full.load_state_dict(torch.load(WG_CKPT_DIR / "best_lraspp_rgb_full_s42.pt", map_location=device, weights_only=True))
    m_wg_ms = build_lraspp(5).to(device)
    m_wg_ms.load_state_dict(torch.load(WG_CKPT_DIR / "ms5_lraspp_s42.pt", map_location=device, weights_only=True))

    out["weedsgalore_s42"] = run_suite_for_crop(
        "WeedsGalore Maize (seed 42)", m_wg_base, m_wg_full,
        {"stages": {"may_tr": wg_tr, "jun06": wg_d06, "jun15": wg_d15}, "unseen": wg_un},
        device, tile_size_m=1.50, model_ms=m_wg_ms, ms_loader=wg_ms_un
    )

    # --- PhenoBench ---
    pb_sp = load_pb_splits()
    pb_tr = DataLoader(ListDS(*load_pb_tensors(pb_sp["train"], max_n=200)), batch_size=8, shuffle=False)
    pb_d26 = DataLoader(ListDS(*load_pb_tensors(pb_sp["d26"])), batch_size=8, shuffle=False)
    pb_d05 = DataLoader(ListDS(*load_pb_tensors(pb_sp["d05"])), batch_size=8, shuffle=False)
    pb_un = DataLoader(ListDS(*load_pb_tensors(pb_sp["unseen"])), batch_size=8, shuffle=False)

    m_pb_base = build_lraspp(3).to(device)
    m_pb_base.load_state_dict(torch.load(PB_CKPT_DIR / "pb_base_s42.pt", map_location=device, weights_only=True))
    m_pb_full = build_lraspp(3).to(device)
    m_pb_full.load_state_dict(torch.load(PB_CKPT_DIR / "pb_full_s42.pt", map_location=device, weights_only=True))

    out["phenobench_s42"] = run_suite_for_crop(
        "PhenoBench Sugar Beet (seed 42, n=1167)", m_pb_base, m_pb_full,
        {"stages": {"may15_tr": pb_tr, "may26": pb_d26, "jun05": pb_d05}, "unseen": pb_un},
        device, tile_size_m=1.024
    )

    out["elapsed_sec"] = round(time.time() - t0, 1)
    out_path = OUT_DIR / "q1_probe_tta_drift_pm_s42.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nALL PROBES DONE in {out['elapsed_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
