#!/usr/bin/env python3
"""Day-1 Q1 Upgrade Smoke Test (Deterministic, seed 42 first, expandable to 5 seeds):
  1. Modern LayerNorm architectures (ZERO BatchNorm):
       - Swin-T-FPN (Vision Transformer, LayerNorm, ~29M)
       - ConvNeXt-Tiny-FPN (Modern CNN, LayerNorm, ~29M)
     Evaluated on WeedsGalore strict cross-date:
       RGB baseline vs 5-band MS vs Ours (standard priors) vs Ours (PT-CC) + Geo-TTA,
       plus Tent/SAR (LN affine) and FP16 deployment latency.
  2. Proposed Prior-Targeted Adaptive Canopy Compositing (PT-CC) on LRASPP-MNv3:
       - Rare-weed-preserving scale crop + target foreground coverage matching pi* ~ U(0.05, 0.45)
       - Tested on WeedsGalore (and later PhenoBench).
  3. Fair 5-band MS tuned control on LRASPP-MNv3 (lr sweep + geometric/canopy priors)
     to establish an unassailable MS upper bound.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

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
import torchvision.models as tv_models
from torchvision.models.segmentation import (
    lraspp_mobilenet_v3_large, LRASPP_MobileNet_V3_Large_Weights,
)

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.use_deterministic_algorithms(True, warn_only=True)

WG_ROOT = Path(os.environ.get("WG_ROOT", "/data/datasets/uav_cmkd_tta/weedsgalore-dataset"))
OUT_DIR = Path(os.environ.get("Q1_RUN_DIR", "/data/runs/uav_cmkd_tta_q1"))


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def list_wg_by_date(root: Path):
    by_date = {}
    for d in sorted(p.name for p in root.iterdir() if p.is_dir() and p.name.startswith("2023-")):
        ids = sorted({f.name.rsplit("_", 1)[0] for f in (root / d / "images").glob("*_R.png")})
        by_date[d] = ids
    return by_date


def apply_strong_photo(rgb: np.ndarray) -> np.ndarray:
    out = rgb.copy()
    if random.random() < 0.8:
        gains = np.array([random.uniform(0.75, 1.25) for _ in range(3)], dtype=np.float32)[:, None, None]
        gamma = random.uniform(0.8, 1.25)
        out = np.clip((out ** gamma) * gains, 0.0, 1.0)
    if random.random() < 0.4:
        _, h, w = out.shape
        if random.random() < 0.5:
            grad = np.linspace(random.uniform(0.65, 1.0), random.uniform(0.95, 1.15), w, dtype=np.float32)[None, None, :]
        else:
            grad = np.linspace(random.uniform(0.65, 1.0), random.uniform(0.95, 1.15), h, dtype=np.float32)[None, :, None]
        out = np.clip(out * grad, 0.0, 1.0)
    return out


class WGDataset(Dataset):
    def __init__(self, root: Path, sample_ids, in_bands=3, augment=False,
                 strong_photo=False, use_zoom=False, use_copypaste=False,
                 use_ptcc=False, crop_size=512):
        self.ids = list(sample_ids)
        self.in_bands = in_bands
        self.augment = augment
        self.strong_photo = strong_photo
        self.use_zoom = use_zoom
        self.use_copypaste = use_copypaste
        self.use_ptcc = use_ptcc
        self.crop_size = crop_size
        chs = ("R", "G", "B", "NIR", "RE") if in_bands == 5 else ("R", "G", "B")
        self.cache = []
        for sid in self.ids:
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
            self.cache.append((img, lbl, sid))

    def __len__(self):
        return len(self.cache)

    def _zoom_crop(self, img, lbl, preserve_weed=False):
        _, H, W = img.shape
        cs = self.crop_size
        if self.use_zoom or self.use_ptcc:
            scale = random.uniform(0.85, 1.80)
            nh, nw = max(cs, int(round(H * scale))), max(cs, int(round(W * scale)))
            t_img = torch.from_numpy(img).unsqueeze(0)
            t_lbl = torch.from_numpy(lbl).unsqueeze(0).unsqueeze(0).float()
            img = F.interpolate(t_img, size=(nh, nw), mode="bilinear", align_corners=False)[0].numpy()
            lbl = F.interpolate(t_lbl, size=(nh, nw), mode="nearest")[0, 0].long().numpy()
            H, W = nh, nw
        has_weed = preserve_weed and bool((lbl == 2).any())
        best_crop = None
        tries = 6 if has_weed else 1
        for _ in range(tries):
            y0 = random.randint(0, H - cs)
            x0 = random.randint(0, W - cs)
            sub_lbl = lbl[y0:y0+cs, x0:x0+cs]
            best_crop = (img[:, y0:y0+cs, x0:x0+cs], sub_lbl)
            if not has_weed or (sub_lbl == 2).sum() >= 20:
                break
        return best_crop[0].copy(), best_crop[1].copy()

    def __getitem__(self, idx):
        img, lbl, sid = self.cache[idx]
        img, lbl = img.copy(), lbl.copy()
        if self.augment:
            img, lbl = self._zoom_crop(img, lbl, preserve_weed=self.use_ptcc)
            if self.use_ptcc:
                # Prior-Targeted Adaptive Canopy Compositing (PT-CC):
                # Target canopy coverage pi* ~ U(0.05, 0.45), iteratively paste up to 3 zoomed donors
                if random.random() < 0.65:
                    pi_target = random.uniform(0.05, 0.45)
                    for _ in range(3):
                        if float((lbl > 0).mean()) >= pi_target:
                            break
                        j = random.randint(0, len(self.cache) - 1)
                        img2, lbl2, _ = self.cache[j]
                        img2, lbl2 = self._zoom_crop(img2.copy(), lbl2.copy(), preserve_weed=True)
                        fg = lbl2 > 0
                        img[:, fg] = img2[:, fg]
                        lbl[fg] = lbl2[fg]
            elif self.use_copypaste and random.random() < 0.5:
                j = random.randint(0, len(self.cache) - 1)
                img2, lbl2, _ = self.cache[j]
                img2, lbl2 = self._zoom_crop(img2.copy(), lbl2.copy())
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
            if self.strong_photo and self.in_bands == 3:
                img = apply_strong_photo(img)
            elif random.random() < 0.5:
                img = np.clip(img * random.uniform(0.85, 1.15), 0.0, 1.0)
        return torch.from_numpy(img), torch.from_numpy(lbl), sid


def adapt_first_conv(conv: nn.Conv2d, in_bands: int) -> nn.Conv2d:
    new_conv = nn.Conv2d(
        in_bands, conv.out_channels,
        kernel_size=conv.kernel_size, stride=conv.stride,
        padding=conv.padding, bias=(conv.bias is not None)
    )
    with torch.no_grad():
        new_conv.weight[:, :3] = conv.weight
        mean_w = conv.weight.mean(dim=1, keepdim=True)
        for c in range(3, in_bands):
            new_conv.weight[:, c:c+1] = mean_w
        if conv.bias is not None:
            new_conv.bias.copy_(conv.bias)
    return new_conv


class MultiScaleMLPDecoder(nn.Module):
    """SegFormer-style lightweight All-MLP decoder using GroupNorm/LayerNorm (ZERO BatchNorm)."""
    def __init__(self, in_dims, embed_dim=128, num_classes=3):
        super().__init__()
        self.projs = nn.ModuleList([nn.Conv2d(d, embed_dim, 1) for d in in_dims])
        self.fuse = nn.Sequential(
            nn.Conv2d(embed_dim * len(in_dims), embed_dim, 1, bias=False),
            nn.GroupNorm(8, embed_dim),
            nn.GELU(),
            nn.Dropout2d(0.1),
            nn.Conv2d(embed_dim, num_classes, 1),
        )

    def forward(self, feats, out_hw):
        h0, w0 = feats[0].shape[-2:]
        ups = []
        for f, proj in zip(feats, self.projs):
            y = proj(f)
            if y.shape[-2:] != (h0, w0):
                y = F.interpolate(y, size=(h0, w0), mode="bilinear", align_corners=False)
            ups.append(y)
        x = self.fuse(torch.cat(ups, dim=1))
        return F.interpolate(x, size=out_hw, mode="bilinear", align_corners=False)


class SwinTSeg(nn.Module):
    """Swin-T (LayerNorm Vision Transformer) + Zero-BN Multi-Scale MLP Decoder."""
    def __init__(self, in_bands=3, num_classes=3):
        super().__init__()
        swin = tv_models.swin_t(weights=tv_models.Swin_T_Weights.DEFAULT)
        if in_bands != 3:
            swin.features[0][0] = adapt_first_conv(swin.features[0][0], in_bands)
        self.features = swin.features
        self.decoder = MultiScaleMLPDecoder([96, 192, 384, 768], embed_dim=128, num_classes=num_classes)

    def forward(self, x):
        hw = x.shape[-2:]
        feats = []
        h = x
        for i, layer in enumerate(self.features):
            h = layer(h)
            if i in (1, 3, 5, 7):
                # Swin features are (B, H, W, C) -> (B, C, H, W)
                feats.append(h.permute(0, 3, 1, 2).contiguous())
        return {"out": self.decoder(feats, hw)}


class ConvNeXtTinySeg(nn.Module):
    """ConvNeXt-Tiny (LayerNorm Modern CNN) + Zero-BN Multi-Scale MLP Decoder."""
    def __init__(self, in_bands=3, num_classes=3):
        super().__init__()
        cn = tv_models.convnext_tiny(weights=tv_models.ConvNeXt_Tiny_Weights.DEFAULT)
        if in_bands != 3:
            cn.features[0][0] = adapt_first_conv(cn.features[0][0], in_bands)
        self.features = cn.features
        self.decoder = MultiScaleMLPDecoder([96, 192, 384, 768], embed_dim=128, num_classes=num_classes)

    def forward(self, x):
        hw = x.shape[-2:]
        feats = []
        h = x
        for i, layer in enumerate(self.features):
            h = layer(h)
            if i in (1, 3, 5, 7):
                feats.append(h)
        return {"out": self.decoder(feats, hw)}


def build_model(arch: str, in_bands=3, num_classes=3):
    if arch == "lraspp_mnv3":
        m = lraspp_mobilenet_v3_large(weights=LRASPP_MobileNet_V3_Large_Weights.DEFAULT)
        m.classifier.low_classifier = nn.Conv2d(40, num_classes, 1)
        m.classifier.high_classifier = nn.Conv2d(128, num_classes, 1)
        if in_bands != 3:
            m.backbone["0"][0] = adapt_first_conv(m.backbone["0"][0], in_bands)
        return m
    elif arch == "swin_t_fpn":
        return SwinTSeg(in_bands=in_bands, num_classes=num_classes)
    elif arch == "convnext_tiny_fpn":
        return ConvNeXtTinySeg(in_bands=in_bands, num_classes=num_classes)
    raise ValueError(arch)


def dice_loss(logits, targets, num_classes=3, smooth=1.0):
    probs = F.softmax(logits, dim=1)
    onehot = F.one_hot(targets, num_classes).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    inter = (probs * onehot).sum(dims)
    union = probs.sum(dims) + onehot.sum(dims)
    return 1.0 - ((2.0 * inter + smooth) / (union + smooth)).mean()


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
        "plant_miou": round(float(np.mean(ious[1:])) * 100, 2),
        "bg_iou": round(ious[0] * 100, 2),
    }


@torch.no_grad()
def evaluate(model, loader, device, geo_tta=False):
    model.eval()
    preds, targets = [], []
    for x, y, _ in loader:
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
        preds.append(probs.argmax(dim=1).cpu().numpy())
        targets.append(y.numpy())
    return compute_metrics(preds, targets)


def eval_tent_ln(model, loader, device, lr=1e-4):
    """Tent entropy minimization on LayerNorm/GroupNorm affine parameters (FP32 for grad stability)."""
    m = copy.deepcopy(model).to(device).eval()
    params = []
    for mod in m.modules():
        if isinstance(mod, (nn.LayerNorm, nn.GroupNorm)):
            mod.requires_grad_(True)
            if mod.weight is not None: params.append(mod.weight)
            if mod.bias is not None: params.append(mod.bias)
        else:
            mod.requires_grad_(False)
    opt = torch.optim.Adam(params, lr=lr)
    preds, targets = [], []
    for x, y, _ in loader:
        x_dev = x.to(device)
        opt.zero_grad()
        p = F.softmax(m(x_dev)["out"], dim=1)
        ent = -(p * torch.log(p.clamp(min=1e-7))).sum(dim=1).mean()
        ent.backward()
        opt.step()
        with torch.no_grad():
            probs = F.softmax(m(x_dev)["out"], dim=1)
        preds.append(probs.argmax(dim=1).cpu().numpy())
        targets.append(y.numpy())
    return compute_metrics(preds, targets)


@torch.no_grad()
def benchmark_gpu_latency(model, in_bands, device, hw=512, warmup=10, iters=50):
    model.eval()
    x = torch.randn(1, in_bands, hw, hw, device=device)
    for _ in range(warmup):
        with torch.amp.autocast("cuda", dtype=torch.float16):
            _ = model(x)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        with torch.amp.autocast("cuda", dtype=torch.float16):
            _ = model(x)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0 / iters
    n_params = sum(p.numel() for p in model.parameters())
    return {"params_m": round(n_params / 1e6, 2), "fp16_ms_512": round(ms, 2)}


def train_and_eval(arch, tr_ids, va_ids, te_06, te_15, in_bands=3,
                   strong_photo=False, use_zoom=False, use_copypaste=False, use_ptcc=False,
                   epochs=70, lr=3e-4, batch_size=8, seed=42, device="cuda",
                   eval_geo=True, eval_ln_tent=False, save_ckpt=None):
    seed_everything(seed)
    tr_ds = WGDataset(WG_ROOT, tr_ids, in_bands=in_bands, augment=True,
                      strong_photo=strong_photo, use_zoom=use_zoom,
                      use_copypaste=use_copypaste, use_ptcc=use_ptcc)
    va_ds = WGDataset(WG_ROOT, va_ids, in_bands=in_bands, augment=False)
    un_ds = WGDataset(WG_ROOT, te_06 + te_15, in_bands=in_bands, augment=False)
    d06_ds = WGDataset(WG_ROOT, te_06, in_bands=in_bands, augment=False)
    d15_ds = WGDataset(WG_ROOT, te_15, in_bands=in_bands, augment=False)

    tr_ld = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
    va_ld = DataLoader(va_ds, batch_size=batch_size, shuffle=False)
    un_ld = DataLoader(un_ds, batch_size=batch_size, shuffle=False)
    d06_ld = DataLoader(d06_ds, batch_size=batch_size, shuffle=False)
    d15_ld = DataLoader(d15_ds, batch_size=batch_size, shuffle=False)

    model = build_model(arch, in_bands=in_bands, num_classes=3).to(device)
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
                loss = 0.7 * F.cross_entropy(out, y, weight=ce_w) + 0.3 * dice_loss(out, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()
        if (ep + 1) % 5 == 0 or ep == epochs - 1:
            m = evaluate(model, va_ld, device)
            if m["miou"] > best_miou:
                best_miou = m["miou"]
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    if save_ckpt is not None:
        torch.save(best_state, save_ckpt)
    res = {
        "seed": seed,
        "best_val_miou": best_miou,
        "unseen": evaluate(model, un_ld, device),
        "d06": evaluate(model, d06_ld, device),
        "d15": evaluate(model, d15_ld, device),
    }
    if eval_geo:
        res["unseen_geo"] = evaluate(model, un_ld, device, geo_tta=True)
        res["d06_geo"] = evaluate(model, d06_ld, device, geo_tta=True)
        res["d15_geo"] = evaluate(model, d15_ld, device, geo_tta=True)
    if eval_ln_tent:
        res["unseen_tent_ln"] = eval_tent_ln(model, un_ld, device, lr=1e-4)
    return res, model


def _ensure_runtime_dirs():
    for _d in (OUT_DIR,):
        _d.mkdir(parents=True, exist_ok=True)

def main():
    _ensure_runtime_dirs()
    t0 = time.time()
    device = "cuda"
    by_date = list_wg_by_date(WG_ROOT)
    early_all = by_date["2023-05-25"] + by_date["2023-05-30"]
    seed_everything(42)
    random.shuffle(early_all)
    tr_cd, va_cd = early_all[:80], early_all[80:]
    te_06, te_15 = by_date["2023-06-06"], by_date["2023-06-15"]
    assert set(s[:10] for s in tr_cd + va_cd).isdisjoint(set(s[:10] for s in te_06 + te_15))

    out = {"seed": 42, "latency": {}, "experiments": {}}
    ckpt_dir = OUT_DIR / "ckpts_s42"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for arch in ("lraspp_mnv3", "swin_t_fpn", "convnext_tiny_fpn"):
        m_tmp = build_model(arch, in_bands=3).to(device)
        out["latency"][arch] = benchmark_gpu_latency(m_tmp, 3, device)
        del m_tmp
    torch.cuda.empty_cache()
    print(f"Latency (FP16 512x512): {out['latency']}", flush=True)

    # 1. PT-CC vs Standard Ours vs Tuned 5-ch MS on LRASPP-MNv3 (seed 42)
    print("=== [1/3] LRASPP-MNv3: PT-CC & Tuned 5-ch MS (seed 42) ===", flush=True)
    specs_lr = [
        ("lraspp_rgb_ptcc",        "lraspp_mnv3", 3, True,  True,  False, True,  70, 1e-3, 8, False),
        ("lraspp_ms5_lr5e4",       "lraspp_mnv3", 5, False, False, False, False, 70, 5e-4, 8, False),
        ("lraspp_ms5_lr2e3",       "lraspp_mnv3", 5, False, False, False, False, 70, 2e-3, 8, False),
        ("lraspp_ms5_zoom_cp",     "lraspp_mnv3", 5, False, True,  True,  False, 70, 1e-3, 8, False),
    ]
    for tag, arch, bands, sp, zm, cp, ptcc, ep, lr, bs, lnt in specs_lr:
        r, _ = train_and_eval(arch, tr_cd, va_cd, te_06, te_15, in_bands=bands,
                              strong_photo=sp, use_zoom=zm, use_copypaste=cp, use_ptcc=ptcc,
                              epochs=ep, lr=lr, batch_size=bs, seed=42, device=device,
                              eval_ln_tent=lnt, save_ckpt=ckpt_dir / f"{tag}_s42.pt")
        out["experiments"][tag] = r
        print(f"  {tag:24s}: 1v={r['unseen']['miou']:5.2f} (W={r['unseen']['weed_iou']:5.2f}) | 4v={r['unseen_geo']['miou']:5.2f} (W={r['unseen_geo']['weed_iou']:5.2f}) | d15_4v={r['d15_geo']['miou']:5.2f}", flush=True)

    # 2. Swin-T-FPN (LayerNorm Vision Transformer)
    print("\n=== [2/3] Swin-T-FPN (LayerNorm Vision Transformer, seed 42) ===", flush=True)
    specs_swin = [
        ("swin_t_rgb_base",  "swin_t_fpn", 3, False, False, False, False, 70, 2e-4, 4, True),
        ("swin_t_ms5_ref",   "swin_t_fpn", 5, False, False, False, False, 70, 2e-4, 4, False),
        ("swin_t_rgb_ours",  "swin_t_fpn", 3, True,  True,  True,  False, 70, 2e-4, 4, False),
        ("swin_t_rgb_ptcc",  "swin_t_fpn", 3, True,  True,  False, True,  70, 2e-4, 4, False),
    ]
    for tag, arch, bands, sp, zm, cp, ptcc, ep, lr, bs, lnt in specs_swin:
        r, _ = train_and_eval(arch, tr_cd, va_cd, te_06, te_15, in_bands=bands,
                              strong_photo=sp, use_zoom=zm, use_copypaste=cp, use_ptcc=ptcc,
                              epochs=ep, lr=lr, batch_size=bs, seed=42, device=device,
                              eval_ln_tent=lnt, save_ckpt=ckpt_dir / f"{tag}_s42.pt")
        out["experiments"][tag] = r
        extra = f" | TentLN={r['unseen_tent_ln']['miou']:5.2f}" if lnt else ""
        print(f"  {tag:24s}: 1v={r['unseen']['miou']:5.2f} (W={r['unseen']['weed_iou']:5.2f}) | 4v={r['unseen_geo']['miou']:5.2f} (W={r['unseen_geo']['weed_iou']:5.2f}) | d15_4v={r['d15_geo']['miou']:5.2f}{extra}", flush=True)

    # 3. ConvNeXt-Tiny-FPN (LayerNorm Modern CNN)
    print("\n=== [3/3] ConvNeXt-Tiny-FPN (LayerNorm Modern CNN, seed 42) ===", flush=True)
    specs_cn = [
        ("convnext_rgb_base", "convnext_tiny_fpn", 3, False, False, False, False, 70, 2e-4, 4, True),
        ("convnext_ms5_ref",  "convnext_tiny_fpn", 5, False, False, False, False, 70, 2e-4, 4, False),
        ("convnext_rgb_ours", "convnext_tiny_fpn", 3, True,  True,  True,  False, 70, 2e-4, 4, False),
        ("convnext_rgb_ptcc", "convnext_tiny_fpn", 3, True,  True,  False, True,  70, 2e-4, 4, False),
    ]
    for tag, arch, bands, sp, zm, cp, ptcc, ep, lr, bs, lnt in specs_cn:
        r, _ = train_and_eval(arch, tr_cd, va_cd, te_06, te_15, in_bands=bands,
                              strong_photo=sp, use_zoom=zm, use_copypaste=cp, use_ptcc=ptcc,
                              epochs=ep, lr=lr, batch_size=bs, seed=42, device=device,
                              eval_ln_tent=lnt, save_ckpt=ckpt_dir / f"{tag}_s42.pt")
        out["experiments"][tag] = r
        extra = f" | TentLN={r['unseen_tent_ln']['miou']:5.2f}" if lnt else ""
        print(f"  {tag:24s}: 1v={r['unseen']['miou']:5.2f} (W={r['unseen']['weed_iou']:5.2f}) | 4v={r['unseen_geo']['miou']:5.2f} (W={r['unseen_geo']['weed_iou']:5.2f}) | d15_4v={r['d15_geo']['miou']:5.2f}{extra}", flush=True)

    out["elapsed_sec"] = round(time.time() - t0, 1)
    p = OUT_DIR / "q1_smoke_layernorm_ptcc_s42.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nDONE in {out['elapsed_sec']}s -> {p}", flush=True)


if __name__ == "__main__":
    main()
