import copy, json, math, random, time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.models.segmentation import (
    lraspp_mobilenet_v3_large, LRASPP_MobileNet_V3_Large_Weights,
    deeplabv3_mobilenet_v3_large, DeepLabV3_MobileNet_V3_Large_Weights,
    deeplabv3_resnet50, DeepLabV3_ResNet50_Weights,
)

DATA_ROOT = Path("/data/datasets/uav_cmkd_tta/weedsgalore-dataset")
OUT_DIR = Path("/data/runs/uav_cmkd_tta_w24")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEEDS = [42, 123, 2026]

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def list_samples_by_date(root: Path):
    by_date = {}
    for d in sorted(p.name for p in root.iterdir() if p.is_dir() and p.name.startswith("2023-")):
        img_dir = root / d / "images"
        ids = sorted({f.name.rsplit("_", 1)[0] for f in img_dir.glob("*_R.png")})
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

class CachedWGDataset(Dataset):
    def __init__(self, root: Path, sample_ids, in_bands=3, augment=False,
                 strong_photo=False, use_zoom=False, use_copypaste=False, crop_size=512):
        self.ids = list(sample_ids)
        self.in_bands = in_bands
        self.augment = augment
        self.strong_photo = strong_photo
        self.use_zoom = use_zoom
        self.use_copypaste = use_copypaste
        self.crop_size = crop_size
        chs = ("R", "G", "B", "NIR", "RE") if in_bands == 5 else ("R", "G", "B")
        self.cache = []
        for sid in self.ids:
            date_dir = sid[:10]
            base = root / date_dir / "images" / sid
            bands = []
            for ch in chs:
                arr = np.asarray(Image.open(f"{base}_{ch}.png"), dtype=np.float32)
                arr = arr / (65535.0 if arr.max() > 255.0 else (255.0 if arr.max() > 1.0 else 1.0))
                bands.append(arr)
            img = np.stack(bands, axis=0)
            lbl = np.asarray(Image.open(root / date_dir / "semantics" / f"{sid}.png"), dtype=np.int64)
            lbl = np.where(lbl > 1, 2, lbl)
            self.cache.append((img, lbl, sid))

    def __len__(self):
        return len(self.cache)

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
        img, lbl, sid = self.cache[idx]
        img, lbl = img.copy(), lbl.copy()
        if self.augment:
            img, lbl = self._zoom_crop(img, lbl)
            if self.use_copypaste and random.random() < 0.5:
                j = random.randint(0, len(self.cache) - 1)
                img2, lbl2, _ = self.cache[j]
                img2, lbl2 = self._zoom_crop(img2.copy(), lbl2.copy())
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
    return new_conv

def build_arch(arch: str, in_bands=3, num_classes=3):
    if arch == "lraspp_mnv3":
        m = lraspp_mobilenet_v3_large(weights=LRASPP_MobileNet_V3_Large_Weights.DEFAULT)
        m.classifier.low_classifier = nn.Conv2d(40, num_classes, 1)
        m.classifier.high_classifier = nn.Conv2d(128, num_classes, 1)
        if in_bands != 3:
            m.backbone["0"][0] = adapt_first_conv(m.backbone["0"][0], in_bands)
        return m
    elif arch == "deeplabv3_mnv3":
        m = deeplabv3_mobilenet_v3_large(weights=DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT)
        m.classifier[4] = nn.Conv2d(256, num_classes, 1)
        if m.aux_classifier is not None:
            m.aux_classifier[4] = nn.Conv2d(10, num_classes, 1)
        if in_bands != 3:
            m.backbone["0"][0] = adapt_first_conv(m.backbone["0"][0], in_bands)
        return m
    elif arch == "deeplabv3_r50":
        m = deeplabv3_resnet50(weights=DeepLabV3_ResNet50_Weights.DEFAULT)
        m.classifier[4] = nn.Conv2d(256, num_classes, 1)
        if m.aux_classifier is not None:
            m.aux_classifier[4] = nn.Conv2d(256, num_classes, 1)
        if in_bands != 3:
            m.backbone.conv1 = adapt_first_conv(m.backbone.conv1, in_bands)
        return m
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
        "bg_iou": round(ious[0] * 100, 2),
        "crop_iou": round(ious[1] * 100, 2),
        "weed_iou": round(ious[2] * 100, 2),
        "miou": round(float(np.mean(ious)) * 100, 2),
        "plant_miou": round(float(np.mean(ious[1:])) * 100, 2),
    }

@torch.no_grad()
def evaluate(model, loader, device, geo_tta=False, bn_tta=False):
    m = copy.deepcopy(model).to(device) if bn_tta else model
    m.eval()
    if bn_tta:
        for mod in m.modules():
            if isinstance(mod, nn.BatchNorm2d):
                mod.train()
    preds, targets = [], []
    for x, y, _ in loader:
        x = x.to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            if not geo_tta:
                probs = F.softmax(m(x)["out"], dim=1)
            else:
                p0 = F.softmax(m(x)["out"], dim=1)
                p1 = torch.flip(F.softmax(m(torch.flip(x, dims=[3]))["out"], dim=1), dims=[3])
                p2 = torch.flip(F.softmax(m(torch.flip(x, dims=[2]))["out"], dim=1), dims=[2])
                p3 = torch.flip(F.softmax(m(torch.flip(x, dims=[2, 3]))["out"], dim=1), dims=[2, 3])
                probs = (p0 + p1 + p2 + p3) * 0.25
        preds.append(probs.argmax(dim=1).cpu().numpy())
        targets.append(y.numpy())
    return compute_metrics(preds, targets)

@torch.no_grad()
def measure_latency_ms(model, in_bands, device):
    model.eval()
    x = torch.randn(1, in_bands, 600, 600, device=device)
    for _ in range(8):
        with torch.amp.autocast("cuda", dtype=torch.float16):
            _ = model(x)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(40):
        with torch.amp.autocast("cuda", dtype=torch.float16):
            _ = model(x)
    torch.cuda.synchronize()
    return round((time.perf_counter() - t0) / 40 * 1000, 2)

def train_and_eval(arch, tr_ids, va_ids, te_06, te_15, in_bands=3,
                   strong_photo=False, use_zoom=False, use_copypaste=False,
                   epochs=70, lr=1e-3, seed=42, device="cuda", eval_geo=False, eval_bn_tta=False):
    seed_everything(seed)
    bs = 4 if arch == "deeplabv3_r50" else 8
    tr_ds = CachedWGDataset(DATA_ROOT, tr_ids, in_bands=in_bands, augment=True,
                            strong_photo=strong_photo, use_zoom=use_zoom, use_copypaste=use_copypaste)
    va_ds = CachedWGDataset(DATA_ROOT, va_ids, in_bands=in_bands, augment=False)
    un_ds = CachedWGDataset(DATA_ROOT, te_06 + te_15, in_bands=in_bands, augment=False)
    d06_ds = CachedWGDataset(DATA_ROOT, te_06, in_bands=in_bands, augment=False)
    d15_ds = CachedWGDataset(DATA_ROOT, te_15, in_bands=in_bands, augment=False)

    tr_ld = DataLoader(tr_ds, batch_size=bs, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
    va_ld = DataLoader(va_ds, batch_size=bs, shuffle=False)
    un_ld = DataLoader(un_ds, batch_size=bs, shuffle=False)
    d06_ld = DataLoader(d06_ds, batch_size=bs, shuffle=False)
    d15_ld = DataLoader(d15_ds, batch_size=bs, shuffle=False)

    model = build_arch(arch, in_bands=in_bands, num_classes=3).to(device)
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
    out_res = {
        "seed": seed,
        "unseen": evaluate(model, un_ld, device),
        "d06": evaluate(model, d06_ld, device),
        "d15": evaluate(model, d15_ld, device),
    }
    if eval_geo:
        out_res["unseen_geo"] = evaluate(model, un_ld, device, geo_tta=True)
        out_res["d06_geo"] = evaluate(model, d06_ld, device, geo_tta=True)
        out_res["d15_geo"] = evaluate(model, d15_ld, device, geo_tta=True)
    if eval_bn_tta:
        out_res["unseen_bn_tta"] = evaluate(model, un_ld, device, bn_tta=True)
    return out_res, model

def summarize_runs(runs, key="unseen"):
    out = {}
    for metric in ("miou", "crop_iou", "weed_iou", "plant_miou", "bg_iou"):
        vals = [r[key][metric] for r in runs]
        mean = float(np.mean(vals))
        std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        out[metric] = {"mean": round(mean, 2), "std": round(std, 2), "vals": vals}
    return out

def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    by_date = list_samples_by_date(DATA_ROOT)
    early_all = by_date["2023-05-25"] + by_date["2023-05-30"]
    seed_everything(42)
    random.shuffle(early_all)
    tr_cd, va_cd = early_all[:80], early_all[80:]
    te_06, te_15 = by_date["2023-06-06"], by_date["2023-06-15"]
    assert set(s[:10] for s in tr_cd + va_cd).isdisjoint(set(s[:10] for s in te_06 + te_15))

    all_results = {"seeds": SEEDS, "architectures": {}}

    # Part A: Full 3-seed ablation on LRASPP-MobileNetV3-Large
    print("=== PART A: 3-Seed Ablation on LRASPP-MobileNetV3-Large ===")
    a_specs = [
        ("ms_5ch",         5, False, False, False, False, False),
        ("rgb_base",       3, False, False, False, False, True),
        ("rgb_photo",      3, True,  False, False, False, False),
        ("rgb_photo_zoom", 3, True,  True,  False, False, False),
        ("rgb_full",       3, True,  True,  True,  True,  False),
    ]
    a_res = {}
    for name, bands, photo, zoom, cp, egeo, ebntta in a_specs:
        runs = []
        for s in SEEDS:
            r, mdl = train_and_eval(
                "lraspp_mnv3", tr_cd, va_cd, te_06, te_15,
                in_bands=bands, strong_photo=photo, use_zoom=zoom, use_copypaste=cp,
                epochs=70, lr=1e-3, seed=s, device=device, eval_geo=egeo, eval_bn_tta=ebntta
            )
            runs.append(r)
            if name == "rgb_full" and s == 42:
                torch.save(mdl.state_dict(), OUT_DIR / "best_lraspp_rgb_full_s42.pt")
            if name == "rgb_base" and s == 42:
                torch.save(mdl.state_dict(), OUT_DIR / "base_lraspp_rgb_s42.pt")
            if name == "ms_5ch" and s == 42:
                torch.save(mdl.state_dict(), OUT_DIR / "ms5_lraspp_s42.pt")
        summary = {
            "runs": runs,
            "unseen_summary": summarize_runs(runs, "unseen"),
            "d06_summary": summarize_runs(runs, "d06"),
            "d15_summary": summarize_runs(runs, "d15"),
        }
        if egeo:
            summary["unseen_geo_summary"] = summarize_runs(runs, "unseen_geo")
            summary["d06_geo_summary"] = summarize_runs(runs, "d06_geo")
            summary["d15_geo_summary"] = summarize_runs(runs, "d15_geo")
        if ebntta:
            summary["unseen_bn_tta_summary"] = summarize_runs(runs, "unseen_bn_tta")
        a_res[name] = summary
        u = summary["unseen_summary"]["miou"]
        p = summary["unseen_summary"]["plant_miou"]
        d15 = summary["d15_summary"]["miou"]
        msg = f"  [LRASPP] {name:<15}: Unseen mIoU={u['mean']}±{u['std']} | Plant={p['mean']}±{p['std']} | 06-15={d15['mean']}±{d15['std']}"
        if egeo:
            ug = summary["unseen_geo_summary"]["miou"]
            msg += f" | +Geo-TTA={ug['mean']}±{ug['std']}"
        if ebntta:
            ub = summary["unseen_bn_tta_summary"]["miou"]
            msg += f" | +BN-TTA={ub['mean']}±{ub['std']}"
        print(msg)

    m_tmp = build_arch("lraspp_mnv3", 3).to(device)
    a_res["efficiency"] = {
        "params_M": round(sum(p.numel() for p in m_tmp.parameters()) / 1e6, 2),
        "latency_ms_fp16": measure_latency_ms(m_tmp, 3, device),
    }
    all_results["architectures"]["lraspp_mnv3"] = a_res
    (OUT_DIR / "w24_results.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")

    # Part B: Cross-Architecture Generalization (DeepLabV3-MNv3 & DeepLabV3-ResNet50)
    for arch, ep, lr in [("deeplabv3_mnv3", 70, 1e-3), ("deeplabv3_r50", 60, 5e-4)]:
        print(f"\n=== PART B: Cross-Architecture 3-Seed Validation on {arch} ===")
        b_specs = [
            ("ms_5ch",   5, False, False, False, False, False),
            ("rgb_base", 3, False, False, False, False, True),
            ("rgb_full", 3, True,  True,  True,  True,  False),
        ]
        b_res = {}
        for name, bands, photo, zoom, cp, egeo, ebntta in b_specs:
            runs = []
            for s in SEEDS:
                r, _ = train_and_eval(
                    arch, tr_cd, va_cd, te_06, te_15,
                    in_bands=bands, strong_photo=photo, use_zoom=zoom, use_copypaste=cp,
                    epochs=ep, lr=lr, seed=s, device=device, eval_geo=egeo, eval_bn_tta=ebntta
                )
                runs.append(r)
            summary = {
                "runs": runs,
                "unseen_summary": summarize_runs(runs, "unseen"),
                "d06_summary": summarize_runs(runs, "d06"),
                "d15_summary": summarize_runs(runs, "d15"),
            }
            if egeo:
                summary["unseen_geo_summary"] = summarize_runs(runs, "unseen_geo")
                summary["d15_geo_summary"] = summarize_runs(runs, "d15_geo")
            if ebntta:
                summary["unseen_bn_tta_summary"] = summarize_runs(runs, "unseen_bn_tta")
            b_res[name] = summary
            u = summary["unseen_summary"]["miou"]
            p = summary["unseen_summary"]["plant_miou"]
            msg = f"  [{arch}] {name:<10}: Unseen mIoU={u['mean']}±{u['std']} | Plant={p['mean']}±{p['std']}"
            if egeo:
                ug = summary["unseen_geo_summary"]["miou"]
                msg += f" | +Geo-TTA={ug['mean']}±{ug['std']}"
            if ebntta:
                ub = summary["unseen_bn_tta_summary"]["miou"]
                msg += f" | +BN-TTA={ub['mean']}±{ub['std']}"
            print(msg)

        m_tmp = build_arch(arch, 3).to(device)
        b_res["efficiency"] = {
            "params_M": round(sum(p.numel() for p in m_tmp.parameters()) / 1e6, 2),
            "latency_ms_fp16": measure_latency_ms(m_tmp, 3, device),
        }
        all_results["architectures"][arch] = b_res
        (OUT_DIR / "w24_results.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")

    all_results["elapsed_sec"] = round(time.time() - t0, 1)
    (OUT_DIR / "w24_results.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nW2.4 ALL FINISHED in {all_results['elapsed_sec']}s -> {OUT_DIR / 'w24_results.json'}")

if __name__ == "__main__":
    main()