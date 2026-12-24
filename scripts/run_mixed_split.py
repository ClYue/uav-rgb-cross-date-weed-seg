"""同协议下的官方混合切分对照（补 -0.54% 与 +9.24% 之间的协议差）。

问题
----
现有两个数字被并列用作"混合日期基准掩盖了跨生育期域偏移"的证据：
  - 混合切分 MS 73.83% vs RGB 74.37%（差 -0.54%）——来自 run_pilots.py，50 ep、无 Dice
  - 严格跨日期 MS 62.39% vs RGB 53.15%（差 +9.24%）——来自 run_w24_full.py，70 ep、CE+Dice、3 种子
两者之间同时变了两个变量（切分方式 + 训练协议），因此不能把差值单独归因于切分方式。

本脚本
------
在 W24 完全相同的协议下（70 ep、0.7*CE + 0.3*Dice、AdamW lr=1e-3、COS 调度、
类别权重 [0.5,2.0,3.0]、3 个随机种子）重跑官方混合切分，得到唯一变量为切分方式的
同口径 MS vs RGB 差值。

用法
----
python run_mixed_split.py --smoke     # 1 epoch × 1 seed 冒烟
python run_mixed_split.py             # 全量
输出: /data/runs/uav_cmkd_tta_mixedsplit/mixed_split.json
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import run_w24_full as w24

OUT_DIR = Path("/data/runs/uav_cmkd_tta_mixedsplit")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEEDS = [42, 123, 2026]


def read_split(path: Path):
    if not path.exists():
        sys.exit(f"[FAIL] 切分文件缺失: {path}")
    return [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]


def self_check(tr, va, te):
    """切分合法性自检：三份互不相交且覆盖全部 156 张。"""
    s_tr, s_va, s_te = set(tr), set(va), set(te)
    if s_tr & s_va or s_tr & s_te or s_va & s_te:
        sys.exit("[FAIL] 官方切分存在重叠，无法作为干净对照")
    total = len(s_tr) + len(s_va) + len(s_te)
    if total != 156:
        sys.exit(f"[FAIL] 切分总数 {total} != 156")
    # 混合切分必须真的跨了全部 4 个日期，否则这个对照没意义
    dates_in_train = {s[:10] for s in tr}
    if len(dates_in_train) < 4:
        sys.exit(f"[FAIL] 训练集只覆盖 {len(dates_in_train)} 个日期，不是混合切分")
    print(f"[ok] 自检: train={len(tr)} val={len(va)} test={len(te)}, "
          f"train 覆盖 {len(dates_in_train)} 个日期 {sorted(dates_in_train)}")


def train_eval_official(in_bands, epochs, lr, seed, tr, va, te, device="cuda"):
    """与 run_w24_full.train_and_eval 完全一致的协议，仅评测集换成官方 test。"""
    w24.seed_everything(seed)
    bs = 8
    tr_ds = w24.CachedWGDataset(w24.DATA_ROOT, tr, in_bands=in_bands, augment=True)
    va_ds = w24.CachedWGDataset(w24.DATA_ROOT, va, in_bands=in_bands, augment=False)
    te_ds = w24.CachedWGDataset(w24.DATA_ROOT, te, in_bands=in_bands, augment=False)

    tr_ld = DataLoader(tr_ds, batch_size=bs, shuffle=True, num_workers=0,
                       pin_memory=True, drop_last=True)
    va_ld = DataLoader(va_ds, batch_size=bs, shuffle=False)
    te_ld = DataLoader(te_ds, batch_size=bs, shuffle=False)

    model = w24.build_arch("lraspp_mnv3", in_bands=in_bands, num_classes=3).to(device)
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
    return {"seed": seed, "official_test": w24.evaluate(model, te_ld, device),
            "best_val_miou": round(best_miou, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--det", action="store_true", help="开启 cudnn 确定性模式")
    ap.add_argument("--epochs", type=int, default=70)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    if args.det:
        import os
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
        print("[cfg] deterministic=True")

    root = w24.DATA_ROOT / "splits"
    tr = read_split(root / "train.txt")
    va = read_split(root / "val.txt")
    te = read_split(root / "test.txt")
    self_check(tr, va, te)

    epochs = 1 if args.smoke else args.epochs
    seeds = SEEDS[:1] if args.smoke else SEEDS
    t0 = time.time()
    out = {"_meta": {"protocol": "70ep CE+Dice AdamW lr=1e-3, 3 seeds, LRASPP-MNv3",
                     "split": "official mixed-date", "smoke": args.smoke,
                     "epochs": epochs, "lr": args.lr},
           "splits": {"train": len(tr), "val": len(va), "test": len(te)},
           "configs": {}}

    for name, bands in [("ms_5ch", 5), ("rgb_3ch", 3)]:
        print(f"\n=== {name} (in_bands={bands}) ===")
        runs = []
        for s in seeds:
            t1 = time.time()
            r = train_eval_official(bands, epochs, args.lr, s, tr, va, te)
            runs.append(r)
            print("  seed %-5d official-test mIoU=%6.2f  plant=%6.2f  (%.0fs)"
                  % (s, r["official_test"]["miou"], r["official_test"]["plant_miou"],
                     time.time() - t1))
        out["configs"][name] = {
            "in_bands": bands, "runs": runs,
            "summary": w24.summarize_runs(
                [{"official_test": x["official_test"]} for x in runs], "official_test"),
        }
        (OUT_DIR / "mixed_split.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    ms = out["configs"]["ms_5ch"]["summary"]["miou"]
    rgb = out["configs"]["rgb_3ch"]["summary"]["miou"]
    print(f"\n=== 同协议混合切分: MS {ms['mean']:.2f}±{ms['std']:.2f} "
          f"vs RGB {rgb['mean']:.2f}±{rgb['std']:.2f} -> MS-RGB = {ms['mean']-rgb['mean']:+.2f} ===")
    print(f"DONE in {time.time() - t0:.0f}s -> {OUT_DIR / 'mixed_split.json'}")


if __name__ == "__main__":
    main()
