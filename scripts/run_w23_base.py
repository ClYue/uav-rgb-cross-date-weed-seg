"""补跑 w23 实现下的纯 RGB 基线（3 种子），用于与 CMKD / 光谱头同批次配对。

为什么必须补
------------
w23_det 的 5-ch teacher 是 60.42±2.36，而 w24_det 的同配置 ms_5ch 是 63.03±2.93，
差 2.6 点。两者不是同一实现：
  - w24 用 CachedWGDataset（预加载内存）+ 无额外增益扰动
  - w23 用 WGDataset（每 epoch 读盘）+ 额外有 0.5 概率的全局 gain[0.85,1.15]
所以 w23_det 的 CMKD 不能与 w24_det 的 rgb_base 配对比较，差值里混着实现差异。
必须在本脚本的同一实现、同一增强下重跑 3 个种子的纯 RGB 基线，才能做配对 t 检验。

用法: python run_w23_base.py
输出: /data/runs/uav_cmkd_tta_w23_det/w23_base.json
"""
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch.utils.data import DataLoader

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.use_deterministic_algorithms(True, warn_only=True)

import run_w23_iter as w23

OUT_DIR = Path("/data/runs/uav_cmkd_tta_w23_det")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEEDS = [42, 123, 2026]

_CUR_SEED = [42]
_ORIG_INIT = DataLoader.__init__


def _worker_init(worker_id):
    s = torch.initial_seed() % (2 ** 32)
    np.random.seed(s)
    random.seed(s)


def _seeded_init(self, *args, **kwargs):
    if kwargs.get("num_workers", 0) > 0:
        kwargs.setdefault("worker_init_fn", _worker_init)
        g = torch.Generator()
        g.manual_seed(_CUR_SEED[0])
        kwargs.setdefault("generator", g)
    _ORIG_INIT(self, *args, **kwargs)


DataLoader.__init__ = _seeded_init


def main():
    by_date = w23.list_samples_by_date(w23.DATA_ROOT)
    expect = {"2023-05-25": 48, "2023-05-30": 48, "2023-06-06": 48, "2023-06-15": 12}
    for d, n in expect.items():
        if len(by_date.get(d, [])) != n:
            sys.exit(f"[FAIL] {d} 张数不符")
    if DataLoader.__init__ is not _seeded_init:
        sys.exit("[FAIL] 注入未生效")

    early = by_date["2023-05-25"] + by_date["2023-05-30"]
    w23.seed_everything(42)
    random.shuffle(early)
    tr, va = early[:80], early[80:]
    te06, te15 = by_date["2023-06-06"], by_date["2023-06-15"]
    print(f"[ok] 自检通过: train {len(tr)} / val {len(va)} / test {len(te06)+len(te15)}")

    def ev(model, ids, bands=3):
        ld = DataLoader(w23.WGDataset(w23.DATA_ROOT, ids, in_bands=bands),
                        batch_size=8, shuffle=False)
        return w23.evaluate(model, ld, "cuda")

    out = {"_meta": {"epochs": 70, "seeds": SEEDS,
                     "note": "w23 实现下的纯 RGB 基线，用于与 CMKD/光谱头同批次配对"},
           "per_seed": []}
    t0 = time.time()
    for s in SEEDS:
        _CUR_SEED[0] = s
        t1 = time.time()
        m, _ = w23.train_model(tr, va, in_bands=3, epochs=70, seed=s, device="cuda")
        rec = {"seed": s, "unseen": ev(m, te06 + te15), "d06": ev(m, te06), "d15": ev(m, te15),
               "elapsed_sec": round(time.time() - t1, 1)}
        out["per_seed"].append(rec)
        print("  seed %-5d unseen=%6.2f  d06=%6.2f  d15=%6.2f  (%.0fs)"
              % (s, rec["unseen"]["miou"], rec["d06"]["miou"], rec["d15"]["miou"],
                 rec["elapsed_sec"]))
        (OUT_DIR / "w23_base.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    vals = [r["unseen"]["miou"] for r in out["per_seed"]]
    out["summary"] = {"miou": {"mean": round(float(np.mean(vals)), 2),
                               "std": round(float(np.std(vals, ddof=1)), 2),
                               "vals": vals}}
    (OUT_DIR / "w23_base.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nRGB 基线(同批次) %.2f +/- %.2f  vals=%s"
          % (out["summary"]["miou"]["mean"], out["summary"]["miou"]["std"], vals))
    print(f"DONE in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
