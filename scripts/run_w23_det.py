"""在确定性配置下重跑 W2.1–2.3 的 CMKD 与光谱重建头（3 种子）。

为什么重跑
----------
大纲 P2 与 §3.2 把「静态 MS→RGB 蒸馏无效」当成实测证据引用（CMKD 55.23、光谱重建头 51.33），
但这三个数来自 w23 阶段：单种子、cudnn 非确定性。项目评估报告已把它标为「软证据」，
正文却当硬数据用——口径不一致，且审稿人一问「3 种子方差呢」就答不上。

本脚本
------
复用 run_w23_iter.py 的 train_model / 数据集 / 损失（协议零改动），只做三件事：
  1. 打开 cudnn 确定性；
  2. 给 DataLoader 注入固定 worker 种子（w23 数据集不缓存，num_workers 必须保留 4，
     否则 70 epoch 跑不动；但 worker 随机性会破坏确定性，故用 worker_init_fn + generator 固定）；
  3. 3 个种子各训 teacher(5ch) + CMKD(3ch) + 光谱头(3ch)，另外把 seed42 的 CMKD 再跑一遍
     做确定性阳性对照。

用法
----
python run_w23_det.py --smoke     # 2 epoch × 1 seed 冒烟
python run_w23_det.py             # 全量
输出: /data/runs/uav_cmkd_tta_w23_det/w23_det.json
"""
import argparse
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

# --- 给 DataLoader 注入确定性（不改原脚本）------------------------------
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


def self_check():
    """开跑前硬自检：数据完整、切分无泄漏、注入生效。"""
    by_date = w23.list_samples_by_date(w23.DATA_ROOT)
    expect = {"2023-05-25": 48, "2023-05-30": 48, "2023-06-06": 48, "2023-06-15": 12}
    for d, n in expect.items():
        got = len(by_date.get(d, []))
        if got != n:
            sys.exit(f"[FAIL] {d} 期望 {n} 张，实际 {got} 张")

    early = by_date["2023-05-25"] + by_date["2023-05-30"]
    w23.seed_everything(42)
    random.shuffle(early)
    tr, va = early[:80], early[80:]
    te = by_date["2023-06-06"] + by_date["2023-06-15"]
    if not set(s[:10] for s in tr + va).isdisjoint(set(s[:10] for s in te)):
        sys.exit("[FAIL] 日期泄露")

    if DataLoader.__init__ is not _seeded_init:
        sys.exit("[FAIL] DataLoader 注入未生效")
    print(f"[ok] 自检：4 日期样本数正确，train {len(tr)} / val {len(va)} / test {len(te)}，"
          f"注入生效，确定性已开")


def run_one(seed, epochs, tr, va, te06, te15, out):
    """一个种子的完整链条：teacher -> CMKD -> 光谱头。"""
    _CUR_SEED[0] = seed
    t0 = time.time()

    teacher, _ = w23.train_model(tr, va, in_bands=5, epochs=epochs, seed=seed,
                                 device="cuda")
    t_un = w23.evaluate(teacher, w23.DataLoader(
        w23.WGDataset(w23.DATA_ROOT, te06 + te15, in_bands=5), batch_size=8, shuffle=False), "cuda")

    cmkd, _ = w23.train_model(tr, va, in_bands=3, teacher_ms=teacher, use_cmkd=True,
                              epochs=epochs, seed=seed, device="cuda")
    cmkd_un = w23.evaluate(cmkd, w23.DataLoader(
        w23.WGDataset(w23.DATA_ROOT, te06 + te15, in_bands=3), batch_size=8, shuffle=False), "cuda")

    spec, _ = w23.train_model(tr, va, in_bands=3, teacher_ms=teacher, use_cmkd=True,
                              use_spec_head=True, epochs=epochs, seed=seed, device="cuda")
    spec_un = w23.evaluate(spec, w23.DataLoader(
        w23.WGDataset(w23.DATA_ROOT, te06 + te15, in_bands=3), batch_size=8, shuffle=False), "cuda")

    rec = {"seed": seed, "teacher": t_un, "cmkd": cmkd_un, "spec": spec_un,
           "elapsed_sec": round(time.time() - t0, 1)}
    out.append(rec)
    print("  seed %-5d teacher=%6.2f  CMKD=%6.2f  SpecHead=%6.2f  (%.0fs)"
          % (seed, t_un["miou"], cmkd_un["miou"], spec_un["miou"], rec["elapsed_sec"]))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    self_check()

    by_date = w23.list_samples_by_date(w23.DATA_ROOT)
    early = by_date["2023-05-25"] + by_date["2023-05-30"]
    w23.seed_everything(42)
    random.shuffle(early)
    tr, va = early[:80], early[80:]
    te06, te15 = by_date["2023-06-06"], by_date["2023-06-15"]

    epochs = 2 if args.smoke else 70
    seeds = SEEDS[:1] if args.smoke else SEEDS
    results = {"_meta": {"epochs": epochs, "smoke": args.smoke, "seeds": seeds,
                         "note": "cudnn 确定性 + DataLoader worker seed 固定"},
               "per_seed": []}
    t_all = time.time()

    for s in seeds:
        run_one(s, epochs, tr, va, te06, te15, results["per_seed"])
        (OUT_DIR / "w23_det.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    if not args.smoke:
        # 确定性阳性对照：seed42 的 CMKD 完整链条再跑一遍
        print("\n=== 确定性对照：seed 42 CMKD 重跑 ===")
        _CUR_SEED[0] = 42
        teacher2, _ = w23.train_model(tr, va, in_bands=5, epochs=epochs, seed=42, device="cuda")
        cmkd2, _ = w23.train_model(tr, va, in_bands=3, teacher_ms=teacher2, use_cmkd=True,
                                   epochs=epochs, seed=42, device="cuda")
        v2 = w23.evaluate(cmkd2, w23.DataLoader(
            w23.WGDataset(w23.DATA_ROOT, te06 + te15, in_bands=3), batch_size=8, shuffle=False), "cuda")
        first = results["per_seed"][0]["cmkd"]["miou"]
        results["determinism_check"] = {
            "seed": 42, "first_run_cmkd_miou": first, "second_run_cmkd_miou": v2["miou"],
            "identical": abs(first - v2["miou"]) < 1e-6,
        }
        print("  第一次 %.4f  第二次 %.4f  -> %s"
              % (first, v2["miou"], "一致" if results["determinism_check"]["identical"] else "不一致"))
        (OUT_DIR / "w23_det.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # 汇总
    if len(results["per_seed"]) > 1:
        for key in ("cmkd", "spec"):
            vals = [r[key]["miou"] for r in results["per_seed"]]
            results[f"{key}_summary"] = {
                "mean": round(float(np.mean(vals)), 2),
                "std": round(float(np.std(vals, ddof=1)), 2),
                "vals": vals,
            }
            print("%-6s %.2f +/- %.2f  vals=%s"
                  % (key, results[f"{key}_summary"]["mean"],
                     results[f"{key}_summary"]["std"], vals))
        (OUT_DIR / "w23_det.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"\nDONE in {time.time() - t_all:.0f}s -> {OUT_DIR / 'w23_det.json'}")


if __name__ == "__main__":
    main()
