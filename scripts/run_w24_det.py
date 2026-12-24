"""在确定性模式下重跑 W2.4 全部 38 个训练，用于替换不可复现的原始结果。

为什么必须重跑
--------------
run_repro_check.py 证明：用 w24 原样代码、原 seed，LRASPP/rgb_base/seed42 得到 55.65，
而 w24 记录 57.33（差 1.68）；ms_5ch 差 0.15。同一份代码跑两次对不上，
说明 cudnn 卷积算法选择存在非确定性。在这种前提下，mean ± std 和 n=3 的配对 t 检验
都不可靠，投稿时也无法通过可复现性检查。

run_determinism_test.py 证明：开启 cudnn.deterministic + use_deterministic_algorithms
后，同 seed 连跑两次结果逐位一致（57.70 / 41.26 / 39.03 / 40.14）。

本脚本
------
完全复用 run_w24_full 的训练与评测函数（协议零改动），只做两件事：
  1. 打开确定性
  2. 输出目录改为 /data/runs/uav_cmkd_tta_w24_det（不覆盖原始结果，便于对照）

用法: python run_w24_det.py
输出: /data/runs/uav_cmkd_tta_w24_det/w24_results.json
"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from pathlib import Path

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.use_deterministic_algorithms(True, warn_only=True)

import run_w24_full as w24

w24.OUT_DIR = Path("/data/runs/uav_cmkd_tta_w24_det")
w24.OUT_DIR.mkdir(parents=True, exist_ok=True)

if __name__ == "__main__":
    print("[cfg] deterministic=True, benchmark=False, OUT_DIR=%s" % w24.OUT_DIR)
    w24.main()
