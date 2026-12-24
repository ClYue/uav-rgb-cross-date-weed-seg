"""Measure realistic deployment FP16 latencies (cudnn.benchmark=True) for:
  1. 1-view single-frame inference (Ours without Geo-TTA)
  2. 4-view Geo-TTA sequential (exact evaluation loop)
  3. 4-view Geo-TTA batched (stacked batch=4 deployment implementation)

Saves results to /data/runs/uav_cmkd_tta_w24_det/latency_geo_tta.json.
"""
import json
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

import run_w24_full as w24

OUT_PATH = Path("/data/runs/uav_cmkd_tta_w24_det/latency_geo_tta.json")


@torch.no_grad()
def bench_mode(model, x, mode: str, warmup=15, runs=60):
    model.eval()

    def step():
        with torch.amp.autocast("cuda", dtype=torch.float16):
            if mode == "1view":
                _ = F.softmax(model(x)["out"], dim=1)
            elif mode == "4view_seq":
                p0 = F.softmax(model(x)["out"], dim=1)
                p1 = torch.flip(F.softmax(model(torch.flip(x, dims=[3]))["out"], dim=1), dims=[3])
                p2 = torch.flip(F.softmax(model(torch.flip(x, dims=[2]))["out"], dim=1), dims=[2])
                p3 = torch.flip(F.softmax(model(torch.flip(x, dims=[2, 3]))["out"], dim=1), dims=[2, 3])
                _ = (p0 + p1 + p2 + p3) * 0.25
            elif mode == "4view_batched":
                xb = torch.cat([
                    x,
                    torch.flip(x, dims=[3]),
                    torch.flip(x, dims=[2]),
                    torch.flip(x, dims=[2, 3]),
                ], dim=0)
                probs = F.softmax(model(xb)["out"], dim=1)
                p0 = probs[0:1]
                p1 = torch.flip(probs[1:2], dims=[3])
                p2 = torch.flip(probs[2:3], dims=[2])
                p3 = torch.flip(probs[3:4], dims=[2, 3])
                _ = (p0 + p1 + p2 + p3) * 0.25

    for _ in range(warmup):
        step()
    torch.cuda.synchronize()

    times_ms = []
    for _ in range(runs):
        t0 = time.perf_counter()
        step()
        torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(times_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    return {
        "mean_ms": round(mean_ms, 2),
        "std_ms": round(float(arr.std(ddof=1)), 2),
        "median_ms": round(float(np.median(arr)), 2),
        "fps_mean": round(1000.0 / mean_ms, 1),
    }


def main():
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    device = "cuda"
    prop = torch.cuda.get_device_properties(0)
    out = {
        "device": prop.name,
        "torch_version": torch.__version__,
        "input_shape": [1, 3, 600, 600],
        "cudnn_benchmark": True,
        "fp16_amp": True,
        "architectures": {},
    }

    x = torch.randn(1, 3, 600, 600, device=device)
    for arch in ("lraspp_mnv3", "deeplabv3_mnv3", "deeplabv3_r50"):
        m = w24.build_arch(arch, in_bands=3, num_classes=3).to(device).eval()
        params_m = round(sum(p.numel() for p in m.parameters()) / 1e6, 2)
        r_1v = bench_mode(m, x, "1view")
        r_4s = bench_mode(m, x, "4view_seq")
        r_4b = bench_mode(m, x, "4view_batched")
        out["architectures"][arch] = {
            "params_M": params_m,
            "1view": r_1v,
            "4view_seq": r_4s,
            "4view_batched": r_4b,
        }
        print(
            f"[{arch:14s}] params={params_m:5.2f}M | "
            f"1-view={r_1v['mean_ms']:5.2f}ms ({r_1v['fps_mean']:4.1f} FPS) | "
            f"4v-batched={r_4b['mean_ms']:5.2f}ms ({r_4b['fps_mean']:4.1f} FPS) | "
            f"4v-seq={r_4s['mean_ms']:5.2f}ms ({r_4s['fps_mean']:4.1f} FPS)"
        )
        del m
        torch.cuda.empty_cache()

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {OUT_PATH}")


if __name__ == "__main__":
    main()
