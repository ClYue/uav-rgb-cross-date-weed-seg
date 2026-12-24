#!/usr/bin/env python3
"""Convert exported static ONNX models to RK3576 RKNN (FP16 and INT8 w8a8).

Run on the x86_64 training server with ~/rknn_env (rknn-toolkit2==2.3.2):
  ~/rknn_env/bin/python convert_rknn.py [--models tag1,tag2] [--quant fp16,int8]

Protocol:
  - input is uint8 RGB [0,255] -> mean 0, std 255 (matches training /255 scaling)
  - INT8 calibration uses only early-season training tiles (leakage-free):
      WeedsGalore 80 May tiles / PhenoBench 100 05-15 train tiles
  - random-init reference backbones (DeepLabV3-MNv3, DeepLabV3-R50) are
    converted for latency / size / memory measurement only.
"""
import argparse
import json
import time
from pathlib import Path

from rknn.api import RKNN

ROOT = Path("/data/runs/uav_cmkd_tta_rk3576")
ONNX_DIR = ROOT / "onnx"
OUT_DIR = ROOT / "rknn"
CALIB = {
    "wg": str(ROOT / "calib" / "calib_wg.txt"),
    "pb": str(ROOT / "calib" / "calib_pb.txt"),
}
MODELS = [
    ("lraspp_mnv3_wg_s42", "wg"),
    ("lraspp_mnv3_pb_s42", "pb"),
    ("deeplabv3_mnv3", "wg"),
    ("deeplabv3_r50", "wg"),
]
INPUT_SIZE = [[1, 3, 600, 600]]


def convert(tag: str, calib_key: str, quant: str):
    onnx_path = ONNX_DIR / f"{tag}_1x3x600x600.onnx"
    out_path = OUT_DIR / f"{tag}_{quant}.rknn"
    rknn = RKNN(verbose=True)
    t0 = time.time()
    try:
        ret = rknn.config(
            target_platform="rk3576",
            mean_values=[[0, 0, 0]],
            std_values=[[255, 255, 255]],
            quantized_dtype="w8a8",
        )
        if ret != 0:
            raise RuntimeError(f"rknn.config failed: {ret}")
        ret = rknn.load_onnx(model=str(onnx_path), input_size_list=INPUT_SIZE)
        if ret != 0:
            raise RuntimeError(f"rknn.load_onnx failed: {ret}")
        if quant == "int8":
            ret = rknn.build(do_quantization=True, dataset=CALIB[calib_key])
        else:
            ret = rknn.build(do_quantization=False)
        if ret != 0:
            raise RuntimeError(f"rknn.build failed: {ret}")
        ret = rknn.export_rknn(str(out_path))
        if ret != 0:
            raise RuntimeError(f"rknn.export_rknn failed: {ret}")
        return {
            "tag": tag,
            "quant": quant,
            "calib": calib_key if quant == "int8" else None,
            "file": str(out_path),
            "size_mb": round(out_path.stat().st_size / 1e6, 2),
            "elapsed_sec": round(time.time() - t0, 1),
        }
    finally:
        rknn.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="", help="comma-separated tags (default: all)")
    ap.add_argument("--quant", default="fp16,int8")
    args = ap.parse_args()
    tags = [s for s in args.models.split(",") if s]
    quants = [s for s in args.quant.split(",") if s]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = OUT_DIR / "rknn_convert_report.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else []

    for tag, calib_key in MODELS:
        if tags and tag not in tags:
            continue
        for q in quants:
            print(f"\n===== convert {tag} {q} =====", flush=True)
            info = convert(tag, calib_key, q)
            report = [r for r in report if not (r["tag"] == tag and r["quant"] == q)]
            report.append(info)
            report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print("DONE", json.dumps(info), flush=True)
    print("ALL DONE ->", report_path)


if __name__ == "__main__":
    main()
