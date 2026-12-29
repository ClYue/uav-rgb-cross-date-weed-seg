#!/usr/bin/env python3
"""Convert PM-CC ONNX models & LayerNorm reference backbones to RK3576 RKNN (FP16 & INT8).
Run with ~/rknn_env/bin/python (rknn-toolkit2==2.3.2).
"""
import json
import os
import time
from pathlib import Path
from rknn.api import RKNN

ROOT = Path(os.environ.get("RKNN_WORK_DIR", str(Path(os.environ.get("Q1_RUN_DIR", "/data/runs/uav_cmkd_tta_q1")) / "rk3576_pmcc")))
ONNX_DIR = ROOT / "onnx"
OUT_DIR = ROOT / "rknn"
CALIB_DIR = Path(os.environ.get("RKNN_CALIB_DIR", "/data/runs/uav_cmkd_tta_rk3576/calib"))
CALIB = {"wg": str(CALIB_DIR / "calib_wg.txt"), "pb": str(CALIB_DIR / "calib_pb.txt")}
SPECS = [
    ("lraspp_wg_pmcc_s42", "wg", ["fp16", "int8"]),
    ("lraspp_pb_pmcc_s42", "pb", ["fp16", "int8"]),
    ("convnext_tiny_fpn_ref", "wg", ["fp16", "int8"]),
    ("swin_t_fpn_ref", "wg", ["fp16"]),
]


def convert_one(tag, calib_key, quant):
    onnx_p = ONNX_DIR / f"{tag}_1x3x600x600.onnx"
    if not onnx_p.exists():
        return {"tag": tag, "quant": quant, "status": "missing_onnx"}
    out_p = OUT_DIR / f"{tag}_{quant}.rknn"
    rknn = RKNN(verbose=False)
    t0 = time.time()
    try:
        ret = rknn.config(target_platform="rk3576", mean_values=[[0, 0, 0]],
                          std_values=[[255, 255, 255]], quantized_dtype="w8a8")
        if ret != 0: return {"tag": tag, "quant": quant, "status": "config_fail", "ret": ret}
        ret = rknn.load_onnx(model=str(onnx_p), input_size_list=[[1, 3, 600, 600]])
        if ret != 0: return {"tag": tag, "quant": quant, "status": "load_fail", "ret": ret}
        ret = rknn.build(do_quantization=(quant == "int8"), dataset=CALIB[calib_key] if quant == "int8" else None)
        if ret != 0: return {"tag": tag, "quant": quant, "status": "build_fail", "ret": ret}
        ret = rknn.export_rknn(str(out_p))
        if ret != 0: return {"tag": tag, "quant": quant, "status": "export_fail", "ret": ret}
        return {"tag": tag, "quant": quant, "status": "ok",
                "size_mb": round(out_p.stat().st_size / 1e6, 2),
                "elapsed_sec": round(time.time() - t0, 1)}
    except Exception as e:
        return {"tag": tag, "quant": quant, "status": "exception", "error": repr(e)}
    finally:
        rknn.release()


def _ensure_runtime_dirs():
    for _d in (OUT_DIR,):
        _d.mkdir(parents=True, exist_ok=True)

def main():
    _ensure_runtime_dirs()
    rep = []
    for tag, ck, qs in SPECS:
        for q in qs:
            print(f"[RKNN] {tag} ({q}) ...", flush=True)
            info = convert_one(tag, ck, q)
            rep.append(info)
            print("  ->", info, flush=True)
    (OUT_DIR / "rknn_convert_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("RKNN CONVERT DONE")


if __name__ == "__main__":
    main()
