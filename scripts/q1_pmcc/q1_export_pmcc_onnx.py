#!/usr/bin/env python3
"""Export locked PM-CC mainline weights (WG s42, PB s42) + LayerNorm reference backbones
(ConvNeXt-Tiny-FPN, Swin-T-FPN) to static 600x600 ONNX for RK3576 RKNN conversion.

Run with ~/yolo/bin/python first (exports & verifies ONNX with onnxruntime), then run
convert_pmcc_rknn.py with ~/rknn_env/bin/python (rknn-toolkit2==2.3.2).
"""
import inspect
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q1_exp_layernorm_and_ptcc as q1m

RUN_DIR = Path(os.environ.get("Q1_RUN_DIR", "/data/runs/uav_cmkd_tta_q1"))
OUT_DIR = Path(os.environ.get("ONNX_OUT_DIR", str(RUN_DIR / "rk3576_pmcc" / "onnx")))
INPUT_SHAPE = (1, 3, 600, 600)


class Wrapper(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
    def forward(self, x):
        return self.m(x)["out"]


def export_one(tag, arch, ckpt_path=None, opset=12):
    torch.manual_seed(42)
    m = q1m.build_model(arch, in_bands=3, num_classes=3)
    if ckpt_path is not None:
        m.load_state_dict(torch.load(ckpt_path, map_location="cpu"), strict=True)
    m.eval()
    w = Wrapper(m).eval()
    x = torch.randn(*INPUT_SHAPE)
    with torch.no_grad():
        y = w(x)
    out_p = OUT_DIR / f"{tag}_1x3x600x600.onnx"
    kw = dict(input_names=["input"], output_names=["logits"], opset_version=opset, do_constant_folding=True)
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kw["dynamo"] = False
    try:
        with torch.no_grad():
            torch.onnx.export(w, (x,), str(out_p), **kw)
        info = {
            "tag": tag, "arch": arch, "status": "ok",
            "onnx_mb": round(out_p.stat().st_size / 1e6, 2),
            "out_shape": list(y.shape), "opset": opset,
        }
        try:
            import onnxruntime as ort
            sess = ort.InferenceSession(str(out_p), providers=["CPUExecutionProvider"])
            yo = sess.run(None, {"input": x.numpy()})[0]
            info["max_abs_diff"] = float(np.max(np.abs(yo - y.numpy())))
            info["argmax_agree"] = float((yo.argmax(1) == y.numpy().argmax(1)).mean())
        except Exception as e:
            info["ort_note"] = repr(e)
        return info
    except Exception as e:
        return {"tag": tag, "arch": arch, "status": "export_failed", "error": repr(e)}


def _ensure_runtime_dirs():
    for _d in (OUT_DIR,):
        _d.mkdir(parents=True, exist_ok=True)

def main():
    _ensure_runtime_dirs()
    ckpt_dir = RUN_DIR / "ckpts_pmcc_5seed"
    specs = [
        ("lraspp_wg_pmcc_s42", "lraspp_mnv3", ckpt_dir / "wg_pmcc_s42.pt", 12),
        ("lraspp_pb_pmcc_s42", "lraspp_mnv3", ckpt_dir / "pb_pmcc_s42.pt", 12),
        ("convnext_tiny_fpn_ref", "convnext_tiny_fpn", None, 13),
        ("swin_t_fpn_ref", "swin_t_fpn", None, 14),
    ]
    rep = []
    for tag, arch, ckpt, op in specs:
        print(f"[ONNX] {tag} ({arch}, opset={op}) ...", flush=True)
        info = export_one(tag, arch, ckpt, opset=op)
        rep.append(info)
        print("  ->", info, flush=True)
    (OUT_DIR / "export_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("ONNX EXPORT DONE")


if __name__ == "__main__":
    main()
