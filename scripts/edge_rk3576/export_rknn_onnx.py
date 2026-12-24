#!/usr/bin/env python3
"""Export seeded PyTorch segmentation models to static single-frame ONNX for RK3576.

Run on the x86_64 training server with the training venv (torch + torchvision):
  ~/yolo/bin/python export_rknn_onnx.py

Outputs (under OUT_DIR):
  lraspp_mnv3_wg_s42_1x3x600x600.onnx   (WeedsGalore rgb_full seed 42 weights)
  lraspp_mnv3_pb_s42_1x3x600x600.onnx   (PhenoBench rgb_full seed 42 weights)
  deeplabv3_mnv3_1x3x600x600.onnx       (random-init, latency/volume reference only)
  deeplabv3_r50_1x3x600x600.onnx        (random-init, latency/volume reference only)
  export_report.json
"""
import hashlib
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

PROJECT_DIR = Path("/data/projects/uav_cmkd_tta")
sys.path.insert(0, str(PROJECT_DIR))
import run_w24_full as w24  # noqa: E402

OUT_DIR = Path("/data/runs/uav_cmkd_tta_rk3576/onnx")
OPSET = 12
INPUT_SHAPE = (1, 3, 600, 600)

SPECS = [
    # tag, arch, checkpoint (None => random init), true-trained flag
    ("lraspp_mnv3_wg_s42", "lraspp_mnv3",
     "/data/runs/uav_cmkd_tta_w24_det/best_lraspp_rgb_full_s42.pt", True),
    ("lraspp_mnv3_pb_s42", "lraspp_mnv3",
     "/data/runs/uav_cmkd_tta_phenobench_det/qualitative/pb_full_s42.pt", True),
    ("deeplabv3_mnv3", "deeplabv3_mnv3", None, False),
    ("deeplabv3_r50", "deeplabv3_r50", None, False),
]


class SegLogitsWrapper(nn.Module):
    """torchvision segmentation model -> plain logits tensor (B, 3, H, W)."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x)["out"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_one(tag: str, arch: str, ckpt: str | None, trained: bool, opset: int = OPSET):
    torch.manual_seed(42)
    np.random.seed(42)
    model = w24.build_arch(arch, in_bands=3, num_classes=3)
    if ckpt:
        state = torch.load(ckpt, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state, strict=True)
    model.eval()
    wrapper = SegLogitsWrapper(model).eval()

    x = torch.randn(*INPUT_SHAPE)
    with torch.no_grad():
        y = wrapper(x)

    out_path = OUT_DIR / f"{tag}_{INPUT_SHAPE[0]}x3x600x600.onnx"
    kwargs = dict(
        input_names=["input"],
        output_names=["logits"],
        opset_version=opset,
        do_constant_folding=True,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    with torch.no_grad():
        torch.onnx.export(wrapper, (x,), str(out_path), **kwargs)

    import onnx
    import onnxruntime as ort

    onnx.checker.check_model(str(out_path))
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    y_onnx = sess.run(None, {"input": x.numpy()})[0]
    y_torch = y.numpy()
    diff = float(np.max(np.abs(y_onnx - y_torch)))
    agree = float((y_onnx.argmax(1) == y_torch.argmax(1)).mean())
    info = {
        "tag": tag,
        "arch": arch,
        "checkpoint": ckpt,
        "weights": "trained_seed42" if trained else "random_init_reference_only",
        "opset": opset,
        "input_shape": list(INPUT_SHAPE),
        "output_shape": list(y_onnx.shape),
        "onnx_mb": round(out_path.stat().st_size / 1e6, 2),
        "max_abs_logit_diff": diff,
        "argmax_agreement": agree,
        "sha256": sha256_file(out_path),
    }
    del sess, model, wrapper
    return info


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = []
    for tag, arch, ckpt, trained in SPECS:
        print(f"[export] {tag} ...", flush=True)
        info = export_one(tag, arch, ckpt, trained)
        report.append(info)
        print(
            f"  -> {info['onnx_mb']} MB | max|dlogit|={info['max_abs_logit_diff']:.3e} "
            f"| argmax agree={info['argmax_agreement']:.6f}",
            flush=True,
        )
    (OUT_DIR / "export_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print("ALL DONE ->", OUT_DIR / "export_report.json")


if __name__ == "__main__":
    main()
