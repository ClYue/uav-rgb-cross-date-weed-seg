#!/usr/bin/env python3
"""PyTorch GPU reference on the exact 8-bit board input tiles (isolates 8-bit input effect).

Run on the server with ~/yolo/bin/python:
  ~/yolo/bin/python eval_gpu_8bit.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

sys.path.insert(0, "/data/projects/uav_cmkd_tta")
import run_w24_full as w24  # noqa: E402

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.use_deterministic_algorithms(True, warn_only=True)

IMG_DIR = Path("/data/runs/uav_cmkd_tta_rk3576/eval/wg/images")
LBL_DIR = Path("/data/runs/uav_cmkd_tta_rk3576/eval/wg/labels")
CKPT = "/data/runs/uav_cmkd_tta_w24_det/best_lraspp_rgb_full_s42.pt"
OUT = Path("/data/runs/uav_cmkd_tta_rk3576/gpu_8bit_eval.json")


def update_cm(cm, pred, gt):
    m = (gt >= 0) & (gt < 3)
    cm += np.bincount(3 * gt[m] + pred[m], minlength=9).reshape(3, 3)


def metrics(cm):
    ious = []
    for c in range(3):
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


def main():
    torch.manual_seed(42)
    model = w24.build_arch("lraspp_mnv3", in_bands=3, num_classes=3).cuda()
    sd = torch.load(CKPT, map_location="cpu")
    model.load_state_dict(sd, strict=True)
    model.eval()
    cms = {k: np.zeros((3, 3), dtype=np.int64) for k in
           ("1v_all", "4v_all", "1v_d06", "1v_d15", "4v_d06", "4v_d15")}
    files = sorted(IMG_DIR.glob("*.png"))
    with torch.no_grad():
        for i, p in enumerate(files):
            img = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
            x = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).cuda()
            with torch.amp.autocast("cuda", dtype=torch.float16):
                p0 = F.softmax(model(x)["out"], dim=1)
                p1 = torch.flip(F.softmax(model(torch.flip(x, dims=[3]))["out"], dim=1), dims=[3])
                p2 = torch.flip(F.softmax(model(torch.flip(x, dims=[2]))["out"], dim=1), dims=[2])
                p3 = torch.flip(F.softmax(model(torch.flip(x, dims=[2, 3]))["out"], dim=1), dims=[2, 3])
                pavg = (p0 + p1 + p2 + p3) * 0.25
            pred1 = p0.argmax(1)[0].cpu().numpy().astype(np.uint8)
            pred4 = pavg.argmax(1)[0].cpu().numpy().astype(np.uint8)
            gt = np.asarray(Image.open(LBL_DIR / f"{p.stem}.png"), dtype=np.uint8)
            update_cm(cms["1v_all"], pred1, gt)
            update_cm(cms["4v_all"], pred4, gt)
            k = "d06" if p.stem.startswith("2023-06-06") else "d15"
            update_cm(cms[f"1v_{k}"], pred1, gt)
            update_cm(cms[f"4v_{k}"], pred4, gt)
            if (i + 1) % 20 == 0:
                print("done", i + 1, flush=True)
    res = {k: metrics(v) for k, v in cms.items()}
    res["note"] = "PyTorch FP16 AMP on 8-bit PNG board inputs (WeedsGalore seed42 rgb_full)"
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
