#!/usr/bin/env python3
"""RK3576 board-side PhenoBench unseen-date accuracy check (FP16 vs INT8, 1-view vs 4-view Geo-TTA).

Run on the board with ~/rk3576_edge/venv:
  ~/rk3576_edge/venv/bin/python bench_rk3576_accuracy_pb.py --model lraspp_mnv3_pb_s42_fp16 --core 0
  ~/rk3576_edge/venv/bin/python bench_rk3576_accuracy_pb.py --model lraspp_mnv3_pb_s42_int8 --core 1
"""
import argparse
import json
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image
from rknnlite.api import RKNNLite

ROOT = Path.home() / "rk3576_edge"
IMG_DIR = ROOT / "eval" / "pb" / "images"
LBL_DIR = ROOT / "eval" / "pb" / "labels"
MODEL_DIR = ROOT / "models"
OUT_DIR = ROOT / "results"
NUM_CLASSES = 3


def softmax_np(logits):
    x = logits - logits.max(axis=0, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=0, keepdims=True)


def view_probs(rknn, img_hwc):
    x = img_hwc[None]
    variants = [
        (x, None),
        (x[:, :, ::-1, :], 2),
        (x[:, ::-1, :, :], 1),
        (x[:, ::-1, ::-1, :], (1, 2)),
    ]
    out = []
    for arr, flip_axes in variants:
        logits = rknn.inference(inputs=[arr])[0][0]
        p = softmax_np(logits.astype(np.float32))
        if flip_axes is not None:
            p = np.flip(p, axis=flip_axes)
        out.append(np.ascontiguousarray(p))
    return out


def update_cm(cm, pred, gt):
    mask = (gt >= 0) & (gt < NUM_CLASSES)
    cm += np.bincount(NUM_CLASSES * gt[mask] + pred[mask], minlength=NUM_CLASSES ** 2).reshape(3, 3)


def metrics_from_cm(cm):
    ious = []
    for c in range(NUM_CLASSES):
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--core", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    core_mask = RKNNLite.NPU_CORE_0 if args.core == 0 else RKNNLite.NPU_CORE_1
    rknn = RKNNLite(verbose=False)
    if rknn.load_rknn(str(MODEL_DIR / f"{args.model}.rknn")) != 0:
        raise RuntimeError("load_rknn failed")
    if rknn.init_runtime(core_mask=core_mask) != 0:
        raise RuntimeError("init_runtime failed")

    cms = {k: np.zeros((3, 3), dtype=np.int64) for k in
           ("1v_all", "4v_all", "1v_d26", "1v_d05", "4v_d26", "4v_d05")}
    files = sorted(IMG_DIR.glob("*.png"))
    if args.limit:
        files = files[: args.limit]
    t0 = time.time()
    for i, p in enumerate(files):
        sid = p.stem
        img = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
        gt = np.asarray(Image.open(LBL_DIR / f"{sid}.png"), dtype=np.uint8)
        assert img.shape == (600, 600, 3) and gt.shape == (600, 600), (sid, img.shape, gt.shape)
        probs = view_probs(rknn, img)
        p1 = probs[0].argmax(axis=0).astype(np.uint8)
        pavg = (probs[0] + probs[1] + probs[2] + probs[3]) * 0.25
        p4 = pavg.argmax(axis=0).astype(np.uint8)
        update_cm(cms["1v_all"], p1, gt)
        update_cm(cms["4v_all"], p4, gt)
        key = "d26" if sid.startswith("05-26") else "d05"
        update_cm(cms[f"1v_{key}"], p1, gt)
        update_cm(cms[f"4v_{key}"], p4, gt)
        if (i + 1) % 100 == 0:
            print(f"  [{args.model}] {i + 1}/{len(files)} ({time.time() - t0:.0f}s)", flush=True)
    rknn.release()

    res = {
        "model": args.model,
        "dataset": "PhenoBench unseen test (05-26 + 06-05)",
        "n_images": len(files),
        "core": args.core,
        "elapsed_sec": round(time.time() - t0, 1),
        "1v": metrics_from_cm(cms["1v_all"]),
        "4v": metrics_from_cm(cms["4v_all"]),
        "1v_d26": metrics_from_cm(cms["1v_d26"]),
        "1v_d05": metrics_from_cm(cms["1v_d05"]),
        "4v_d26": metrics_from_cm(cms["4v_d26"]),
        "4v_d05": metrics_from_cm(cms["4v_d05"]),
        "confusion_1v": cms["1v_all"].tolist(),
        "confusion_4v": cms["4v_all"].tolist(),
    }
    out_path = OUT_DIR / f"accuracy_pb_{args.model}.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("model", "n_images", "1v", "4v", "4v_d05")}, indent=2), flush=True)
    print("DONE ->", out_path)


if __name__ == "__main__":
    main()
