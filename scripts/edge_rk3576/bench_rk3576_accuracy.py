#!/usr/bin/env python3
"""RK3576 board-side unseen-date accuracy check (FP16 vs INT8, 1-view vs 4-view Geo-TTA).

Runs on the board with ~/rk3576_edge/venv:
  ~/rk3576_edge/venv/bin/python bench_rk3576_accuracy.py [--models tag1,tag2]

Protocol matches run_w24_full.py compute_metrics exactly (global pixel confusion
matrix, bg/crop/weed IoU, overall mIoU, plant mIoU; per-date splits 06-06 / 06-15).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
from rknnlite.api import RKNNLite

ROOT = Path.home() / "rk3576_edge"
IMG_DIR = ROOT / "eval" / "wg" / "images"
LBL_DIR = ROOT / "eval" / "wg" / "labels"
MODEL_DIR = ROOT / "models"
OUT_DIR = ROOT / "results"
NUM_CLASSES = 3


def softmax_np(logits: np.ndarray) -> np.ndarray:
    x = logits - logits.max(axis=0, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=0, keepdims=True)


def view_probs(rknn: RKNNLite, img_hwc: np.ndarray):
    """Return [p0, p1, p2, p3] aligned back to original orientation (3,H,W)."""
    x = img_hwc[None]  # 1,H,W,3
    variants = [
        (x, None),
        (x[:, :, ::-1, :], 2),
        (x[:, ::-1, :, :], 1),
        (x[:, ::-1, ::-1, :], (1, 2)),
    ]
    out = []
    for arr, flip_axes in variants:
        logits = rknn.inference(inputs=[arr])[0][0]  # (3,H,W)
        p = softmax_np(logits.astype(np.float32))
        if flip_axes is not None:
            p = np.flip(p, axis=flip_axes)
        out.append(np.ascontiguousarray(p))
    return out


def update_cm(cm: np.ndarray, pred: np.ndarray, gt: np.ndarray):
    mask = (gt >= 0) & (gt < NUM_CLASSES)
    cm += np.bincount(NUM_CLASSES * gt[mask] + pred[mask], minlength=NUM_CLASSES ** 2).reshape(3, 3)


def metrics_from_cm(cm: np.ndarray):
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


def evaluate_model(tag: str, core_mask=None):
    rknn = RKNNLite(verbose=False)
    ret = rknn.load_rknn(str(MODEL_DIR / f"{tag}.rknn"))
    if ret != 0:
        raise RuntimeError(f"load_rknn failed {tag}: {ret}")
    if core_mask is None:
        core_mask = RKNNLite.NPU_CORE_0
    ret = rknn.init_runtime(core_mask=core_mask)
    if ret != 0:
        raise RuntimeError(f"init_runtime failed {tag}: {ret}")

    cms = {
        "1v_all": np.zeros((3, 3), dtype=np.int64),
        "4v_all": np.zeros((3, 3), dtype=np.int64),
        "1v_d06": np.zeros((3, 3), dtype=np.int64),
        "1v_d15": np.zeros((3, 3), dtype=np.int64),
        "4v_d06": np.zeros((3, 3), dtype=np.int64),
        "4v_d15": np.zeros((3, 3), dtype=np.int64),
    }
    files = sorted(IMG_DIR.glob("*.png"))
    t0 = time.time()
    for i, p in enumerate(files):
        sid = p.stem
        img = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
        gt = np.asarray(Image.open(LBL_DIR / f"{sid}.png"), dtype=np.uint8)
        assert img.shape == (600, 600, 3) and gt.shape == (600, 600), (img.shape, gt.shape)
        probs = view_probs(rknn, img)
        p1 = probs[0].argmax(axis=0).astype(np.uint8)
        pavg = (probs[0] + probs[1] + probs[2] + probs[3]) * 0.25
        p4 = pavg.argmax(axis=0).astype(np.uint8)
        update_cm(cms["1v_all"], p1, gt)
        update_cm(cms["4v_all"], p4, gt)
        key = "d06" if sid.startswith("2023-06-06") else "d15"
        update_cm(cms[f"1v_{key}"], p1, gt)
        update_cm(cms[f"4v_{key}"], p4, gt)
        if (i + 1) % 10 == 0:
            print(f"  [{tag}] {i + 1}/{len(files)} ({time.time() - t0:.0f}s)", flush=True)
    rknn.release()

    res = {
        "model": tag,
        "n_images": len(files),
        "elapsed_sec": round(time.time() - t0, 1),
        "1v": metrics_from_cm(cms["1v_all"]),
        "4v": metrics_from_cm(cms["4v_all"]),
        "1v_d06": metrics_from_cm(cms["1v_d06"]),
        "1v_d15": metrics_from_cm(cms["1v_d15"]),
        "4v_d06": metrics_from_cm(cms["4v_d06"]),
        "4v_d15": metrics_from_cm(cms["4v_d15"]),
        "confusion_1v": cms["1v_all"].tolist(),
        "confusion_4v": cms["4v_all"].tolist(),
    }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="lraspp_mnv3_wg_s42_fp16,lraspp_mnv3_wg_s42_int8")
    ap.add_argument("--out", default=str(OUT_DIR / "accuracy_wg.json"))
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out)
    all_res = json.loads(out_path.read_text()) if out_path.exists() else []
    for tag in [s for s in args.models.split(",") if s]:
        print(f"=== evaluate {tag} ===", flush=True)
        r = evaluate_model(tag)
        all_res = [x for x in all_res if x["model"] != tag] + [r]
        out_path.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
        print(json.dumps({k: r[k] for k in ("model", "1v", "4v", "1v_d15", "4v_d15")}, indent=2), flush=True)
    print("DONE ->", out_path)


if __name__ == "__main__":
    main()
