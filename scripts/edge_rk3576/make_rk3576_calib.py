#!/usr/bin/env python3
"""Build zero-leakage RKNN INT8 calibration sets for the RK3576 edge benchmark.

Rules:
  - WeedsGalore: only the 80 early-season May training tiles (05-25 + 05-30,
    seed=42 shuffle split), never the June test dates. 16-bit bands are mapped
    to 8-bit RGB exactly as the board will see them: round(v16 / 257).
  - PhenoBench: only samples from the 810 training tiles of 2020-05-15
    (seed=42 split, val=202 excluded), resized to 600x600 bilinear like the
    training/eval pipeline, 8-bit RGB.

Outputs under /data/runs/uav_cmkd_tta_rk3576/calib:
  wg/*.png, pb/*.png, calib_wg.txt, calib_pb.txt, calib_meta.json
"""
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

WG_ROOT = Path("/data/datasets/uav_cmkd_tta/weedsgalore-dataset")
PB_ROOT = Path("/data/datasets/uav_cmkd_tta/phenobench")
OUT_DIR = Path("/data/runs/uav_cmkd_tta_rk3576/calib")
N_PB = 100


def wg_train_ids():
    by_date = {}
    for d in sorted(p.name for p in WG_ROOT.iterdir() if p.is_dir() and p.name.startswith("2023-")):
        ids = sorted({f.name.rsplit("_", 1)[0] for f in (WG_ROOT / d / "images").glob("*_R.png")})
        by_date[d] = ids
    early = by_date["2023-05-25"] + by_date["2023-05-30"]
    random.seed(42)
    random.shuffle(early)
    tr_ids, va_ids = early[:80], early[80:]
    assert set(s[:10] for s in tr_ids + va_ids).isdisjoint({"2023-06-06", "2023-06-15"})
    return tr_ids, va_ids


def build_wg():
    tr_ids, va_ids = wg_train_ids()
    out_dir = OUT_DIR / "wg"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for sid in tr_ids:
        d = sid[:10]
        bands = []
        for ch in ("R", "G", "B"):
            arr = np.asarray(Image.open(WG_ROOT / d / "images" / f"{sid}_{ch}.png"))
            assert arr.dtype == np.uint16, (sid, ch, arr.dtype)
            bands.append(np.rint(arr.astype(np.float32) / 257.0).clip(0, 255).astype(np.uint8))
        rgb = np.stack(bands, axis=-1)
        rel = f"wg/{sid}.png"
        Image.fromarray(rgb, mode="RGB").save(OUT_DIR / rel, optimize=False)
        paths.append(str(OUT_DIR / rel))
    (OUT_DIR / "calib_wg.txt").write_text("\n".join(paths) + "\n", encoding="utf-8")
    return {"wg_train": len(tr_ids), "wg_val": len(va_ids), "wg_calib": len(paths)}


def pb_train_ids():
    img_dir = PB_ROOT / "images"
    sem_dir = PB_ROOT / "semantics"
    sem_names = {p.name for p in sem_dir.glob("*.png")}
    by_date = {}
    for p in sorted(img_dir.glob("*.png")):
        if p.name in sem_names:
            by_date.setdefault(p.name[:5], []).append(p.name)
    early = list(by_date["05-15"])
    random.seed(42)
    random.shuffle(early)
    n_val = int(round(len(early) * 0.2))
    tr_ids, va_ids = early[n_val:], early[:n_val]
    assert len(tr_ids) == 810 and len(va_ids) == 202, (len(tr_ids), len(va_ids))
    return tr_ids, va_ids


def build_pb():
    tr_ids, va_ids = pb_train_ids()
    rng = random.Random(42)
    chosen = sorted(rng.sample(tr_ids, N_PB))
    out_dir = OUT_DIR / "pb"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in chosen:
        im = Image.open(PB_ROOT / "images" / name).convert("RGB")
        if im.size != (600, 600):
            im = im.resize((600, 600), Image.BILINEAR)
        rel = f"pb/{name}"
        im.save(OUT_DIR / rel)
        paths.append(str(OUT_DIR / rel))
    (OUT_DIR / "calib_pb.txt").write_text("\n".join(paths) + "\n", encoding="utf-8")
    return {"pb_train": len(tr_ids), "pb_val": len(va_ids), "pb_calib": len(paths)}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = {}
    meta.update(build_wg())
    meta.update(build_pb())
    meta["wg_sources"] = "16-bit uint16 bands -> round(v/257) -> 8-bit RGB PNG"
    meta["pb_sources"] = "2020-05-15 train split only, 600x600 bilinear RGB PNG"
    meta["seed"] = 42
    (OUT_DIR / "calib_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    print("first wg png size:", (OUT_DIR / "wg" / (wg_train_ids()[0][0] + ".png")).stat().st_size)
    for sub in ("wg", "pb"):
        pngs = list((OUT_DIR / sub).glob("*.png"))
        print(sub, "files:", len(pngs), "total MB:", round(sum(p.stat().st_size for p in pngs) / 1e6, 1))
    # sanity: ensure both splits do not touch June / 05-26 / 06-05 files
    assert "2023-06" not in (OUT_DIR / "calib_wg.txt").read_text()
    pb_txt = (OUT_DIR / "calib_pb.txt").read_text()
    assert "05-26" not in pb_txt and "06-05" not in pb_txt
    print("leakage checks passed")


if __name__ == "__main__":
    main()
