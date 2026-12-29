#!/usr/bin/env python3
"""Materialise RK3576 board-ready evaluation sets (8-bit RGB 600x600 PNG + label PNG).

Matches training preprocessing exactly:
  - WeedsGalore: 16-bit bands -> round(v/257) -> 8-bit RGB; labels: np.where(lbl>1, 2, lbl).
  - PhenoBench: 1024x1024 RGB -> bilinear resize 600x600; labels:
    {1,3}->1 (crop), {2,4}->2 (weed), nearest resize 600x600.
Only unseen June test tiles (WG: 06-06 + 06-15) and PhenoBench test dates (05-26 + 06-05).

Outputs under /data/runs/uav_cmkd_tta_rk3576/eval:
  wg/images/*.png, wg/labels/*.png
  pb/images/*.png, pb/labels/*.png
  meta.json / wg_test.txt / pb_test.txt
"""
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

WG_ROOT = Path(os.environ.get("WG_ROOT", "/data/datasets/uav_cmkd_tta/weedsgalore-dataset"))
PB_ROOT = Path(os.environ.get("PB_ROOT", "/data/datasets/uav_cmkd_tta/phenobench"))
OUT = Path(os.environ.get("RKNN_EVAL_DIR", "/data/runs/uav_cmkd_tta_rk3576/eval"))


def build_wg():
    img_dir = OUT / "wg" / "images"
    lbl_dir = OUT / "wg" / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    ids = []
    for d in ("2023-06-06", "2023-06-15"):
        ids += sorted({f.name.rsplit("_", 1)[0] for f in (WG_ROOT / d / "images").glob("*_R.png")})
    lines = []
    for sid in ids:
        d = sid[:10]
        bands = []
        for ch in ("R", "G", "B"):
            arr = np.asarray(Image.open(WG_ROOT / d / "images" / f"{sid}_{ch}.png"))
            assert arr.dtype == np.uint16
            bands.append(np.rint(arr.astype(np.float32) / 257.0).clip(0, 255).astype(np.uint8))
        Image.fromarray(np.stack(bands, axis=-1), mode="RGB").save(img_dir / f"{sid}.png")
        lbl = np.asarray(Image.open(WG_ROOT / d / "semantics" / f"{sid}.png"), dtype=np.uint8)
        lbl = np.where(lbl > 1, 2, lbl).astype(np.uint8)
        Image.fromarray(lbl, mode="L").save(lbl_dir / f"{sid}.png")
        lines.append(f"{sid},{d}")
    (OUT / "wg_test.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"wg_n": len(ids), "wg_d06": sum(1 for s in ids if s.startswith("2023-06-06")),
            "wg_d15": sum(1 for s in ids if s.startswith("2023-06-15"))}


def build_pb():
    img_src, sem_src = PB_ROOT / "images", PB_ROOT / "semantics"
    img_dir = OUT / "pb" / "images"
    lbl_dir = OUT / "pb" / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    sem_names = {p.name for p in sem_src.glob("*.png")}
    names = [p.name for p in sorted(img_src.glob("*.png")) if p.name in sem_names]
    test = [n for n in names if n[:5] in ("05-26", "06-05")]
    lines = []
    for name in test:
        im = Image.open(img_src / name).convert("RGB")
        if im.size != (600, 600):
            im = im.resize((600, 600), Image.BILINEAR)
        im.save(img_dir / name)
        raw = np.asarray(Image.open(sem_src / name))
        lbl = np.zeros(raw.shape, dtype=np.uint8)
        lbl[(raw == 1) | (raw == 3)] = 1
        lbl[(raw == 2) | (raw == 4)] = 2
        li = Image.fromarray(lbl, mode="L")
        if li.size != (600, 600):
            li = li.resize((600, 600), Image.NEAREST)
        li.save(lbl_dir / name)
        lines.append(f"{name},{name[:5]}")
    (OUT / "pb_test.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"pb_n": len(test), "pb_d26": sum(1 for n in test if n.startswith("05-26")),
            "pb_d05": sum(1 for n in test if n.startswith("06-05"))}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {}
    meta.update(build_wg())
    meta.update(build_pb())
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    for sub in ("wg", "pb"):
        n_img = len(list((OUT / sub / "images").glob("*.png")))
        n_lbl = len(list((OUT / sub / "labels").glob("*.png")))
        mb = sum(p.stat().st_size for p in (OUT / sub).rglob("*.png")) / 1e6
        print(sub, "images", n_img, "labels", n_lbl, f"total {mb:.1f} MB")


if __name__ == "__main__":
    main()
