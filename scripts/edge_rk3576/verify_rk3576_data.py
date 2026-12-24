#!/usr/bin/env python3
"""Server-side verification of RK3576 eval/calib data integrity (run with ~/yolo/bin/python)."""
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image

WG = Path("/data/datasets/uav_cmkd_tta/weedsgalore-dataset")
PB = Path("/data/datasets/uav_cmkd_tta/phenobench")
EVAL = Path("/data/runs/uav_cmkd_tta_rk3576/eval")
CAL = Path("/data/runs/uav_cmkd_tta_rk3576/calib")

print("=== counts ===")
for sub in ("wg", "pb"):
    ni = len(list((EVAL / sub / "images").glob("*.png")))
    nl = len(list((EVAL / sub / "labels").glob("*.png")))
    print(sub, "images", ni, "labels", nl)
    assert ni == nl

print("=== WG label priors vs paper (d06 plant 8.9%, d15 plant 42.2%) ===")
for date, key in (("2023-06-06", "d06"), ("2023-06-15", "d15")):
    lbls = sorted((EVAL / "wg" / "labels").glob(f"{date}_*.png"))
    tot = crop = weed = 0
    for p in lbls:
        a = np.asarray(Image.open(p))
        tot += a.size
        crop += int((a == 1).sum())
        weed += int((a == 2).sum())
    print(key, "n", len(lbls), "crop%", round(100 * crop / tot, 2), "weed%", round(100 * weed / tot, 2),
          "plant%", round(100 * (crop + weed) / tot, 2))

print("=== PB label priors vs paper (d26 plant 11.4%, d05 plant 25.7%) ===")
for date, key in (("05-26", "d26"), ("06-05", "d05")):
    lbls = sorted((EVAL / "pb" / "labels").glob(f"{date}_*.png"))
    tot = crop = weed = 0
    for p in lbls:
        a = np.asarray(Image.open(p))
        tot += a.size
        crop += int((a == 1).sum())
        weed += int((a == 2).sum())
    print(key, "n", len(lbls), "crop%", round(100 * crop / tot, 2), "weed%", round(100 * weed / tot, 2),
          "plant%", round(100 * (crop + weed) / tot, 2))

print("=== WG eval image parity: round(uint16/257) == saved 8-bit RGB ===")
ids = sorted(p.stem for p in (EVAL / "wg" / "images").glob("*.png"))
for sid in ids[:3] + ids[-3:]:
    d = sid[:10]
    bands = []
    for ch in ("R", "G", "B"):
        a = np.asarray(Image.open(WG / d / "images" / f"{sid}_{ch}.png"))
        assert a.dtype == np.uint16
        bands.append(np.rint(a.astype(np.float32) / 257.0).clip(0, 255).astype(np.uint8))
    expect = np.stack(bands, axis=-1)
    got = np.asarray(Image.open(EVAL / "wg" / "images" / f"{sid}.png").convert("RGB"))
    assert np.array_equal(expect, got), sid
print("WG parity OK on 6 samples")

print("=== PB eval image parity: bilinear resize of original == saved ===")
names = sorted(p.name for p in (EVAL / "pb" / "images").glob("*.png"))
for name in names[:3] + names[-3:]:
    im = Image.open(PB / "images" / name).convert("RGB")
    if im.size != (600, 600):
        im = im.resize((600, 600), Image.BILINEAR)
    expect = np.asarray(im)
    got = np.asarray(Image.open(EVAL / "pb" / "images" / name).convert("RGB"))
    assert np.array_equal(expect, got), name
print("PB parity OK on 6 samples")

print("=== calib leakage re-check ===")
wg_txt = (CAL / "calib_wg.txt").read_text()
pb_txt = (CAL / "calib_pb.txt").read_text()
assert "2023-06" not in wg_txt
assert "05-26" not in pb_txt and "06-05" not in pb_txt
wg_ids = [Path(l).stem for l in wg_txt.splitlines() if l.strip()]
assert all(i.startswith(("2023-05-25", "2023-05-30")) for i in wg_ids)
# WG calib must be subset of the 80 train ids (seed42 split)
by_date = {}
for d in sorted(p.name for p in WG.iterdir() if p.is_dir() and p.name.startswith("2023-")):
    by_date[d] = sorted({f.name.rsplit("_", 1)[0] for f in (WG / d / "images").glob("*_R.png")})
early = by_date["2023-05-25"] + by_date["2023-05-30"]
random.seed(42)
random.shuffle(early)
train80 = set(early[:80])
assert set(wg_ids) <= train80, "calib contains non-train tiles"
print("WG calib", len(wg_ids), "all within train80; PB calib", len([l for l in pb_txt.splitlines() if l.strip()]), "all 05-15")
assert all(Path(l).name.startswith("05-15") for l in pb_txt.splitlines() if l.strip())
print("ALL_SERVER_CHECKS: PASS")
