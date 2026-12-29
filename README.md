# Cross-Growth-Stage Pure-RGB UAV Weed Mapping (PM-CC & Dual-TTA Diagnosis)

Official deterministic five-seed code, mechanistic diagnostics, unified publication figures, and verified JSON result logs for the manuscript:

> **Why test-time adaptation collapses under canopy closure: Prior-matched canopy compositing for cross-growth-stage pure-RGB UAV weed mapping**  
> Chunlong Yue\*, Qian Li, Bo Peng, Kaikai Zhou, Junyi Zhang  
> *College of Energy and Intelligent Engineering, Henan University of Animal Husbandry and Economy, Zhengzhou 450046, China*

---

## Overview

This repository archives the unified **five-seed** (`42, 123, 2026, 7, 99`) experimental suite: 20 BN-family test-time adaptation (TTA) configurations (including streaming momentum-smoothed EMA AdaBN at $\beta \in \{0.90, 0.99\}$ and two-pass Global Pooled AdaBN) plus LayerNorm entropy adaptation across BatchNorm (BN) and BatchNorm-free LayerNorm/GroupNorm backbones, per-tile two-component BN mixture linearity ($R^2(l)$) and Wasserstein-2 ($W_2$) drift diagnostics, single-variable $\pi$-sweep and pre-registered `PI-BN` tests, **Prior-Matched Canopy Compositing (`PM-CC`) + Frozen-BN Geo-TTA**, nominal 0.25 m boom prescription-map evaluation, qualitative unseen-date segmentation overlays, and Rockchip RK3576 6-TOPS edge NPU compilation, latency/thermal benchmarking, and **direct on-board PM-CC FP16/INT8 accuracy scoring**.

### Key Unified Five-Seed Findings (`n = 5`, `df = 4`)

| Experiment / Benchmark | Metric | Result | Source Log |
|---|---|---|---|
| WeedsGalore (maize, 2023) — Pooled vs. strict cross-date MS–RGB gap | mIoU gap | +1.24 pooled (3-seed ref.) → **+9.59 cross-date (7.7×)** | `results/q1_pmcc/q1_master_verified.json` |
| Dual TTA collapse — Mode 1 (BN prior shift: Stateless / EMA / Global AdaBN) | Unseen mIoU Δ | **−5.03 to −8.74** (WG; Global −8.54, *p* = 0.0010) / **−19.89 to −26.22** (PB; EMA $\beta$=0.99 −26.22, *p* = 4.4e−5; Shallow-16 −33.90) | `q1_master_verified.json`, `q1_ema_adabn_5seed.json` |
| Dual TTA collapse — Mode 2 (Entropy minority collapse, ConvNeXt Tent-LN) | PB Weed IoU Δ | **−12.16** (`46.44% → 34.28%`, *p* = 0.0042) | `results/q1_pmcc/q1_master_verified.json` |
| Shallow BN $W_2$ drift reduction via `PM-CC` at closure (vs. Base) | Shallow $W_2$ Δ | **−65.9%** (WG Jun 15) / **−50.1%** (PB Jun 5; 11.8× tighter SD vs. Naive Full) | `results/q1_pmcc/q1_master_verified.json` |
| WeedsGalore — LRASPP-MNv3 (3.22 M) Base → `PM-CC + Geo-TTA` | Unseen mIoU / Weed | **67.14 ± 0.87%** (4v vs Base 1v +13.24, *p* = 0.00022; 1v vs 1v +11.79, *p* = 0.00046) / **52.60%** | `results/q1_pmcc/q1_master_verified.json` |
| WeedsGalore — Pure-RGB `PM-CC` vs. 5-ch MS 4v / `MS5+ZCP` ceiling | Unseen mIoU | Beats MS5 Ref 4v **+2.98** (*p* = 0.0363); **97.2%** of 69.08% | `results/q1_pmcc/q1_master_verified.json` |
| WeedsGalore — 4-architecture transfer | PM-CC 4v mIoU | **67.14 / 59.04 / 67.84 / 67.91%** (beats standard MS5 Ref on 3/4) | `results/q1_pmcc/q1_master_verified.json` |
| PhenoBench (1,167 unseen tiles) — Zero-retuning `PM-CC` rescue | Unseen mIoU | **74.19 ± 1.64%** (min seed 71.61%; SD 4.4× tighter than Naive Full; ConvNeXt **81.25%**) | `results/q1_pmcc/q1_master_verified.json` |
| 0.25 m boom prescription maps — Omission / Sprayed area | Omission / Non-spray | **3.63%** WG (98.45% capture); **17.89%** (ConvNeXt) to **26.50%** (LRASPP) on PB (**81.4–81.6%** theoretical non-sprayed area) | `results/q1_pmcc/q1_master_verified.json` |
| RK3576 6-TOPS NPU — Static INT8 binary & board throughput | Size / 4v / 1v | **6.94 MB**, **3.1 FPS** (4v dual-core 320.8 ms) / **8.9 FPS** (1v dual-core 112.4 ms); 2.42% drift over 5 min | `results/q1_pmcc/rknn_convert_report.json`, `rk3576_latency_*.json` |
| RK3576 direct PM-CC seed-42 board accuracy (all unseen tiles) | Board 4v mIoU (FP16 → INT8) | **WG: 67.91% → 68.25%** (60 tiles); **PB: 74.79% → 75.03%** (1,167 tiles); desktop PyTorch reference 67.92% / 74.79% | `results/q1_pmcc/rk3576_accuracy_*_pmcc_*.json` |

---

## Repository Structure

```text
.
├── scripts/
│   ├── q1_pmcc/                        # Unified 5-seed Q1 suite (main manuscript)
│   │   ├── q1_exp_layernorm_and_ptcc.py # Core model builders, soft Dice loss, photometric block, metrics, Tent-LN
│   │   ├── q1_probe_tta_and_drift.py    # 17 BN-family TTA evaluators + Tent-LN and 47-layer BN W2 drift hooks
│   │   ├── q1_exp_ema_adabn.py          # 5-seed streaming EMA AdaBN (beta=0.90, 0.99) & Global Pooled AdaBN controls
│   │   ├── q1_stats_and_tables.py       # Exact paired t-tests (Student-t), Cohen's dz, per-tile bootstrap & Wilcoxon
│   │   ├── q1_exp_wg_5seed.py           # WeedsGalore multi-backbone × 5-seed benchmark & TTA/drift/prescription eval
│   │   ├── q1_exp_pb_5seed.py           # PhenoBench LRASPP/ConvNeXt 5-seed benchmark, TTA & prescription maps
│   │   ├── q1_exp_pmcc_ab.py            # PM-CC + RW-Crop 5-seed training & evaluation (LRASPP, WG & PB)
│   │   ├── q1_exp_pmcc_xarch.py         # PM-CC 5-seed cross-architecture transfer (DeepLabV3, ConvNeXt, Swin-T on WG)
│   │   ├── q1_exp_pb_cn_pmcc.py         # PM-CC 5-seed ConvNeXt on PhenoBench
│   │   ├── q1_exp_pibn.py               # Linearity R^2(l), pi-sweep & exploratory PI-BN / oracle upper-bound tests
│   │   ├── q1_exp_pibn_confirm.py       # Pre-registered confirmatory ExG PI-BN 5-seed evaluation (frozen config)
│   │   ├── q1_export_pmcc_onnx.py       # Static 600×600 ONNX export & onnxruntime argmax verification
│   │   ├── q1_convert_pmcc_rknn.py      # rknn-toolkit2 2.3.2 FP16/INT8 compilation across architectures
│   │   ├── q1_build_master_metrics.py   # Rebuilds master JSON from archived logs (.json/.gz), with --verify mode
│   │   ├── q1_make_figures.py           # Unified generator for vector PDF/PNG quantitative figures + Graphical Abstract
│   │   ├── q1_make_fig8_qualitative_maps.py # Qualitative 4x5 unseen-date segmentation & 0.25 m boom-grid renderer
│   │   └── q1_audit_manuscript.py       # Automated metric-presence audit against master JSON
│   └── edge_rk3576/                    # Kickpi K7 real-board latency, 5-min thermal & INT8/FP16 accuracy runners
├── results/
│   └── q1_pmcc/                        # Master verified JSON + gzipped 5-seed logs + board JSONs + diagnostic log
├── assets/
│   └── fig1_assets/                    # Small field thumbnails for Fig. 1/2 (see NOTICE.txt for CC licenses)
├── figures/                            # Created on demand by figure generator (PDF + PNG outputs)
├── requirements.txt
└── LICENSE
```

---

## Installation

- Python 3.10+; install Python dependencies with `pip install -r requirements.txt`.
- Only **numpy, scipy, pillow, matplotlib** are needed for CPU verification of logged metrics (`--verify`) and figure regeneration; **PyTorch/torchvision** is needed only for GPU training/inference; **onnx / onnxruntime** for ONNX verification; **rknn-toolkit2==2.3.2** on an x86_64 Linux host for RKNN compilation (and `rknn-toolkit-lite2==2.3.2` on the RK3576 board).
- Training scripts enable deterministic execution (`cudnn.deterministic = True`, `cudnn.benchmark = False`, `torch.use_deterministic_algorithms(True, warn_only=True)`, and `CUBLAS_WORKSPACE_CONFIG=:4096:8`). All primary GPU runs reported in the manuscript were executed with **PyTorch `2.14.1+cu130`**, **torchvision `0.29.2+cu132`**, **CUDA `13.0`**, on an **NVIDIA Quadro RTX 4000 (8 GB)** GPU.

## Public Datasets and Path Configuration

Both datasets are public and are not redistributed as full images here:

1. **WeedsGalore** (Maize, 2023; 5-band UAV, 156 tiles, 2.5 mm GSD, CC BY 4.0): Celikkan et al. (2025), *IEEE/CVF WACV 2025*, pp. 4767–4777. DOI `10.1109/WACV61041.2025.00467`.
2. **PhenoBench** (Sugar beet, 2020; RGB UAV, 2,179 public train/val tiles, 1.0 mm GSD, CC BY-SA 4.0): Weyler et al. (2024), *IEEE TPAMI*, 46(12), 9583–9594. DOI `10.1109/TPAMI.2024.3419548`.

Scripts use the original server paths as defaults, overridable by environment variables so no source edits are needed on another machine:

| Environment variable | Purpose | Original server default |
|---|---|---|
| `WG_ROOT` | Local WeedsGalore dataset root | `/data/datasets/uav_cmkd_tta/weedsgalore-dataset` |
| `PB_ROOT` | Local PhenoBench dataset root | `/data/datasets/uav_cmkd_tta/phenobench` |
| `Q1_RUN_DIR` | Working directory for run JSON outputs and saved checkpoints | `/data/runs/uav_cmkd_tta_q1` |
| `Q1_DATA_DIR` | Input directory of archived JSON/gz result logs | `<repo>/results/q1_pmcc` |
| `FIG_OUT_DIR` | Output directory for regenerated PDF/PNG figures | `<repo>/figures` |
| `RKNN_EVAL_DIR` | Directory of 8-bit 600×600 unseen test PNGs/labels generated by `make_rk3576_eval.py` (used by board benchmarks and qualitative figure renderer) | `/data/runs/uav_cmkd_tta_rk3576/eval` |
| `ONNX_OUT_DIR` / `RKNN_WORK_DIR` / `RKNN_CALIB_DIR` | ONNX export, RKNN build, and early-date calibration list directories | Under `Q1_RUN_DIR/rk3576_pmcc` and server calibration path |

Small display thumbnails in `assets/fig1_assets/` are adapted crops of the public datasets and remain under their respective dataset licenses (WeedsGalore CC BY 4.0; PhenoBench CC BY-SA 4.0; see `assets/fig1_assets/NOTICE.txt`). All source code is MIT licensed.

---

## Quick Verification (Tested End-to-End Without GPU or PyTorch)

The following commands were executed on an isolated copy of this repository (excluding `.git`) and passed:

```bash
# 1. Zero-side-effect check (~3 s on CPU): rebuild all master metrics from archived .json/.json.gz
#    logs and assert exact equality with archived results/q1_pmcc/q1_master_verified.json.
python scripts/q1_pmcc/q1_build_master_metrics.py --verify

# Optional: write a freshly rebuilt copy to another path instead
python scripts/q1_pmcc/q1_build_master_metrics.py --out rebuilt_master.json

# 2. Regenerate all 8 vector PDF figures (+ PNG previews) and Graphical Abstract from repo logs (~40 s CPU)
#    Outputs to ./figures/ (override with FIG_OUT_DIR=/some/dir).
python scripts/q1_pmcc/q1_make_figures.py

# 3. Check formatted manuscript metric presence against master JSON (optional: set MANUSCRIPT_TEX=/path/to/file.tex)
python scripts/q1_pmcc/q1_audit_manuscript.py
```

In isolated verification, regenerated metrics were field-for-field identical to the archived master JSON and the eight log-based quantitative figures plus Graphical Abstract (nine PNGs in total) matched the manuscript's PNG exports with pixel mean absolute difference 0.0. To regenerate the checkpoint-based qualitative segmentation figure (`fig8_qualitative_maps.pdf/.png`) on a GPU host with saved seed-42 checkpoints under `Q1_RUN_DIR` (`ckpts_wg_5seed`, `ckpts_pb_5seed`, `ckpts_pmcc_5seed`):

```bash
python scripts/edge_rk3576/make_rk3576_eval.py             # materialise 8-bit unseen eval tiles under RKNN_EVAL_DIR
python scripts/q1_pmcc/q1_make_fig8_qualitative_maps.py    # render qualitative 4x5 segmentation + 0.25 m boom-grid figure
```

---

## Full Retraining and Edge Deployment Pipeline (GPU / NPU Host Required)

Training requires a CUDA GPU and PyTorch (`torch>=2.1`, `torchvision>=0.16`). Set `WG_ROOT`, `PB_ROOT`, and `Q1_RUN_DIR` to your local paths. All training runs are incremental/resumable and skip completed `(config, seed)` pairs in the output JSON.

```bash
export WG_ROOT=/path/to/weedsgalore-dataset
export PB_ROOT=/path/to/phenobench
export Q1_RUN_DIR=/path/to/q1_runs

# 1. Main WeedsGalore & PhenoBench 5-seed benchmarks (Base, MS refs, augmentation ladder, cross-arch)
python scripts/q1_pmcc/q1_exp_wg_5seed.py --group lraspp   # then: deeplab, swin, convnext
python scripts/q1_pmcc/q1_exp_wg_5seed.py --group deeplab
python scripts/q1_pmcc/q1_exp_wg_5seed.py --group swin
python scripts/q1_pmcc/q1_exp_wg_5seed.py --group convnext
python scripts/q1_pmcc/q1_exp_pb_5seed.py --group lraspp
python scripts/q1_pmcc/q1_exp_pb_5seed.py --group convnext

# 2. PM-CC 5-seed runs (LRASPP WG+PB, cross-arch WG, PB ConvNeXt)
python scripts/q1_pmcc/q1_exp_pmcc_ab.py
python scripts/q1_pmcc/q1_exp_pmcc_xarch.py
python scripts/q1_pmcc/q1_exp_pb_cn_pmcc.py

# 3. Mechanistic and pre-registered PI-BN tests
python scripts/q1_pmcc/q1_exp_pibn.py
python scripts/q1_pmcc/q1_exp_pibn_confirm.py

# 4. Export static 600x600 ONNX models from saved PM-CC seed-42 weights and compile RKNN binaries
python scripts/q1_pmcc/q1_export_pmcc_onnx.py      # host with torch + onnxruntime
python scripts/q1_pmcc/q1_convert_pmcc_rknn.py     # x86_64 Linux host with rknn-toolkit2==2.3.2

# 5. Copy .rknn files and early-date-only INT8 calibration lists to the Kickpi K7 board
#    and run the board benchmarks in scripts/edge_rk3576/.
```

Exact calibration protocol: INT8 calibration lists are restricted strictly to early-season training tiles (`calib_wg.txt` and `calib_pb.txt` from `05-15` PB training pool and early-date WG training pool). Target-date unseen tiles are never used for calibration or BN updates.

## License

Source code is released under the MIT License (see [LICENSE](LICENSE)). Dataset thumbnails in `assets/fig1_assets/` remain under their respective dataset licenses as detailed in `assets/fig1_assets/NOTICE.txt`.
