# Cross-Growth-Stage Pure-RGB UAV Crop–Weed Segmentation

Official deterministic code and experimental result logs for the manuscript:

> **Decomposing photometric and canopy-scale shifts for cross-growth-stage pure-RGB UAV mapping in site-specific weed management**  
> Chunlong Yue\*, Qian Li, Bo Peng, Kaikai Zhou, Junyi Zhang  
> *College of Energy and Intelligent Engineering, Henan University of Animal Husbandry and Economy, Zhengzhou 450046, China*

---

## Overview

This repository provides the deterministic training, zero-date-leakage evaluation, statistical testing, GPU latency benchmarking, and Rockchip RK3576 embedded NPU (INT8/FP16) deployment scripts—together with all JSON result logs underlying every table and figure in the manuscript.

### Key Findings (Deterministic 3-Seed Protocol: Seeds `42, 123, 2026`)

| Experiment / Benchmark | Metric | Result | Source Log |
|---|---|---:|---|
| WeedsGalore (maize, 2023) — Pooled split MS vs. RGB | mIoU gap | +1.24 (76.19% vs. 74.95%) | `results/mixed_split_det.json` |
| WeedsGalore — Strict cross-date MS vs. RGB | mIoU gap | **+9.44 (7.6× larger)** | `results/w24_results_det.json` |
| WeedsGalore — LRASPP-MNv3-L (3.22 M) RGB baseline → Ours + Geo-TTA | Unseen mIoU | **53.59% → 66.75%** (+13.16, *p* = 0.0159) | `results/w24_results_det.json` |
| WeedsGalore — Weed IoU (baseline → Ours + Geo-TTA) | Unseen Weed IoU | **29.76% → 52.26%** (+22.50) | `results/w24_results_det.json` |
| WeedsGalore — BN-TTA failure (LRASPP / DeepLabV3-MNv3) | Unseen mIoU $\Delta$ | **−8.17** (*p* = 0.0466) / **−9.07** (*p* = 0.0048) | `results/w24_results_det.json` |
| PhenoBench (sugar beet, 2020; 1,167 unseen tiles) — Zero-retuning transfer | Unseen mIoU | **67.32% → 73.95%** (8.6× lower seed SD) | `results/phenobench_results_det.json` |
| PhenoBench — BN-TTA failure at dense canopy (5 June, $n = 601$) | 5 Jun mIoU $\Delta$ | **−30.81** (*p* = 0.0453) | `results/phenobench_results_det.json` |
| GPU deployment (Quadro RTX 4000, 600×600 FP16) | 4-view batched | **17.04 ms (58.7 FPS)**, 5.65× faster than ResNet50 | `results/latency_geo_tta.json` |
| Embedded edge (RK3576 6-TOPS NPU, zero-leakage INT8, seed 42) | 4-view mIoU / latency | **67.47% maize / 74.50% beet**, **314.7 ms (3.2 FPS)** | `results/rk3576_edge_benchmark.json` |

---

## Repository Structure

```text
.
├── scripts/
│   ├── run_w24_full.py            # Core training, physical shift priors, Geo-TTA & BN-TTA
│   ├── run_w24_det.py             # Deterministic cuDNN wrapper for WeedsGalore (Tables 2, 3, 5)
│   ├── run_mixed_split.py         # Official pooled-split control (Table 2)
│   ├── run_w23_det.py             # Matched FP32 CMKD & auxiliary spectral-head control (Table 3 note)
│   ├── run_w23_base.py            # Matched FP32 RGB control
│   ├── run_phenobench_det.py      # Zero-retuning cross-crop validation on PhenoBench (Table 4)
│   ├── run_phenobench_vis_s42.py  # Seed-42 qualitative export for PhenoBench (Fig. 6)
│   ├── bench_geo_tta_latency.py   # GPU FP16 1-view / 4-view batched / 4-view sequential latency (Table 5)
│   ├── verify_stats.py            # Exact paired t-tests, 95% CIs, and Cohen's d verification
│   ├── verify_det_extra.py        # Additional deterministic checks
│   ├── edge_rk3576/               # ONNX export, zero-leakage INT8 calibration, RKNN conversion & board benchmarks (Table 6)
│   └── figures/                   # Publication figure generation scripts (Figs. 2–6)
├── results/                       # Deterministic JSON result logs for all tables and figures
├── requirements.txt
└── LICENSE
```

---

## Public Datasets

Both datasets used in this study are publicly available under open licenses and are not redistributed in this repository:

1. **WeedsGalore** (Maize, 2023; 5-band UAV, 156 tiles, 2.5 mm GSD, CC BY 4.0):  
   Celikkan et al. (2025), *IEEE/CVF WACV 2025*, pp. 4767–4777. DOI: `10.1109/WACV61041.2025.00467`
2. **PhenoBench** (Sugar beet, 2020; RGB UAV, 2,179 public train+val tiles, 1.0 mm GSD, CC BY-SA 4.0):  
   Weyler et al. (2024), *IEEE TPAMI*, 46(12), 9583–9594. DOI: `10.1109/TPAMI.2024.3419548`

---

## Quick Reproduction

### 1. Re-verify All Paper Statistics from Logged JSONs

```bash
python scripts/verify_stats.py
python scripts/edge_rk3576/verify_rk3576_data.py
```

### 2. Deterministic Training & Cross-Date Evaluation

Update `DATA_ROOT` and `OUT_DIR` at the top of the scripts to point to your local dataset directory, then run:

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8

# WeedsGalore strict cross-date ablation & cross-architecture (3 deterministic seeds)
python scripts/run_w24_det.py

# WeedsGalore official pooled-split control
python scripts/run_mixed_split.py

# PhenoBench zero-retuning cross-crop transfer (1,167 unseen tiles)
python scripts/run_phenobench_det.py

# GPU FP16 deployment latency (cudnn.benchmark=True)
python scripts/bench_geo_tta_latency.py
```

### 3. RK3576 Embedded INT8 Deployment (Leakage-Free Calibration)

```bash
# On x86_64 conversion host (rknn-toolkit2==2.3.2)
python scripts/edge_rk3576/export_rknn_onnx.py
python scripts/edge_rk3576/make_rk3576_calib.py
python scripts/edge_rk3576/convert_rknn.py

# On RK3576 arm64 board (rknn-toolkit-lite2==2.3.2, unprivileged user, performance governor)
python scripts/edge_rk3576/bench_rk3576_latency.py
python scripts/edge_rk3576/bench_rk3576_accuracy.py
python scripts/edge_rk3576/bench_rk3576_accuracy_pb.py
python scripts/edge_rk3576/bench_rk3576_sustained.py
```

---

## Reproducibility Note

All accuracy experiments enable `torch.backends.cudnn.deterministic = True`, `torch.backends.cudnn.benchmark = False`, `torch.use_deterministic_algorithms(True, warn_only=True)`, and `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Deployment latencies are benchmarked separately with `cudnn.benchmark = True` (15 warm-up + 60 timed passes).

## License

Released under the MIT License. See [LICENSE](LICENSE) for details.
