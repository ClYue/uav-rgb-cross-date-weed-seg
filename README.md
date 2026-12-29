# Cross-Growth-Stage Pure-RGB UAV Weed Mapping (PM-CC & Dual-TTA Diagnosis)

Official deterministic five-seed code, mechanistic diagnostics, and verified JSON result logs for the manuscript:

> **Why test-time adaptation collapses under canopy closure: Prior-matched canopy compositing for cross-growth-stage pure-RGB UAV weed mapping**  
> Chunlong Yue\*, Qian Li, Bo Peng, Kaikai Zhou, Junyi Zhang  
> *College of Energy and Intelligent Engineering, Henan University of Animal Husbandry and Economy, Zhengzhou 450046, China*

---

## Overview

This repository archives the complete unified **five-seed** (`42, 123, 2026, 7, 99`) experimental suite—covering 11 modern test-time adaptation (TTA) methods across BatchNorm (BN) and LayerNorm backbones, per-tile two-component BN mixture linearity ($R^2(l)$) and Wasserstein-2 ($W_2$) drift diagnostics, single-variable $\pi$-sweep and pre-registered `PI-BN` negative upper-bound tests, **Prior-Matched Canopy Compositing (`PM-CC`) + Frozen-BN Geo-TTA**, 0.25 m variable-rate boom prescription-map evaluation, and Rockchip RK3576 6-TOPS edge NPU compilation/benchmarking.

### Key Unified Five-Seed Findings (`n = 5`, `df = 4`)

| Experiment / Benchmark | Metric | Result | Source Log |
|---|---|---:|---|
| WeedsGalore (maize, 2023) — Pooled vs. strict cross-date MS–RGB gap | mIoU gap | +1.24 pooled → **+9.59 cross-date (7.7×)** | `results/q1_pmcc/q1_master_verified.json` |
| Dual TTA collapse — Mode 1 (BN prior shift, AdaBN / Shallow-16 BN) | Unseen mIoU $\Delta$ | **−8.74** (WG) / **−24.42** to **−33.90** (PB) | `results/q1_pmcc/q1_master_verified.json` |
| Dual TTA collapse — Mode 2 (Entropy minority collapse, ConvNeXt Tent-LN) | PB Weed IoU $\Delta$ | **−12.16** (`46.44% → 34.28%`, *p* = 0.0042) | `results/q1_pmcc/q1_master_verified.json` |
| Shallow BN $W_2$ drift reduction via `PM-CC` at canopy closure | Shallow $W_2$ $\Delta$ | **−65.9%** (WG Jun 15) / **−50.1%** (PB Jun 5, 12× SD) | `results/q1_pmcc/q1_master_verified.json` |
| WeedsGalore — LRASPP-MNv3 (3.22 M) Base → `PM-CC + Geo-TTA` | Unseen mIoU / Weed | **67.14 ± 0.87%** (+13.24, *p* = 0.00022) / **52.60%** | `results/q1_pmcc/q1_master_verified.json` |
| WeedsGalore — Pure-RGB `PM-CC` vs. 5-ch MS 4v / Fair `MS5+ZCP` ceiling | Unseen mIoU | Beats MS4v **+2.98** (*p* = 0.0363); **97.2%** of 69.08% | `results/q1_pmcc/q1_master_verified.json` |
| WeedsGalore — 4-architecture transfer (`DeepLabV3`, `ConvNeXt-T`, `Swin-T`) | Unseen mIoU | **59.04% / 67.84% / 67.91%** (beats MS4v on 3/4) | `results/q1_pmcc/q1_master_verified.json` |
| PhenoBench (sugar beet, 2020; 1,167 tiles) — Zero-retuning `PM-CC` rescue | Unseen mIoU | **74.19 ± 1.64%** (4.4× tighter SD; ConvNeXt **81.25%**) | `results/q1_pmcc/q1_master_verified.json` |
| 0.25 m boom prescription maps — Omission / Sprayed area | Omission / Non-spray | **3.63%** WG (98.45% capture); **17.9–26.5%** PB (**81.4–81.6%**) | `results/q1_pmcc/q1_master_verified.json` |
| RK3576 6-TOPS NPU — Static INT8 binary & real-board throughput | Size / 4v / 1v | **6.94 MB** (61× smaller than Swin-T), **3.1 / 8.9 FPS** | `results/q1_pmcc/rknn_convert_report.json` |

---

## Repository Structure

```text
.
├── scripts/
│   ├── q1_pmcc/                    # Unified 5-seed Q1 suite (main manuscript)
│   │   ├── q1_exp_wg_5seed.py      # WeedsGalore 4-arch × 5-seed + 11-method TTA + BN W2 + 0.25m maps
│   │   ├── q1_exp_pb_5seed.py      # PhenoBench 2-paradigm × 5-seed + 11-method TTA + Tent-LN
│   │   ├── q1_exp_pmcc_ab.py       # PM-CC 5-seed training & evaluation (LRASPP, WG & PB)
│   │   ├── q1_exp_pmcc_xarch.py    # PM-CC 5-seed cross-architecture transfer (WG)
│   │   ├── q1_exp_pb_cn_pmcc.py    # PM-CC 5-seed ConvNeXt-Tiny-FPN (PB)
│   │   ├── q1_exp_pibn.py          # Linearity R^2(l), pi-sweep & GT-Oracle PI-BN diagnostic
│   │   ├── q1_exp_pibn_confirm.py  # Pre-registered confirmatory ExG PI-BN 5-seed evaluation
│   │   ├── q1_export_pmcc_onnx.py  # Static 600×600 ONNX export & argmax fidelity verification
│   │   ├── q1_convert_pmcc_rknn.py # RK3576 RKNN FP16/INT8 compilation across LRASPP/ConvNeXt/Swin-T
│   │   ├── q1_build_master_metrics.py # Master verified JSON aggregator (single source of truth)
│   │   ├── q1_make_figures.py      # Publication vector PDF/PNG generator (Figs. 1–6 & Graphical Abstract)
│   │   └── q1_audit_manuscript.py  # Automated metric-consistency auditor
│   ├── edge_rk3576/                # Real-board Kickpi K7 RK3576 latency, 5-min thermal & INT8 eval
│   └── ...                         # Archived initial 3-seed control scripts
├── results/
│   ├── q1_pmcc/                    # Master verified JSON + gzipped 5-seed experimental logs
│   └── ...                         # RK3576 real-board benchmark logs & pooled-split reference
├── requirements.txt
└── LICENSE
```

---

## Public Datasets

Both public benchmarks are available under open licenses and are not redistributed here:

1. **WeedsGalore** (Maize, 2023; 5-band UAV, 156 tiles, 2.5 mm GSD, CC BY 4.0):  
   Celikkan et al. (2025), *IEEE/CVF WACV 2025*, pp. 4767–4777. DOI: `10.1109/WACV61041.2025.00467`
2. **PhenoBench** (Sugar beet, 2020; RGB UAV, 2,179 public train+val tiles, 1.0 mm GSD, CC BY-SA 4.0):  
   Weyler et al. (2024), *IEEE TPAMI*, 46(12), 9583–9594. DOI: `10.1109/TPAMI.2024.3419548`

---

## Quick Verification

```bash
# 1. Rebuild master verified metrics JSON from logged 5-seed runs
python scripts/q1_pmcc/q1_build_master_metrics.py

# 2. Regenerate all 6 publication figures + Graphical Abstract
python scripts/q1_pmcc/q1_make_figures.py
```

## License

Released under the MIT License. See [LICENSE](LICENSE) for details.
